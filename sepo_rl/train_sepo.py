"""Actor-Critic PPO-SEPO training for an instruction-tuned SEDD policy."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch

from sepo_rl.neighbors import select_anchor_neighbor
from sepo_rl.sedd_policy import (
    AnchorSNISState,
    SeddPolicy,
    canonicalize_after_eos,
    estimate_anchor_log_marginal_from_state,
    generate_completion,
    sample_anchor_snis_state,
)
from sepo_rl.sepo_math import all_neighbor_sepo_objective, masked_categorical_kl
from sepo_rl.shards import ShardedTensorDataset


SMOKE_TRAINING_CONFIG_KEYS = (
    "model_path",
    "actor_checkpoint",
    "helpful_reward_model_dir",
    "helpful_reward_max_length",
    "critic_lora_rank",
    "train_data",
    "valid_data",
    "updates",
    "ppo_epochs",
    "completion_tokens",
    "denoising_steps",
    "sampling_eps",
    "score_time",
    "anchor_snis_samples",
    "anchor_snis_chunk_size",
    "kl_trace_points",
    "ppo_epsilon",
    "ppo_ratio_reduction",
    "kl_beta",
    "actor_lr",
    "critic_lr",
    "adam_betas",
    "weight_decay",
    "grad_clip",
    "eos_token_id",
    "max_length",
    "save_best_only",
    "save_full_state",
    "save_top_k",
    "checkpoint_metric",
    "policy_prompt_template",
    "policy_tokenizer_dir",
)


class TopKCheckpoint:
    """Retain the best SEPO checkpoints without depending on RM training code."""

    def __init__(self, output_dir, mode, top_k):
        if mode not in {"min", "max"}:
            raise ValueError("mode must be 'min' or 'max'")
        if int(top_k) <= 0:
            raise ValueError("top_k must be positive")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.top_k = int(top_k)
        self.records = []

    @property
    def best_metric(self):
        return None if not self.records else self.records[0]["metric"]

    def _sorted(self, records):
        return sorted(
            records,
            key=lambda item: (item["metric"], -item["step"]),
            reverse=self.mode == "max",
        )

    def would_improve(self, metric):
        metric = float(metric)
        if len(self.records) < self.top_k:
            return True
        worst = self.records[-1]["metric"]
        return metric < worst if self.mode == "min" else metric > worst

    def _write_manifest(self):
        payload = [
            {"metric": record["metric"], "step": record["step"], "path": record["path"]}
            for record in self.records
        ]
        temporary = self.output_dir / "top_k.json.tmp"
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, self.output_dir / "top_k.json")

    def _update_best_alias(self):
        best_path = self.output_dir / self.records[0]["path"]
        temporary = self.output_dir / "best.pt.tmp"
        temporary.unlink(missing_ok=True)
        os.link(best_path, temporary)
        os.replace(temporary, self.output_dir / "best.pt")

    def update(self, metric, state):
        metric = float(metric)
        if not self.would_improve(metric):
            return False
        if "step" not in state:
            raise ValueError("top-K checkpoint state must include step")
        step = int(state["step"])
        filename = f"best_step_{step}.pt"
        candidate = {"metric": metric, "step": step, "path": filename}
        retained = self._sorted(
            [record for record in self.records if record["step"] != step] + [candidate]
        )[: self.top_k]
        if candidate not in retained:
            return False

        payload = dict(state)
        payload["best_metric"] = metric
        temporary = self.output_dir / f"{filename}.tmp"
        torch.save(payload, temporary)
        os.replace(temporary, self.output_dir / filename)
        retained_paths = {record["path"] for record in retained}
        for record in self.records:
            if record["path"] not in retained_paths:
                (self.output_dir / record["path"]).unlink(missing_ok=True)
        self.records = retained
        self._write_manifest()
        self._update_best_alias()
        return True


def smoke_config_signature(config):
    payload = {key: config.get(key) for key in SMOKE_TRAINING_CONFIG_KEYS}
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _format_duration(seconds):
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def compute_regularized_reward(
    reward: torch.Tensor,
    sampled_kl: torch.Tensor,
    *,
    beta: float,
) -> torch.Tensor:
    if beta < 0:
        raise ValueError("beta must be non-negative")
    if reward.shape != sampled_kl.shape:
        raise ValueError("reward and sampled_kl must have the same shape")
    return reward - float(beta) * sampled_kl


def select_checkpoint_metric(evaluation, metric_name):
    if metric_name not in {"reward", "regularized_reward"}:
        raise ValueError(
            "checkpoint_metric must be 'reward' or 'regularized_reward'"
        )
    metric = float(evaluation[metric_name])
    if not math.isfinite(metric):
        raise ValueError(f"checkpoint metric {metric_name} is not finite")
    return metric


def encode_legacy_policy_prompt(tokenizer, prompt_ids, *, prompt_limit):
    prompt_limit = int(prompt_limit)
    text = tokenizer.decode(prompt_ids.tolist(), skip_special_tokens=False)
    assistant_suffix = "\n\nAssistant:\n"
    if not text.endswith(assistant_suffix):
        raise ValueError("HH policy prompt must end with an Assistant marker")
    body = text[:-len(assistant_suffix)].strip()
    prefix_ids = tokenizer.encode("Instruction:\n", add_special_tokens=False)
    suffix_ids = tokenizer.encode("\n\nResponse:\n", add_special_tokens=False)
    body_ids = tokenizer.encode(body, add_special_tokens=False)
    body_budget = prompt_limit - len(prefix_ids) - len(suffix_ids)
    if body_budget <= 0:
        raise ValueError("prompt_limit is too small for the legacy template")
    encoded = prefix_ids + body_ids[-body_budget:] + suffix_ids
    return torch.tensor(encoded, dtype=torch.long)


def load_policy_tokenizer(config, *, tokenizer_class=None):
    if tokenizer_class is None:
        from transformers import GPT2TokenizerFast

        tokenizer_class = GPT2TokenizerFast
    tokenizer_dir = config.get("policy_tokenizer_dir")
    if not tokenizer_dir:
        raise ValueError("policy_tokenizer_dir is required for legacy prompts")
    return tokenizer_class.from_pretrained(
        tokenizer_dir,
        local_files_only=True,
    )


def completion_variable_mask(
    completion: torch.Tensor,
    *,
    eos_token_id: int,
) -> torch.Tensor:
    """Mark generated tokens through the first EOS, excluding EOS padding."""

    if completion.ndim != 2:
        raise ValueError("completion must have shape [batch, length]")
    eos = completion.eq(int(eos_token_id))
    eos_count = eos.cumsum(dim=-1)
    return eos_count.eq(0) | (eos & eos_count.eq(1))


def assess_smoke_run(
    history,
    *,
    baseline_evaluation,
    final_evaluation,
    parameter_delta,
    elapsed_seconds,
    production_budget_hours,
    minimum_projected_updates=1000,
):
    """Apply conservative numerical, quality, and runtime gates to a smoke run."""

    required = (
        "actor/loss",
        "actor/grad_norm",
        "actor/advantage",
        "actor/sampled_kl",
        "actor/clipped_fraction",
        "actor/ratio_mean",
        "critic/loss",
    )
    complete = len(history) >= 100
    finite = complete and all(
        key in metrics and math.isfinite(float(metrics[key]))
        for metrics in history
        for key in required
    )
    if history:
        advantages = torch.tensor(
            [float(metrics.get("actor/advantage", float("nan"))) for metrics in history]
        )
        gradient_norms = torch.tensor(
            [float(metrics.get("actor/grad_norm", float("nan"))) for metrics in history]
        )
        tail = history[-min(20, len(history)):]
        head = history[:min(20, len(history))]
        tail_clipping = sum(float(item.get("actor/clipped_fraction", 1.0)) for item in tail) / len(tail)
        head_kl = sum(float(item.get("actor/sampled_kl", float("inf"))) for item in head) / len(head)
        tail_kl = sum(float(item.get("actor/sampled_kl", float("inf"))) for item in tail) / len(tail)
        tail_ratio = sum(float(item.get("actor/ratio_mean", float("inf"))) for item in tail) / len(tail)
        advantage_std = float(advantages.std(unbiased=False))
        excessive_grad_fraction = float((gradient_norms > 10.0).float().mean())
    else:
        tail_clipping = head_kl = tail_kl = tail_ratio = float("inf")
        advantage_std = 0.0
        excessive_grad_fraction = 1.0

    mean_step_time = float(elapsed_seconds) / max(len(history), 1)
    projected_updates = int(
        float(production_budget_hours) * 3600.0 / max(mean_step_time, 1e-9)
    )
    baseline_reward = float(baseline_evaluation["regularized_reward"])
    final_reward = float(final_evaluation["regularized_reward"])
    gates = {
        "completed_100_updates": complete,
        "all_metrics_finite": finite,
        "actor_parameters_changed": float(parameter_delta) > 1e-8,
        "advantage_has_signal": math.isfinite(advantage_std) and advantage_std > 1e-4,
        "gradient_norm_controlled": excessive_grad_fraction <= 0.8,
        "clipping_not_saturated": math.isfinite(tail_clipping) and tail_clipping < 0.8,
        "ratio_stable": math.isfinite(tail_ratio) and 0.5 <= tail_ratio <= 1.5,
        "kl_stable": math.isfinite(tail_kl) and tail_kl <= max(0.5, 10.0 * max(head_kl, 0.0) + 0.05),
        "heldout_not_regressed": final_reward >= baseline_reward - 0.25,
        "runtime_viable": projected_updates >= int(minimum_projected_updates),
    }
    return {
        "format_version": 1,
        "passed": all(gates.values()),
        "gates": gates,
        "updates": len(history),
        "mean_step_time_seconds": mean_step_time,
        "projected_updates": projected_updates,
        "production_budget_hours": float(production_budget_hours),
        "parameter_delta": float(parameter_delta),
        "advantage_std": advantage_std,
        "tail_clipped_fraction": tail_clipping,
        "tail_ratio_mean": tail_ratio,
        "head_kl_mean": head_kl,
        "tail_kl_mean": tail_kl,
        "baseline_regularized_reward": baseline_reward,
        "final_regularized_reward": final_reward,
    }


def _trainable_parameters(model):
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def _cpu_state_dict(model, *, trainable_only=False):
    trainable_names = None
    if trainable_only:
        trainable_names = {
            name for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
    return {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
        if trainable_names is None or name in trainable_names
    }


def _autocast_context(device):
    if device.type != "cuda":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


def _gather_anchor(log_scores, positions, tokens):
    rows = torch.arange(log_scores.shape[0], device=log_scores.device)
    return log_scores[rows, positions, tokens]


@dataclass(frozen=True)
class SepoRollout:
    sequence: torch.Tensor
    attention_mask: torch.Tensor
    variable_mask: torch.Tensor
    anchor_positions: torch.Tensor
    anchor_tokens: torch.Tensor
    old_anchor_log_score: torch.Tensor
    old_anchor_log_pi: torch.Tensor
    anchor_snis_state: AnchorSNISState
    advantage: torch.Tensor
    target_reward: torch.Tensor
    raw_reward: torch.Tensor
    sampled_kl: torch.Tensor


class ShardedPromptSource:
    """Iterate randomly ordered shards while keeping reads shard-local."""

    def __init__(
        self,
        train_dataset,
        valid_dataset,
        *,
        seed,
        eval_prompts,
        prompt_transform=None,
    ):
        if eval_prompts <= 0:
            raise ValueError("eval_prompts must be positive")
        self.train_dataset = train_dataset
        self.valid_dataset = valid_dataset
        self.generator = torch.Generator().manual_seed(int(seed))
        self.prompt_transform = prompt_transform
        self._train_iterator = iter(())
        self._validation = [
            self._prompt_from_item(valid_dataset[index])
            for index in range(min(int(eval_prompts), len(valid_dataset)))
        ]

    @classmethod
    def from_paths(
        cls,
        train_path,
        valid_path,
        *,
        seed,
        eval_prompts,
        prompt_transform=None,
    ):
        return cls(
            ShardedTensorDataset(train_path),
            ShardedTensorDataset(valid_path),
            seed=seed,
            eval_prompts=eval_prompts,
            prompt_transform=prompt_transform,
        )

    def _prompt_from_item(self, item):
        length = int(item["length"])
        if length <= 0:
            raise ValueError("SEPO prompt length must be positive")
        prompt = item["input_ids"][:length].long().clone()
        if self.prompt_transform is not None:
            prompt = self.prompt_transform(prompt)
        return prompt

    def _epoch_indices(self):
        shard_order = torch.randperm(
            len(self.train_dataset.shards),
            generator=self.generator,
        ).tolist()
        shard_start = 0
        starts = []
        for offset in self.train_dataset.offsets:
            starts.append(shard_start)
            shard_start = int(offset)
        for shard_index in shard_order:
            start = starts[shard_index]
            count = int(self.train_dataset.shards[shard_index]["count"])
            row_order = torch.randperm(count, generator=self.generator).tolist()
            for row_index in row_order:
                yield start + row_index

    def next_train_prompt(self):
        try:
            index = next(self._train_iterator)
        except StopIteration:
            self._train_iterator = iter(self._epoch_indices())
            index = next(self._train_iterator)
        return self._prompt_from_item(self.train_dataset[index])

    def validation_prompts(self):
        return [prompt.clone() for prompt in self._validation]


class SeddSEPOBackend:
    """Actor-Critic PPO-SEPO backend using one SNIS anchor per completion."""

    def __init__(
        self,
        *,
        actor_policy,
        old_policy,
        reference_policy,
        reward_model,
        critic,
        prompt_source,
        actor_optimizer,
        critic_optimizer,
        config,
        device,
        generator,
    ):
        self.actor_policy = actor_policy
        self.old_policy = old_policy
        self.reference_policy = reference_policy
        self.reward_model = reward_model
        self.critic = critic
        self.prompt_source = prompt_source
        self.actor_optimizer = actor_optimizer
        self.critic_optimizer = critic_optimizer
        self.config = dict(config)
        self.device = torch.device(device)
        self.generator = generator
        self._actor_steps_since_refresh = 0
        self.score_time = self.config.get("score_time")
        if self.score_time is None:
            steps = int(self.config["denoising_steps"])
            eps = float(self.config.get("sampling_eps", 1e-5))
            self.score_time = (1.0 - eps) / steps

        self.actor_policy.model.eval()
        self.old_policy.model.eval()
        self.reference_policy.model.eval()
        self.reward_model.eval()
        self.critic.eval()
        self.old_policy.model.requires_grad_(False)
        self.reference_policy.model.requires_grad_(False)
        self.reward_model.requires_grad_(False)

    def _seeded_generator(self, seed):
        return torch.Generator(device=self.device).manual_seed(int(seed))

    def _next_snis_seed(self):
        return int(
            torch.randint(
                0,
                2**31 - 1,
                (1,),
                device=self.device,
                generator=self.generator,
            ).item()
        )

    def _generation(self, policy, prompt, *, generator=None):
        result = generate_completion(
            policy,
            prompt,
            completion_tokens=int(self.config["completion_tokens"]),
            steps=int(self.config["denoising_steps"]),
            eps=float(self.config.get("sampling_eps", 1e-5)),
            eos_token_id=int(self.config["eos_token_id"]),
            generator=self.generator if generator is None else generator,
            trace_points=int(self.config.get("kl_trace_points", 8)),
        )
        sequence = result.sequence
        completion = result.answer
        if sequence.ndim == 1:
            sequence = sequence.unsqueeze(0)
            completion = completion.unsqueeze(0)
        completion = canonicalize_after_eos(
            completion,
            int(self.config["eos_token_id"]),
        )
        sequence = torch.cat((sequence[:, : result.prompt_length], completion), dim=-1)
        completion_mask = completion_variable_mask(
            completion,
            eos_token_id=int(self.config["eos_token_id"]),
        )
        prompt_mask = torch.ones(
            (sequence.shape[0], result.prompt_length),
            device=sequence.device,
            dtype=torch.bool,
        )
        variable_mask = torch.cat((torch.zeros_like(prompt_mask), completion_mask), dim=-1)
        attention_mask = torch.cat((prompt_mask, completion_mask), dim=-1)
        return result, sequence, attention_mask, variable_mask

    def _anchor_snis_state(
        self,
        policy,
        sequence,
        variable_mask,
        anchor_positions,
        anchor_tokens,
        *,
        seed,
    ):
        return sample_anchor_snis_state(
            policy,
            sequence,
            anchor_positions=anchor_positions,
            anchor_tokens=anchor_tokens,
            variable_mask=variable_mask,
            time=self.score_time,
            num_samples=int(self.config.get("anchor_snis_samples", 4)),
            generator=self._seeded_generator(seed),
        )

    def _anchor_marginal(self, policy, state):
        return estimate_anchor_log_marginal_from_state(
            policy,
            state,
            time=self.score_time,
            chunk_size=int(self.config.get("anchor_snis_chunk_size", 4)),
        )

    @torch.no_grad()
    def _trajectory_kl(self, policy, reference_policy, result, variable_mask):
        if result.trace_sequences is None or result.trace_times is None:
            return torch.zeros(variable_mask.shape[0], device=self.device)
        trace_count, batch, length = result.trace_sequences.shape
        flat_sequences = result.trace_sequences.reshape(trace_count * batch, length)
        flat_times = result.trace_times.reshape(trace_count * batch, 1)
        old_probabilities = policy.transition_probabilities(
            flat_sequences,
            flat_times,
            result.trace_step_size,
        )
        reference_probabilities = reference_policy.transition_probabilities(
            flat_sequences,
            flat_times,
            result.trace_step_size,
        )
        vocab = old_probabilities.shape[-1]
        old_probabilities = old_probabilities.reshape(
            trace_count, batch, length, vocab
        ).permute(1, 0, 2, 3)
        reference_probabilities = reference_probabilities.reshape(
            trace_count, batch, length, vocab
        ).permute(1, 0, 2, 3)
        trace_states = result.trace_sequences.permute(1, 0, 2)
        valid_states = variable_mask[:, None, :] & trace_states.eq(
            int(policy.mask_token_id)
        )
        return masked_categorical_kl(
            old_probabilities,
            reference_probabilities,
            valid_states,
        )

    def _reward_and_value(self, sequence, attention_mask, variable_mask):
        with torch.no_grad(), _autocast_context(self.device):
            reward = self.reward_model(sequence, attention_mask, variable_mask).float()
            value = self.critic(sequence, attention_mask, variable_mask).float()
        return reward, value

    def sample_old(self):
        prompt = self.prompt_source.next_train_prompt().to(
            self.device, dtype=torch.long, non_blocking=True
        )
        result, sequence, attention_mask, variable_mask = self._generation(
            self.old_policy, prompt
        )
        snis_seed = self._next_snis_seed()
        with torch.no_grad():
            old_log_scores = self.old_policy.log_scores(sequence, self.score_time)
            old_log_scores = old_log_scores[..., : self.old_policy.data_vocab_size]
            anchor = select_anchor_neighbor(
                old_log_scores,
                sequence,
                variable_mask,
            )
            old_anchor_log_score = _gather_anchor(
                old_log_scores,
                anchor.positions,
                anchor.tokens,
            ).detach()
        anchor_snis_state = self._anchor_snis_state(
            self.old_policy,
            sequence,
            variable_mask,
            anchor.positions,
            anchor.tokens,
            seed=snis_seed,
        )
        old_anchor_log_pi, _ = self._anchor_marginal(
            self.old_policy,
            anchor_snis_state,
        )
        sampled_kl = self._trajectory_kl(
            self.old_policy,
            self.reference_policy,
            result,
            variable_mask,
        )
        raw_reward, value = self._reward_and_value(
            sequence, attention_mask, variable_mask
        )
        target_reward = compute_regularized_reward(
            raw_reward,
            sampled_kl,
            beta=float(self.config["kl_beta"]),
        )
        advantage = target_reward - value
        return SepoRollout(
            sequence=sequence,
            attention_mask=attention_mask,
            variable_mask=variable_mask,
            anchor_positions=anchor.positions,
            anchor_tokens=anchor.tokens,
            old_anchor_log_score=old_anchor_log_score,
            old_anchor_log_pi=old_anchor_log_pi,
            anchor_snis_state=anchor_snis_state,
            advantage=advantage.detach(),
            target_reward=target_reward.detach(),
            raw_reward=raw_reward.detach(),
            sampled_kl=sampled_kl.detach(),
        )

    def actor_step(self, rollout):
        self.actor_optimizer.zero_grad(set_to_none=True)
        if self._actor_steps_since_refresh == 0:
            current_anchor_log_pi = rollout.old_anchor_log_pi
            snis_metrics = {}
        else:
            current_anchor_log_pi, snis_metrics = self._anchor_marginal(
                self.actor_policy,
                rollout.anchor_snis_state,
            )
        current_log_score = self.actor_policy.log_scores(
            rollout.sequence, self.score_time
        )[..., : self.actor_policy.data_vocab_size]
        loss, objective_metrics = all_neighbor_sepo_objective(
            log_score=current_log_score,
            log_anchor_score_old=rollout.old_anchor_log_score,
            log_anchor_pi_current=current_anchor_log_pi,
            log_anchor_pi_old=rollout.old_anchor_log_pi,
            anchor_positions=rollout.anchor_positions,
            anchor_tokens=rollout.anchor_tokens,
            current_tokens=rollout.sequence,
            variable_mask=rollout.variable_mask,
            advantage=rollout.advantage,
            epsilon=float(self.config.get("ppo_epsilon", 0.2)),
            ratio_reduction=str(
                self.config.get("ppo_ratio_reduction", "token_mean")
            ),
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite SEPO actor loss")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            _trainable_parameters(self.actor_policy.model),
            float(self.config.get("grad_clip", 1.0)),
        )
        if not torch.isfinite(grad_norm):
            raise FloatingPointError("non-finite SEPO actor gradient norm")
        self.actor_optimizer.step()
        self._actor_steps_since_refresh += 1
        metrics = {
            "loss": float(loss.detach()),
            "grad_norm": float(grad_norm),
            "advantage": float(rollout.advantage.mean()),
            "reward": float(rollout.raw_reward.mean()),
            "regularized_reward": float(rollout.target_reward.mean()),
            "sampled_kl": float(rollout.sampled_kl.mean()),
        }
        metrics.update(
            {name: float(value.float().mean()) for name, value in objective_metrics.items()}
        )
        metrics.update(
            {f"snis_{name}": float(value.float().mean()) for name, value in snis_metrics.items()}
        )
        return metrics

    def critic_step(self, rollout):
        self.critic_optimizer.zero_grad(set_to_none=True)
        self.critic.train()
        with _autocast_context(self.device):
            value = self.critic(
                rollout.sequence,
                rollout.attention_mask,
                rollout.variable_mask,
            ).float()
            loss = torch.nn.functional.mse_loss(value, rollout.target_reward)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite SEPO critic loss")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            _trainable_parameters(self.critic),
            float(self.config.get("grad_clip", 1.0)),
        )
        if not torch.isfinite(grad_norm):
            raise FloatingPointError("non-finite SEPO critic gradient norm")
        self.critic_optimizer.step()
        self.critic.eval()
        return {
            "loss": float(loss.detach()),
            "grad_norm": float(grad_norm),
            "value": float(value.detach().mean()),
        }

    @torch.no_grad()
    def refresh_old(self):
        self.old_policy.model.load_state_dict(self.actor_policy.model.state_dict())
        self.old_policy.model.eval()
        self.old_policy.model.requires_grad_(False)
        self._actor_steps_since_refresh = 0

    @torch.no_grad()
    def _evaluate_prompt(self, prompt, generator):
        prompt = prompt.to(self.device, dtype=torch.long, non_blocking=True)
        result, sequence, attention_mask, variable_mask = self._generation(
            self.actor_policy,
            prompt,
            generator=generator,
        )
        sampled_kl = self._trajectory_kl(
            self.actor_policy,
            self.reference_policy,
            result,
            variable_mask,
        )
        with _autocast_context(self.device):
            raw_reward = self.reward_model(
                sequence, attention_mask, variable_mask
            ).float()
        regularized = compute_regularized_reward(
            raw_reward,
            sampled_kl,
            beta=float(self.config["kl_beta"]),
        )
        return raw_reward, sampled_kl, regularized

    @torch.no_grad()
    def evaluate(self):
        rewards = []
        kls = []
        regularized = []
        seed = int(self.config.get("seed", 0)) + 1_000_000
        for index, prompt in enumerate(self.prompt_source.validation_prompts()):
            generator = torch.Generator(device=self.device).manual_seed(seed + index)
            reward, sampled_kl, target = self._evaluate_prompt(prompt, generator)
            rewards.append(reward.cpu())
            kls.append(sampled_kl.cpu())
            regularized.append(target.cpu())
        if not rewards:
            raise ValueError("validation prompt set is empty")
        reward_mean = torch.cat(rewards).mean().item()
        kl_mean = torch.cat(kls).mean().item()
        regularized_mean = torch.cat(regularized).mean().item()
        evaluation = {
            "reward": reward_mean,
            "sampled_kl": kl_mean,
            "regularized_reward": regularized_mean,
        }
        evaluation["metric"] = select_checkpoint_metric(
            evaluation,
            self.config.get("checkpoint_metric", "regularized_reward"),
        )
        return evaluation

    def checkpoint_state(self):
        state = {
            "stage": "sepo",
            "model": _cpu_state_dict(self.actor_policy.model),
            "critic_trainable_state": _cpu_state_dict(
                self.critic, trainable_only=True
            ),
            "config": dict(self.config),
        }
        if bool(self.config.get("save_full_state", False)):
            state["actor_optimizer"] = self.actor_optimizer.state_dict()
            state["critic_optimizer"] = self.critic_optimizer.state_dict()
        return state


class SEPOTrainer:
    """Enforce the rollout -> actor -> critic -> old-policy update order."""

    def __init__(
        self,
        backend,
        *,
        ppo_epochs: int,
        checkpoint=None,
        eval_every: int = 0,
        console_log_every: int = 1,
        log_fn=None,
        evaluate_before_training: bool = False,
        max_wall_time_seconds: float = 0.0,
        final_eval_reserve_seconds: float = 0.0,
        clock=None,
    ):
        if ppo_epochs <= 0:
            raise ValueError("ppo_epochs must be positive")
        if eval_every < 0:
            raise ValueError("eval_every must be non-negative")
        if console_log_every <= 0:
            raise ValueError("console_log_every must be positive")
        if max_wall_time_seconds < 0 or final_eval_reserve_seconds < 0:
            raise ValueError("wall-clock limits must be non-negative")
        self.backend = backend
        self.ppo_epochs = int(ppo_epochs)
        self.checkpoint = checkpoint
        self.eval_every = int(eval_every)
        self.console_log_every = int(console_log_every)
        self.log_fn = log_fn
        self.evaluate_before_training = bool(evaluate_before_training)
        self.max_wall_time_seconds = float(max_wall_time_seconds)
        self.final_eval_reserve_seconds = float(final_eval_reserve_seconds)
        self.clock = time.perf_counter if clock is None else clock
        self.step = 0
        self.history = []

    def run_update(self):
        rollout = self.backend.sample_old()
        metrics = {}
        for epoch in range(self.ppo_epochs):
            actor_metrics = self.backend.actor_step(rollout)
            critic_metrics = self.backend.critic_step(rollout)
            metrics.update({f"actor/{name}": value for name, value in actor_metrics.items()})
            metrics.update({f"critic/{name}": value for name, value in critic_metrics.items()})
            metrics["ppo_epoch"] = epoch + 1
        self.backend.refresh_old()
        self.step += 1
        metrics["step"] = self.step
        if self.log_fn is not None:
            self.log_fn(metrics, self.step)
        return metrics

    def _evaluate_and_checkpoint(self):
        print(f"[sepo][valid] starting at update={self.step}", flush=True)
        evaluation = self.backend.evaluate()
        if "metric" not in evaluation:
            raise ValueError("backend evaluation must include a 'metric' value")
        saved = False
        if (
            self.checkpoint is not None
            and self.checkpoint.would_improve(evaluation["metric"])
        ):
            state = dict(self.backend.checkpoint_state())
            state["step"] = self.step
            state["validation"] = evaluation
            saved = self.checkpoint.update(evaluation["metric"], state)
        values = {f"valid/{name}": value for name, value in evaluation.items()}
        values["valid/saved_best"] = float(saved)
        values["valid/saved_top_k"] = float(saved)
        if self.log_fn is not None:
            self.log_fn(values, self.step)
        print(
            f"[sepo][valid] update={self.step} "
            f"reward={evaluation.get('reward', float('nan')):.4f} "
            f"sampled_kl={evaluation.get('sampled_kl', float('nan')):.4f} "
            f"regularized_reward={evaluation.get('regularized_reward', evaluation['metric']):.4f} "
            f"checkpoint_metric={evaluation['metric']:.4f} "
            f"saved_top_k={saved}",
            flush=True,
        )
        return evaluation

    def fit(self, *, total_updates: int):
        if total_updates <= 0:
            raise ValueError("total_updates must be positive")
        last_evaluation_step = -1
        started_at = self.clock()
        step_durations = []
        stopped_for_time = False
        if self.evaluate_before_training:
            self._evaluate_and_checkpoint()
            last_evaluation_step = self.step
        print(
            f"Starting SEPO progress: updates={total_updates} "
            f"print_every={self.console_log_every}",
            flush=True,
        )
        for _ in range(total_updates):
            elapsed_before = max(self.clock() - started_at, 0.0)
            estimated_step = (
                sum(step_durations[-20:]) / len(step_durations[-20:])
                if step_durations
                else 0.0
            )
            if self.max_wall_time_seconds and (
                elapsed_before >= self.max_wall_time_seconds
                or (
                    estimated_step > 0
                    and elapsed_before
                    + estimated_step
                    + self.final_eval_reserve_seconds
                    >= self.max_wall_time_seconds
                )
            ):
                stopped_for_time = True
                print(
                    f"[sepo] stopping for wall-clock budget at update={self.step} "
                    f"elapsed={_format_duration(elapsed_before)}",
                    flush=True,
                )
                break
            next_step = self.step + 1
            print(
                f"[sepo] processing update={next_step}/{total_updates} "
                f"({100.0 * next_step / total_updates:.2f}%)",
                flush=True,
            )
            step_started_at = self.clock()
            metrics = self.run_update()
            self.history.append(dict(metrics))
            measured_step_time = max(self.clock() - step_started_at, 0.0)
            step_durations.append(measured_step_time)
            if (
                self.step == 1
                or self.step % self.console_log_every == 0
                or self.step == total_updates
            ):
                elapsed = max(self.clock() - started_at, 1e-6)
                step_time = max(measured_step_time, 1e-6)
                updates_per_second = self.step / elapsed
                eta = (total_updates - self.step) / max(updates_per_second, 1e-12)
                print(
                    f"[sepo] update={self.step}/{total_updates} "
                    f"({100.0 * self.step / total_updates:.2f}%) "
                    f"actor_loss={metrics.get('actor/loss', float('nan')):.4f} "
                    f"critic_loss={metrics.get('critic/loss', float('nan')):.4f} "
                    f"reward={metrics.get('actor/reward', float('nan')):.4f} "
                    f"sampled_kl={metrics.get('actor/sampled_kl', float('nan')):.4f} "
                    f"speed={updates_per_second:.4f} update/s "
                    f"step_time={step_time:.2f}s "
                    f"elapsed={_format_duration(elapsed)} eta={_format_duration(eta)}",
                    flush=True,
                )
            if self.eval_every and self.step % self.eval_every == 0:
                self._evaluate_and_checkpoint()
                last_evaluation_step = self.step
        should_finalize = (
            self.checkpoint is not None
            or self.eval_every > 0
            or self.evaluate_before_training
        )
        if should_finalize and last_evaluation_step != self.step:
            self._evaluate_and_checkpoint()
        elapsed = max(self.clock() - started_at, 0.0)
        return {
            "completed_updates": self.step,
            "requested_updates": int(total_updates),
            "stopped_for_time": stopped_for_time,
            "elapsed_seconds": elapsed,
            "mean_step_time_seconds": (
                sum(step_durations) / len(step_durations) if step_durations else 0.0
            ),
        }


def load_config(path):
    from omegaconf import OmegaConf

    return OmegaConf.to_container(OmegaConf.load(Path(path)), resolve=True)


def _extract_model_state(checkpoint):
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        return checkpoint["model"]
    if isinstance(checkpoint, dict) and checkpoint and all(
        torch.is_tensor(value) for value in checkpoint.values()
    ):
        return checkpoint
    raise ValueError("SEDD checkpoint does not contain a model state")


def _assert_sft_checkpoint_differs_from_base(base_state, checkpoint_state):
    """Reject accidentally pointing SEPO at an unchanged base checkpoint."""

    for name, base_value in base_state.items():
        checkpoint_value = checkpoint_state.get(name)
        if not torch.is_tensor(checkpoint_value):
            continue
        if base_value.shape != checkpoint_value.shape:
            return name
        if not torch.equal(base_value.detach().cpu(), checkpoint_value.detach().cpu()):
            return name
    raise ValueError(
        "SEDD actor checkpoint is identical to the configured base model; "
        "SEPO requires the trained SFT best checkpoint"
    )


def _load_sedd_policies(config, device):
    project_root = Path(__file__).resolve().parents[1]
    sedd_root = project_root / "third_party" / "sedd"
    sedd_path = str(sedd_root)
    if sedd_path not in sys.path:
        sys.path.insert(0, sedd_path)
    from load_model import load_model

    print("Loading SEDD actor checkpoint on CPU...", flush=True)
    actor_model, graph, noise = load_model(config["model_path"], torch.device("cpu"))
    checkpoint = torch.load(
        config["actor_checkpoint"],
        map_location="cpu",
        weights_only=False,
    )
    model_state = _extract_model_state(checkpoint)
    changed_key = _assert_sft_checkpoint_differs_from_base(
        actor_model.state_dict(), model_state
    )
    result = actor_model.load_state_dict(model_state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise ValueError(
            "SEDD actor checkpoint mismatch: "
            f"missing={result.missing_keys[:3]} unexpected={result.unexpected_keys[:3]}"
        )
    checkpoint_step = checkpoint.get("step") if isinstance(checkpoint, dict) else None
    print(
        "Loaded SEDD SFT actor: "
        f"path={config['actor_checkpoint']} step={checkpoint_step} "
        f"verified_changed_tensor={changed_key}",
        flush=True,
    )
    del model_state, checkpoint

    old_model = copy.deepcopy(actor_model)
    reference_model = copy.deepcopy(actor_model)
    actor_model.to(device=device, dtype=torch.float32)
    old_model.to(device=device, dtype=torch.bfloat16)
    reference_model.to(device=device, dtype=torch.bfloat16)
    noise.to(device)

    actor_model.requires_grad_(True)
    old_model.requires_grad_(False)
    reference_model.requires_grad_(False)
    actor_model.eval()
    old_model.eval()
    reference_model.eval()
    return (
        SeddPolicy(actor_model, graph, noise, device=device),
        SeddPolicy(old_model, graph, noise, device=device),
        SeddPolicy(reference_model, graph, noise, device=device),
    )


def _load_reward_and_critic(config, device):
    from sepo_rl.reward_models import (
        build_helpful_critic_model,
        build_helpful_reward_model,
    )

    print("Loading frozen GPT-2 Large Helpful reward model...", flush=True)
    reward_model = build_helpful_reward_model(
        config["helpful_reward_model_dir"],
        torch_dtype=torch.bfloat16,
        max_length=int(config.get("helpful_reward_max_length", 1024)),
    )

    print("Loading trainable Helpful GPT-2 Large critic instance...", flush=True)
    critic = build_helpful_critic_model(
        config["helpful_reward_model_dir"],
        lora_rank=int(config.get("critic_lora_rank", 1)),
        torch_dtype=torch.bfloat16,
        max_length=int(config.get("helpful_reward_max_length", 1024)),
    )

    reward_model.to(device)
    critic.to(device)
    reward_model.requires_grad_(False)
    reward_model.eval()
    critic.eval()
    return reward_model, critic


def _adamw(parameters, *, lr, config, device):
    kwargs = {
        "lr": float(lr),
        "betas": tuple(config.get("adam_betas", (0.9, 0.95))),
        "weight_decay": float(config.get("weight_decay", 0.0)),
    }
    if device.type == "cuda":
        kwargs["fused"] = True
    try:
        return torch.optim.AdamW(parameters, **kwargs)
    except TypeError:
        kwargs.pop("fused", None)
        return torch.optim.AdamW(parameters, **kwargs)


def build_training_backend(config):
    if not torch.cuda.is_available():
        raise RuntimeError("SEPO training requires CUDA; use --check-only before GPU mode")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("SEPO training requires CUDA bfloat16 support")
    if not bool(config.get("save_best_only", True)):
        raise ValueError("SEPO pipeline requires save_best_only=true")

    seed = int(config.get("seed", 0))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda")
    prompt_template = config.get("policy_prompt_template", "chat")
    prompt_transform = None
    if prompt_template == "legacy":
        tokenizer = load_policy_tokenizer(config)
        prompt_limit = int(config["max_length"]) - int(config["completion_tokens"])
        prompt_transform = lambda prompt: encode_legacy_policy_prompt(
            tokenizer,
            prompt,
            prompt_limit=prompt_limit,
        )
    elif prompt_template != "chat":
        raise ValueError("policy_prompt_template must be 'chat' or 'legacy'")
    prompt_source = ShardedPromptSource.from_paths(
        config["train_data"],
        config["valid_data"],
        seed=seed,
        eval_prompts=int(config.get("eval_prompts", 8)),
        prompt_transform=prompt_transform,
    )
    actor_policy, old_policy, reference_policy = _load_sedd_policies(
        config, device
    )
    reward_model, critic = _load_reward_and_critic(config, device)
    actor_parameters = _trainable_parameters(actor_policy.model)
    critic_parameters = _trainable_parameters(critic)
    if not actor_parameters or not critic_parameters:
        raise ValueError("actor and critic must both expose trainable parameters")
    actor_optimizer = _adamw(
        actor_parameters,
        lr=config["actor_lr"],
        config=config,
        device=device,
    )
    critic_optimizer = _adamw(
        critic_parameters,
        lr=config["critic_lr"],
        config=config,
        device=device,
    )
    generator = torch.Generator(device=device).manual_seed(seed)
    print(
        "SEPO models ready: "
        f"actor_params={sum(p.numel() for p in actor_parameters):,} "
        f"critic_trainable={sum(p.numel() for p in critic_parameters):,}",
        flush=True,
    )
    return SeddSEPOBackend(
        actor_policy=actor_policy,
        old_policy=old_policy,
        reference_policy=reference_policy,
        reward_model=reward_model,
        critic=critic,
        prompt_source=prompt_source,
        actor_optimizer=actor_optimizer,
        critic_optimizer=critic_optimizer,
        config=config,
        device=device,
        generator=generator,
    )


def _init_wandb(config):
    try:
        import wandb
    except ImportError:
        return None
    mode = os.environ.get("WANDB_MODE")
    if not mode:
        mode = "online" if os.environ.get("WANDB_API_KEY") else "offline"
    return wandb.init(
        project=config.get("wandb_project", "sedd-sepo"),
        name=config.get("run_name", "sedd-sepo"),
        config=config,
        mode=mode,
    )


def _wandb_logger(run):
    if run is None:
        return None

    def log(values, step):
        serializable = {}
        for name, value in values.items():
            if torch.is_tensor(value):
                value = float(value.detach().float().mean())
            serializable[name] = value
        run.log(serializable, step=step)

    return log


def parse_args():
    parser = argparse.ArgumentParser(description="Train SEDD with Actor-Critic SEPO.")
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    print(
        "Starting Actor-Critic PPO-SEPO: "
        f"updates={config['updates']} ppo_epochs={config['ppo_epochs']} "
        f"denoising_steps={config['denoising_steps']} "
        f"neighbors=all anchor_snis_M={config['anchor_snis_samples']} "
        f"anchor_snis_chunk={config.get('anchor_snis_chunk_size', 4)} "
        f"kl_trace_points={config.get('kl_trace_points', 8)}",
        flush=True,
    )
    backend = build_training_backend(config)
    tracker = TopKCheckpoint(
        config["output_dir"],
        mode="max",
        top_k=int(config.get("save_top_k", 1)),
    )
    run = _init_wandb(config)
    trainer = SEPOTrainer(
        backend,
        ppo_epochs=int(config["ppo_epochs"]),
        checkpoint=tracker,
        eval_every=int(config.get("eval_every", 100)),
        console_log_every=int(config.get("console_log_every", 1)),
        log_fn=_wandb_logger(run),
        evaluate_before_training=True,
        max_wall_time_seconds=float(config.get("max_wall_time_hours", 0.0)) * 3600.0,
        final_eval_reserve_seconds=float(
            config.get("final_eval_reserve_minutes", 20.0)
        ) * 60.0,
    )
    try:
        summary = trainer.fit(total_updates=int(config["updates"]))
    finally:
        if run is not None:
            run.finish()
    print(
        f"Best SEPO checkpoint: {Path(config['output_dir']) / 'best.pt'} "
        f"metric={tracker.best_metric} completed_updates={summary['completed_updates']} "
        f"elapsed={_format_duration(summary['elapsed_seconds'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
