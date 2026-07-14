"""SEDD sampling and selected-neighbor scoring for SEPO."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from sedd_sft.generation_utils import project_prompt_tokens
from sepo_rl.sepo_math import harmonic_log_mean


@dataclass(frozen=True)
class GenerationResult:
    sequence: torch.Tensor
    answer: torch.Tensor
    prompt_length: int
    steps: int
    trace_sequences: torch.Tensor | None = None
    trace_times: torch.Tensor | None = None
    trace_step_size: float | None = None


@dataclass(frozen=True)
class AnchorSNISState:
    """Old-policy parent samples reused across PPO epochs."""

    target: torch.Tensor
    parents: torch.Tensor
    variable_mask: torch.Tensor
    sampling_log_probability: torch.Tensor


class SeddPolicy:
    """Thin adapter around a SEDD model, graph, and noise schedule.

    The adapter deliberately imports none of SEDD's Transformer modules. This
    keeps CPU validation independent of FlashAttention while the caller can
    still pass the original loaded model, graph, and noise objects on GPU.
    """

    def __init__(self, model: Any, graph: Any, noise: Any, device=None):
        self.model = model
        self.graph = graph
        self.noise = noise
        if device is None:
            try:
                device = next(model.parameters()).device
            except (AttributeError, StopIteration):
                device = torch.device("cpu")
        self.device = torch.device(device)
        self.data_vocab_size = int(graph.dim - 1 if graph.absorb else graph.dim)
        self.mask_token_id = int(graph.dim - 1) if graph.absorb else None

    def _time_tensor(self, sequence: torch.Tensor, time) -> torch.Tensor:
        value = torch.as_tensor(time, device=sequence.device, dtype=torch.float32)
        if value.ndim == 0:
            value = value.expand(sequence.shape[0]).unsqueeze(-1)
        elif value.ndim == 1:
            if value.shape[0] == 1:
                value = value.expand(sequence.shape[0])
            if value.shape[0] != sequence.shape[0]:
                raise ValueError("time must be scalar or have one value per batch item")
            value = value.unsqueeze(-1)
        elif value.shape != (sequence.shape[0], 1):
            raise ValueError("time must have shape [batch, 1]")
        return value

    def _model_sigma(self, sigma: torch.Tensor) -> torch.Tensor:
        try:
            parameter = next(self.model.parameters())
        except (AttributeError, StopIteration):
            return sigma
        return sigma.to(dtype=parameter.dtype)

    def _model_forward(self, sequence: torch.Tensor, sigma: torch.Tensor):
        sigma = self._model_sigma(sigma.reshape(-1))
        if sequence.device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                return self.model(sequence, sigma)
        return self.model(sequence, sigma)

    def log_scores(self, sequence: torch.Tensor, time) -> torch.Tensor:
        time_tensor = self._time_tensor(sequence, time)
        sigma = self.noise(time_tensor)[0]
        return self._model_forward(sequence, sigma)

    @torch.no_grad()
    def transition_probabilities(self, sequence, time, step_size):
        """Return the analytic SEDD transition used by the actual sampler."""

        time_tensor = self._time_tensor(sequence, time)
        step = torch.as_tensor(
            step_size, device=sequence.device, dtype=time_tensor.dtype
        )
        current_sigma = self.noise(time_tensor)[0]
        next_sigma = self.noise((time_tensor - step).clamp_min(0.0))[0]
        delta_sigma = current_sigma - next_sigma
        log_score = self._model_forward(sequence, current_sigma)
        staggered = self.graph.staggered_score(log_score.exp(), delta_sigma)
        probabilities = staggered * self.graph.transp_transition(
            sequence, delta_sigma
        )
        probabilities = probabilities.float().clamp_min(0.0)
        return probabilities / probabilities.sum(dim=-1, keepdim=True).clamp_min(
            torch.finfo(probabilities.dtype).tiny
        )

    @torch.no_grad()
    def analytic_step(self, sequence, time, step_size, generator=None):
        probabilities = self.transition_probabilities(sequence, time, step_size)
        return _sample_categorical(probabilities, generator=generator)

    @torch.no_grad()
    def denoise(self, sequence, time, generator=None):
        time_tensor = self._time_tensor(sequence, time)
        sigma = self.noise(time_tensor)[0]
        log_score = self._model_forward(sequence, sigma)
        staggered = self.graph.staggered_score(log_score.exp(), sigma)
        probabilities = staggered * self.graph.transp_transition(sequence, sigma)
        if self.graph.absorb:
            probabilities = probabilities[..., :-1]
        return _sample_categorical(probabilities, generator=generator)


def _sample_categorical(
    probabilities: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    if probabilities.ndim < 2:
        raise ValueError("categorical probabilities require a vocabulary dimension")
    vocab = probabilities.shape[-1]
    flat = probabilities.float().clamp_min(0.0).reshape(-1, vocab)
    totals = flat.sum(dim=-1, keepdim=True)
    if torch.any(totals <= 0):
        raise ValueError("categorical probabilities must have positive mass")
    draws = torch.multinomial(
        flat / totals,
        num_samples=1,
        replacement=True,
        generator=generator,
    )
    return draws.reshape(probabilities.shape[:-1])


@torch.no_grad()
def generate_completion(
    policy,
    prompt_ids,
    *,
    completion_tokens: int = 128,
    steps: int = 128,
    eps: float = 1e-5,
    denoise: bool = True,
    eos_token_id: int | None = None,
    generator: torch.Generator | None = None,
    trace_points: int = 0,
) -> GenerationResult:
    """Generate exactly ``completion_tokens`` while projecting the prompt."""

    if completion_tokens <= 0:
        raise ValueError("completion_tokens must be positive")
    if steps <= 0:
        raise ValueError("steps must be positive")
    if trace_points < 0:
        raise ValueError("trace_points must be non-negative")
    if not 0.0 < eps < 1.0:
        raise ValueError("eps must be in (0, 1)")
    if getattr(policy, "mask_token_id", None) is None:
        raise ValueError("conditional completion requires an absorbing MASK token")

    prompt = torch.as_tensor(prompt_ids, device=policy.device, dtype=torch.long)
    squeeze_batch = prompt.ndim == 1
    if squeeze_batch:
        prompt = prompt.unsqueeze(0)
    if prompt.ndim != 2 or prompt.shape[1] == 0:
        raise ValueError("prompt_ids must be a non-empty 1D or 2D tensor")

    answer = torch.full(
        (prompt.shape[0], completion_tokens),
        int(policy.mask_token_id),
        device=prompt.device,
        dtype=torch.long,
    )
    sequence = torch.cat((prompt, answer), dim=-1)
    timesteps = torch.linspace(1.0, eps, steps + 1, device=prompt.device)
    step_size = (1.0 - eps) / steps
    trace_indices = set(
        torch.linspace(
            0,
            steps - 1,
            steps=min(trace_points, steps),
        ).round().long().tolist()
        if trace_points
        else []
    )
    trace_sequences = []
    trace_times = []

    for index in range(steps):
        time = timesteps[index].expand(prompt.shape[0], 1)
        sequence = project_prompt_tokens(sequence, prompt)
        if index in trace_indices:
            trace_sequences.append(sequence.clone())
            trace_times.append(time.clone())
        sequence = policy.analytic_step(
            sequence,
            time,
            step_size,
            generator=generator,
        )
        sequence = project_prompt_tokens(sequence, prompt)

    if denoise:
        time = timesteps[-1].expand(prompt.shape[0], 1)
        sequence = policy.denoise(sequence, time, generator=generator)
        sequence = project_prompt_tokens(sequence, prompt)

    generated = sequence[:, prompt.shape[1] :]
    if eos_token_id is not None:
        generated = canonicalize_after_eos(generated, eos_token_id)
        sequence = torch.cat((prompt, generated), dim=-1)

    if squeeze_batch:
        sequence = sequence.squeeze(0)
        generated = generated.squeeze(0)
    return GenerationResult(
        sequence=sequence,
        answer=generated,
        prompt_length=prompt.shape[1],
        steps=steps,
        trace_sequences=(torch.stack(trace_sequences) if trace_sequences else None),
        trace_times=(torch.stack(trace_times) if trace_times else None),
        trace_step_size=step_size if trace_sequences else None,
    )


def canonicalize_after_eos(ids: torch.Tensor, eos_token_id: int) -> torch.Tensor:
    """Replace every token following the first EOS with EOS itself."""

    if ids.ndim not in (1, 2):
        raise ValueError("ids must have shape [length] or [batch, length]")
    result = ids.clone()
    after_or_at_eos = result.eq(int(eos_token_id)).cumsum(dim=-1).gt(0)
    return torch.where(
        after_or_at_eos,
        torch.full_like(result, int(eos_token_id)),
        result,
    )


def _validate_selected_neighbors(
    sequence: torch.Tensor,
    positions: torch.Tensor,
    tokens: torch.Tensor,
) -> tuple[int, int, int]:
    if sequence.ndim != 2:
        raise ValueError("sequence must have shape [batch, length]")
    if positions.ndim == 1 and sequence.shape[0] == 1:
        positions = positions.unsqueeze(0)
    if tokens.ndim == 1 and sequence.shape[0] == 1:
        tokens = tokens.unsqueeze(0)
    if positions.shape != tokens.shape or positions.ndim != 2:
        raise ValueError("positions and tokens must have shape [batch, samples]")
    if positions.shape[0] != sequence.shape[0]:
        raise ValueError("neighbor batch must match sequence batch")
    if positions.numel() and (
        positions.min().item() < 0 or positions.max().item() >= sequence.shape[1]
    ):
        raise ValueError("neighbor position is outside the sequence")
    return sequence.shape[0], sequence.shape[1], positions.shape[1]


def score_selected_neighbors(
    policy,
    sequence: torch.Tensor,
    positions: torch.Tensor,
    tokens: torch.Tensor,
    *,
    time,
) -> torch.Tensor:
    """Gather concrete log scores for selected Hamming-one neighbors."""

    _validate_selected_neighbors(sequence, positions, tokens)
    positions = positions.to(device=sequence.device, dtype=torch.long)
    tokens = tokens.to(device=sequence.device, dtype=torch.long)
    log_scores = policy.log_scores(sequence, time)
    if tokens.numel() and (
        tokens.min().item() < 0 or tokens.max().item() >= log_scores.shape[-1]
    ):
        raise ValueError("neighbor token is outside the policy vocabulary")
    selected_positions = log_scores.gather(
        dim=1,
        index=positions.unsqueeze(-1).expand(-1, -1, log_scores.shape[-1]),
    )
    return selected_positions.gather(dim=-1, index=tokens.unsqueeze(-1)).squeeze(-1)


def _neighbor_sequences(sequence, positions, tokens):
    batch, length, samples = _validate_selected_neighbors(sequence, positions, tokens)
    neighbors = sequence[:, None, :].expand(batch, samples, length).clone()
    neighbors.scatter_(dim=-1, index=positions.unsqueeze(-1), src=tokens.unsqueeze(-1))
    return neighbors.reshape(batch * samples, length)


def _data_log_probabilities(policy, sequence, time):
    log_scores = policy.log_scores(sequence, time)
    vocab = int(policy.data_vocab_size)
    if vocab <= 0 or vocab > log_scores.shape[-1]:
        raise ValueError("policy.data_vocab_size is inconsistent with model output")
    return torch.log_softmax(log_scores[..., :vocab].float(), dim=-1)


def _sample_parent_sequences(
    policy,
    neighbors,
    variable_mask,
    *,
    time,
    num_samples,
    chunk_size,
    generator,
):
    parent_chunks = []
    for start in range(0, neighbors.shape[0], chunk_size):
        stop = min(start + chunk_size, neighbors.shape[0])
        target = neighbors[start:stop]
        mask = variable_mask[start:stop]
        log_probabilities = _data_log_probabilities(policy, target, time)
        vocab = log_probabilities.shape[-1]
        draws = torch.multinomial(
            log_probabilities.exp().reshape(-1, vocab),
            num_samples=num_samples,
            replacement=True,
            generator=generator,
        )
        draws = draws.reshape(target.shape[0], target.shape[1], num_samples)
        draws = draws.permute(0, 2, 1)
        parents = target[:, None, :].expand(-1, num_samples, -1).clone()
        parents = torch.where(mask[:, None, :], draws, parents)
        parent_chunks.append(parents)
        del log_probabilities, draws
    return torch.cat(parent_chunks, dim=0)


@torch.no_grad()
def sample_anchor_snis_state(
    policy,
    sequence: torch.Tensor,
    *,
    anchor_positions: torch.Tensor,
    anchor_tokens: torch.Tensor,
    variable_mask: torch.Tensor,
    time,
    num_samples: int = 4,
    generator: torch.Generator | None = None,
) -> AnchorSNISState:
    """Sample one old-policy SNIS proposal that can be reused by PPO."""

    if sequence.ndim != 2:
        raise ValueError("sequence must have shape [batch, length]")
    batch, length = sequence.shape
    if anchor_positions.shape != (batch,) or anchor_tokens.shape != (batch,):
        raise ValueError("anchor positions and tokens must have shape [batch]")
    if variable_mask.shape != (batch, length):
        raise ValueError("variable_mask must match sequence")
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")

    anchor_positions = anchor_positions.to(device=sequence.device, dtype=torch.long)
    anchor_tokens = anchor_tokens.to(device=sequence.device, dtype=torch.long)
    variable_mask = variable_mask.to(device=sequence.device, dtype=torch.bool)
    if torch.any(variable_mask.sum(dim=-1) == 0):
        raise ValueError("every sequence needs at least one variable position")
    if not torch.all(variable_mask.gather(1, anchor_positions[:, None]).squeeze(1)):
        raise ValueError("anchor must replace a variable completion position")
    if torch.any(anchor_tokens < 0) or torch.any(
        anchor_tokens >= int(policy.data_vocab_size)
    ):
        raise ValueError("anchor token is outside the data vocabulary")

    target = sequence.clone()
    target.scatter_(1, anchor_positions[:, None], anchor_tokens[:, None])
    proposal_log_probabilities = _data_log_probabilities(policy, target, time)
    vocab = proposal_log_probabilities.shape[-1]
    draws = torch.multinomial(
        proposal_log_probabilities.exp().reshape(batch * length, vocab),
        num_samples=num_samples,
        replacement=True,
        generator=generator,
    ).reshape(batch, length, num_samples).permute(0, 2, 1)
    parents = target[:, None, :].expand(-1, num_samples, -1).clone()
    parents = torch.where(variable_mask[:, None, :], draws, parents)
    sampled_log_probability = proposal_log_probabilities.gather(
        dim=-1,
        index=draws.permute(0, 2, 1),
    ).permute(0, 2, 1)
    sampled_log_probability = torch.where(
        variable_mask[:, None, :], sampled_log_probability, 0.0
    ).sum(dim=-1)
    return AnchorSNISState(
        target=target.detach(),
        parents=parents.detach(),
        variable_mask=variable_mask.detach(),
        sampling_log_probability=sampled_log_probability.detach(),
    )


@torch.no_grad()
def estimate_anchor_log_marginal_from_state(
    policy,
    state: AnchorSNISState,
    *,
    time,
    chunk_size: int = 4,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Estimate the anchor marginal from fixed parents with IS correction."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if state.target.ndim != 2 or state.parents.ndim != 3:
        raise ValueError("SNIS target and parents must have rank 2 and 3")
    batch, num_samples, length = state.parents.shape
    if state.target.shape != (batch, length):
        raise ValueError("SNIS target must match parent batch and sequence length")
    if state.variable_mask.shape != (batch, length):
        raise ValueError("SNIS variable mask must match target")
    if state.sampling_log_probability.shape != (batch, num_samples):
        raise ValueError("SNIS proposal log probability must match parent samples")

    target = state.target
    parents = state.parents
    variable_mask = state.variable_mask.to(device=target.device, dtype=torch.bool)
    current_proposal = _data_log_probabilities(policy, target, time)
    current_parent_log_probability = current_proposal.gather(
        dim=-1,
        index=parents.permute(0, 2, 1),
    ).permute(0, 2, 1)
    current_parent_log_probability = torch.where(
        variable_mask[:, None, :], current_parent_log_probability, 0.0
    ).sum(dim=-1)
    log_importance = (
        current_parent_log_probability
        - state.sampling_log_probability.to(current_parent_log_probability)
    )
    normalized_log_importance = log_importance - torch.logsumexp(
        log_importance, dim=-1, keepdim=True
    )

    parent_flat = parents.reshape(batch * num_samples, length)
    target_flat = target[:, None, :].expand(-1, num_samples, -1).reshape(
        batch * num_samples, length
    )
    mask_flat = variable_mask[:, None, :].expand(-1, num_samples, -1).reshape(
        batch * num_samples, length
    )

    conditional_chunks = []
    for start in range(0, parent_flat.shape[0], chunk_size):
        stop = min(start + chunk_size, parent_flat.shape[0])
        log_probabilities = _data_log_probabilities(
            policy, parent_flat[start:stop], time
        )
        target_log_probabilities = log_probabilities.gather(
            dim=-1,
            index=target_flat[start:stop].unsqueeze(-1),
        ).squeeze(-1)
        conditional_chunks.append(
            torch.where(mask_flat[start:stop], target_log_probabilities, 0.0).sum(
                dim=-1
            )
        )

    log_conditionals = torch.cat(conditional_chunks).reshape(batch, num_samples)
    log_marginal = -torch.logsumexp(
        normalized_log_importance - log_conditionals,
        dim=-1,
    )
    normalized_importance = normalized_log_importance.exp()
    proposal_ess = normalized_importance.square().sum(dim=-1).reciprocal()
    metrics = {
        "snis_samples": torch.tensor(num_samples, device=target.device),
        "mean_log_conditional": log_conditionals.mean().detach(),
        "min_log_marginal": log_marginal.min().detach(),
        "max_log_marginal": log_marginal.max().detach(),
        "proposal_ess": proposal_ess.mean().detach(),
        "proposal_weight_max": normalized_importance.max().detach(),
    }
    return log_marginal.detach(), metrics


@torch.no_grad()
def estimate_anchor_log_marginal(
    policy,
    sequence: torch.Tensor,
    *,
    anchor_positions: torch.Tensor,
    anchor_tokens: torch.Tensor,
    variable_mask: torch.Tensor,
    time,
    num_samples: int = 4,
    chunk_size: int = 4,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Estimate one sequence-neighbor marginal with harmonic SNIS."""

    state = sample_anchor_snis_state(
        policy,
        sequence,
        anchor_positions=anchor_positions,
        anchor_tokens=anchor_tokens,
        variable_mask=variable_mask,
        time=time,
        num_samples=num_samples,
        generator=generator,
    )
    return estimate_anchor_log_marginal_from_state(
        policy,
        state,
        time=time,
        chunk_size=chunk_size,
    )


@torch.no_grad()
def estimate_neighbor_marginals(
    policy,
    sequence: torch.Tensor,
    positions: torch.Tensor,
    tokens: torch.Tensor,
    *,
    variable_mask: torch.Tensor,
    time,
    num_samples: int = 4,
    chunk_size: int = 1,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Estimate selected neighbor marginals with harmonic-mean SNIS.

    Each neighbor is identified by one answer position and replacement token.
    Parent contexts are sampled from the policy's full token conditionals over
    all answer positions, while the harmonic conditional is evaluated at the
    selected position. This follows the paper's SNIS construction for each
    fixed one-token neighbor ``y`` without the absorbing sampler's copy rule.
    """

    batch, length, samples = _validate_selected_neighbors(sequence, positions, tokens)
    if variable_mask.shape != (batch, length):
        raise ValueError("variable_mask must match sequence")
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if torch.any(variable_mask.to(torch.bool).sum(dim=-1) == 0):
        raise ValueError("every sequence needs at least one variable position")

    positions = positions.to(device=sequence.device, dtype=torch.long)
    tokens = tokens.to(device=sequence.device, dtype=torch.long)
    variable_mask = variable_mask.to(device=sequence.device, dtype=torch.bool)
    if not torch.all(variable_mask.gather(dim=1, index=positions)):
        raise ValueError("every neighbor must replace a variable answer position")
    if tokens.numel() and (
        tokens.min().item() < 0 or tokens.max().item() >= int(policy.data_vocab_size)
    ):
        raise ValueError("marginal estimation only supports non-MASK data tokens")

    neighbors = _neighbor_sequences(sequence, positions, tokens)
    flat_mask = variable_mask[:, None, :].expand(batch, samples, length)
    flat_mask = flat_mask.reshape(batch * samples, length)
    flat_positions = positions.reshape(-1)
    flat_target_tokens = tokens.reshape(-1)
    parents = _sample_parent_sequences(
        policy,
        neighbors,
        flat_mask,
        time=time,
        num_samples=num_samples,
        chunk_size=chunk_size,
        generator=generator,
    )

    parent_flat = parents.reshape(batch * samples * num_samples, length)
    repeated_positions = flat_positions[:, None].expand(-1, num_samples).reshape(-1)
    repeated_tokens = flat_target_tokens[:, None].expand(-1, num_samples).reshape(-1)
    conditional_chunks = []
    for start in range(0, parent_flat.shape[0], chunk_size):
        stop = min(start + chunk_size, parent_flat.shape[0])
        log_probabilities = _data_log_probabilities(
            policy, parent_flat[start:stop], time
        )
        row = torch.arange(stop - start, device=sequence.device)
        conditional_chunks.append(
            log_probabilities[
                row,
                repeated_positions[start:stop],
                repeated_tokens[start:stop],
            ]
        )
        del log_probabilities

    log_conditionals = torch.cat(conditional_chunks).reshape(
        batch * samples, num_samples
    )
    log_marginal = harmonic_log_mean(log_conditionals, dim=-1)
    log_marginal = log_marginal.reshape(batch, samples)
    metrics = {
        "snis_samples": torch.tensor(num_samples, device=sequence.device),
        "mean_log_conditional": log_conditionals.mean().detach(),
        "min_log_marginal": log_marginal.min().detach(),
        "max_log_marginal": log_marginal.max().detach(),
    }
    return log_marginal.detach(), metrics
