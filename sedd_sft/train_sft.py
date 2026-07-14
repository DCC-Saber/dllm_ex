"""
SEDD-SFT training script.

Usage:
    python sedd_sft/train_sft.py --config configs/sft_dse_8ep.yaml
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEDD_ROOT = PROJECT_ROOT / "third_party" / "sedd"
sys.path.insert(0, str(SEDD_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from sedd_sft.dataset import AlpacaSFTDataset
from sedd_sft.loss_sft import sedd_sft_loss


def config_get(config, key, default=None):
    if isinstance(config, dict):
        return config.get(key, default)
    return config.get(key, default)


def should_save_full_state(config):
    return bool(config_get(config, "save_full_state", True))


def should_save_periodic_checkpoint(config, step):
    if bool(config_get(config, "save_best_only", False)):
        return False
    save_every = int(config_get(config, "save_every", 1000))
    return should_save_full_state(config) and save_every > 0 and step > 0 and step % save_every == 0


def should_save_final_checkpoint(config):
    return not bool(config_get(config, "save_best_only", False))


def update_top_k_records(records, *, metric, step, path, top_k):
    if int(top_k) < 1:
        raise ValueError("top_k must be positive")
    candidate = {"metric": float(metric), "step": int(step), "path": str(path)}
    ranked = sorted([*records, candidate], key=lambda item: item["metric"])
    kept = ranked[: int(top_k)]
    if candidate not in kept:
        return list(records), [], False
    evicted = [record for record in records if record not in kept]
    return kept, evicted, True


def compose_training_loss(base_loss_vec, cold_start_loss_vec, cold_start_weight):
    """Keep the likelihood-style base loss and all-MASK auxiliary explicit."""
    return base_loss_vec + float(cold_start_weight) * cold_start_loss_vec


def execute_training_loss_components(
    base_forward,
    cold_forward,
    scaler,
    loss_scale,
    accum_steps,
    cold_start_weight,
):
    """Backpropagate each forward component before constructing the next graph."""
    base_loss_vec, base_metrics = base_forward()
    base_loss = base_loss_vec.mean() * float(loss_scale) / int(accum_steps)
    scaler.scale(base_loss).backward()

    detached_base_loss = base_loss_vec.detach()
    cold_start_loss_vec = torch.zeros_like(detached_base_loss)
    if cold_forward is not None and float(cold_start_weight) > 0:
        cold_start_loss_vec, _ = cold_forward()
        cold_loss = (
            cold_start_loss_vec.mean()
            * float(cold_start_weight)
            * float(loss_scale)
            / int(accum_steps)
        )
        scaler.scale(cold_loss).backward()
        cold_start_loss_vec = cold_start_loss_vec.detach()

    combined_loss_vec = compose_training_loss(
        detached_base_loss, cold_start_loss_vec, cold_start_weight
    )
    return combined_loss_vec, base_metrics, cold_start_loss_vec


def load_checkpoint_for_resume(path, model, optimizer, scaler, device):
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt.get("optimizer", {}))
        if "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        return ckpt.get("step", 0), ckpt.get("best_valid_loss", float("inf"))

    model.load_state_dict(ckpt)
    return 0, float("inf")


def evaluate(model, graph, noise, dataloader, device, max_batches=50,
             time_weighting="none", dsigma_clip=10.0, fixed_t=None,
             t_min=None, t_max=1.0, loss_mode="answer_dse",
             reduction="token_mean", force_answer_mask=False,
             ce_aux_weight=0.0, contrastive_weight=0.0,
             contrastive_margin=0.2, contrastive_tau=1.0,
             time_sampling="uniform_t",
             dsigma_norm_t_min=0.05, dsigma_norm_t_max=0.95,
             dsigma_norm_weight_min=0.5,
             dsigma_norm_weight_max=1.5):
    """Run validation loss (per-token mean)."""
    model.eval()
    total_loss = 0
    count = 0
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= max_batches:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            loss_vec, _, _ = sedd_sft_loss(
                model, graph, noise, batch,
                loss_mode=loss_mode,
                time_weighting=time_weighting,
                dsigma_clip=dsigma_clip,
                reduction=reduction,
                fixed_t=fixed_t,
                t_min=t_min,
                t_max=t_max,
                dsigma_norm_t_min=dsigma_norm_t_min,
                dsigma_norm_t_max=dsigma_norm_t_max,
                dsigma_norm_weight_min=dsigma_norm_weight_min,
                dsigma_norm_weight_max=dsigma_norm_weight_max,
                force_answer_mask=force_answer_mask,
                ce_aux_weight=ce_aux_weight,
                contrastive_weight=contrastive_weight,
                contrastive_margin=contrastive_margin,
                contrastive_tau=contrastive_tau,
                time_sampling=time_sampling,
            )
            loss = loss_vec.mean()
            total_loss += loss.item()
            count += 1
    model.train()
    return total_loss / max(count, 1)


def evaluate_metrics(model, graph, noise, dataloader, device, max_batches=50, **loss_kwargs):
    """Run validation and return averaged auxiliary loss metrics."""
    model.eval()
    totals = {}
    count = 0
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= max_batches:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            loss_vec, metrics = sedd_sft_loss(
                model, graph, noise, batch,
                return_metrics=True,
                **loss_kwargs,
            )
            values = {
                "loss": loss_vec.mean().item(),
                "token_loss": metrics["token_mean_loss"].mean().item(),
                "contrastive_gap": metrics["contrastive_gap"].item(),
                "contrastive_loss": metrics["contrastive_loss"].item(),
                "mask_ratio": metrics["mask_ratio"].item(),
            }
            for key, value in values.items():
                totals[key] = totals.get(key, 0.0) + value
            count += 1
    model.train()
    denom = max(count, 1)
    return {key: value / denom for key, value in totals.items()}


def main():
    from load_model import load_model

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--resume", type=str, default=None, help="resume from checkpoint path")
    parser.add_argument("--wandb", action="store_true", help="enable wandb logging")
    parser.add_argument("--wandb_project", type=str, default="sedd-sft")
    parser.add_argument("--wandb_run_name", type=str, default=None)
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # setup output dirs
    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs(f"{config.output_dir}/checkpoints", exist_ok=True)
    os.makedirs(f"{config.output_dir}/logs", exist_ok=True)

    # wandb
    use_wandb = args.wandb
    if use_wandb:
        import wandb
        run_name = args.wandb_run_name or "sedd-sft"
        wandb.init(
            project=args.wandb_project,
            name=run_name,
            config=OmegaConf.to_container(config, resolve=True),
        )

    def log_metrics(metrics, step):
        parts = [f"step={step}"]
        for k, v in metrics.items():
            if k == "lr":
                parts.append(f"{k}={v:.2e}")
            elif k == "grad_norm":
                parts.append(f"{k}={v:.1f}")
            elif isinstance(v, float):
                parts.append(f"{k}={v:.4f}")
            else:
                parts.append(f"{k}={v}")
        print(" ".join(parts))
        if use_wandb:
            wandb.log(metrics, step=step)

    # load model
    print("Loading SEDD model...")
    model, graph, noise = load_model(config.model_path, device)
    model.train()

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model params: {n_params:,}")

    # load dataset
    data_path = config.train_data_path
    print(f"Loading dataset from {data_path}")
    dataset = AlpacaSFTDataset(data_path)

    shuffle = True
    micro_bs = config.micro_batch_size
    accum_steps = config.get("grad_accum_steps", 1)

    dataloader = DataLoader(
        dataset,
        batch_size=micro_bs,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=True,
    )

    valid_dataset = AlpacaSFTDataset(config.valid_data_path)
    valid_loader = DataLoader(valid_dataset, batch_size=config.micro_batch_size, shuffle=False, num_workers=0)

    # optimizer — start with lr=0 for warmup
    warmup_steps = config.get("warmup", 0)
    init_lr = 0.0 if warmup_steps > 0 else config.lr

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=init_lr,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.999),
    )

    scaler = torch.amp.GradScaler("cuda")

    lr_schedule = config.get("lr_schedule", "constant")
    min_lr = config.get("min_lr", 0.0)

    def get_lr(step):
        if warmup_steps > 0 and step < warmup_steps:
            return config.lr * step / warmup_steps
        if lr_schedule == "cosine":
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            return min_lr + 0.5 * (config.lr - min_lr) * (1 + math.cos(progress * math.pi))
        return config.lr

    def save_checkpoint(path, step, best_valid_loss, extra=None):
        ckpt = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "step": step,
            "best_valid_loss": best_valid_loss,
        }
        if extra:
            ckpt.update(extra)
        torch.save(ckpt, path)

    def save_model_only(path):
        checkpoint_dtype = str(config.get("checkpoint_dtype", "float32"))
        state = {}
        for name, value in model.state_dict().items():
            saved = value.detach().cpu()
            if checkpoint_dtype == "bfloat16" and saved.is_floating_point():
                saved = saved.to(torch.bfloat16)
            elif checkpoint_dtype != "float32":
                raise ValueError(f"Unsupported checkpoint_dtype: {checkpoint_dtype}")
            state[name] = saved
        torch.save(state, path)

    # training loop
    loss_mode = config.get("loss_mode", "answer_dse")
    time_weighting = config.get("time_weighting", "none")
    time_sampling = config.get("time_sampling", "uniform_t")
    loss_scale = float(config.get("loss_scale", 1.0))
    dsigma_clip = config.get("dsigma_clip", 10.0)
    dsigma_norm_t_min = config.get("dsigma_norm_t_min", 0.05)
    dsigma_norm_t_max = config.get("dsigma_norm_t_max", 0.95)
    dsigma_norm_weight_min = config.get("dsigma_norm_weight_min", 0.5)
    dsigma_norm_weight_max = config.get("dsigma_norm_weight_max", 1.5)
    reduction = config.get("reduction", "token_mean")
    t_min = config.get("t_min", None)
    t_max = config.get("t_max", 1.0)
    high_t_prob = float(config.get("high_t_prob", 0.0))
    cold_start_prob = float(config.get("cold_start_prob", 0.0))
    cold_start_weight = float(config.get("cold_start_weight", 0.0))
    high_t_min = config.get("high_t_min", 0.8)
    high_t_max = config.get("high_t_max", 0.999)
    cold_start_t_min = config.get("cold_start_t_min", t_min)
    cold_start_t_max = config.get("cold_start_t_max", t_max)
    ce_aux_weight = float(config.get("ce_aux_weight", 0.0))
    contrastive_weight = float(config.get("contrastive_weight", 0.0))
    contrastive_margin = float(config.get("contrastive_margin", 0.2))
    contrastive_tau = float(config.get("contrastive_tau", 1.0))
    best_metric = config.get("best_metric", "valid_loss")
    step = 0
    epoch = 0
    best_valid_loss = float("inf")
    log_every = config.get("log_every", 10)
    eval_every = config.get("eval_every", 500)
    eval_fixed_t = list(config.get("eval_fixed_t", []))
    save_every = config.get("save_every", 1000)
    save_full_state = should_save_full_state(config)
    save_best_only = bool(config.get("save_best_only", False))
    save_top_k = int(config.get("save_top_k", 1))
    top_checkpoint_records = []
    total_steps = config.get("total_steps", 50000)
    last_grad_norm = 0.0

    # resume from checkpoint
    if args.resume:
        step, best_valid_loss = load_checkpoint_for_resume(args.resume, model, optimizer, scaler, device)
        print(f"Resumed from step {step} (best_valid_loss={best_valid_loss:.4f})")
    else:
        print(
            "Starting SFT training... "
            f"loss_mode={loss_mode} reduction={reduction} "
            f"time_sampling={time_sampling} time_weighting={time_weighting} "
            f"loss_scale={loss_scale} t_min={t_min} t_max={t_max} "
            f"dsigma_norm=[{dsigma_norm_t_min},{dsigma_norm_t_max}]"
            f"->{dsigma_norm_weight_min},{dsigma_norm_weight_max} "
            f"high_t_prob={high_t_prob} cold_start_prob={cold_start_prob} "
            f"cold_start_weight={cold_start_weight} "
            f"cold_start_t_min={cold_start_t_min} cold_start_t_max={cold_start_t_max} "
            f"ce_aux_weight={ce_aux_weight} "
            f"contrastive_weight={contrastive_weight} "
            f"contrastive_margin={contrastive_margin} "
            f"save_best_only={save_best_only} "
            f"save_full_state={save_full_state}"
        )

    # set initial lr
    for pg in optimizer.param_groups:
        pg["lr"] = get_lr(step)

    micro_step = 0
    accum_log_loss = 0.0
    accum_log_token_loss = 0.0
    accum_log_mask_ratio = 0.0
    accum_log_masked_loss = 0.0
    accum_log_ce_aux_loss = 0.0
    accum_log_contrastive_gap = 0.0
    accum_log_contrastive_loss = 0.0
    accum_log_cold_start_loss = 0.0
    accum_log_answer_tokens = 0.0
    accum_log_count = 0
    while step < total_steps:
        epoch += 1
        for batch in dataloader:
            if step >= total_steps:
                break

            batch = {k: v.to(device) for k, v in batch.items()}
            force_answer_mask = False
            batch_t_min = t_min
            batch_t_max = t_max
            mixture_draw = torch.rand((), device=device).item()
            if mixture_draw < cold_start_prob:
                force_answer_mask = True
                batch_t_min = cold_start_t_min
                batch_t_max = cold_start_t_max
            elif mixture_draw < cold_start_prob + high_t_prob:
                batch_t_min = high_t_min
                batch_t_max = high_t_max

            def base_forward():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    return sedd_sft_loss(
                        model, graph, noise, batch,
                        loss_mode=loss_mode,
                        time_weighting=time_weighting,
                        dsigma_clip=dsigma_clip,
                        dsigma_norm_t_min=dsigma_norm_t_min,
                        dsigma_norm_t_max=dsigma_norm_t_max,
                        dsigma_norm_weight_min=dsigma_norm_weight_min,
                        dsigma_norm_weight_max=dsigma_norm_weight_max,
                        reduction=reduction,
                        stratified=True,
                        t_min=batch_t_min,
                        t_max=batch_t_max,
                        force_answer_mask=force_answer_mask,
                        ce_aux_weight=ce_aux_weight,
                        contrastive_weight=contrastive_weight,
                        contrastive_margin=contrastive_margin,
                        contrastive_tau=contrastive_tau,
                        time_sampling=time_sampling,
                        return_metrics=True,
                    )

            def cold_forward():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    return sedd_sft_loss(
                        model, graph, noise, batch,
                        loss_mode=loss_mode,
                        time_weighting=time_weighting,
                        dsigma_clip=dsigma_clip,
                        dsigma_norm_t_min=dsigma_norm_t_min,
                        dsigma_norm_t_max=dsigma_norm_t_max,
                        dsigma_norm_weight_min=dsigma_norm_weight_min,
                        dsigma_norm_weight_max=dsigma_norm_weight_max,
                        reduction=reduction,
                        stratified=True,
                        t_min=cold_start_t_min,
                        t_max=cold_start_t_max,
                        force_answer_mask=True,
                        ce_aux_weight=0.0,
                        contrastive_weight=0.0,
                        time_sampling=time_sampling,
                        return_metrics=True,
                    )

            loss_vec, loss_metrics, cold_start_loss_vec = execute_training_loss_components(
                base_forward=base_forward,
                cold_forward=cold_forward if cold_start_weight > 0 else None,
                scaler=scaler,
                loss_scale=loss_scale,
                accum_steps=accum_steps,
                cold_start_weight=cold_start_weight,
            )
            micro_step += 1

            valid_mask = (batch["loss_mask"].bool() & batch["attention_mask"].bool()).float()
            accum_log_loss += loss_vec.mean().detach().item()
            accum_log_token_loss += loss_metrics["token_mean_loss"].mean().detach().item()
            accum_log_mask_ratio += loss_metrics["mask_ratio"].detach().item()
            accum_log_masked_loss += loss_metrics["masked_token_loss"].detach().item()
            accum_log_ce_aux_loss += loss_metrics["ce_aux_loss"].detach().item()
            accum_log_contrastive_gap += loss_metrics["contrastive_gap"].detach().item()
            accum_log_contrastive_loss += loss_metrics["contrastive_loss"].detach().item()
            accum_log_cold_start_loss += cold_start_loss_vec.mean().detach().item()
            accum_log_answer_tokens += valid_mask.sum(dim=-1).mean().detach().item()
            accum_log_count += 1

            if micro_step % accum_steps == 0:
                scaler.unscale_(optimizer)
                raw_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                last_grad_norm = raw_norm.item()

                # set lr for NEXT step before optimizer.step
                next_step = step + 1
                for pg in optimizer.param_groups:
                    pg["lr"] = get_lr(next_step)

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

                step = next_step

                if step % log_every == 0:
                    lr = optimizer.param_groups[0]["lr"]
                    denom = max(accum_log_count, 1)
                    log_metrics({
                        "train_loss": accum_log_loss / denom,
                        "train_token_loss": accum_log_token_loss / denom,
                        "masked_token_loss": accum_log_masked_loss / denom,
                        "ce_aux_loss": accum_log_ce_aux_loss / denom,
                        "contrastive_gap": accum_log_contrastive_gap / denom,
                        "contrastive_loss": accum_log_contrastive_loss / denom,
                        "cold_start_loss": accum_log_cold_start_loss / denom,
                        "mask_ratio": accum_log_mask_ratio / denom,
                        "answer_tokens": accum_log_answer_tokens / denom,
                        "lr": lr,
                        "grad_norm": last_grad_norm,
                    }, step)

                accum_log_loss = 0.0
                accum_log_token_loss = 0.0
                accum_log_mask_ratio = 0.0
                accum_log_masked_loss = 0.0
                accum_log_ce_aux_loss = 0.0
                accum_log_contrastive_gap = 0.0
                accum_log_contrastive_loss = 0.0
                accum_log_cold_start_loss = 0.0
                accum_log_answer_tokens = 0.0
                accum_log_count = 0

                if step % eval_every == 0:
                    valid_loss = evaluate(model, graph, noise, valid_loader, device,
                                         loss_mode=loss_mode,
                                         time_weighting=time_weighting,
                                         dsigma_clip=dsigma_clip,
                                         dsigma_norm_t_min=dsigma_norm_t_min,
                                         dsigma_norm_t_max=dsigma_norm_t_max,
                                         dsigma_norm_weight_min=dsigma_norm_weight_min,
                                         dsigma_norm_weight_max=dsigma_norm_weight_max,
                                         reduction=reduction,
                                         t_min=t_min,
                                         t_max=t_max,
                                         ce_aux_weight=ce_aux_weight,
                                         contrastive_weight=contrastive_weight,
                                         contrastive_margin=contrastive_margin,
                                         contrastive_tau=contrastive_tau,
                                         time_sampling=time_sampling)
                    valid_token_loss = evaluate(model, graph, noise, valid_loader, device,
                                                loss_mode=loss_mode,
                                                time_weighting=time_weighting,
                                                dsigma_clip=dsigma_clip,
                                                dsigma_norm_t_min=dsigma_norm_t_min,
                                                dsigma_norm_t_max=dsigma_norm_t_max,
                                                dsigma_norm_weight_min=dsigma_norm_weight_min,
                                                dsigma_norm_weight_max=dsigma_norm_weight_max,
                                                reduction="token_mean",
                                                t_min=t_min,
                                                t_max=t_max,
                                                ce_aux_weight=ce_aux_weight,
                                                contrastive_weight=contrastive_weight,
                                                contrastive_margin=contrastive_margin,
                                                contrastive_tau=contrastive_tau,
                                                time_sampling=time_sampling)
                    valid_high_t = evaluate(model, graph, noise, valid_loader, device,
                                            loss_mode=loss_mode,
                                            time_weighting=time_weighting,
                                            dsigma_clip=dsigma_clip,
                                            dsigma_norm_t_min=dsigma_norm_t_min,
                                            dsigma_norm_t_max=dsigma_norm_t_max,
                                            dsigma_norm_weight_min=dsigma_norm_weight_min,
                                            dsigma_norm_weight_max=dsigma_norm_weight_max,
                                            reduction="token_mean",
                                            t_min=high_t_min,
                                            t_max=high_t_max,
                                            ce_aux_weight=ce_aux_weight,
                                            contrastive_weight=contrastive_weight,
                                            contrastive_margin=contrastive_margin,
                                            contrastive_tau=contrastive_tau,
                                            time_sampling=time_sampling)
                    valid_all_mask = evaluate(model, graph, noise, valid_loader, device,
                                              loss_mode=loss_mode,
                                              time_weighting=time_weighting,
                                              dsigma_clip=dsigma_clip,
                                              dsigma_norm_t_min=dsigma_norm_t_min,
                                              dsigma_norm_t_max=dsigma_norm_t_max,
                                              dsigma_norm_weight_min=dsigma_norm_weight_min,
                                              dsigma_norm_weight_max=dsigma_norm_weight_max,
                                              reduction="token_mean",
                                              force_answer_mask=True,
                                              t_min=high_t_min,
                                              t_max=high_t_max,
                                              ce_aux_weight=ce_aux_weight,
                                              contrastive_weight=0.0,
                                              contrastive_margin=contrastive_margin,
                                              contrastive_tau=contrastive_tau,
                                              time_sampling=time_sampling)
                    valid_all_mask_mid = evaluate(model, graph, noise, valid_loader, device,
                                                  loss_mode=loss_mode,
                                                  time_weighting=time_weighting,
                                                  dsigma_clip=dsigma_clip,
                                                  dsigma_norm_t_min=dsigma_norm_t_min,
                                                  dsigma_norm_t_max=dsigma_norm_t_max,
                                                  dsigma_norm_weight_min=dsigma_norm_weight_min,
                                                  dsigma_norm_weight_max=dsigma_norm_weight_max,
                                                  reduction="token_mean",
                                                  force_answer_mask=True,
                                                  t_min=cold_start_t_min,
                                                  t_max=cold_start_t_max,
                                                  ce_aux_weight=ce_aux_weight,
                                                  contrastive_weight=0.0,
                                                  contrastive_margin=contrastive_margin,
                                                  contrastive_tau=contrastive_tau,
                                                  time_sampling=time_sampling)
                    valid_prompt_metrics = evaluate_metrics(
                        model, graph, noise, valid_loader, device,
                        loss_mode=loss_mode,
                        time_weighting=time_weighting,
                        dsigma_clip=dsigma_clip,
                        dsigma_norm_t_min=dsigma_norm_t_min,
                        dsigma_norm_t_max=dsigma_norm_t_max,
                        dsigma_norm_weight_min=dsigma_norm_weight_min,
                        dsigma_norm_weight_max=dsigma_norm_weight_max,
                        reduction="token_mean",
                        t_min=t_min,
                        t_max=t_max,
                        ce_aux_weight=ce_aux_weight,
                        contrastive_weight=contrastive_weight,
                        contrastive_margin=contrastive_margin,
                        contrastive_tau=contrastive_tau,
                        time_sampling=time_sampling,
                    )
                    valid_metrics = {
                        "valid_loss": valid_loss,
                        "valid_token_loss": valid_token_loss,
                        "valid_high_t": valid_high_t,
                        "valid_all_mask": valid_all_mask,
                        "valid_all_mask_mid": valid_all_mask_mid,
                        "valid_prompt_gap": valid_prompt_metrics["contrastive_gap"],
                        "valid_rank_loss": valid_prompt_metrics["contrastive_loss"],
                    }
                    if reduction == "sum":
                        valid_metrics["valid_seq_loss"] = valid_loss
                    for t_value in eval_fixed_t:
                        t_float = float(t_value)
                        bucket_loss = evaluate(
                            model, graph, noise, valid_loader, device,
                            loss_mode=loss_mode,
                            time_weighting=time_weighting,
                            dsigma_clip=dsigma_clip,
                            dsigma_norm_t_min=dsigma_norm_t_min,
                            dsigma_norm_t_max=dsigma_norm_t_max,
                            dsigma_norm_weight_min=dsigma_norm_weight_min,
                            dsigma_norm_weight_max=dsigma_norm_weight_max,
                            reduction="token_mean",
                            fixed_t=t_float,
                            t_min=t_min,
                            t_max=t_max,
                            ce_aux_weight=ce_aux_weight,
                            contrastive_weight=contrastive_weight,
                            contrastive_margin=contrastive_margin,
                            contrastive_tau=contrastive_tau,
                            time_sampling=time_sampling,
                        )
                        valid_metrics[f"valid_t_{t_float:.1f}"] = bucket_loss
                    log_metrics(valid_metrics, step)

                    selected_valid_loss = valid_metrics.get(best_metric, valid_loss)
                    if save_top_k > 1:
                        candidate_path = (
                            f"{config.output_dir}/checkpoints/best_step_{step}.pt"
                        )
                        kept, evicted, accepted = update_top_k_records(
                            top_checkpoint_records,
                            metric=selected_valid_loss,
                            step=step,
                            path=candidate_path,
                            top_k=save_top_k,
                        )
                        if accepted:
                            if save_full_state:
                                save_checkpoint(
                                    candidate_path,
                                    step,
                                    selected_valid_loss,
                                    extra={"best_metric": best_metric},
                                )
                            else:
                                save_model_only(candidate_path)
                            for record in evicted:
                                if os.path.exists(record["path"]):
                                    os.remove(record["path"])
                            top_checkpoint_records = kept
                            best_valid_loss = kept[0]["metric"]
                            with open(
                                f"{config.output_dir}/checkpoints/top_k.json",
                                "w",
                                encoding="utf-8",
                            ) as handle:
                                json.dump(kept, handle, indent=2)
                            print(
                                f"  [eval] top-{save_top_k} checkpoint saved "
                                f"({best_metric}={selected_valid_loss:.4f}, step={step})"
                            )
                    elif selected_valid_loss < best_valid_loss:
                        best_valid_loss = selected_valid_loss
                        best_path = f"{config.output_dir}/checkpoints/best.pt"
                        if save_full_state:
                            save_checkpoint(
                                best_path,
                                step,
                                best_valid_loss,
                                extra={"best_metric": best_metric},
                            )
                        else:
                            save_model_only(best_path)
                        print(f"  [eval] best.pt replaced ({best_metric}={selected_valid_loss:.4f})")

                if should_save_periodic_checkpoint(config, step):
                    save_checkpoint(f"{config.output_dir}/checkpoints/latest.pt", step, best_valid_loss)
                    print(f"  [ckpt] saved latest.pt (step={step})")

    # final save
    if should_save_final_checkpoint(config):
        if save_full_state:
            save_checkpoint(f"{config.output_dir}/checkpoints/latest.pt", step, best_valid_loss)
        save_model_only(f"{config.output_dir}/checkpoints/final.pt")
    print(f"Training complete. Best valid loss: {best_valid_loss:.4f}")

    if use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
