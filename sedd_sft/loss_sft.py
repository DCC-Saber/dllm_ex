import torch
import torch.nn.functional as F


def sample_diffusion_times(noise, batch_size, device, t_min, t_max,
                           stratified=False, time_sampling="uniform_t"):
    """Sample diffusion times and return their total noise and rate."""
    lower_t = float(t_min)
    upper_t = float(t_max)
    if not lower_t < upper_t:
        raise ValueError(f"Expected t_min < t_max, got {lower_t} >= {upper_t}")

    if time_sampling == "uniform_t":
        if stratified:
            u = torch.rand(batch_size, device=device)
            bins = (torch.arange(batch_size, device=device).float() + u) / batch_size
            bins = bins[torch.randperm(batch_size, device=device)]
            t = lower_t + (upper_t - lower_t) * bins
        else:
            t = (upper_t - lower_t) * torch.rand(batch_size, device=device) + lower_t
        sigma, dsigma = noise(t)
        return t, sigma, dsigma

    if time_sampling != "uniform_sigma":
        raise ValueError(f"Unknown time sampling measure: {time_sampling}")

    lower = torch.full((batch_size,), lower_t, device=device)
    upper = torch.full((batch_size,), upper_t, device=device)
    sigma_lower, _ = noise(lower)
    sigma_upper, _ = noise(upper)
    if not torch.all(sigma_lower < sigma_upper):
        raise ValueError("uniform_sigma requires a strictly increasing noise schedule")

    if stratified:
        u = torch.rand(batch_size, device=device)
        bins = (torch.arange(batch_size, device=device).float() + u) / batch_size
        bins = bins[torch.randperm(batch_size, device=device)]
    else:
        bins = torch.rand(batch_size, device=device)
    target_sigma = sigma_lower + (sigma_upper - sigma_lower) * bins

    # Noise schedules are scalar and monotone, so bisection is stable and
    # keeps this estimator independent of a schedule-specific inverse API.
    left = lower
    right = upper
    for _ in range(32):
        midpoint = (left + right) / 2
        midpoint_sigma, _ = noise(midpoint)
        left = torch.where(midpoint_sigma < target_sigma, midpoint, left)
        right = torch.where(midpoint_sigma < target_sigma, right, midpoint)

    t = (left + right) / 2
    sigma, dsigma = noise(t)
    return t, sigma, dsigma


def build_wrong_prompt_input_ids(input_ids, cond_mask, attention_mask, shift=1):
    """Replace each sample's prompt tokens with another sample's prompt tokens."""
    B = input_ids.shape[0]
    wrong_input_ids = input_ids.clone()
    if B < 2:
        return wrong_input_ids

    perm = torch.roll(torch.arange(B, device=input_ids.device), shifts=int(shift))
    prompt_mask = cond_mask.bool() & attention_mask.bool()

    for row in range(B):
        target_pos = torch.nonzero(prompt_mask[row], as_tuple=False).flatten()
        if target_pos.numel() == 0:
            continue

        source_tokens = input_ids[perm[row]][prompt_mask[perm[row]]]
        if source_tokens.numel() == 0:
            continue

        repeats = (target_pos.numel() + source_tokens.numel() - 1) // source_tokens.numel()
        fitted_source = source_tokens.repeat(repeats)[:target_pos.numel()]
        wrong_input_ids[row, target_pos] = fitted_source

    return wrong_input_ids


def sedd_sft_loss(model, graph, noise, batch, sampling_eps=1e-3,
                  time_weighting="none", dsigma_clip=10.0,
                  reduction="token_mean", fixed_t=None, stratified=False,
                  t_min=None, t_max=1.0, loss_mode="answer_dse",
                  dsigma_norm_t_min=0.05, dsigma_norm_t_max=0.95,
                  dsigma_norm_weight_min=0.5,
                  dsigma_norm_weight_max=1.5,
                  force_answer_mask=False, ce_aux_weight=0.0,
                  contrastive_weight=0.0, contrastive_margin=0.2,
                  contrastive_tau=1.0, contrastive_prompt_shift=1,
                  time_sampling="uniform_t",
                  return_metrics=False):
    """
    Conditional SFT loss for SEDD.

    Args:
        model: SEDD model
        graph: Absorbing graph
        noise: noise schedule
        batch: dict with input_ids, cond_mask, loss_mask, attention_mask
        sampling_eps: minimum time value
        time_weighting: one of "none", "dsigma", "range_norm_dsigma",
                        "batch_norm_dsigma", "clipped_dsigma", "sqrt_dsigma"
        dsigma_clip: max dsigma value for clipped_dsigma mode
        dsigma_norm_*: fixed global range-normalization controls for
                       range_norm_dsigma.
        reduction: "sum" (sequence-level sum) or "token_mean" (per-token mean)
        fixed_t: if not None, use this fixed time value instead of random
        t_min/t_max: random time sampling range. Defaults to [sampling_eps, 1].
        loss_mode: "answer_dse" for the legacy objective or
                   "conditional_dwdse" for prompt-conditioned answer DWDSE.
        force_answer_mask: if True, replace every valid answer token with MASK.
                           This matches the cold-start generation state.
        ce_aux_weight: optional cross-entropy anchor on actually masked answer
                       tokens. This is an auxiliary term, not a replacement for
                       score entropy.
        contrastive_weight: optional prompt-contrastive cDWDSE ranking weight.
        contrastive_margin: desired token-normalized wrong-correct energy gap.
        contrastive_tau: softplus temperature for the ranking penalty.
        contrastive_prompt_shift: batch roll used to construct wrong prompts.
        return_metrics: if True, return (loss, metrics_dict) instead of the
                        legacy (loss, mask_ratio, masked_token_loss) tuple.

    Returns:
        loss: [B] tensor
    """
    from model import utils as mutils

    input_ids = batch["input_ids"]          # [B, L]
    cond_mask = batch["cond_mask"]          # [B, L] 1=prompt (keep clean)
    loss_mask = batch["loss_mask"]          # [B, L] 1=answer (compute loss)
    attention_mask = batch["attention_mask"] # [B, L] 1=valid, 0=padding

    # trim to batch max effective length to reduce padding noise
    max_len = attention_mask.sum(dim=1).max().item()
    input_ids = input_ids[:, :max_len]
    cond_mask = cond_mask[:, :max_len]
    loss_mask = loss_mask[:, :max_len]
    attention_mask = attention_mask[:, :max_len]

    B = input_ids.shape[0]
    device = input_ids.device
    if loss_mode not in ("answer_dse", "conditional_dwdse", "masked_ce"):
        raise ValueError(f"Unknown loss_mode: {loss_mode}")

    lower_t = sampling_eps if t_min is None else max(float(t_min), sampling_eps)
    upper_t = float(t_max)
    if not lower_t < upper_t:
        raise ValueError(f"Expected t_min < t_max, got {lower_t} >= {upper_t}")

    # Sample in time or cumulative-noise space. Uniform sigma with no
    # per-sample weight is the low-variance DWDSE estimator.
    if fixed_t is not None:
        fixed_t = float(fixed_t)
        if fixed_t < lower_t or fixed_t > upper_t:
            raise ValueError(f"fixed_t={fixed_t} outside [{lower_t}, {upper_t}]")
        t = torch.full((B,), fixed_t, device=device)
        sigma, dsigma = noise(t)
    else:
        t, sigma, dsigma = sample_diffusion_times(
            noise,
            batch_size=B,
            device=device,
            t_min=lower_t,
            t_max=upper_t,
            stratified=stratified,
            time_sampling=time_sampling,
        )

    # add noise to all tokens, then overwrite tokens that should stay clean.
    x_noised = graph.sample_transition(input_ids, sigma[:, None])

    # Keep prompt and padding clean; only valid answer tokens are noised.
    # Padding is not part of the sequence distribution and should not become
    # visible mask noise for shorter samples in a mixed-length batch.
    keep_clean_mask = cond_mask.bool() | (~attention_mask.bool())
    xt = torch.where(keep_clean_mask, input_ids, x_noised)
    if force_answer_mask:
        mask_id = graph.dim - 1
        response_window = ~cond_mask.bool()
        xt = torch.where(response_window, torch.full_like(xt, mask_id), xt)

    # forward pass -> log score
    log_score_fn = mutils.get_score_fn(model, train=True, sampling=False)
    log_score = log_score_fn(xt, sigma)

    # mask: only answer tokens, exclude padding
    valid_mask = (loss_mask.bool() & attention_mask.bool()).float()

    # time-step weighting. conditional_dwdse defaults are controlled by config;
    # this branch keeps the API explicit rather than silently changing weights.
    if time_sampling == "uniform_sigma" and time_weighting == "dsigma":
        raise ValueError("uniform_sigma already represents the DWDSE measure; use time_weighting='none'")
    if time_weighting == "none":
        weight = torch.ones_like(dsigma)
    elif time_weighting == "dsigma":
        weight = dsigma
    elif time_weighting == "range_norm_dsigma":
        lo_t = torch.full_like(t, float(dsigma_norm_t_min))
        hi_t = torch.full_like(t, float(dsigma_norm_t_max))
        _, lo_dsigma = noise(lo_t)
        _, hi_dsigma = noise(hi_t)
        denom = (hi_dsigma - lo_dsigma).detach().clamp(min=1e-8)
        normalized = ((dsigma - lo_dsigma.detach()) / denom).clamp(0.0, 1.0)
        min_w = float(dsigma_norm_weight_min)
        max_w = float(dsigma_norm_weight_max)
        weight = min_w + normalized * (max_w - min_w)
    elif time_weighting == "batch_norm_dsigma":
        weight = dsigma / dsigma.mean().detach().clamp(min=1e-8)
    elif time_weighting == "clipped_dsigma":
        weight = dsigma.clamp(max=dsigma_clip)
        weight = weight / weight.mean().detach().clamp(min=1e-8)
    elif time_weighting == "sqrt_dsigma":
        weight = torch.sqrt(dsigma)
        weight = weight / weight.mean().detach().clamp(min=1e-8)
    else:
        raise ValueError(f"Unknown time_weighting: {time_weighting}")

    mask_id = graph.dim - 1  # absorbing MASK token
    token_count = valid_mask.sum(dim=-1).clamp(min=1.0)  # [B]

    # ---- masked_ce: direct cross-entropy on MASKed positions ----
    if loss_mode == "masked_ce":
        actual_mask = (xt == mask_id) & valid_mask.bool()
        mask_count = actual_mask.float().sum(dim=-1).clamp(min=1.0)  # [B]

        # log_softmax over real tokens only (exclude MASK at dim -1).
        # Shared sigma-dependent constant cancels in softmax, recovering
        # p(x_{0,i}=j | x_{t,-i}).
        log_probs = F.log_softmax(log_score[..., :-1].float(), dim=-1)  # [B, L, V-1]
        nll = -log_probs.gather(-1, input_ids.unsqueeze(-1)).squeeze(-1)  # [B, L]
        weighted_nll = weight[:, None] * nll * actual_mask.float()
        seq_loss = weighted_nll.sum(dim=-1)  # [B]

        if reduction == "sum":
            loss = seq_loss
        elif reduction == "token_mean":
            loss = seq_loss / mask_count
        else:
            raise ValueError(f"Unknown reduction: {reduction}")

        mask_ratio = mask_count / token_count
        masked_token_loss = (nll * actual_mask.float()).sum(dim=-1) / mask_count  # [B]

        if return_metrics:
            metrics = {
                "mask_ratio": mask_ratio.mean(),
                "masked_token_loss": masked_token_loss.mean(),
                "token_mean_loss": seq_loss / mask_count,
                "answer_tokens": token_count.mean(),
                "masked_tokens": actual_mask.float().sum(dim=-1).mean(),
                "ce_aux_loss": masked_token_loss.mean(),
                "dwdse_token_loss": seq_loss / mask_count,
                "contrastive_gap": torch.tensor(0.0, device=device),
                "contrastive_loss": torch.tensor(0.0, device=device),
            }
            return loss, metrics

        return loss, mask_ratio.mean(), masked_token_loss.mean()

    # ---- score-entropy path (answer_dse / conditional_dwdse) ----
    def compute_weighted_seq_loss(score, score_xt):
        token_loss = graph.score_entropy(score, sigma[:, None], score_xt, input_ids)
        weighted_token_loss = weight[:, None] * token_loss * valid_mask
        seq_loss = weighted_token_loss.sum(dim=-1)
        return seq_loss, weighted_token_loss

    seq_dwdse_loss, weighted_token_loss = compute_weighted_seq_loss(log_score, xt)

    ce_aux_loss = torch.zeros_like(input_ids, dtype=torch.float32)
    ce_aux_weight = float(ce_aux_weight)
    if ce_aux_weight > 0:
        # exclude MASK dim from softmax to recover proper token probs
        vocab_no_mask = log_score.shape[-1] - 1
        ce_aux_loss = F.cross_entropy(
            log_score[..., :-1].reshape(-1, vocab_no_mask).float(),
            input_ids.reshape(-1),
            reduction="none",
        ).reshape_as(input_ids)

    seq_loss = seq_dwdse_loss.clone()  # [B]

    actual_mask = (xt == mask_id) & valid_mask.bool()
    raw_mask_count = actual_mask.float().sum(dim=-1)
    mask_count = raw_mask_count.clamp(min=1.0)  # [B]
    if ce_aux_weight > 0:
        seq_loss = seq_loss + ce_aux_weight * (ce_aux_loss * actual_mask.float()).sum(dim=-1)
    mask_ratio = mask_count / token_count  # [B]
    masked_token_loss = (weighted_token_loss * actual_mask.float()).sum(dim=-1) / mask_count  # [B]
    ce_aux_token_loss = (ce_aux_loss * actual_mask.float()).sum(dim=-1) / mask_count

    contrastive_weight = float(contrastive_weight)
    contrastive_gap = torch.zeros_like(seq_loss)
    contrastive_loss = torch.zeros_like(seq_loss)
    if contrastive_weight > 0 and B > 1:
        wrong_input_ids = build_wrong_prompt_input_ids(
            input_ids, cond_mask, attention_mask, shift=contrastive_prompt_shift
        )
        prompt_mask = cond_mask.bool() & attention_mask.bool()
        xt_wrong_prompt = torch.where(prompt_mask, wrong_input_ids, xt)
        wrong_log_score = log_score_fn(xt_wrong_prompt, sigma)
        wrong_seq_dwdse_loss, _ = compute_weighted_seq_loss(wrong_log_score, xt_wrong_prompt)

        correct_energy = seq_dwdse_loss / token_count
        wrong_energy = wrong_seq_dwdse_loss / token_count
        contrastive_gap = wrong_energy - correct_energy
        tau = max(float(contrastive_tau), 1e-6)
        contrastive_loss = tau * F.softplus(
            (correct_energy - wrong_energy + float(contrastive_margin)) / tau
        )
        # Keep the configured rank coefficient independent of answer length
        # after token-mean normalization below.
        seq_loss = seq_loss + contrastive_weight * contrastive_loss * token_count

    if reduction == "sum":
        loss = seq_loss
    elif reduction == "token_mean":
        loss = seq_loss / token_count
    else:
        raise ValueError(f"Unknown reduction: {reduction}")

    if return_metrics:
        metrics = {
            "mask_ratio": mask_ratio.mean(),
            "masked_token_loss": masked_token_loss.mean(),
            "token_mean_loss": seq_loss / token_count,
            "answer_tokens": token_count.mean(),
            "masked_tokens": raw_mask_count.mean(),
            "ce_aux_loss": ce_aux_token_loss.mean(),
            "dwdse_token_loss": seq_dwdse_loss / token_count,
            "contrastive_gap": contrastive_gap.mean(),
            "contrastive_loss": contrastive_loss.mean(),
        }
        return loss, metrics

    return loss, mask_ratio.mean(), masked_token_loss.mean()
