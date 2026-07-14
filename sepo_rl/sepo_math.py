"""Numerically stable estimators for the sampled SEPO policy objective."""

from __future__ import annotations

import math

import torch


_MIN_LOG_PROBABILITY = -80.0


def _bounded_log_probability(value: torch.Tensor) -> torch.Tensor:
    return value.float().clamp(min=_MIN_LOG_PROBABILITY, max=0.0)


def _bounded_log_score(value: torch.Tensor) -> torch.Tensor:
    return value.float().clamp(
        min=_MIN_LOG_PROBABILITY,
        max=-_MIN_LOG_PROBABILITY,
    )


def harmonic_log_mean(log_conditionals: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Return the log harmonic mean of conditional probabilities.

    SEPO reconstructs a marginal probability from corruption-conditioned
    probabilities with this harmonic-mean identity. Computing the reciprocal
    mean in log space avoids overflow when one conditional is very small.
    """

    if log_conditionals.shape[dim] == 0:
        raise ValueError("harmonic mean requires at least one conditional")
    # Sequence conditionals are products over as many as 128 tokens, so valid
    # log probabilities routinely fall far below -80. logsumexp is already
    # stable and does not require the token-level clamp used elsewhere.
    bounded = log_conditionals.float().clamp(max=0.0)
    count = bounded.shape[dim]
    return math.log(count) - torch.logsumexp(-bounded, dim=dim)


def all_neighbor_sepo_objective(
    *,
    log_score: torch.Tensor,
    log_anchor_score_old: torch.Tensor,
    log_anchor_pi_current: torch.Tensor,
    log_anchor_pi_old: torch.Tensor,
    anchor_positions: torch.Tensor,
    anchor_tokens: torch.Tensor,
    current_tokens: torch.Tensor,
    variable_mask: torch.Tensor,
    advantage: torch.Tensor,
    epsilon: float = 0.2,
    ratio_reduction: str = "sequence",
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Language-scaled PPO-SEPO over every valid Hamming-one neighbor.

    One SNIS anchor reconstructs the sequence-level PPO ratio. Neighbor
    coefficients are normalized score ratios and detached; only ``log_score``
    remains on the actor gradient path, as required by Eq. (9).
    """

    if not 0.0 <= epsilon < 1.0:
        raise ValueError("epsilon must be in [0, 1)")
    if ratio_reduction not in {"sequence", "token_mean"}:
        raise ValueError("ratio_reduction must be 'sequence' or 'token_mean'")
    if log_score.ndim != 3:
        raise ValueError("current log scores must have shape [batch, length, vocab]")
    batch, length, vocab = log_score.shape
    if current_tokens.shape != (batch, length):
        raise ValueError("current_tokens must match score sequence dimensions")
    if variable_mask.shape != (batch, length):
        raise ValueError("variable_mask must match score sequence dimensions")
    for name, value in {
        "log_anchor_pi_current": log_anchor_pi_current,
        "log_anchor_pi_old": log_anchor_pi_old,
        "log_anchor_score_old": log_anchor_score_old,
        "anchor_positions": anchor_positions,
        "anchor_tokens": anchor_tokens,
        "advantage": advantage,
    }.items():
        if value.shape != (batch,):
            raise ValueError(f"{name} must have shape [batch]")

    current_tokens = current_tokens.to(device=log_score.device, dtype=torch.long)
    variable_mask = variable_mask.to(device=log_score.device, dtype=torch.bool)
    anchor_positions = anchor_positions.to(device=log_score.device, dtype=torch.long)
    anchor_tokens = anchor_tokens.to(device=log_score.device, dtype=torch.long)
    if torch.any(current_tokens[variable_mask] >= vocab):
        raise ValueError("variable positions must contain data tokens")
    if torch.any(anchor_positions < 0) or torch.any(anchor_positions >= length):
        raise ValueError("anchor position is outside the sequence")
    if torch.any(anchor_tokens < 0) or torch.any(anchor_tokens >= vocab):
        raise ValueError("anchor token is outside the data vocabulary")
    if not torch.all(variable_mask.gather(1, anchor_positions[:, None]).squeeze(1)):
        raise ValueError("anchor must replace a variable completion position")

    token_ids = torch.arange(vocab, device=log_score.device)
    valid_neighbors = variable_mask.unsqueeze(-1) & token_ids.ne(
        current_tokens.unsqueeze(-1)
    )
    if torch.any(valid_neighbors.flatten(1).sum(dim=-1) == 0):
        raise ValueError("every sequence needs at least one valid neighbor")

    rows = torch.arange(batch, device=log_score.device)
    current_anchor_score = log_score.detach().float()[
        rows, anchor_positions, anchor_tokens
    ]
    old_anchor_score = log_anchor_score_old.detach().float()
    raw_log_ratio = (
        log_anchor_pi_current.detach().float()
        - log_anchor_pi_old.detach().float()
        + old_anchor_score
        - current_anchor_score
    )
    if ratio_reduction == "token_mean":
        ratio_denominator = variable_mask.sum(dim=-1).clamp_min(1).float()
        log_ratio = raw_log_ratio / ratio_denominator
    else:
        log_ratio = raw_log_ratio
    log_ratio = log_ratio.clamp(min=-20.0, max=20.0)
    ratio = log_ratio.exp()
    clipped_ratio = ratio.clamp(min=1.0 - epsilon, max=1.0 + epsilon)
    detached_advantage = advantage.detach().float()
    surrogate = torch.minimum(
        ratio * detached_advantage,
        clipped_ratio * detached_advantage,
    )

    detached_scores = log_score.detach().float().masked_fill(
        ~valid_neighbors, float("-inf")
    )
    neighbor_weights = torch.softmax(detached_scores.flatten(1), dim=-1).reshape_as(
        detached_scores
    )
    weighted_log_score = (
        neighbor_weights * torch.where(valid_neighbors, log_score.float(), 0.0)
    ).sum(dim=(1, 2))
    loss = (surrogate.detach() * weighted_log_score).mean()

    metrics = {
        "ratio_mean": ratio.mean().detach(),
        "ratio_max": ratio.max().detach(),
        "raw_log_ratio_mean": raw_log_ratio.mean().detach(),
        "effective_log_ratio_mean": log_ratio.mean().detach(),
        "clipped_fraction": ratio.ne(clipped_ratio).float().mean().detach(),
        "approx_kl": (ratio - 1.0 - log_ratio).mean().detach(),
        "neighbor_weight_sum": neighbor_weights.sum(dim=(1, 2)).mean().detach(),
        "neighbor_entropy": -(
            neighbor_weights
            * torch.where(
                valid_neighbors,
                neighbor_weights.clamp_min(torch.finfo(neighbor_weights.dtype).tiny).log(),
                0.0,
            )
        ).sum(dim=(1, 2)).mean().detach(),
    }
    return loss, metrics


def masked_categorical_kl(
    old_probabilities: torch.Tensor,
    reference_probabilities: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean categorical KL over selected denoising states and variable tokens."""

    if old_probabilities.shape != reference_probabilities.shape:
        raise ValueError("old and reference probabilities must have identical shapes")
    if old_probabilities.ndim != 4:
        raise ValueError("probabilities must have shape [batch, trace, length, vocab]")
    if valid_mask.shape != old_probabilities.shape[:-1]:
        raise ValueError("valid_mask must match probability state dimensions")
    valid_mask = valid_mask.to(device=old_probabilities.device, dtype=torch.bool)

    tiny = torch.finfo(torch.float32).tiny
    old = old_probabilities.float().clamp_min(tiny)
    reference = reference_probabilities.float().clamp_min(tiny)
    old = old / old.sum(dim=-1, keepdim=True)
    reference = reference / reference.sum(dim=-1, keepdim=True)
    per_state = (old * (old.log() - reference.log())).sum(dim=-1).clamp_min(0.0)
    numerator = torch.where(valid_mask, per_state, 0.0).sum(dim=(1, 2))
    denominator = valid_mask.sum(dim=(1, 2)).clamp_min(1)
    return numerator / denominator


def proposal_expectation(
    target_weights: torch.Tensor,
    values: torch.Tensor,
    proposal: torch.Tensor,
    *,
    dim: int = -1,
) -> torch.Tensor:
    """Exactly enumerate the expectation of an importance-sampled sum."""

    target_weights, values, proposal = torch.broadcast_tensors(
        target_weights, values, proposal
    )
    unsupported = (target_weights != 0) & (proposal <= 0)
    if torch.any(unsupported):
        raise ValueError("proposal must support every non-zero target weight")
    importance = torch.where(
        proposal > 0,
        target_weights / proposal.clamp_min(torch.finfo(proposal.dtype).tiny),
        torch.zeros_like(proposal),
    )
    return (proposal * importance * values).sum(dim=dim)


def sampled_neighbor_estimate(
    log_target_weight: torch.Tensor,
    values: torch.Tensor,
    proposal_log_prob: torch.Tensor,
    *,
    dim: int = -1,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Estimate a neighbor sum from proposal samples and report weight health."""

    log_target_weight, values, proposal_log_prob = torch.broadcast_tensors(
        log_target_weight, values, proposal_log_prob
    )
    log_importance = (
        _bounded_log_probability(log_target_weight.detach())
        - _bounded_log_probability(proposal_log_prob.detach())
    ).clamp(min=_MIN_LOG_PROBABILITY, max=-_MIN_LOG_PROBABILITY)
    normalized = torch.softmax(log_importance, dim=dim)
    estimate = (normalized * values).sum(dim=dim)
    effective_sample_size = normalized.square().sum(dim=dim).reciprocal()
    metrics = {
        "effective_sample_size": effective_sample_size.detach(),
        "max_normalized_weight": normalized.max(dim=dim).values.detach(),
    }
    return estimate, metrics


def stratified_neighbor_estimate(
    log_target_weight: torch.Tensor,
    values: torch.Tensor,
    proposal_log_prob: torch.Tensor,
    *,
    valid_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Estimate a token sum per position, then average valid positions.

    Inputs use ``[batch, position, token_sample]`` layout. Positions are
    enumerated rather than sampled, so the proposal probability contains only
    the conditional token probability within each position stratum.
    """

    log_target_weight, values, proposal_log_prob = torch.broadcast_tensors(
        log_target_weight, values, proposal_log_prob
    )
    if log_target_weight.ndim != 3:
        raise ValueError(
            "stratified neighbor tensors must have shape "
            "[batch, position, token_sample]"
        )
    if valid_mask.shape != log_target_weight.shape:
        raise ValueError("valid_mask must match stratified neighbor tensors")
    valid_mask = valid_mask.to(device=values.device, dtype=torch.bool)
    samples_per_position = valid_mask.sum(dim=-1)
    expected_samples = log_target_weight.shape[-1]
    partially_valid = (samples_per_position != 0) & (
        samples_per_position != expected_samples
    )
    if torch.any(partially_valid):
        raise ValueError("each position must contain all token samples or be padding")
    position_valid = samples_per_position > 0
    if torch.any(position_valid.sum(dim=-1) == 0):
        raise ValueError("every batch item needs at least one valid position")

    log_importance = (
        _bounded_log_probability(log_target_weight.detach())
        - _bounded_log_probability(proposal_log_prob.detach())
    ).clamp(min=_MIN_LOG_PROBABILITY, max=-_MIN_LOG_PROBABILITY)
    importance = torch.where(valid_mask, log_importance.exp(), 0.0)
    weighted_values = importance * values
    per_position = weighted_values.sum(dim=-1) / samples_per_position.clamp_min(1)
    estimate = (
        torch.where(position_valid, per_position, 0.0).sum(dim=-1)
        / position_valid.sum(dim=-1)
    )

    weight_sum = importance.sum(dim=-1)
    normalized = importance / weight_sum.clamp_min(torch.finfo(importance.dtype).tiny).unsqueeze(-1)
    effective_sample_size = weight_sum.square() / importance.square().sum(
        dim=-1
    ).clamp_min(torch.finfo(importance.dtype).tiny)
    max_normalized_weight = normalized.max(dim=-1).values
    metric_denominator = position_valid.sum().clamp_min(1)
    metrics = {
        "effective_sample_size": (
            torch.where(position_valid, effective_sample_size, 0.0).sum()
            / metric_denominator
        ).detach(),
        "max_normalized_weight": (
            torch.where(position_valid, max_normalized_weight, 0.0).sum()
            / metric_denominator
        ).detach(),
        "importance_weight_mean": (
            importance.sum() / valid_mask.sum().clamp_min(1)
        ).detach(),
        "importance_weight_max": importance.max().detach(),
        "position_count": position_valid.sum(dim=-1).float().mean().detach(),
    }
    return estimate, metrics


def _expand_advantage(advantage: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    expanded = advantage
    while expanded.ndim < target.ndim:
        expanded = expanded.unsqueeze(-1)
    return torch.broadcast_to(expanded, target.shape)


def sepo_clipped_objective(
    *,
    log_score: torch.Tensor,
    log_pi_current: torch.Tensor,
    log_pi_old: torch.Tensor,
    log_score_old: torch.Tensor,
    proposal_log_prob: torch.Tensor,
    advantage: torch.Tensor,
    epsilon: float = 0.2,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return the sampled PPO-SEPO loss from Eq. (9) of the paper.

    In accordance with the SEPO score-function derivation, the sampled
    marginal probabilities, old-policy quantities, proposal probabilities,
    advantage, and PPO coefficient are treated as fixed coefficients. The only
    gradient path is the current policy's selected-neighbor ``log_score``.
    """

    if not 0.0 <= epsilon < 1.0:
        raise ValueError("epsilon must be in [0, 1)")
    squeeze_position = log_score.ndim == 2
    if squeeze_position:
        log_score = log_score.unsqueeze(1)
        log_pi_current = log_pi_current.unsqueeze(1)
        log_pi_old = log_pi_old.unsqueeze(1)
        log_score_old = log_score_old.unsqueeze(1)
        proposal_log_prob = proposal_log_prob.unsqueeze(1)
        if valid_mask is not None:
            valid_mask = valid_mask.unsqueeze(1)
    if log_score.ndim != 3:
        raise ValueError(
            "SEPO neighbor tensors must have shape "
            "[batch, position, token_sample]"
        )
    expected_shape = log_score.shape
    named_tensors = {
        "log_pi_current": log_pi_current,
        "log_pi_old": log_pi_old,
        "log_score_old": log_score_old,
        "proposal_log_prob": proposal_log_prob,
    }
    for name, value in named_tensors.items():
        if value.shape != expected_shape:
            raise ValueError(f"{name} must have shape {expected_shape}")
    if valid_mask is None:
        valid_mask = torch.ones_like(log_score, dtype=torch.bool)
    elif valid_mask.shape != expected_shape:
        raise ValueError(f"valid_mask must have shape {expected_shape}")

    current_log_score_coefficient = _bounded_log_score(log_score.detach())
    current_log_pi = _bounded_log_probability(log_pi_current.detach())
    old_log_pi = _bounded_log_probability(log_pi_old.detach())
    old_log_score = _bounded_log_score(log_score_old.detach())
    proposal_log_probability = _bounded_log_probability(proposal_log_prob.detach())
    detached_advantage = _expand_advantage(advantage.detach().float(), log_score)

    log_ratio = (
        current_log_pi - old_log_pi + old_log_score - current_log_score_coefficient
    ).clamp(min=_MIN_LOG_PROBABILITY, max=-_MIN_LOG_PROBABILITY)
    ratio = log_ratio.exp()
    clipped_ratio = ratio.clamp(min=1.0 - epsilon, max=1.0 + epsilon)
    surrogate = torch.minimum(
        ratio * detached_advantage,
        clipped_ratio * detached_advantage,
    )

    loss_per_batch, importance_metrics = stratified_neighbor_estimate(
        current_log_pi,
        surrogate.detach() * log_score,
        proposal_log_probability,
        valid_mask=valid_mask,
    )
    loss = loss_per_batch.mean()
    log_importance = (current_log_pi - proposal_log_probability).clamp(
        min=_MIN_LOG_PROBABILITY, max=-_MIN_LOG_PROBABILITY
    )
    coefficient = torch.where(
        valid_mask,
        log_importance.exp() * surrogate.detach(),
        0.0,
    )
    metrics = {
        "clipped_fraction": ratio.ne(clipped_ratio).float()[valid_mask].mean().detach(),
        "ratio_mean": ratio[valid_mask].mean().detach(),
        "approx_kl": (ratio - 1.0 - log_ratio)[valid_mask].mean().detach(),
        "coefficient_abs_mean": coefficient.abs()[valid_mask].mean().detach(),
    }
    metrics.update(importance_metrics)
    return loss, metrics
