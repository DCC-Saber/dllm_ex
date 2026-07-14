"""Sampling utilities for the one-token neighbors used by SEPO."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class NeighborSamples:
    """Position-stratified one-token neighbors and proposal probabilities."""

    positions: torch.Tensor
    tokens: torch.Tensor
    proposal_log_prob: torch.Tensor
    valid_mask: torch.Tensor

    @property
    def log_prob(self) -> torch.Tensor:
        return self.proposal_log_prob


@dataclass(frozen=True)
class AnchorNeighbor:
    """One high-probability Hamming-one neighbor per generated sequence."""

    positions: torch.Tensor
    tokens: torch.Tensor


def select_anchor_neighbor(
    log_scores: torch.Tensor,
    current_tokens: torch.Tensor,
    eligible_mask: torch.Tensor,
) -> AnchorNeighbor:
    """Select the highest-score valid replacement without flattening 50k vocab rows."""

    batch, length, vocab = _validate_neighbor_inputs(
        log_scores, current_tokens, eligible_mask
    )
    eligible_mask = eligible_mask.to(device=log_scores.device, dtype=torch.bool)
    current_tokens = current_tokens.to(device=log_scores.device, dtype=torch.long)
    if torch.any(eligible_mask.sum(dim=-1) == 0):
        raise ValueError("every batch item must contain an eligible anchor position")
    if torch.any(current_tokens[eligible_mask] >= vocab):
        raise ValueError("eligible anchor positions must contain data tokens")

    candidate_scores = log_scores.detach().float().clone()
    candidate_scores.scatter_(
        dim=-1,
        index=current_tokens.clamp_max(vocab - 1).unsqueeze(-1),
        value=float("-inf"),
    )
    candidate_scores = candidate_scores.masked_fill(
        ~eligible_mask.unsqueeze(-1), float("-inf")
    )
    position_mass = torch.logsumexp(candidate_scores, dim=-1)
    positions = position_mass.argmax(dim=-1)
    selected_rows = candidate_scores[
        torch.arange(batch, device=log_scores.device), positions
    ]
    tokens = selected_rows.argmax(dim=-1)
    return AnchorNeighbor(positions=positions, tokens=tokens)


def _validate_neighbor_inputs(
    old_log_scores: torch.Tensor,
    current_tokens: torch.Tensor,
    eligible_mask: torch.Tensor,
) -> tuple[int, int, int]:
    if old_log_scores.ndim != 3:
        raise ValueError("old_log_scores must have shape [batch, length, vocab]")
    batch, length, vocab = old_log_scores.shape
    if current_tokens.shape != (batch, length):
        raise ValueError("current_tokens must match the first two score dimensions")
    if eligible_mask.shape != (batch, length):
        raise ValueError("eligible_mask must match current_tokens")
    if vocab < 2:
        raise ValueError("at least two vocabulary entries are required")
    if current_tokens.numel() and (
        current_tokens.min().item() < 0 or current_tokens.max().item() >= vocab
    ):
        raise ValueError("current_tokens contains an out-of-vocabulary token")
    return batch, length, vocab


def build_position_token_proposal(
    old_log_scores: torch.Tensor,
    current_tokens: torch.Tensor,
    eligible_mask: torch.Tensor,
    *,
    uniform_mix: float = 0.1,
) -> torch.Tensor:
    """Build a full-support token proposal independently at each position.

    The score component favors neighbors preferred by the frozen old policy.
    Mixing it with a uniform distribution ensures every valid replacement has
    non-zero probability. Every eligible ``[batch, position]`` row sums to one;
    ineligible rows are exactly zero.
    """

    batch, length, vocab = _validate_neighbor_inputs(
        old_log_scores, current_tokens, eligible_mask
    )
    if not 0.0 < uniform_mix <= 1.0:
        raise ValueError("uniform_mix must be in (0, 1]")

    eligible_mask = eligible_mask.to(device=old_log_scores.device, dtype=torch.bool)
    current_tokens = current_tokens.to(device=old_log_scores.device, dtype=torch.long)
    token_ids = torch.arange(vocab, device=old_log_scores.device)
    support = eligible_mask.unsqueeze(-1) & token_ids.ne(current_tokens.unsqueeze(-1))
    if torch.any(eligible_mask.sum(dim=-1) == 0):
        raise ValueError("every batch item must contain an eligible neighbor")

    logits = old_log_scores.float().clamp(min=-80.0, max=80.0)
    masked_logits = logits.masked_fill(~support, float("-inf"))
    masked_logits = torch.where(
        eligible_mask.unsqueeze(-1),
        masked_logits,
        torch.zeros_like(masked_logits),
    )
    score_proposal = torch.softmax(masked_logits, dim=-1).masked_fill(~support, 0.0)
    uniform_proposal = support.to(score_proposal.dtype) / float(vocab - 1)
    proposal = (1.0 - uniform_mix) * score_proposal + uniform_mix * uniform_proposal
    proposal = proposal.masked_fill(~support, 0.0)

    normalizer = proposal.sum(dim=-1, keepdim=True)
    proposal = torch.where(
        eligible_mask.unsqueeze(-1),
        proposal / normalizer.clamp_min(torch.finfo(proposal.dtype).tiny),
        torch.zeros_like(proposal),
    )
    return proposal


def sample_stratified_neighbor_proposal(
    old_log_scores: torch.Tensor,
    current_tokens: torch.Tensor,
    eligible_mask: torch.Tensor,
    *,
    tokens_per_position: int,
    uniform_mix: float = 0.1,
    generator: torch.Generator | None = None,
) -> NeighborSamples:
    """Sample ``K`` replacement tokens at every eligible answer position.

    Position strata are padded to the largest eligible-position count in the
    batch. ``valid_mask`` removes those padded samples from every estimator.
    Padded entries still contain a valid fallback neighbor so downstream model
    forwards never see an invalid position or the unchanged token.
    """

    if tokens_per_position <= 0:
        raise ValueError("tokens_per_position must be positive")
    proposal = build_position_token_proposal(
        old_log_scores,
        current_tokens,
        eligible_mask,
        uniform_mix=uniform_mix,
    )
    batch, length, vocab = proposal.shape
    eligible_mask = eligible_mask.to(device=proposal.device, dtype=torch.bool)
    position_counts = eligible_mask.sum(dim=-1)
    max_positions = int(position_counts.max().item())
    position_slots = torch.arange(max_positions, device=proposal.device)
    valid_positions = position_slots.unsqueeze(0) < position_counts.unsqueeze(1)
    positions = torch.empty(
        (batch, max_positions),
        device=proposal.device,
        dtype=torch.long,
    )

    for batch_index in range(batch):
        eligible_positions = torch.nonzero(
            eligible_mask[batch_index], as_tuple=False
        ).flatten()
        count = int(eligible_positions.numel())
        positions[batch_index, :count] = eligible_positions
        if count < max_positions:
            positions[batch_index, count:] = eligible_positions[0]

    selected_proposal = proposal.gather(
        dim=1,
        index=positions.unsqueeze(-1).expand(batch, max_positions, vocab),
    )
    tokens = torch.multinomial(
        selected_proposal.reshape(batch * max_positions, vocab),
        num_samples=tokens_per_position,
        replacement=True,
        generator=generator,
    ).reshape(batch, max_positions, tokens_per_position)
    sampled_probability = selected_proposal.gather(
        dim=-1,
        index=tokens,
    )
    expanded_positions = positions.unsqueeze(-1).expand_as(tokens)
    valid_mask = valid_positions.unsqueeze(-1).expand_as(tokens)
    return NeighborSamples(
        positions=expanded_positions,
        tokens=tokens,
        proposal_log_prob=sampled_probability.clamp_min(
            torch.finfo(proposal.dtype).tiny
        ).log(),
        valid_mask=valid_mask,
    )
