from __future__ import annotations

import torch
from torch.nn import functional as F


def masked_binary_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Binary cross entropy over scored labels only."""
    raw = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    weight = mask.to(raw.dtype)
    return (raw * weight).sum() / weight.sum().clamp_min(1.0)


def element_selection_loss(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Cross entropy for a set-valued element target or NULL."""
    log_probability = probabilities.clamp_min(1e-12).log()
    raw = -(targets * log_probability).sum(dim=-1)
    weight = mask.to(raw.dtype)
    return (raw * weight).sum() / weight.sum().clamp_min(1.0)


def role_swap_margin_loss(
    original_core_logit: torch.Tensor,
    swapped_core_logit: torch.Tensor,
    margin: float = 0.15,
) -> torch.Tensor:
    """Require the original owner statement to outrank its speaker-swapped pair."""
    return F.relu(margin - (original_core_logit - swapped_core_logit)).mean()


def arce_loss(
    output: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    swapped_output: dict[str, torch.Tensor] | None = None,
    element_weight: float = 0.25,
    role_swap_weight: float = 0.15,
    role_swap_margin: float = 0.15,
) -> dict[str, torch.Tensor]:
    label_loss = masked_binary_loss(
        output["logits"], targets["labels"], targets["label_mask"]
    )
    core_loss = masked_binary_loss(
        output["core_logit"], targets["y_core"], targets["core_mask"]
    )
    classification = core_loss + label_loss
    selection = element_selection_loss(
        output["selector_probabilities"],
        targets["evidence_target"],
        targets["evidence_mask"],
    )
    counterfactual = classification.new_zeros(())
    if swapped_output is not None:
        counterfactual = role_swap_margin_loss(
            output["core_logit"],
            swapped_output["core_logit"],
            role_swap_margin,
        )
    total = classification + element_weight * selection + role_swap_weight * counterfactual
    return {
        "total": total,
        "classification": classification,
        "element": selection,
        "role_swap": counterfactual,
    }
