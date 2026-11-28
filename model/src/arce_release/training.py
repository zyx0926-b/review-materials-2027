from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F

from .data import ACTIVE_LABELS


def positive_weights(
    rows: list[dict[str, Any]],
) -> tuple[torch.Tensor, float]:
    weights = []
    for label in ACTIVE_LABELS:
        values = [
            int(row["labels"][label])
            for row in rows
            if row["labels"][label] in {"0", "1"}
            and int(row["label_mask"].get(label, 0))
        ]
        positive = sum(values)
        negative = len(values) - positive
        weights.append(min(50.0, negative / max(positive, 1)))
    core = [
        int(row["y_core"])
        for row in rows
        if row["y_core"] in {"0", "1"}
    ]
    positive = sum(core)
    return (
        torch.tensor(weights, dtype=torch.float32),
        min(50.0, (len(core) - positive) / max(positive, 1)),
    )


def classification_loss(
    output: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    label_pos_weight: torch.Tensor,
    core_pos_weight: float,
) -> torch.Tensor:
    logits = output["logits"]
    label_raw = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        targets["labels"],
        pos_weight=label_pos_weight,
        reduction="none",
    )
    group_weight = logits.new_tensor(
        [0.5, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5]
    )
    label_mask = targets["label_mask"].to(logits.dtype)
    label_loss = (label_raw * label_mask * group_weight).sum() / (
        label_mask * group_weight
    ).sum().clamp_min(1)
    core_raw = torch.nn.functional.binary_cross_entropy_with_logits(
        output["core_logit"],
        targets["y_core"],
        pos_weight=output["core_logit"].new_tensor(core_pos_weight),
        reduction="none",
    )
    core_mask = targets["core_mask"].to(logits.dtype)
    core_loss = (core_raw * core_mask).sum() / core_mask.sum().clamp_min(1)
    return label_loss + core_loss


def selector_loss(
    probabilities: torch.Tensor | None,
    targets: dict[str, torch.Tensor],
    max_elements: int,
) -> torch.Tensor:
    if probabilities is None:
        return targets["labels"].new_zeros(())
    target = targets["evidence_target"]
    supervised = targets["evidence_mask"]
    nll = -(
        target * torch.log(probabilities.clamp_min(1e-8))
    ).sum(dim=-1)
    positive = supervised & (target[:, :, max_elements] < 0.5)
    negative = supervised & (target[:, :, max_elements] > 0.5)
    result = probabilities.new_zeros(())
    if positive.any():
        result = result + nll[positive].mean()
    if negative.any():
        result = result + 0.1 * nll[negative].mean()
    return result


def role_swap_margin_loss(
    original_core_logit: torch.Tensor,
    swapped_core_logit: torch.Tensor,
    margin: float = 0.15,
) -> torch.Tensor:
    """Require the original owner statement to outrank its speaker-swapped pair."""
    return F.relu(margin - (original_core_logit - swapped_core_logit)).mean()
