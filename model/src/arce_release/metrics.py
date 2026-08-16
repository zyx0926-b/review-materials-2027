from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .data import ACTIVE_LABELS


def choose_f1_threshold(y_true: np.ndarray, probability: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    if not len(thresholds):
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1],
        1e-12,
    )
    best = np.flatnonzero(f1 == np.nanmax(f1))
    return float(thresholds[int(best[-1])])


def binary_metrics(
    y_true: np.ndarray,
    probability: np.ndarray,
    threshold: float,
) -> dict[str, float | int | None]:
    prediction = (probability >= threshold).astype(np.int64)
    has_two = len(np.unique(y_true)) == 2
    return {
        "n": int(len(y_true)),
        "positive_n": int(y_true.sum()),
        "threshold": float(threshold),
        "auprc": (
            float(average_precision_score(y_true, probability))
            if has_two
            else None
        ),
        "auroc": (
            float(roc_auc_score(y_true, probability))
            if has_two
            else None
        ),
        "precision": float(
            precision_score(y_true, prediction, zero_division=0)
        ),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
    }


def evaluate(
    rows: Sequence[dict[str, Any]],
    label_probabilities: np.ndarray,
    core_probabilities: np.ndarray,
    threshold: float | None = None,
    label_thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    p_core = np.asarray(core_probabilities, dtype=np.float64).reshape(-1)
    if len(p_core) != len(rows):
        raise ValueError("core probability count does not match rows")
    core_mask = np.asarray(
        [row["y_core"] in {"0", "1"} for row in rows],
        dtype=bool,
    )
    y_core = np.asarray(
        [0 if row["y_core"] == "U" else int(row["y_core"]) for row in rows],
        dtype=np.int64,
    )
    selected = (
        choose_f1_threshold(y_core[core_mask], p_core[core_mask])
        if threshold is None
        else float(threshold)
    )
    result: dict[str, Any] = {
        "y_core": binary_metrics(
            y_core[core_mask],
            p_core[core_mask],
            selected,
        ),
        "per_label": {},
        "source_slices": {},
        "human_confirmed_slice": None,
    }
    for label_i, label in enumerate(ACTIVE_LABELS):
        mask = np.asarray(
            [
                row["labels"][label] in {"0", "1"}
                and int(row["label_mask"].get(label, 0))
                for row in rows
            ],
            dtype=bool,
        )
        target = np.asarray(
            [
                0 if row["labels"][label] == "U" else int(row["labels"][label])
                for row in rows
            ],
            dtype=np.int64,
        )
        if label_thresholds is not None and label in label_thresholds:
            label_threshold = float(label_thresholds[label])
        else:
            label_threshold = choose_f1_threshold(
                target[mask],
                label_probabilities[mask, label_i],
            )
        result["per_label"][label] = binary_metrics(
            target[mask],
            label_probabilities[mask, label_i],
            label_threshold,
        )
    for source in sorted({row["source_group_private"] for row in rows}):
        mask = core_mask & np.asarray(
            [row["source_group_private"] == source for row in rows],
            dtype=bool,
        )
        result["source_slices"][source] = binary_metrics(
            y_core[mask],
            p_core[mask],
            selected,
        )
    human_mask = core_mask & np.asarray(
        [row["label_origin"] == "HUMAN_CONFIRMED" for row in rows],
        dtype=bool,
    )
    if human_mask.sum():
        result["human_confirmed_slice"] = binary_metrics(
            y_core[human_mask],
            p_core[human_mask],
            selected,
        )
    return result
