from __future__ import annotations

from typing import Iterable


def character_scores(predicted: tuple[int, int], gold: tuple[int, int]) -> dict[str, float]:
    predicted_set = set(range(*predicted))
    gold_set = set(range(*gold))
    overlap = len(predicted_set & gold_set)
    precision = overlap / len(predicted_set) if predicted_set else 0.0
    recall = overlap / len(gold_set) if gold_set else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "exact": float(predicted == gold)}


def best_character_scores(
    predicted: tuple[int, int],
    acceptable: Iterable[tuple[int, int]],
) -> dict[str, float]:
    scores = [character_scores(predicted, item) for item in acceptable]
    return max(scores, key=lambda row: (row["f1"], row["exact"])) if scores else {"precision": 0.0, "recall": 0.0, "f1": 0.0, "exact": 0.0}


def end_to_end_success(
    label_correct: bool,
    role_eligible: bool,
    element_hit: bool,
    span_f1: float,
) -> bool:
    return bool(label_correct and role_eligible and element_hit and span_f1 > 0.0)
