from __future__ import annotations

from typing import Any


TASKS = ("CORE", "T0", "B1", "B2", "B3", "B4", "S1", "S2", "S4")
OWNER_TASKS = {"CORE", "T0", "B1", "B2", "B3", "B4"}
COMMUNITY_TASKS = {"S1", "S2", "S4"}
VALID_STATUS = {"OK", "ABSTAIN", "INSUFFICIENT_CONTEXT", "EXCLUDE"}
VALID_FLAGS = {
    "AUTHOR_ROLE",
    "QUOTE_BOUNDARY",
    "NEGATION",
    "COMMUNITY_ONLY",
    "INSUFFICIENT_CONTEXT",
    "TRUNCATED",
    "CODEBOOK_BOUNDARY",
    "DATA_QUALITY",
}


def validate_prediction(prediction: dict[str, Any], thread: dict[str, Any]) -> list[str]:
    """Validate one model response against its blinded source thread."""
    errors: list[str] = []
    if prediction.get("schema_version") != "arce-llm-evaluation":
        errors.append("unexpected schema_version")
    if prediction.get("record_status") not in VALID_STATUS:
        errors.append("invalid record_status")

    labels = prediction.get("labels", {})
    scores = prediction.get("scores", {})
    for task in TASKS:
        label = labels.get(task)
        score = scores.get(task)
        if label not in {0, 1, "U"}:
            errors.append(f"{task} label must be 0, 1, or U")
            continue
        if not isinstance(score, (int, float)) or not 0 <= float(score) <= 100:
            errors.append(f"{task} score must be between 0 and 100")
            continue
        if label == 1 and score < 50:
            errors.append(f"{task} positive label requires score >= 50")
        if label == 0 and score >= 50:
            errors.append(f"{task} negative label requires score < 50")
        if label == "U" and score != 50:
            errors.append(f"{task} unknown label requires score = 50")

    by_id = {str(item["element_id"]): item for item in thread.get("elements", [])}
    evidence_count = {task: 0 for task in TASKS}
    s4_elements: set[str] = set()
    for item in prediction.get("evidence", []):
        task = str(item.get("label", ""))
        element_id = str(item.get("element_id", ""))
        element = by_id.get(element_id)
        if task not in TASKS:
            errors.append("evidence has an unknown label")
            continue
        if element is None:
            errors.append("evidence refers to an unknown element")
            continue
        quote = str(item.get("exact_quote", ""))
        if not quote or quote not in str(element.get("text", "")):
            errors.append("evidence is not a continuous source substring")
        role = str(element.get("role", ""))
        if task in OWNER_TASKS and role not in {"OWNER_POST", "OWNER_COMMENT"}:
            errors.append("owner-task evidence has an ineligible speaker")
        if task in COMMUNITY_TASKS and role != "COMMUNITY_COMMENT":
            errors.append("community-task evidence has an ineligible speaker")
        evidence_count[task] += 1
        if task == "S4":
            s4_elements.add(element_id)

    for task in TASKS:
        label = labels.get(task)
        count = evidence_count[task]
        if label == 1 and count == 0:
            errors.append(f"{task} positive label requires evidence")
        if label in {0, "U"} and count:
            errors.append(f"{task} non-positive label must not return evidence")
    if labels.get("S4") == 1 and len(s4_elements) < 3:
        errors.append("S4 requires evidence from three distinct comments")

    flags = prediction.get("review_flags", [])
    if not isinstance(flags, list) or any(flag not in VALID_FLAGS for flag in flags):
        errors.append("invalid review_flags")
    if len(str(prediction.get("decision_note", ""))) > 160:
        errors.append("decision_note exceeds 160 characters")
    return errors
