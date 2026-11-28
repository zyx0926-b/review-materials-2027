from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch
from torch.utils.data import Dataset


ACTIVE_LABELS = ("T0", "B1", "B2", "B3", "B4", "S1", "S2", "S4")
TASKS = ("CORE",) + ACTIVE_LABELS
ROLE_ORDER = {
    "OWNER_POST": 0,
    "OWNER_COMMENT": 1,
    "COMMUNITY_COMMENT": 2,
    "QUOTED_SOURCE": 3,
    "ROLE_UNCERTAIN": 4,
}
ROLE_TOKENS = {
    "OWNER_POST": "[unused1]",
    "OWNER_COMMENT": "[unused2]",
    "COMMUNITY_COMMENT": "[unused3]",
    "QUOTED_SOURCE": "[unused4]",
    "ROLE_UNCERTAIN": "[unused5]",
}
OWNER_ROLES = {"OWNER_POST", "OWNER_COMMENT"}
CONTEXT_ROLES = {
    "COMMUNITY_COMMENT",
    "QUOTED_SOURCE",
    "ROLE_UNCERTAIN",
}
ROLE_GROUP = {
    "OWNER_POST": "OWNER_POST",
    "OWNER_COMMENT": "OWNER_COMMENT",
    "COMMUNITY_COMMENT": "COMMUNITY_COMMENT",
    "QUOTED_SOURCE": "CONTEXT_OTHER",
    "ROLE_UNCERTAIN": "CONTEXT_OTHER",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}") from exc
    return rows


class Rows(Dataset):
    def __init__(self, rows: Sequence[dict[str, Any]]) -> None:
        self.rows = list(rows)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.rows[index]


class CounterfactualPairs(Dataset):
    def __init__(self, pairs: Sequence[dict[str, Any]]) -> None:
        self.pairs = list(pairs)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.pairs[index]


def select_elements(
    row: dict[str, Any],
    max_elements: int,
) -> list[dict[str, str]]:
    elements = list(row["elements"])
    if len(elements) <= max_elements:
        return elements
    post = [
        item for item in elements if item["role"] == "OWNER_POST"
    ][:1]
    queues = [
        [item for item in elements if item["role"] == "OWNER_COMMENT"],
        [item for item in elements if item["role"] == "COMMUNITY_COMMENT"],
        [item for item in elements if item["role"] == "QUOTED_SOURCE"],
        [item for item in elements if item["role"] == "ROLE_UNCERTAIN"],
    ]
    selected = list(post)
    while len(selected) < max_elements and any(queues):
        for queue in queues:
            if queue and len(selected) < max_elements:
                selected.append(queue.pop(0))
    order = {
        str(item["element_id"]): index
        for index, item in enumerate(elements)
    }
    return sorted(selected, key=lambda item: order[str(item["element_id"])])


def _head_tail(values: list[int], budget: int) -> list[int]:
    if budget <= 0:
        return []
    if len(values) <= budget:
        return values
    head = max(1, int(round(budget * 0.75)))
    tail = budget - head
    return values[:head] if tail <= 0 else values[:head] + values[-tail:]


def _allocate_group(
    capacities: list[int],
    budget: int,
) -> list[int]:
    if not capacities or budget <= 0:
        return [0] * len(capacities)
    allocation = [0] * len(capacities)
    remaining = min(budget, sum(capacities))
    for index, capacity in enumerate(capacities):
        if remaining and capacity:
            allocation[index] = 1
            remaining -= 1
    while remaining:
        changed = False
        for index, capacity in enumerate(capacities):
            if allocation[index] < capacity:
                allocation[index] += 1
                remaining -= 1
                changed = True
                if not remaining:
                    break
        if not changed:
            break
    return allocation


def allocate_role_budget_ids(
    tokenizer: Any,
    elements: Sequence[dict[str, str]],
    total_wordpieces: int,
    role_budget_ratio: dict[str, float],
) -> list[list[int]]:
    raw = [
        tokenizer.encode(str(element["text"]), add_special_tokens=False)
        for element in elements
    ]
    special_count = tokenizer.num_special_tokens_to_add(pair=False)
    content_budget = max(
        1,
        total_wordpieces - special_count - len(elements),
    )
    groups = (
        "OWNER_POST",
        "OWNER_COMMENT",
        "COMMUNITY_COMMENT",
        "CONTEXT_OTHER",
    )
    group_indices = {
        group: [
            index
            for index, element in enumerate(elements)
            if ROLE_GROUP[element["role"]] == group
        ]
        for group in groups
    }
    capacities = {
        group: sum(len(raw[index]) for index in indices)
        for group, indices in group_indices.items()
    }
    group_budget = {
        group: min(
            capacities[group],
            int(content_budget * float(role_budget_ratio[group])),
        )
        for group in groups
    }
    remaining = content_budget - sum(group_budget.values())
    while remaining:
        changed = False
        for group in groups:
            if group_budget[group] < capacities[group]:
                group_budget[group] += 1
                remaining -= 1
                changed = True
                if not remaining:
                    break
        if not changed:
            break

    result: list[list[int]] = [[] for _ in elements]
    for group in groups:
        indices = group_indices[group]
        allocations = _allocate_group(
            [len(raw[index]) for index in indices],
            group_budget[group],
        )
        for index, budget in zip(indices, allocations):
            result[index] = _head_tail(raw[index], budget)
    return result


def _sequence_feature(
    tokenizer: Any,
    elements: Sequence[dict[str, str]],
    allocated: Sequence[list[int]],
    include_roles: set[str] | None,
) -> tuple[dict[str, list[int]], list[int]]:
    flat_ids: list[int] = []
    membership: list[int] = []
    for slot, (element, content_ids) in enumerate(zip(elements, allocated)):
        if include_roles is not None and element["role"] not in include_roles:
            continue
        marker = tokenizer.convert_tokens_to_ids(ROLE_TOKENS[element["role"]])
        flat_ids.append(marker)
        membership.append(slot)
        flat_ids.extend(content_ids)
        membership.extend([slot] * len(content_ids))
    input_ids = tokenizer.build_inputs_with_special_tokens(flat_ids)
    prefix = max(1, len(input_ids) - len(flat_ids) - 1)
    token_membership = (
        [-1] * prefix
        + membership
        + [-1] * max(0, len(input_ids) - len(flat_ids) - prefix)
    )[: len(input_ids)]
    if len(token_membership) < len(input_ids):
        token_membership.extend([-1] * (len(input_ids) - len(token_membership)))
    return (
        {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "token_type_ids": tokenizer.create_token_type_ids_from_sequences(
                flat_ids
            ),
        },
        token_membership,
    )


def _pad_membership(
    values: Sequence[list[int]],
    max_tokens: int,
) -> torch.Tensor:
    result = torch.full((len(values), max_tokens), -1, dtype=torch.long)
    for row_index, row in enumerate(values):
        result[row_index, : len(row)] = torch.tensor(row, dtype=torch.long)
    return result


def _target_value(
    row: dict[str, Any],
    task: str,
) -> str:
    if task == "CORE":
        return str(row.get("y_core", "U"))
    return str(row["labels"].get(task, "U"))


def _eligible_role(task: str, role: str) -> bool:
    if task in {"CORE", "T0", "B1", "B2", "B3", "B4"}:
        return role in OWNER_ROLES
    return role == "COMMUNITY_COMMENT"


def _evidence_ids(row: dict[str, Any], task: str) -> set[str]:
    by_label = row.get("acceptable_evidence_by_label")
    if by_label is None:
        by_label = {}
        for item in row.get("evidence", []):
            by_label.setdefault(item["label"], []).append(item)
    labels = ("B1", "B2", "B3", "B4") if task == "CORE" else (task,)
    result: set[str] = set()
    for label in labels:
        if label != "T0" and str(row["labels"].get(label, "U")) != "1":
            continue
        for item in by_label.get(label, []):
            result.add(str(item.get("element_id", "")))
    return result


@dataclass
class ARCECollator:
    tokenizer: Any
    max_wordpieces: int = 512
    max_elements: int = 16
    role_budget_ratio: dict[str, float] | None = None

    def __post_init__(self) -> None:
        if self.role_budget_ratio is None:
            self.role_budget_ratio = {
                "OWNER_POST": 0.5,
                "OWNER_COMMENT": 0.25,
                "COMMUNITY_COMMENT": 0.1875,
                "CONTEXT_OTHER": 0.0625,
            }

    def _targets(
        self,
        rows: Sequence[dict[str, Any]],
        selected_elements: Sequence[list[dict[str, str]]],
    ) -> dict[str, torch.Tensor]:
        batch_size = len(rows)
        labels = torch.zeros(batch_size, len(ACTIVE_LABELS))
        label_mask = torch.zeros_like(labels, dtype=torch.bool)
        core = torch.zeros(batch_size)
        core_mask = torch.zeros(batch_size, dtype=torch.bool)
        evidence_target = torch.zeros(
            batch_size,
            len(TASKS),
            self.max_elements + 1,
        )
        evidence_mask = torch.zeros(
            batch_size,
            len(TASKS),
            dtype=torch.bool,
        )
        for row_index, (row, elements) in enumerate(
            zip(rows, selected_elements)
        ):
            if str(row.get("y_core")) in {"0", "1"}:
                core[row_index] = int(row["y_core"])
                core_mask[row_index] = True
            for label_index, label in enumerate(ACTIVE_LABELS):
                value = str(row["labels"].get(label, "U"))
                if (
                    value in {"0", "1"}
                    and int(row["label_mask"].get(label, 0))
                ):
                    labels[row_index, label_index] = int(value)
                    label_mask[row_index, label_index] = True
            element_index = {
                str(element["element_id"]): index
                for index, element in enumerate(elements)
            }
            element_role = {
                str(element["element_id"]): str(element["role"])
                for element in elements
            }
            for task_index, task in enumerate(TASKS):
                value = _target_value(row, task)
                if value == "0":
                    evidence_target[
                        row_index, task_index, self.max_elements
                    ] = 1.0
                    evidence_mask[row_index, task_index] = True
                    continue
                if value != "1":
                    continue
                accepted = [
                    element_index[item]
                    for item in _evidence_ids(row, task)
                    if item in element_index
                    and _eligible_role(task, element_role[item])
                ]
                if accepted:
                    mass = 1.0 / len(accepted)
                    for slot in accepted:
                        evidence_target[row_index, task_index, slot] = mass
                    evidence_mask[row_index, task_index] = True
        return {
            "labels": labels,
            "label_mask": label_mask,
            "y_core": core,
            "core_mask": core_mask,
            "evidence_target": evidence_target,
            "evidence_mask": evidence_mask,
        }

    def __call__(self, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        joint_features = []
        owner_features = []
        context_features = []
        joint_membership = []
        owner_membership = []
        context_membership = []
        roles = []
        node_mask = []
        owner_mask = []
        context_mask = []
        community_mask = []
        element_ids = []
        selected_rows = []
        for row in rows:
            elements = select_elements(row, self.max_elements)
            allocated = allocate_role_budget_ids(
                self.tokenizer,
                elements,
                self.max_wordpieces,
                self.role_budget_ratio or {},
            )
            joint, joint_map = _sequence_feature(
                self.tokenizer,
                elements,
                allocated,
                None,
            )
            owner, owner_map = _sequence_feature(
                self.tokenizer,
                elements,
                allocated,
                OWNER_ROLES,
            )
            context, context_map = _sequence_feature(
                self.tokenizer,
                elements,
                allocated,
                CONTEXT_ROLES,
            )
            joint_features.append(joint)
            owner_features.append(owner)
            context_features.append(context)
            joint_membership.append(joint_map)
            owner_membership.append(owner_map)
            context_membership.append(context_map)
            role_row = [ROLE_ORDER[element["role"]] for element in elements]
            valid_count = len(elements)
            roles.append(
                role_row + [ROLE_ORDER["OWNER_POST"]] * (
                    self.max_elements - valid_count
                )
            )
            node_mask.append(
                [True] * valid_count + [False] * (
                    self.max_elements - valid_count
                )
            )
            owner_mask.append(
                [element["role"] in OWNER_ROLES for element in elements]
                + [False] * (self.max_elements - valid_count)
            )
            context_mask.append(
                [element["role"] in CONTEXT_ROLES for element in elements]
                + [False] * (self.max_elements - valid_count)
            )
            community_mask.append(
                [
                    element["role"] == "COMMUNITY_COMMENT"
                    for element in elements
                ]
                + [False] * (self.max_elements - valid_count)
            )
            element_ids.append([str(element["element_id"]) for element in elements])
            selected_rows.append(elements)

        joint_encoded = self.tokenizer.pad(
            joint_features, padding=True, return_tensors="pt"
        )
        owner_encoded = self.tokenizer.pad(
            owner_features, padding=True, return_tensors="pt"
        )
        context_encoded = self.tokenizer.pad(
            context_features, padding=True, return_tensors="pt"
        )
        return {
            "joint_encoded": joint_encoded,
            "owner_encoded": owner_encoded,
            "context_encoded": context_encoded,
            "joint_membership": _pad_membership(
                joint_membership, joint_encoded["input_ids"].shape[1]
            ),
            "owner_membership": _pad_membership(
                owner_membership, owner_encoded["input_ids"].shape[1]
            ),
            "context_membership": _pad_membership(
                context_membership, context_encoded["input_ids"].shape[1]
            ),
            "role_matrix": torch.tensor(roles, dtype=torch.long),
            "node_mask": torch.tensor(node_mask, dtype=torch.bool),
            "owner_mask": torch.tensor(owner_mask, dtype=torch.bool),
            "context_mask": torch.tensor(context_mask, dtype=torch.bool),
            "community_mask": torch.tensor(community_mask, dtype=torch.bool),
            "targets": self._targets(rows, selected_rows),
            "case_ids": [str(row["case_id"]) for row in rows],
            "element_ids": element_ids,
        }


@dataclass
class CounterfactualPairCollator:
    base: ARCECollator

    def __call__(self, pairs: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return {
            "pair_ids": [str(pair["pair_id"]) for pair in pairs],
            "original": self.base([pair["original"] for pair in pairs]),
            "counterfactual": self.base(
                [pair["counterfactual"] for pair in pairs]
            ),
        }
