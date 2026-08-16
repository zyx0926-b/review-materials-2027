from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AutoModel

from .data import ACTIVE_LABELS, ROLE_ORDER, TASKS


MODELS_512 = (
    "TEXT_CONCAT_MATCHED_512",
    "SYMMETRIC_DUAL_STREAM_512",
    "ARCE_NO_CONTEXT_512",
    "ARCE_ASYMMETRIC_512",
    "ARCE_FULL_512",
    "ARCE_FULL_CONTROLLED_512",
)
OWNER_TASKS = {"CORE", "T0", "B1", "B2", "B3", "B4"}
COMMUNITY_TASKS = {"S1", "S2", "S4"}


def zero_module(module: nn.Module) -> None:
    for parameter in module.parameters():
        nn.init.zeros_(parameter)


def entmax15(
    logits: torch.Tensor,
    dim: int = -1,
) -> torch.Tensor:
    """Differentiable alpha=1.5 entmax with exact zeros."""
    values = logits / 2.0
    sorted_values, _ = torch.sort(values, dim=dim, descending=True)
    rho = torch.arange(
        1,
        values.shape[dim] + 1,
        dtype=values.dtype,
        device=values.device,
    )
    view = [1] * values.ndim
    view[dim] = -1
    rho = rho.view(view)
    mean = sorted_values.cumsum(dim) / rho
    mean_sq = sorted_values.square().cumsum(dim) / rho
    ss = rho * (mean_sq - mean.square())
    delta = (1.0 - ss) / rho
    taus = mean - torch.sqrt(torch.clamp(delta, min=0.0))
    support = (taus <= sorted_values).sum(dim=dim, keepdim=True).clamp_min(1)
    tau = torch.gather(taus, dim, support - 1)
    output = torch.clamp(values - tau, min=0.0).square()
    return output / output.sum(dim=dim, keepdim=True).clamp_min(1e-12)


class SharedDaptBackbone(nn.Module):
    def __init__(
        self,
        model_path: str | Path,
        max_elements: int,
        work_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            str(model_path),
            local_files_only=True,
            add_pooling_layer=False,
        )
        self.hidden_size = int(self.encoder.config.hidden_size)
        self.max_elements = max_elements
        self.work_dim = work_dim
        self.dropout = nn.Dropout(dropout)

    def pool_nodes(
        self,
        token_states: torch.Tensor,
        membership: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, _, hidden = token_states.shape
        nodes = token_states.new_zeros(
            batch_size,
            self.max_elements,
            hidden,
        )
        counts = token_states.new_zeros(batch_size, self.max_elements, 1)
        valid = membership >= 0
        safe = membership.clamp_min(0)
        nodes.scatter_add_(
            1,
            safe.unsqueeze(-1).expand(-1, -1, hidden),
            token_states * valid.unsqueeze(-1),
        )
        counts.scatter_add_(
            1,
            safe.unsqueeze(-1),
            valid.unsqueeze(-1).to(token_states.dtype),
        )
        return nodes / counts.clamp_min(1.0)

    def encode(
        self,
        encoded: dict[str, torch.Tensor],
        membership: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        token_states = self.encoder(**encoded).last_hidden_state
        return token_states[:, 0], self.pool_nodes(token_states, membership), token_states


class TextConcatMatchedModel(SharedDaptBackbone):
    def __init__(
        self,
        model_path: str | Path,
        max_elements: int = 16,
        work_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(model_path, max_elements, work_dim, dropout)
        self.label_head = nn.Linear(self.hidden_size, len(ACTIVE_LABELS))
        self.core_head = nn.Linear(self.hidden_size, 1)

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        global_state, _, _ = self.encode(
            batch["joint_encoded"],
            batch["joint_membership"],
        )
        state = self.dropout(global_state)
        return {
            "logits": self.label_head(state),
            "core_logit": self.core_head(state).squeeze(-1),
            "selector_probabilities": None,
            "aux_loss": state.new_zeros(()),
        }


class RoleStreamModel(SharedDaptBackbone):
    def __init__(
        self,
        model_path: str | Path,
        mode: str,
        max_elements: int = 16,
        work_dim: int = 256,
        dropout: float = 0.1,
        stream_layers: int = 2,
        attention_heads: int = 4,
        ffn_dim: int = 1024,
    ) -> None:
        super().__init__(model_path, max_elements, work_dim, dropout)
        self.mode = mode
        self.node_projection = nn.Linear(self.hidden_size, work_dim)
        self.owner_flat_projection = nn.Linear(self.hidden_size, work_dim)
        zero_module(self.owner_flat_projection)
        self.role_embedding = nn.Embedding(len(ROLE_ORDER), work_dim)
        self.position_embedding = nn.Embedding(max_elements, work_dim)
        layer = lambda: nn.TransformerEncoderLayer(
            d_model=work_dim,
            nhead=attention_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.owner_encoder = nn.TransformerEncoder(
            layer(),
            num_layers=stream_layers,
            enable_nested_tensor=False,
        )
        self.context_encoder = nn.TransformerEncoder(
            layer(),
            num_layers=stream_layers,
            enable_nested_tensor=False,
        )
        self.owner_to_context = nn.MultiheadAttention(
            work_dim,
            attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.context_to_owner = nn.MultiheadAttention(
            work_dim,
            attention_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.owner_gate = nn.Linear(work_dim * 2, work_dim)
        self.context_gate = nn.Linear(work_dim * 2, work_dim)
        self.owner_norm = nn.LayerNorm(work_dim)
        self.context_norm = nn.LayerNorm(work_dim)
        self.empty_owner = nn.Parameter(torch.zeros(work_dim))
        self.empty_context = nn.Parameter(torch.zeros(work_dim))
        self.task_queries = nn.Parameter(torch.empty(len(TASKS), work_dim))
        self.null_vectors = nn.Parameter(torch.empty(len(TASKS), work_dim))
        self.null_logits = nn.Parameter(torch.zeros(len(TASKS)))
        self.task_classifier = nn.Parameter(torch.empty(len(TASKS), work_dim))
        self.task_bias = nn.Parameter(torch.zeros(len(TASKS)))
        nn.init.normal_(self.task_queries, std=0.02)
        nn.init.normal_(self.null_vectors, std=0.02)
        nn.init.normal_(self.task_classifier, std=0.02)
        if self.controlled_context:
            self.controlled_context_projection = nn.Linear(
                work_dim,
                work_dim,
            )
            self.controlled_context_gate = nn.Linear(
                work_dim * 2,
                work_dim,
            )
            # Each task starts exactly from its role-only stream. Context can
            # enter only after validation-supported learning moves this
            # bounded residual scale away from zero.
            self.context_task_scale = nn.Parameter(
                torch.zeros(len(TASKS))
            )

    @property
    def use_null(self) -> bool:
        return self.mode in {
            "ARCE_FULL_512",
            "ARCE_FULL_CONTROLLED_512",
        }

    @property
    def controlled_context(self) -> bool:
        return self.mode == "ARCE_FULL_CONTROLLED_512"

    @property
    def unrestricted_roles(self) -> bool:
        return self.mode == "SYMMETRIC_DUAL_STREAM_512"

    @property
    def use_context(self) -> bool:
        return self.mode != "ARCE_NO_CONTEXT_512"

    @property
    def symmetric(self) -> bool:
        return self.mode == "SYMMETRIC_DUAL_STREAM_512"

    def prepare_streams(
        self,
        batch: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        owner_cls, owner_raw, _ = self.encode(
            batch["owner_encoded"],
            batch["owner_membership"],
        )
        _, context_raw, _ = self.encode(
            batch["context_encoded"],
            batch["context_membership"],
        )
        positions = torch.arange(
            self.max_elements,
            device=owner_raw.device,
        ).unsqueeze(0)
        shared = (
            self.role_embedding(batch["role_matrix"])
            + self.position_embedding(positions)
        )
        owner_nodes = self.node_projection(owner_raw) + shared
        owner_nodes = owner_nodes + self.owner_flat_projection(
            owner_cls
        ).unsqueeze(1)
        context_nodes = self.node_projection(context_raw) + shared
        owner_mask = batch["owner_mask"]
        owner_nodes = owner_nodes * owner_mask.unsqueeze(-1)
        context_nodes = context_nodes * batch["context_mask"].unsqueeze(-1)
        safe_owner_mask = owner_mask.clone()
        no_owner = ~safe_owner_mask.any(dim=1)
        safe_owner_nodes = owner_nodes.clone()
        if no_owner.any():
            safe_owner_mask[no_owner, 0] = True
            safe_owner_nodes[no_owner, 0] = self.empty_owner
        owner_encoded = self.owner_encoder(
            safe_owner_nodes,
            src_key_padding_mask=~safe_owner_mask,
        )

        context_mask = batch["context_mask"]
        safe_context_mask = context_mask.clone()
        no_context = ~safe_context_mask.any(dim=1)
        safe_context_nodes = context_nodes.clone()
        if no_context.any():
            safe_context_mask[no_context, 0] = True
            safe_context_nodes[no_context, 0] = self.empty_context
        context_encoded = self.context_encoder(
            safe_context_nodes,
            src_key_padding_mask=~safe_context_mask,
        )
        context_encoded = context_encoded * safe_context_mask.unsqueeze(-1)

        if not self.use_context or self.controlled_context:
            return owner_encoded, context_encoded
        owner_context, _ = self.owner_to_context(
            query=owner_encoded,
            key=context_encoded,
            value=context_encoded,
            key_padding_mask=~safe_context_mask,
            need_weights=False,
        )
        owner_gate = torch.sigmoid(
            self.owner_gate(torch.cat([owner_encoded, owner_context], dim=-1))
        )
        routed_owner = self.owner_norm(
            owner_encoded + owner_gate * owner_context
        )
        routed_owner = routed_owner * owner_mask.unsqueeze(-1)
        if not self.symmetric:
            return routed_owner, context_encoded

        context_owner, _ = self.context_to_owner(
            query=context_encoded,
            key=owner_encoded,
            value=owner_encoded,
            key_padding_mask=~safe_owner_mask,
            need_weights=False,
        )
        context_gate = torch.sigmoid(
            self.context_gate(
                torch.cat([context_encoded, context_owner], dim=-1)
            )
        )
        routed_context = self.context_norm(
            context_encoded + context_gate * context_owner
        )
        routed_context = routed_context * safe_context_mask.unsqueeze(-1)
        return routed_owner, routed_context

    def eligibility(
        self,
        batch: dict[str, Any],
    ) -> torch.Tensor:
        batch_size = batch["node_mask"].shape[0]
        allowed = torch.zeros(
            batch_size,
            len(TASKS),
            self.max_elements + 1,
            dtype=torch.bool,
            device=batch["node_mask"].device,
        )
        for task_index, task in enumerate(TASKS):
            if self.unrestricted_roles:
                allowed[:, task_index, : self.max_elements] = batch["node_mask"]
            elif task in OWNER_TASKS:
                allowed[:, task_index, : self.max_elements] = batch["owner_mask"]
            elif task in COMMUNITY_TASKS:
                allowed[:, task_index, : self.max_elements] = batch[
                    "community_mask"
                ]
            if self.use_null:
                allowed[:, task_index, self.max_elements] = True
            else:
                empty = ~allowed[:, task_index, : self.max_elements].any(dim=1)
                allowed[empty, task_index, self.max_elements] = True
        return allowed

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        owner_nodes, context_nodes = self.prepare_streams(batch)
        if self.controlled_context:
            safe_context_mask = batch["context_mask"].clone()
            no_context = ~safe_context_mask.any(dim=1)
            if no_context.any():
                safe_context_mask[no_context, 0] = True
            owner_context, _ = self.owner_to_context(
                query=owner_nodes,
                key=context_nodes,
                value=context_nodes,
                key_padding_mask=~safe_context_mask,
                need_weights=False,
            )
            feature_gate = torch.sigmoid(
                self.controlled_context_gate(
                    torch.cat([owner_nodes, owner_context], dim=-1)
                )
            )
            context_delta = (
                feature_gate
                * self.controlled_context_projection(owner_context)
            )
            context_available = batch["context_mask"].any(
                dim=1,
                keepdim=True,
            )
            context_delta = (
                context_delta
                * context_available.unsqueeze(-1).to(
                    context_delta.dtype
                )
            )
            task_scale = torch.tanh(self.context_task_scale).view(
                1,
                len(TASKS),
                1,
                1,
            )
            owner_task_nodes = (
                owner_nodes.unsqueeze(1)
                + task_scale * context_delta.unsqueeze(1)
            )
            owner_task_nodes = (
                owner_task_nodes
                * batch["owner_mask"].unsqueeze(1).unsqueeze(-1)
            )
            context_task_nodes = context_nodes.unsqueeze(1).expand(
                -1,
                len(TASKS),
                -1,
                -1,
            )
            owner_task_flags = torch.tensor(
                [task in OWNER_TASKS for task in TASKS],
                dtype=torch.bool,
                device=owner_nodes.device,
            ).view(1, len(TASKS), 1, 1)
            task_nodes = torch.where(
                owner_task_flags,
                owner_task_nodes,
                context_task_nodes,
            )
            element_scores = torch.einsum(
                "td,bted->bte",
                self.task_queries,
                task_nodes,
            ) / math.sqrt(self.work_dim)
        else:
            nodes = owner_nodes + context_nodes
            task_nodes = nodes.unsqueeze(1).expand(
                -1,
                len(TASKS),
                -1,
                -1,
            )
            element_scores = torch.einsum(
                "td,bed->bte",
                self.task_queries,
                nodes,
            ) / math.sqrt(self.work_dim)
        null_scores = self.null_logits.view(1, -1, 1).expand(
            owner_nodes.shape[0], -1, -1
        )
        scores = torch.cat([element_scores, null_scores], dim=-1)
        allowed = self.eligibility(batch)
        scores = scores.masked_fill(~allowed, -1e4)
        probabilities = entmax15(scores, dim=-1)
        rationale = torch.einsum(
            "bte,bted->btd",
            probabilities[:, :, : self.max_elements],
            task_nodes,
        )
        rationale = rationale + (
            probabilities[:, :, self.max_elements].unsqueeze(-1)
            * self.null_vectors.unsqueeze(0)
        )
        task_logits = torch.einsum(
            "btd,td->bt",
            self.dropout(rationale),
            self.task_classifier,
        ) + self.task_bias
        return {
            "core_logit": task_logits[:, 0],
            "logits": task_logits[:, 1:],
            "selector_probabilities": probabilities,
            "selector_allowed": allowed,
            "aux_loss": task_logits.new_zeros(()),
        }


def build_model(
    name: str,
    model_path: str | Path,
    max_elements: int,
    work_dim: int,
    dropout: float,
    stream_layers: int,
    attention_heads: int,
    ffn_dim: int,
) -> nn.Module:
    if name not in MODELS_512:
        raise ValueError(f"unknown model: {name}")
    if name == "TEXT_CONCAT_MATCHED_512":
        return TextConcatMatchedModel(
            model_path,
            max_elements,
            work_dim,
            dropout,
        )
    return RoleStreamModel(
        model_path,
        name,
        max_elements,
        work_dim,
        dropout,
        stream_layers,
        attention_heads,
        ffn_dim,
    )


def information_contract(name: str) -> dict[str, Any]:
    return {
        "model": name,
        "independent_core_head": True,
        "core_probability_derived_from_B1_B4": False,
        "source_or_account_input": False,
        "joint_text_path": name == "TEXT_CONCAT_MATCHED_512",
        "owner_context_separate_encoding": name != "TEXT_CONCAT_MATCHED_512",
        "context_direct_core_path": name == "SYMMETRIC_DUAL_STREAM_512",
        "asymmetric_context_router": name
        in {
            "ARCE_ASYMMETRIC_512",
            "ARCE_FULL_512",
            "ARCE_FULL_CONTROLLED_512",
        },
        "controlled_task_specific_context_residual": (
            name == "ARCE_FULL_CONTROLLED_512"
        ),
        "context_residual_zero_initialized": (
            name == "ARCE_FULL_CONTROLLED_512"
        ),
        "role_masked_selector": name != "TEXT_CONCAT_MATCHED_512",
        "null_candidate": name
        in {"ARCE_FULL_512", "ARCE_FULL_CONTROLLED_512"},
        "train_counterfactual_loss": name
        in {"ARCE_FULL_512", "ARCE_FULL_CONTROLLED_512"},
    }
