from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


MODEL_NAMES = (
    "MARKET_ONLY",
    "MISSINGNESS_ONLY",
    "ARCE_STATIC_CONCAT",
    "ARCE_MEAN60_CONCAT",
    "ARCE_TCN_NO_GATE",
    "ARCE_M_FULL",
    "ARCE_MARKET_FULL",
    "ARCE_MARKET_NO_FUTURE_AUX",
    "ARCE_MARKET_NO_NULL",
)


class ResidualTemporalBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(
                channels,
                channels,
                kernel_size=3,
                padding=dilation,
                dilation=dilation,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(channels)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        output = values + self.net(values)
        return self.norm(output.transpose(1, 2)).transpose(1, 2)


class MarketEncoder(nn.Module):
    def __init__(
        self,
        mode: str,
        sequence_features: int = 17,
        static_features: int = 19,
        hidden: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.mode = mode
        sequence_input = sequence_features * 2
        static_input = static_features * 2
        if mode == "static":
            self.static_model = nn.Sequential(
                nn.Linear(sequence_input + static_input, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.LayerNorm(hidden),
                nn.Linear(hidden, hidden),
            )
        elif mode == "mean":
            self.static_model = nn.Sequential(
                nn.Linear(sequence_input + static_input, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.LayerNorm(hidden),
                nn.Linear(hidden, hidden),
            )
        elif mode == "tcn":
            temporal_hidden = hidden // 2
            self.sequence_input = nn.Conv1d(
                sequence_input, temporal_hidden, kernel_size=1
            )
            self.temporal = nn.Sequential(
                ResidualTemporalBlock(temporal_hidden, 1, dropout),
                ResidualTemporalBlock(temporal_hidden, 2, dropout),
                ResidualTemporalBlock(temporal_hidden, 4, dropout),
                ResidualTemporalBlock(temporal_hidden, 8, dropout),
            )
            self.static_model = nn.Sequential(
                nn.Linear(static_input, temporal_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.LayerNorm(temporal_hidden),
            )
            self.output = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.LayerNorm(hidden),
            )
        else:
            raise ValueError(f"unknown market encoder mode: {mode}")

    def forward(
        self,
        sequence: torch.Tensor,
        sequence_mask: torch.Tensor,
        static: torch.Tensor,
        static_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch, candidates, days, _ = sequence.shape
        clean_sequence = torch.nan_to_num(sequence) * sequence_mask
        clean_static = torch.nan_to_num(static) * static_mask
        sequence_input = torch.cat(
            [clean_sequence, sequence_mask], dim=-1
        )
        static_input = torch.cat([clean_static, static_mask], dim=-1)

        if self.mode == "static":
            last = sequence_input[:, :, -1, :]
            return self.static_model(torch.cat([last, static_input], dim=-1))
        if self.mode == "mean":
            day_mask = sequence_mask.any(dim=-1, keepdim=True).to(
                sequence.dtype
            )
            pooled = (sequence_input * day_mask).sum(dim=2) / day_mask.sum(
                dim=2
            ).clamp_min(1.0)
            return self.static_model(torch.cat([pooled, static_input], dim=-1))

        flat = sequence_input.reshape(
            batch * candidates, days, -1
        ).transpose(1, 2)
        temporal = self.temporal(self.sequence_input(flat))
        day_mask = sequence_mask.any(dim=-1).reshape(
            batch * candidates, 1, days
        ).to(temporal.dtype)
        temporal = (temporal * day_mask).sum(dim=-1) / day_mask.sum(
            dim=-1
        ).clamp_min(1.0)
        static_state = self.static_model(
            static_input.reshape(batch * candidates, -1)
        )
        output = self.output(torch.cat([temporal, static_state], dim=-1))
        return output.reshape(batch, candidates, -1)


@dataclass(frozen=True)
class MarketModelContract:
    model_name: str
    sequence_mode: str
    evidence_gate: bool
    bounded_text_residual: bool
    source_or_account_input: bool = False
    stock_identity_embedding: bool = False
    future_value_input: bool = False
    deterministic_evidence_reliability: bool = False
    residual_mechanism_regularization: bool = False
    remove_future_auxiliary: bool = False
    remove_null_market: bool = False
    missingness_only: bool = False


def contract(model_name: str) -> MarketModelContract:
    if model_name == "MARKET_ONLY":
        return MarketModelContract(model_name, "tcn", False, False)
    if model_name == "MISSINGNESS_ONLY":
        return MarketModelContract(
            model_name, "tcn", False, False, missingness_only=True
        )
    if model_name == "ARCE_STATIC_CONCAT":
        return MarketModelContract(model_name, "static", False, True)
    if model_name == "ARCE_MEAN60_CONCAT":
        return MarketModelContract(model_name, "mean", False, True)
    if model_name == "ARCE_TCN_NO_GATE":
        return MarketModelContract(model_name, "tcn", False, True)
    if model_name == "ARCE_M_FULL":
        return MarketModelContract(model_name, "tcn", True, True)
    if model_name == "ARCE_MARKET_FULL":
        return MarketModelContract(
            model_name,
            "tcn",
            True,
            True,
            deterministic_evidence_reliability=True,
            residual_mechanism_regularization=True,
        )
    if model_name == "ARCE_MARKET_NO_FUTURE_AUX":
        return MarketModelContract(
            model_name,
            "tcn",
            True,
            True,
            deterministic_evidence_reliability=True,
            residual_mechanism_regularization=True,
            remove_future_auxiliary=True,
        )
    if model_name == "ARCE_MARKET_NO_NULL":
        return MarketModelContract(
            model_name,
            "tcn",
            True,
            True,
            deterministic_evidence_reliability=True,
            residual_mechanism_regularization=True,
            remove_null_market=True,
        )
    raise ValueError(f"unknown market model: {model_name}")


class ARCEMarketModel(nn.Module):
    """Market residual over a fully frozen ARCE text prediction.

    Account/source identity, stock identity, absolute date and future prices
    are intentionally absent from the forward signature.
    """

    def __init__(
        self,
        model_name: str,
        core_dim: int = 256,
        pair_text_dim: int = 256,
        market_dim: int = 128,
        dropout: float = 0.1,
        maximum_logit_residual: float = 2.0,
    ) -> None:
        super().__init__()
        if model_name not in MODEL_NAMES:
            raise ValueError(model_name)
        self.model_name = model_name
        self.contract = contract(model_name)
        self.maximum_logit_residual = float(maximum_logit_residual)
        self.market_encoder = MarketEncoder(
            self.contract.sequence_mode,
            hidden=market_dim,
            dropout=dropout,
        )
        self.core_projection = nn.Sequential(
            nn.Linear(core_dim, market_dim),
            nn.GELU(),
            nn.LayerNorm(market_dim),
        )
        self.pair_text_projection = nn.Sequential(
            nn.Linear(pair_text_dim, market_dim),
            nn.GELU(),
            nn.LayerNorm(market_dim),
        )
        self.role_embedding = nn.Embedding(4, 16)
        self.session_embedding = nn.Embedding(4, 16)
        candidate_input = market_dim * 4 + 16 + 16 + 5
        self.candidate_scorer = nn.Sequential(
            nn.Linear(candidate_input, market_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(market_dim, 1),
        )
        self.market_only_scorer = nn.Sequential(
            nn.Linear(market_dim + 16, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.null_scorer = nn.Sequential(
            nn.Linear(market_dim + 5, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        residual_input = market_dim * 4 + 5
        self.residual_network = nn.Sequential(
            nn.Linear(residual_input, market_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(market_dim, 1),
        )
        self.text_gate = nn.Sequential(
            nn.Linear(market_dim + 5, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )
        self.residual_scale = nn.Parameter(torch.zeros(()))
        self.market_only_head = nn.Sequential(
            nn.Linear(market_dim, market_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(market_dim // 2, 1),
        )
        self.future_fusion = (
            nn.Sequential(
                nn.Linear(market_dim * 4 + 16 + 16 + 5, market_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.LayerNorm(market_dim),
            )
            if self.contract.deterministic_evidence_reliability
            else None
        )
        # Pair-level auxiliary tasks.  Future values supervise training only;
        # no auxiliary target is accepted by forward as an input.
        self.state_head = nn.Linear(market_dim, 3)
        self.future_binary_head = nn.Linear(market_dim, 1)
        self.future_regression_head = nn.Linear(market_dim, 4)

    def forward(
        self,
        core_state: torch.Tensor,
        base_logit: torch.Tensor,
        selector_summary: torch.Tensor,
        pair_text_state: torch.Tensor,
        pair_text_meta: torch.Tensor,
        sequence: torch.Tensor,
        sequence_mask: torch.Tensor,
        static: torch.Tensor,
        static_mask: torch.Tensor,
        candidate_mask: torch.Tensor,
        role_id: torch.Tensor,
        session_id: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if self.contract.missingness_only:
            sequence = torch.zeros_like(sequence)
            static = torch.zeros_like(static)
        market = self.market_encoder(
            sequence, sequence_mask, static, static_mask
        )
        core = self.core_projection(core_state)
        pair_text = self.pair_text_projection(pair_text_state)
        core_expand = core.unsqueeze(1).expand_as(market)
        role = self.role_embedding(role_id.clamp(0, 3))
        session = self.session_embedding(session_id.clamp(0, 3))

        if self.contract.evidence_gate:
            candidate_features = torch.cat(
                [
                    pair_text,
                    market,
                    pair_text * market,
                    torch.abs(pair_text - market),
                    role,
                    session,
                    pair_text_meta,
                ],
                dim=-1,
            )
            candidate_scores = self.candidate_scorer(
                candidate_features
            ).squeeze(-1)
            if self.contract.deterministic_evidence_reliability:
                role_reliability = torch.where(
                    role_id <= 1,
                    torch.ones_like(candidate_scores),
                    torch.where(
                        role_id == 2,
                        torch.full_like(candidate_scores, 0.35),
                        torch.full_like(candidate_scores, 0.20),
                    ),
                )
                reliability = (
                    pair_text_meta[:, :, 3].clamp(0.0, 1.0)
                    * role_reliability
                    * (0.25 + 0.75 * pair_text_meta[:, :, 1].clamp(0.0, 1.0))
                    * candidate_mask
                )
                evidence_prior = torch.log(reliability.clamp_min(1e-6))
                bounded_adjustment = 0.25 * torch.tanh(candidate_scores)
                candidate_attention = torch.softmax(
                    (evidence_prior + bounded_adjustment).masked_fill(
                        ~candidate_mask, -1e4
                    ),
                    dim=1,
                )
                candidate_attention = candidate_attention * candidate_mask
                candidate_attention = candidate_attention / candidate_attention.sum(
                    dim=1, keepdim=True
                ).clamp_min(1e-8)
                target_reliability = reliability.max(dim=1).values
                target_gate = target_reliability.clamp(0.0, 1.0)
                if self.contract.remove_null_market:
                    target_gate = candidate_mask.any(dim=1).to(market.dtype)
                null_probability = 1.0 - target_gate
            else:
                null_score = self.null_scorer(
                    torch.cat([core, selector_summary], dim=-1)
                )
                all_scores = torch.cat([candidate_scores, null_score], dim=1)
                all_mask = torch.cat(
                    [candidate_mask, torch.ones_like(null_score, dtype=torch.bool)],
                    dim=1,
                )
                attention = torch.softmax(
                    all_scores.masked_fill(~all_mask, -1e4), dim=1
                )
                candidate_attention = attention[:, :-1]
                null_probability = attention[:, -1]
                target_gate = 1.0 - null_probability
        else:
            if self.model_name in {"MARKET_ONLY", "MISSINGNESS_ONLY"}:
                scores = self.market_only_scorer(
                    torch.cat([market, session], dim=-1)
                ).squeeze(-1)
                candidate_attention = torch.softmax(
                    scores.masked_fill(~candidate_mask, -1e4), dim=1
                )
                candidate_attention = candidate_attention * candidate_mask
                candidate_attention = candidate_attention / candidate_attention.sum(
                    dim=1, keepdim=True
                ).clamp_min(1e-8)
            else:
                candidate_attention = candidate_mask.to(market.dtype)
                candidate_attention = candidate_attention / candidate_attention.sum(
                    dim=1, keepdim=True
                ).clamp_min(1.0)
            null_probability = (~candidate_mask.any(dim=1)).to(market.dtype)

        market_aggregate = torch.einsum(
            "bk,bkd->bd", candidate_attention, market
        )
        if self.model_name in {"MARKET_ONLY", "MISSINGNESS_ONLY"}:
            output_logit = self.market_only_head(market_aggregate).squeeze(-1)
            residual = output_logit
            text_gate = torch.ones_like(output_logit)
            target_gate = 1.0 - null_probability
        else:
            residual_core = (
                torch.zeros_like(core)
                if self.contract.residual_mechanism_regularization
                else core
            )
            residual_raw = self.residual_network(
                torch.cat(
                    [
                        residual_core,
                        market_aggregate,
                        core * market_aggregate,
                        torch.abs(core - market_aggregate),
                        selector_summary,
                    ],
                    dim=-1,
                )
            ).squeeze(-1)
            if self.contract.deterministic_evidence_reliability:
                text_gate = (1.0 - selector_summary[:, 1]).clamp(0.0, 1.0)
            else:
                text_gate = torch.sigmoid(
                    self.text_gate(
                        torch.cat([core, selector_summary], dim=-1)
                    )
                ).squeeze(-1)
                target_gate = 1.0 - null_probability
            residual = (
                self.maximum_logit_residual
                * torch.tanh(self.residual_scale)
                * text_gate
                * target_gate
                * torch.tanh(residual_raw)
            )
            output_logit = base_logit + residual

        future_state = (
            self.future_fusion(
                torch.cat(
                    [
                        market,
                        pair_text,
                        market * pair_text,
                        torch.abs(market - pair_text),
                        role,
                        session,
                        pair_text_meta,
                    ],
                    dim=-1,
                )
            )
            if self.future_fusion is not None
            else market
        )
        return {
            "logit": output_logit,
            "probability": torch.sigmoid(output_logit),
            "residual": residual,
            "candidate_attention": candidate_attention,
            "null_probability": null_probability,
            "text_gate": text_gate,
            "target_gate": target_gate,
            "market_state_logits": self.state_head(market),
            "future_binary_logit": self.future_binary_head(future_state).squeeze(-1),
            "future_regression": self.future_regression_head(future_state),
        }
