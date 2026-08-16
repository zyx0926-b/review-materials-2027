from __future__ import annotations

from typing import Any

import torch
from torch import nn


from .model import build_model


class ConditionalSpanHead(nn.Module):
    def __init__(
        self,
        token_dim: int = 768,
        query_dim: int = 256,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.token_projection = nn.Linear(token_dim, hidden_dim)
        self.query_projection = nn.Linear(query_dim, hidden_dim)
        self.normalization = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.start = nn.Linear(hidden_dim, 1)
        self.end = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        token_states: torch.Tensor,
        task_queries: torch.Tensor,
        valid_token_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        conditioned = torch.tanh(
            self.token_projection(token_states)
            + self.query_projection(task_queries).unsqueeze(1)
        )
        conditioned = self.dropout(self.normalization(conditioned))
        start = self.start(conditioned).squeeze(-1)
        end = self.end(conditioned).squeeze(-1)
        start = start.masked_fill(~valid_token_mask, -1e4)
        end = end.masked_fill(~valid_token_mask, -1e4)
        return start, end


def build_frozen_arce(
    config: dict[str, Any], checkpoint: Path, device: torch.device
) -> nn.Module:
    model = build_model(
        "ARCE_FULL_CONTROLLED_512",
        config["encoder"],
        int(config["max_elements"]),
        int(config["work_dim"]),
        float(config["dropout"]),
        int(config["stream_layers"]),
        int(config["attention_heads"]),
        int(config["ffn_dim"]),
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if int(payload["step"]) != 12500 or int(payload["seed"]) != 42:
        raise RuntimeError("the span head requires the frozen ARCE checkpoint at step 12500")
    model.load_state_dict(payload["model_state"], strict=True)
    model.to(device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def marginalized_span_loss(
    start_logits: torch.Tensor,
    end_logits: torch.Tensor,
    accepted_spans: list[list[list[int]]],
) -> torch.Tensor:
    start_log = torch.log_softmax(start_logits.float(), dim=-1)
    end_log = torch.log_softmax(end_logits.float(), dim=-1)
    losses = []
    for row_index, spans in enumerate(accepted_spans):
        scores = torch.stack(
            [
                start_log[row_index, int(start)]
                + end_log[row_index, int(end)]
                for start, end in spans
            ]
        )
        losses.append(-torch.logsumexp(scores, dim=0))
    return torch.stack(losses).mean()
