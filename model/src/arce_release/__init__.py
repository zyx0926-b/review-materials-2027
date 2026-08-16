"""Anonymous release of ARCE and its auxiliary heads."""

from .data import ACTIVE_LABELS, ROLE_ORDER, TASKS, ARCECollator
from .model import RoleStreamModel, build_model, information_contract
from .span import ConditionalSpanHead, marginalized_span_loss

__all__ = [
    "ACTIVE_LABELS",
    "ROLE_ORDER",
    "TASKS",
    "ARCECollator",
    "RoleStreamModel",
    "build_model",
    "information_contract",
    "ConditionalSpanHead",
    "marginalized_span_loss",
]
