"""Placeholder transition used until the real designs are implemented."""

from __future__ import annotations

from torch import Tensor

from ..state import AttentionStreams
from .base import Transition, register_transition


@register_transition("identity")
class IdentityTransition(Transition):
    """P_l = P_{l-1}.

    Ignores the hidden stream, so every layer attends over the initial
    embeddings. Only meant for smoke tests and as a template; it is not a
    meaningful MHPS model.
    """

    def forward(self, p_prev: AttentionStreams, h_prev: Tensor) -> AttentionStreams:
        return p_prev
