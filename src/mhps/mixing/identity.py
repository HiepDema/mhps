"""Placeholder mixing used until the real designs are implemented."""

from __future__ import annotations

from torch import Tensor

from .base import Mixing, register_mixing


@register_mixing("identity")
class IdentityMixing(Mixing):
    """H_l = H̄_l (no cross-head communication). Smoke tests and template only."""

    def forward(self, h_bar: Tensor) -> Tensor:
        return h_bar
