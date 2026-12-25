"""Interface and registry for the cross-head mixing function M (MHPS-L)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, TypeVar

from torch import Tensor, nn

from ..config import MHPSConfig


class Mixing(nn.Module, ABC):
    """Cross-head mixing M_l: (H̄_{l,1}, ..., H̄_{l,N}) -> (H_{l,1}, ..., H_{l,N}).

    Shape contract:
        h_bar: (B, T, N, d) intermediate local hidden states.
        returns: (B, T, N, d) local hidden states H_l.

    This is the only pathway for cross-head communication in MHPS-L. It must
    be computable in parallel over heads and tokens, and token t may only
    depend on tokens <= t.
    """

    def __init__(self, config: MHPSConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx  # 1-based, matching l = 1, ..., L in the paper

    @abstractmethod
    def forward(self, h_bar: Tensor) -> Tensor: ...


_M = TypeVar("_M", bound=type[Mixing])
MIXINGS: dict[str, type[Mixing]] = {}


def register_mixing(name: str) -> Callable[[_M], _M]:
    """Class decorator that makes a mixing function selectable via ``MHPSConfig.mixing``."""

    def decorator(cls: _M) -> _M:
        if name in MIXINGS:
            raise ValueError(f"mixing {name!r} is already registered")
        MIXINGS[name] = cls
        return cls

    return decorator


def build_mixing(config: MHPSConfig, layer_idx: int) -> Mixing:
    try:
        cls = MIXINGS[config.mixing]
    except KeyError:
        raise ValueError(f"unknown mixing {config.mixing!r}; registered: {sorted(MIXINGS)}") from None
    return cls(config, layer_idx)
