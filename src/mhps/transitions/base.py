"""Interface and registry for the transition function T."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, TypeVar

from torch import Tensor, nn

from ..config import MHPSConfig
from ..state import AttentionStreams


class Transition(nn.Module, ABC):
    """Transition function T_l: (P_{l-1}, H_{l-1}) -> P_l.

    Shape contract:
        p_prev: AttentionStreams, each tensor of shape (B, T, N, d).
        h_prev: (B, T, D) for MHPS-G, (B, T, N, d) for MHPS-L.
        returns: AttentionStreams, each tensor of shape (B, T, N, d).

    Requirements for every implementation:
        * MHPS-L: head i may only read P_{l-1,i} and H_{l-1,i}.
        * The output for all roles and heads depends only on layer l-1, so it
          must be computable in parallel (ideally fused into one GEMM).
        * Token t may only depend on tokens <= t (token-wise ops or causal
          convolutions), so the model stays causal.
    """

    variants: tuple[str, ...] = ("global", "local")  # MHPS variants this design supports

    def __init__(self, config: MHPSConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx  # 1-based, matching l = 1, ..., L in the paper

    @abstractmethod
    def forward(self, p_prev: AttentionStreams, h_prev: Tensor) -> AttentionStreams: ...


_T = TypeVar("_T", bound=type[Transition])
TRANSITIONS: dict[str, type[Transition]] = {}


def register_transition(name: str) -> Callable[[_T], _T]:
    """Class decorator that makes a transition selectable via ``MHPSConfig.transition``."""

    def decorator(cls: _T) -> _T:
        if name in TRANSITIONS:
            raise ValueError(f"transition {name!r} is already registered")
        TRANSITIONS[name] = cls
        return cls

    return decorator


def build_transition(config: MHPSConfig, layer_idx: int) -> Transition:
    try:
        cls = TRANSITIONS[config.transition]
    except KeyError:
        raise ValueError(
            f"unknown transition {config.transition!r}; registered: {sorted(TRANSITIONS)}"
        ) from None
    if config.variant not in cls.variants:
        raise ValueError(
            f"transition {config.transition!r} supports variant {list(cls.variants)}, got {config.variant!r}"
        )
    return cls(config, layer_idx)
