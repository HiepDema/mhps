"""MLPs shared by MHPS and the baseline: GPT-2 (GELU) or LLaMA (SwiGLU)."""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

from .headwise import HeadwiseLinear


def _activate(u: Tensor, gated: bool) -> Tensor:
    if gated:  # SwiGLU: c_fc holds [W_gate | W_up]
        gate, up = u.chunk(2, dim=-1)
        return F.silu(gate) * up
    return F.gelu(u, approximate="tanh")


class MLP(nn.Module):
    """MLP on a D-dimensional stream.

    gated=False: GPT-2, c_proj(GELU(c_fc(x))) with the tanh approximation of GELU.
    gated=True:  LLaMA, c_proj(SiLU(x W_gate) * (x W_up)), W_gate and W_up fused in c_fc.
    """

    def __init__(self, dim: int, hidden_dim: int, bias: bool = True, gated: bool = False) -> None:
        super().__init__()
        self.gated = gated
        self.c_fc = nn.Linear(dim, (2 if gated else 1) * hidden_dim, bias=bias)
        self.c_proj = nn.Linear(hidden_dim, dim, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.c_proj(_activate(self.c_fc(x), self.gated))


class HeadwiseMLP(nn.Module):
    """Per-head MLP_{l,i}: R^d -> R^d with independent weights per head.

    Same structure as ``MLP``; operates on (B, T, N, d) and computes all heads
    in parallel.
    """

    def __init__(self, n_heads: int, dim: int, hidden_dim: int, bias: bool = True, gated: bool = False) -> None:
        super().__init__()
        self.gated = gated
        self.c_fc = HeadwiseLinear(n_heads, dim, (2 if gated else 1) * hidden_dim, bias=bias)
        self.c_proj = HeadwiseLinear(n_heads, hidden_dim, dim, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.c_proj(_activate(self.c_fc(x), self.gated))
