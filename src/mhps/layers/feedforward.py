"""GPT-2 MLPs shared by MHPS and the baseline."""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

from .headwise import HeadwiseLinear


class MLP(nn.Module):
    """GPT-2 MLP on a D-dimensional stream: c_proj(GELU(c_fc(x))).

    Uses the tanh approximation of GELU, as in OpenAI's GPT-2.
    """

    def __init__(self, dim: int, hidden_dim: int, bias: bool = True) -> None:
        super().__init__()
        self.c_fc = nn.Linear(dim, hidden_dim, bias=bias)
        self.c_proj = nn.Linear(hidden_dim, dim, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class HeadwiseMLP(nn.Module):
    """Per-head MLP_{l,i}: R^d -> R^d with independent weights per head.

    Same structure as ``MLP``; operates on (B, T, N, d) and computes all heads
    in parallel.
    """

    def __init__(self, n_heads: int, dim: int, hidden_dim: int, bias: bool = True) -> None:
        super().__init__()
        self.c_fc = HeadwiseLinear(n_heads, dim, hidden_dim, bias=bias)
        self.c_proj = HeadwiseLinear(n_heads, hidden_dim, dim, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))
