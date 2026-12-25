"""Layers that apply independent parameters to each head in parallel."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class HeadwiseLinear(nn.Module):
    """N independent linear maps, computed as one batched GEMM.

    Maps (B, T, N, in_features) -> (B, T, N, out_features), where head ``i``
    uses its own ``weight[i]`` and ``bias[i]``.
    """

    def __init__(self, n_heads: int, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(n_heads, in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(n_heads, out_features)) if bias else None
        nn.init.normal_(self.weight, std=0.02)

    def forward(self, x: Tensor) -> Tensor:
        out = torch.einsum("btni,nio->btno", x, self.weight)
        return out if self.bias is None else out + self.bias

    def extra_repr(self) -> str:
        return (
            f"n_heads={self.n_heads}, in_features={self.in_features}, "
            f"out_features={self.out_features}, bias={self.bias is not None}"
        )
