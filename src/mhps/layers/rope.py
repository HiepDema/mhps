"""Rotary position embedding (RoPE, Su et al. 2021), GPT-NeoX / LLaMA layout."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class RotaryEmbedding(nn.Module):
    """Rotates channel pairs (j, j + d/2) of each head by angle t * theta^(-2j/d).

    Applied to queries and keys only, so q_t . k_s depends on t - s alone. The
    cos/sin tables are non-persistent buffers: they are rebuilt on load and
    never appear in a checkpoint.
    """

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE needs an even head_dim, got {head_dim}")
        inv_freq = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        angles = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), inv_freq)  # (T, d/2)
        angles = torch.cat((angles, angles), dim=-1)  # (T, d)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        """x: (B, T, N, d) -> same shape, position t rotated by its angles."""
        seq_len = x.shape[1]
        cos = self.cos[:seq_len, None, :].to(x.dtype)  # (T, 1, d) broadcasts over heads
        sin = self.sin[:seq_len, None, :].to(x.dtype)
        x1, x2 = x.chunk(2, dim=-1)
        return x * cos + torch.cat((-x2, x1), dim=-1) * sin
