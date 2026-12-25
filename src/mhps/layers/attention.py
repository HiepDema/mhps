"""Attention computed directly from persistent streams."""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

from ..config import MHPSConfig
from ..state import AttentionStreams
from .norm import LayerNorm


class StreamAttention(nn.Module):
    """Multi-head causal attention over persistent Q/K/V streams.

    Implements Eqs. (norm) and (mh-attn) of the paper: each stream is
    normalized per head by its own role-specific LayerNorm, and causal scaled
    dot-product attention uses 1/sqrt(d). Unlike GPT-2, there is no c_attn
    projection from the hidden stream. Position information enters through the
    learned position embedding added to the initial streams.
    """

    def __init__(self, config: MHPSConfig) -> None:
        super().__init__()
        head_shape = (config.n_heads, config.head_dim)
        self.q_norm = LayerNorm(head_shape, eps=config.norm_eps, bias=config.bias)
        self.k_norm = LayerNorm(head_shape, eps=config.norm_eps, bias=config.bias)
        self.v_norm = LayerNorm(head_shape, eps=config.norm_eps, bias=config.bias)
        self.dropout = config.dropout

    def forward(self, streams: AttentionStreams) -> Tensor:
        """Returns per-head attention outputs A_{l,i} of shape (B, T, N, d)."""
        q = self.q_norm(streams.q)
        k = self.k_norm(streams.k)
        v = self.v_norm(streams.v)
        # SDPA expects (B, N, T, d); its default scale is 1/sqrt(d).
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        return out.transpose(1, 2)
