"""Attention computed directly from persistent streams."""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn

from ..config import MHPSConfig
from ..state import AttentionStreams
from .norm import build_norm
from .rope import RotaryEmbedding


class StreamAttention(nn.Module):
    """Multi-head causal attention over persistent Q/K/V streams.

    Implements Eqs. (norm), (rope), and (mh-attn) of the paper: each stream is
    normalized per head by its own role-specific norm (LayerNorm or RMSNorm),
    and causal scaled dot-product attention uses 1/sqrt(d). Unlike GPT-2, there is no c_attn
    projection from the hidden stream. Position information enters through
    either the learned position embedding added to the initial streams, or
    (pos_emb="rope") a rotation of the normalized Q and K here. The rotation is
    applied to the attention inputs only, never written back into the
    persistent streams, so it is not compounded across layers.
    """

    def __init__(self, config: MHPSConfig) -> None:
        super().__init__()
        head_shape = (config.n_heads, config.head_dim)
        self.q_norm = build_norm(head_shape, config)
        self.k_norm = build_norm(head_shape, config)
        self.v_norm = build_norm(head_shape, config)
        self.rope = (
            RotaryEmbedding(config.head_dim, config.max_seq_len, config.rope_theta)
            if config.pos_emb == "rope"
            else None
        )
        self.dropout = config.dropout

    def forward(self, streams: AttentionStreams) -> Tensor:
        """Returns per-head attention outputs A_{l,i} of shape (B, T, N, d)."""
        q = self.q_norm(streams.q)
        k = self.k_norm(streams.k)
        v = self.v_norm(streams.v)
        if self.rope is not None:
            q, k = self.rope(q), self.rope(k)
        # SDPA expects (B, N, T, d); its default scale is 1/sqrt(d).
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        return out.transpose(1, 2)
