"""MHPS language model."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .blocks import MHPSGlobalBlock, MHPSLocalBlock
from .config import MHPSConfig
from .embeddings import build_stream_embedding
from .modeling import CausalLM

_BLOCKS = {"global": MHPSGlobalBlock, "local": MHPSLocalBlock}


class MHPSModel(CausalLM):
    """Causal language model with Multi-Head Persistent Streams.

    The state S_l = (P_l, H_l) evolves through L layers. P_0 comes from the
    stream embedding and H_0 = 0 (or H_0 = MLP_H(E[x]) with h0="mlp"). Logits
    are LN(H_L) W_LM, where for MHPS-L the local hidden streams are
    concatenated first.
    """

    config: MHPSConfig

    def __init__(self, config: MHPSConfig) -> None:
        super().__init__(config)
        self.embedding = build_stream_embedding(config)
        block_cls = _BLOCKS[config.variant]
        self.blocks = nn.ModuleList(
            block_cls(config, layer_idx) for layer_idx in range(1, config.n_layers + 1)
        )
        self.post_init()

    def initial_hidden(self, batch_size: int, seq_len: int, ref: Tensor) -> Tensor:
        """H_0 = 0, with shape (B, T, D) for MHPS-G or (B, T, N, d) for MHPS-L."""
        cfg = self.config
        if cfg.variant == "global":
            shape = (batch_size, seq_len, cfg.d_model)
        else:
            shape = (batch_size, seq_len, cfg.n_heads, cfg.head_dim)
        return torch.zeros(shape, dtype=ref.dtype, device=ref.device)

    def hidden_states(self, input_ids: Tensor) -> Tensor:
        batch_size, seq_len = input_ids.shape
        p, h = self.embedding(input_ids)
        if h is None:
            h = self.initial_hidden(batch_size, seq_len, ref=p.q)
        for block in self.blocks:
            p, h = block(p, h)
        # flatten(2) is a no-op for (B, T, D) and concatenates heads for (B, T, N, d).
        return h.flatten(2)
