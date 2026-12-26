"""GPT-2 baseline, following OpenAI's ``gpt-2/src/model.py`` and nanoGPT.

    H_0 = wte[x] + wpe[t]                (then dropout)
    H̃_l = H_{l-1} + Attn_l(LN_1(H_{l-1}))
    H_l = H̃_l + MLP_l(LN_2(H̃_l))
    Z   = LN_f(H_L) W_LM

Pre-LN blocks, LayerNorm with bias (eps 1e-5), fused c_attn projection with
bias, MLP of width 4D with tanh-approximated GELU, and the GPT-2
initialization. The only deliberate deviation from GPT-2 is that the LM head
is not tied to wte. With pos_emb="rope", wpe is dropped and q, k are
rotary-encoded in every layer instead (as in GPT-NeoX).

With ``--arch llama`` (norm="rmsnorm", mlp="swiglu", bias=False,
pos_emb="rope") the same class is a LLaMA-style Transformer: pre-RMSNorm,
SwiGLU MLP, RoPE, no biases, untied LM head. Qwen2 differs from it only by
grouped-query attention and a bias on c_attn.

Every component except the attention input path is shared with MHPS
(LayerNorm, position embedding, SDPA with 1/sqrt(d), c_proj, MLP, dropout
placement, ln_f, LM head, initialization, loss). The differences are exactly
the MHPS design: here Q, K, V are re-projected from LN_1(H_{l-1}) at every
layer, and the hidden stream starts from the token embedding.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import GPT2Config
from ..layers import MLP, RotaryEmbedding, build_norm
from ..modeling import CausalLM


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPT2Config) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.c_attn = nn.Linear(config.d_model, 3 * config.d_model, bias=config.bias)
        self.c_proj = nn.Linear(config.d_model, config.d_model, bias=config.bias)
        self.rope = (
            RotaryEmbedding(config.head_dim, config.max_seq_len, config.rope_theta)
            if config.pos_emb == "rope"
            else None
        )
        self.dropout = config.dropout

    def forward(self, x: Tensor) -> Tensor:
        # (B, T, 3D) -> three tensors of shape (B, T, N, d)
        q, k, v = (t.unflatten(-1, (self.n_heads, -1)) for t in self.c_attn(x).chunk(3, dim=-1))
        if self.rope is not None:
            q, k = self.rope(q), self.rope(k)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        return self.c_proj(out.transpose(1, 2).flatten(2))


class GPT2Block(nn.Module):
    def __init__(self, config: GPT2Config) -> None:
        super().__init__()
        self.ln_1 = build_norm(config.d_model, config)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = build_norm(config.d_model, config)
        self.mlp = MLP(config.d_model, config.ffn_hidden_dim, bias=config.bias, gated=config.mlp == "swiglu")
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, h: Tensor) -> Tensor:
        h = h + self.dropout(self.attn(self.ln_1(h)))
        h = h + self.dropout(self.mlp(self.ln_2(h)))
        return h


class GPT2Model(CausalLM):
    """GPT-2 language model used as the MHPS baseline."""

    def __init__(self, config: GPT2Config) -> None:
        super().__init__(config)
        self.wte = nn.Embedding(config.vocab_size, config.d_model)
        self.wpe = nn.Embedding(config.max_seq_len, config.d_model) if config.pos_emb == "learned" else None
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(GPT2Block(config) for _ in range(config.n_layers))
        self.post_init()

    def hidden_states(self, input_ids: Tensor) -> Tensor:
        seq_len = input_ids.shape[1]
        if seq_len > self.config.max_seq_len:
            raise ValueError(f"sequence length {seq_len} exceeds max_seq_len {self.config.max_seq_len}")
        h = self.wte(input_ids)
        if self.wpe is not None:
            h = h + self.wpe(torch.arange(seq_len, device=input_ids.device))
        h = self.drop(h)
        for block in self.blocks:
            h = block(h)
        return h
