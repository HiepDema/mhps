"""GPT-2 model sizes, shared by MHPS and the baseline.

Usage:
    MHPSConfig(vocab_size=50257, variant="global", **PRESETS["gpt2"])
    GPT2Config(vocab_size=50257, **PRESETS["gpt2"])

"gpt2" and "gpt2-medium" are the official GPT-2 124M and 350M shapes (sizes
quoted with tied embeddings; untying adds V x D parameters). "gpt2-mini" is a
smaller shape for quick experiments. All presets use head_dim = 64.
"""

from __future__ import annotations

PRESETS: dict[str, dict] = {
    "gpt2-mini": dict(d_model=512, n_layers=8, n_heads=8),
    "gpt2": dict(d_model=768, n_layers=12, n_heads=12),
    "gpt2-medium": dict(d_model=1024, n_layers=24, n_heads=16),
}
