# MHPS: Multi-Head Persistent Streams

PyTorch implementation of Multi-Head Persistent Streams. Instead of re-projecting
queries, keys, and values from a shared hidden state at every layer, MHPS keeps
dedicated **query, key, and value streams** across depth, alongside one or more
**hidden streams** used to produce the logits. The baseline is GPT-2.

## Repository layout

```
mhps/
├── mhps_latex.tex              # paper draft (ICML 2027 template)
├── mhps_design_proposals.tex   # design proposals for T and M
├── main.py                     # entry point: pick a configuration with CLI arguments
├── train.py                    # training loop (same CLI arguments + training options)
├── pyproject.toml
├── requirements.txt
├── scripts/
│   ├── count_params.py         # parameter counts per preset (meta device)
│   ├── prepare_data.py         # download, split 70/20/10, tokenize FineWeb-Edu / WikiText-103
│   ├── compare_runs.py         # compare runs: quality + efficiency tables, validation-loss plots
│   └── run_experiment.sh       # end-to-end experiment on a GPU server (clone -> compare)
├── src/mhps/
│   ├── config.py               # BaseLMConfig (shared), MHPSConfig, GPT2Config
│   ├── cli.py                  # add_model_args / config_from_args / build_model
│   ├── presets.py              # GPT-2 model sizes
│   ├── modeling.py             # CausalLM: ln_f, LM head, GPT-2 init, loss (shared)
│   ├── state.py                # AttentionStreams: P_l = (S^Q, S^K, S^V)
│   ├── embeddings.py           # stream initialization (distinct / mlp_based, + wpe) -> P_0
│   ├── blocks.py               # MHPSGlobalBlock (MHPS-G), MHPSLocalBlock (MHPS-L)
│   ├── model.py                # MHPSModel: embeddings -> L blocks -> LM head
│   ├── baselines/
│   │   └── gpt2.py             # GPT-2 baseline
│   ├── layers/                 # building blocks shared by MHPS and the baseline
│   │   ├── attention.py        # StreamAttention: per-stream LayerNorm + causal SDPA
│   │   ├── feedforward.py      # MLP (D) and HeadwiseMLP (d per head), GELU-tanh
│   │   ├── headwise.py         # HeadwiseLinear: N independent linears as one batched GEMM
│   │   └── norm.py             # LayerNorm (global or per-head affine)
│   ├── transitions/            # transition function T
│   │   ├── base.py             # Transition interface + registry
│   │   ├── identity.py         # placeholder (P_l = P_{l-1})
│   │   └── readout.py          # T1, T2, T3 (MHPS-G)
│   └── mixing/                 # cross-head mixing function M (MHPS-L only)
│       ├── base.py             # Mixing interface + registry
│       └── identity.py         # placeholder (H_l = H̄_l)
└── tests/
    ├── test_model.py           # MHPS
    ├── test_gpt2.py            # GPT-2 baseline + fairness checks
    ├── test_cli.py             # configuration selection
    ├── test_train.py           # training loop, metrics, FLOPs, resume, data split/order, optimizer groups
    └── gpt2_reference.py       # port of nanoGPT used as numerical reference
```

## Installation

```bash
pip install -e ".[train,dev]"
# or, without installing the package:
pip install -r requirements.txt
```

## Training: GPT-2 vs MHPS on FineWeb-Edu

`gpt2-mini` has ~52M non-embedding parameters, so a compute-optimal budget is
~1B tokens (20 tokens per parameter). The default dataset is the
[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
`sample-10BT` subset; WikiText-103 (~120M tokens) is a quicker, classic
perplexity benchmark, but a model of this size overfits it within a few epochs.

```bash
# 1. Split 70/20/10 by document and tokenize (GPT-2 BPE, uint16):
#    data/fineweb-edu/{train,val,test}.bin, ~1B/286M/143M tokens, ~2.9 GB
python scripts/prepare_data.py --dataset fineweb-edu --train-tokens 1000000000 --split 0.7 0.2 0.1
# python scripts/prepare_data.py --dataset wikitext-103   # quick alternative (re-split 70/20/10)

# 2. Train both models with identical data order, schedule, and evaluation batches
python train.py --model gpt2 --preset gpt2-mini --out-dir runs/gpt2-mini
python train.py --model mhps --preset gpt2-mini --init mlp_based --transition t3 --out-dir runs/mhps-mini-mlp-t3

# 3. Compare (table + validation-loss curve)
python scripts/compare_runs.py runs/gpt2-mini runs/mhps-mini-mlp-t3 --plot runs/compare.png
```

Defaults: 8 sequences x 1024 tokens x 16 accumulation steps = 131k tokens per
step, 7500 steps (~1B tokens), AdamW (lr 6e-4 with 500 warmup steps and
cosine decay to 6e-5, betas 0.9/0.95, weight decay 0.1 on Linear and Embedding
weights only), gradient clipping at 1.0, bf16 autocast. A micro-batch of 8
needs ~12-13 GB of VRAM for `gpt2-mini`; on a smaller GPU lower `--batch-size`
and raise `--grad-accum` by the same factor, which keeps the tokens per step
(and the comparison) unchanged. `--resume` continues from `<out-dir>/ckpt.pt`,
and `--compile` enables `torch.compile`.

### On a GPU server, end to end

`scripts/run_experiment.sh` runs everything from cloning the repository to
the comparison: virtualenv + requirements, GPU check, tests, data preparation,
both training runs, and `compare_runs.py`. Each step is skipped when already
done and training resumes from its checkpoint, so after an interruption just
run it again.

```bash
mkdir -p /path/to/mhps && cd /path/to/mhps     # e.g. a shared/scratch filesystem
curl -fsSL https://raw.githubusercontent.com/HiepDema/mhps/main/scripts/run_experiment.sh -o run_experiment.sh
tmux new -s mhps 'bash run_experiment.sh'
# results: /path/to/mhps/runs/compare.txt and /path/to/mhps/runs/compare.png
```

The repository is cloned into the current directory when it holds only the
script (otherwise into `./mhps`, or set `REPO_DIR`). The virtualenv, data,
runs, and all caches (pip, Hugging Face, matplotlib) stay inside it, so
nothing is written to `$HOME`.

Settings are environment variables (see the top of the script), e.g.
`TRAIN_TOKENS=200000000 MAX_STEPS=1500` for a shorter experiment,
`BATCH_SIZE=4 GRAD_ACCUM=32` for a GPU with less memory,
`GPU_GPT2=0 GPU_MHPS=1` to train both runs in parallel on two GPUs,
`SETUP_VENV=0` to use the active conda environment, or
`MHPS_ARGS="--init mlp_based --transition t1"` for another MHPS design.
Model arguments for both runs go in `MODEL_ARGS`; give such a pair its own
`GPT2_NAME`, `MHPS_NAME`, and `COMPARE_NAME`, e.g. for a LLaMA-style baseline
and MHPS built from the same components:

```bash
MODEL_ARGS="--arch llama" MHPS_ARGS="--init distinct --transition t1" \
  GPT2_NAME=gpt2-mini-llama MHPS_NAME=gpt2-mini-mhps-distinct-t1-llama \
  COMPARE_NAME=compare-llama bash scripts/run_experiment.sh
```

Metrics, all written to `<out-dir>/log.jsonl`:

| When | Metrics |
|---|---|
| every `--log-interval` steps | train loss, lr, grad norm, step time (ms), training throughput (tokens/s), achieved TFLOP/s, cumulative training FLOPs, peak memory |
| every `--eval-interval` steps (val split) | loss, perplexity, next-token accuracy, inference latency (ms per forward pass on one `--seq-len` sequence), inference throughput (tokens/s at `--batch-size`) |
| end of training (test split) | loss, perplexity, next-token accuracy |

FLOPs per token (forward and training step) are counted once with
`torch.utils.flop_counter`, including the attention matmuls, and stored in
`run.json`. Validation and test use fixed random windows (`--eval-iters`,
`--test-iters` micro-batches), identical for every run. `compare_runs.py`
prints a quality table and an efficiency table, and `--plot` draws the
validation loss against both training tokens and training FLOPs.

## Choosing a configuration

Every architectural choice is a command-line argument with a fixed set of
choices:

| Argument | Choices | Meaning |
|---|---|---|
| `--model` | `mhps`, `gpt2` | MHPS or the GPT-2 baseline |
| `--preset` | `gpt2-mini`, `gpt2`, `gpt2-medium` | model size (override with `--d-model`, `--n-layers`, `--n-heads`) |
| `--arch` | `gpt2` (default), `llama` | components of both models: LayerNorm, GELU MLP, biases, learned positions; or RMSNorm, SwiGLU (width $\frac{2}{3} \cdot 4D$), no biases, RoPE. With `--model gpt2 --arch llama` the baseline is a LLaMA-style Transformer |
| `--norm`, `--mlp`, `--pos-emb`, `--no-bias` | `layernorm`, `rmsnorm`; `gelu`, `swiglu`; `learned`, `rope` | override single components of `--arch` |
| `--rope-theta` | float (default 10000) | RoPE base; RoPE rotates the normalized Q and K in every layer and is never written into the persistent streams |
| `--variant` | `global`, `local` | MHPS-G or MHPS-L |
| `--init` | `distinct`, `mlp_based` | $E^Q, E^K, E^V$, or a shared embedding + $\mathrm{MLP}_Q, \mathrm{MLP}_K, \mathrm{MLP}_V$ |
| `--init-mlp-hidden`, `--init-activations` | int; 3 of `gelu`, `silu`, `relu`, `tanh` | options of `mlp_based` |
| `--h0`, `--h0-activation` | `zero` (default), `mlp`; activation (default `gelu`) | initial hidden stream: $H_0 = 0$, or $H_0 = \mathrm{MLP}_H(E[x]) + \mathrm{wpe}$ on the shared table (`mlp_based` only) |
| `--no-stream-pos` | flag | add the learned position embedding to $H_0$ only, not to $S^Q_0, S^K_0, S^V_0$ (requires `--h0 mlp`) |
| `--pos-targets` | subset of `h`, `q`, `k`, `v` | initial streams that receive the learned position embedding (overrides `--no-stream-pos`; needs `--pos-emb learned`) |
| `--transition` | `identity`, `t1`, `t2`, `t3` (registered names) | transition function $\mathcal{T}$ |
| `--t2-gate-rank`, `--t2-gate-bias` | int (default 64); float (default 2.0) | rank $k$ and initial bias of the T2 gate |
| `--t3-alpha` | `static`, `dynamic` (default) | T3 stream-mixing matrix $\alpha$: learned per head, or token-dependent |
| `--mixing` | `identity`, `m1`, `m2`, `m3`, `m4` | cross-head mixing $\mathcal{M}$ (`local` only), all the identity at initialization: `m1` head-mixing matrix $\beta \in \mathbb{R}^{N\times N}$; `m2` channel shuffle + per-head $d\times d$ map (needs $N \mid d$); `m3` attention across the heads of each token; `m4` dense $D\times D$ map |

T1, T2, and T3 are the MHPS-G designs of `mhps_design_proposals.tex`
(`src/mhps/transitions/readout.py`). T2 and T3 require `--variant global`;
T1 also runs with `--variant local`, where head $i$ reads only its own hidden
stream, $S^r_{\ell-1,i} + \mathrm{Norm}(H_{\ell-1,i}) W^r_{\ell,i}$ with
$W^r_{\ell,i} \in \mathbb{R}^{d\times d}$. `tl` is the MHPS-L transition T-L,
$S^r_{\ell-1,i} + [\mathrm{Norm}([S^Q|S^K|S^V|H]_{\ell-1,i}) W_{\ell,i}]^r$ with
$W_{\ell,i} \in \mathbb{R}^{4d\times 3d}$. `scripts/sweep_mhpsl.sh` launches
eight LLaMA-style MHPS-L runs (M1-M4 x two stream initializations), one per
GPU in its own tmux session:

| `--transition` | Update of $S^r_{\ell,i}$ |
|---|---|
| `t1` | $S^r_{\ell-1,i} + [\mathrm{Norm}(H_{\ell-1}) W^r_\ell]_i$ |
| `t2` | $[G^r_\ell]_i \odot S^r_{\ell-1,i} + (1-[G^r_\ell]_i) \odot [\mathrm{Norm}(H_{\ell-1}) W^r_\ell]_i$, low-rank gate $G^r_\ell$ |
| `t3` | $\sum_{r'} \alpha^{rr'}_{\ell,i} S^{r'}_{\ell-1,i} + [\mathrm{Norm}(H_{\ell-1}) W^r_\ell]_i$, equal to T1 at initialization |

```bash
python main.py --model mhps --variant global --init distinct --transition t1
python main.py --model mhps --variant global --transition t2 --t2-gate-rank 32 --t2-gate-bias 2.0
python main.py --model mhps --variant global --transition t3 --t3-alpha dynamic
python main.py --model mhps --variant local --init mlp_based --mixing identity --preset gpt2
python main.py --model gpt2 --preset gpt2
python main.py --help
```

`main.py` builds the model, prints its configuration and parameter counts next
to the matching GPT-2 baseline, and runs one forward/backward pass. A training
script can reuse the same arguments:

```python
import argparse
from mhps.cli import add_model_args, build_model, config_from_args

parser = argparse.ArgumentParser()
add_model_args(parser)
# parser.add_argument(...)  # training arguments
args = parser.parse_args()
model = build_model(config_from_args(args))
```

`--transition` and `--mixing` read their choices from the registries, so a new
implementation becomes selectable as soon as it is registered.

## Quickstart (Python API)

```python
import torch
from mhps import PRESETS, GPT2Config, GPT2Model, MHPSConfig, MHPSModel

mhps_config = MHPSConfig(
    vocab_size=50257,
    variant="global",          # "global" (MHPS-G) or "local" (MHPS-L)
    init="distinct",           # "distinct" (E^Q, E^K, E^V) or "mlp_based"
    transition="identity",     # registered name of T
    mixing="identity",         # registered name of M (MHPS-L only)
    **PRESETS["gpt2"],         # gpt2-mini, gpt2 (124M), gpt2-medium (350M)
)
mhps = MHPSModel(mhps_config)
baseline = GPT2Model(GPT2Config.from_config(mhps_config))

ids = torch.randint(0, mhps_config.vocab_size, (2, 128))
out = mhps(ids, labels=ids)    # out.logits: (B, T, V), out.loss: next-token CE
```

The single-head formulation in the paper is `variant="global", n_heads=1`.

## GPT-2 baseline

`GPT2Model` follows OpenAI's
[`gpt-2/src/model.py`](https://github.com/openai/gpt-2/blob/master/src/model.py)
and [nanoGPT](https://github.com/karpathy/nanoGPT/blob/master/model.py):

```
H_0 = wte[x] + wpe[t]                 (then dropout)
H̃_l = H_{l-1} + Attn_l(LN_1(H_{l-1}))
H_l = H̃_l + MLP_l(LN_2(H̃_l))
Z   = LN_f(H_L) W_LM
```

It has pre-LN blocks, LayerNorm with bias (eps $10^{-5}$), a fused `c_attn`
projection with bias, an MLP of width $4D$ with tanh-approximated GELU, and the
GPT-2 initialization: $\mathcal{N}(0, 0.02)$ for weights, zero biases, and
$\mathcal{N}(0, 0.02/\sqrt{2L})$ for the residual projections `c_proj`.
The only deliberate deviation is that **the LM head is not tied to `wte`**.

`tests/test_gpt2.py` copies the weights into a port of nanoGPT and checks that
the logits match.

## Fair comparison

Always build the baseline with `GPT2Config.from_config(mhps_config)`, so that
every shared hyperparameter (`BaseLMConfig`) is copied. Both models use the
same code for LayerNorm, the learned position table, causal scaled dot-product
attention ($1/\sqrt{d}$), $W^O$ (`c_proj`), the MLP, dropout placement, `ln_f`,
the LM head, initialization, and the loss. They differ only in the MHPS design:

| | GPT-2 | MHPS |
|---|---|---|
| Token embedding | `wte` + `wpe`, into $H_0$ | $E^Q, E^K, E^V$ (or shared + MLPs), each $+$ `wpe`, into $\mathcal{P}_0$; $H_0=\mathbf{0}$ |
| Q, K, V | $\mathrm{LN}_1(H_{\ell-1})\,W^{\text{c\_attn}}_\ell$ | persistent streams updated by $\mathcal{T}_\ell$ |
| Attention input norm | one LayerNorm on $H$ | per-head LayerNorm on each of the Q, K, V streams |
| MHPS-L only | | per-head $W^O_{\ell,i}$ and MLP; $\mathcal{M}_\ell$ |

In MHPS-L, the per-head MLP width is $4d$, so the total number of MLP hidden
units equals the baseline's $4D$.

Without $\mathcal{T}$ (the identity placeholder), MHPS-G has exactly
$L(3D^2 - D)$ fewer non-embedding parameters than GPT-2: it drops `c_attn`
($3D^2 + 3D$) and `ln_1` ($2D$), and adds three stream LayerNorms ($6D$). A
transition such as T1 adds back $3D^2$ per layer: it reads $H$ through its own
`ln_1` and `c_attn`, exactly like GPT-2, so MHPS-G + T1 has only the $6D$ of
the stream LayerNorms more per layer. T2 adds $6Dk$ for the gate and T3 adds
$9N$ (static) or $9ND$ (dynamic). Run
`python scripts/count_params.py [--transition t1]` for the counts of every preset; there,
"non-embedding" excludes `wte`/`wpe`/$E^r$ but includes the untied LM head.

## Adding a transition or mixing function

Subclass the interface, register it under a name, and import the module in the
package `__init__.py` so that the registration runs:

```python
# src/mhps/transitions/residual_read.py
from mhps.transitions.base import Transition, register_transition
from mhps.state import AttentionStreams

@register_transition("residual_read")
class ResidualReadTransition(Transition):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        ...

    def forward(self, p_prev: AttentionStreams, h_prev) -> AttentionStreams:
        ...
```

Then select it with `MHPSConfig(transition="residual_read")`. Mixing functions
follow the same pattern with `Mixing` and `register_mixing`. Each interface
docstring states its shape contract. Implementations must also respect the
following constraints:

- **MHPS-L locality:** $\mathcal{T}_{\ell,i}$ may only read
  $\mathcal{P}_{\ell-1,i}$ and $H_{\ell-1,i}$, so $\mathcal{M}$ is the only
  cross-head pathway.
- **Parallelism:** all roles and heads within a layer depend only on layer
  $\ell-1$ and should be fused into batched GEMMs.
- **Causality:** token $t$ may only depend on tokens $\le t$.
- **Initialization:** linear weights get $\mathcal{N}(0, 0.02)$ automatically;
  name a projection `c_proj` only if it writes into the residual hidden stream.

The placeholders `identity` exist only to run and test the model; with them,
the attention streams never change across layers.

## Tests

```bash
pytest
# or, without pytest:
python tests/test_model.py
python tests/test_gpt2.py
python tests/test_cli.py
python tests/test_train.py
```

`test_model.py` covers all combinations of variant, init, and head count.
It checks output shapes, gradient flow to every parameter, causality, and that
MHPS-L heads interact only through $\mathcal{M}$. For T1-T3 it also checks
causality, parameter counts, that T3 equals T1 at initialization, and that
the T2 gate starts close to pass-through. `test_gpt2.py` checks the
baseline against nanoGPT, the GPT-2 initialization in both models, and that
the components shared with MHPS are identical, with a parameter difference
equal to exactly the MHPS design. `test_cli.py` checks that every argument
combination builds the intended model and that GPT-2 and MHPS built from the
same arguments share every common hyperparameter.
