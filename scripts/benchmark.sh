#!/usr/bin/env bash
# Efficiency benchmark: trains each model for a few steps on the same GPU, one
# after the other, with the same micro-batch and torch.compile, then prints the
# compare_runs.py tables (step time, throughput, TFLOP/s, peak memory,
# inference latency). The losses of these short runs are meaningless.
#
#   GPU=5 bash scripts/benchmark.sh                  # LLaMA, MHPS-G distinct T1, distinct T2
#   GPU=5 BATCH_SIZE=4 bash scripts/benchmark.sh     # if the largest model runs out of memory
#   GPU=5 NO_COMPILE=1 bash scripts/benchmark.sh     # eager mode
#   GPU=5 OUT_ROOT=/tmp/bench bash scripts/benchmark.sh   # as a user who cannot write to the checkout
#
# The GPU must be idle: another process on it slows every model down by an
# unknown amount. Runs go to $RUNS_DIR/bench-<model>-b<batch>[-eager] (checkpoints
# are deleted) and the tables to $RUNS_DIR/compare-bench-b<batch>[-eager].txt.
# With OUT_ROOT, runs and compile caches go to $OUT_ROOT/runs and $OUT_ROOT/cache.
set -euo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$REPO_DIR"
PY=$REPO_DIR/.venv/bin/python
OUT_ROOT=${OUT_ROOT:-}
RUNS_DIR=${OUT_ROOT:+$OUT_ROOT/runs}
RUNS_DIR=${RUNS_DIR:-runs}
CACHE_DIR=${OUT_ROOT:+$OUT_ROOT/cache}
CACHE_DIR=${CACHE_DIR:-$REPO_DIR/.cache}
mkdir -p "$RUNS_DIR" "$CACHE_DIR"

GPU=${GPU:-0}
BATCH_SIZE=${BATCH_SIZE:-8}
GRAD_ACCUM=${GRAD_ACCUM:-4}
STEPS=${STEPS:-60}
NO_COMPILE=${NO_COMPILE:-0}
COMMON="--preset gpt2-medium --arch llama"
MODELS=(
    "llama|--model gpt2"
    "distinct-t1|--model mhps --init distinct --transition t1"
    "distinct-t2|--model mhps --init distinct --transition t2"
)

export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$GPU
# Same cache locations as run_experiment.sh, which also provides the Python headers
# that torch.compile needs on servers without python3.X-dev.
export XDG_CACHE_HOME=$CACHE_DIR TORCHINDUCTOR_CACHE_DIR=$CACHE_DIR/torchinductor
export TRITON_HOME=$CACHE_DIR TRITON_CACHE_DIR=$CACHE_DIR/triton
compile_args=--compile suffix=""
if [[ $NO_COMPILE == 1 ]]; then
    compile_args="" suffix=-eager
else
    py_ver=$("$PY" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
    py_arch=$("$PY" -c 'import sysconfig; print(sysconfig.get_config_var("MULTIARCH") or "")')
    pydev=$REPO_DIR/.cache/pydev/usr/include  # unpacked by run_experiment.sh; only read here
    if [[ -f $pydev/python$py_ver/Python.h ]]; then
        export C_INCLUDE_PATH=$pydev/python$py_ver:$pydev/$py_arch/python$py_ver:$pydev${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}
    fi
fi

others=$(nvidia-smi -i "$GPU" --query-compute-apps=pid,used_memory --format=csv,noheader 2> /dev/null || true)
if [[ -n $others ]]; then
    echo "WARNING: GPU $GPU is not idle, so the timings will not be comparable:"
    echo "$others"
fi

dirs=()
for entry in "${MODELS[@]}"; do
    name=${entry%%|*} model_args=${entry#*|}
    out=$RUNS_DIR/bench-$name-b$BATCH_SIZE$suffix
    rm -rf "$out"
    echo "=== $name on GPU $GPU: micro-batch $BATCH_SIZE x $GRAD_ACCUM, $STEPS steps -> $out"
    # Evaluate (and benchmark inference) only at the first and the last step.
    if "$PY" train.py --out-dir "$out" $COMMON $model_args $compile_args \
        --batch-size "$BATCH_SIZE" --grad-accum "$GRAD_ACCUM" --max-steps "$STEPS" \
        --warmup-steps 10 --lr 3e-4 --min-lr 3e-5 --eval-interval 1000000 --eval-iters 2 --test-iters 1; then
        dirs+=("$out")
    else
        echo "FAILED: $name (out of memory? try a smaller BATCH_SIZE for every model)"
    fi
    rm -f "$out/ckpt.pt"
done

if (( ${#dirs[@]} > 0 )); then
    "$PY" scripts/compare_runs.py "${dirs[@]}" | tee "$RUNS_DIR/compare-bench-b$BATCH_SIZE$suffix.txt"
fi
