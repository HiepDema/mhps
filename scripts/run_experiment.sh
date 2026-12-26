#!/usr/bin/env bash
# End-to-end experiment on a Linux GPU server: GPT-2 vs MHPS on FineWeb-Edu.
#
#   mkdir -p /path/to/mhps && cd /path/to/mhps
#   curl -fsSL https://raw.githubusercontent.com/HiepDema/mhps/main/scripts/run_experiment.sh -o run_experiment.sh
#   tmux new -s mhps 'bash run_experiment.sh'       # or: nohup bash run_experiment.sh > /dev/null 2>&1 &
#
# Where the repository goes (REPO_DIR), unless set explicitly:
#   * the checkout that contains this script, or the current directory if it is one;
#   * otherwise the current directory itself, if it holds nothing but this script and its logs;
#   * otherwise ./mhps.
# Data, runs, the virtualenv, and all caches (pip, Hugging Face, matplotlib)
# stay inside REPO_DIR, so nothing is written to $HOME.
#
# Steps (each one is skipped when already done, so after an interruption just
# run the script again):
#   1. clone (or update) the repository
#   2. create a virtualenv, install the requirements, check the GPU
#   3. run the test suite
#   4. download FineWeb-Edu, split it 70/20/10, and tokenize it
#   5. train GPT-2 and MHPS with identical training arguments (resuming from checkpoints)
#   6. compare the runs: tables in compare.txt, curves in compare.png
#
# Every setting below can be overridden from the environment, e.g.
#   TRAIN_TOKENS=200000000 MAX_STEPS=1500 bash run_experiment.sh   # shorter experiment
#   BATCH_SIZE=4 GRAD_ACCUM=32 bash run_experiment.sh               # GPU with less memory, same tokens/step
#   GPU_GPT2=0 GPU_MHPS=1 bash run_experiment.sh                    # both runs in parallel on two GPUs
#   GPU_GPT2=1 GPU_MHPS=1 PARALLEL=1 bash run_experiment.sh         # both runs in parallel on one GPU
#   RUN_GPT2=0 GPU_MHPS=5 MHPS_ARGS="..." bash run_experiment.sh    # one more MHPS run against a shared baseline
#   RUN_MHPS=0 GPU_GPT2=4 MODEL_ARGS="..." bash run_experiment.sh   # one more baseline against an existing MHPS run
#   MODEL_ARGS="--arch llama" GPT2_NAME=gpt2-mini-llama MHPS_NAME=gpt2-mini-mhps-distinct-t1-llama \
#     MHPS_ARGS="--init distinct --transition t1" COMPARE_NAME=compare-llama bash run_experiment.sh   # LLaMA-style pair
#   SETUP_VENV=0 bash run_experiment.sh                             # use the active (e.g. conda) environment
#   TORCH_INDEX_URL=https://download.pytorch.org/whl/cu118 bash run_experiment.sh   # older CUDA driver
set -euo pipefail

# --- Settings -----------------------------------------------------------------

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

stray_files() {  # stray_files DIR: entries other than this script and its logs
    find "$1" -mindepth 1 -maxdepth 1 ! -name run_experiment.sh ! -name 'run_experiment_*.log' ! -name .git | head -1
}

default_repo_dir() {
    local top
    for dir in "$SCRIPT_DIR" "$PWD"; do
        if top=$(git -C "$dir" rev-parse --show-toplevel 2> /dev/null) && [[ -f $top/train.py ]]; then
            echo "$top"
            return
        fi
    done
    if [[ -z $(stray_files "$PWD") ]]; then
        echo "$PWD"
    else
        echo "$PWD/mhps"
    fi
}

REPO_URL=${REPO_URL:-https://github.com/HiepDema/mhps.git}
REPO_DIR=${REPO_DIR:-$(default_repo_dir)}
REPO_DIR=$(mkdir -p "$REPO_DIR" && cd "$REPO_DIR" && pwd)  # absolute path
BRANCH=${BRANCH:-main}
CACHE_DIR=${CACHE_DIR:-$REPO_DIR/.cache}
PYTHON=${PYTHON:-python3}          # interpreter used to create the virtualenv
SETUP_VENV=${SETUP_VENV:-1}        # 0: install into and use the active Python environment
TORCH_INDEX_URL=${TORCH_INDEX_URL:-}  # e.g. https://download.pytorch.org/whl/cu118
RUN_TESTS=${RUN_TESTS:-1}
ALLOW_CPU=${ALLOW_CPU:-0}          # 1: do not stop when no GPU is visible

DATASET=${DATASET:-fineweb-edu}
TRAIN_TOKENS=${TRAIN_TOKENS:-1000000000}
SPLIT=${SPLIT:-"0.7 0.2 0.1"}
DATA_ROOT=${DATA_ROOT:-$REPO_DIR/data}
RUNS_DIR=${RUNS_DIR:-$REPO_DIR/runs}

PRESET=${PRESET:-gpt2-mini}
MHPS_ARGS=${MHPS_ARGS:-"--init mlp_based --transition t3 --t3-alpha dynamic"}
MODEL_ARGS=${MODEL_ARGS:-}         # extra model arguments for both runs, e.g. "--n-layers 4"
SEQ_LEN=${SEQ_LEN:-1024}
BATCH_SIZE=${BATCH_SIZE:-8}
GRAD_ACCUM=${GRAD_ACCUM:-16}
MAX_STEPS=${MAX_STEPS:-7500}
TRAIN_ARGS=${TRAIN_ARGS:-}         # extra training arguments for both runs, e.g. "--compile --lr 1e-3"
GPU_GPT2=${GPU_GPT2:-0}
GPU_MHPS=${GPU_MHPS:-0}
PARALLEL=${PARALLEL:-auto}         # auto: in parallel iff GPU_GPT2 != GPU_MHPS; 1: also on one GPU; 0: never
RUN_GPT2=${RUN_GPT2:-1}            # 0: train only the MHPS run (the baseline is trained by another invocation)
RUN_MHPS=${RUN_MHPS:-1}            # 0: train only the baseline (the MHPS run is trained by another invocation)
COMPARE_NAME=${COMPARE_NAME:-compare}  # writes $RUNS_DIR/$COMPARE_NAME.{txt,png}

LOG_FILE=${LOG_FILE:-$PWD/run_experiment_$(date +%Y%m%d_%H%M%S).log}

# Output goes through tee, so Python would otherwise buffer it in 8 KB blocks.
export PYTHONUNBUFFERED=1

# Keep every cache out of $HOME (which may be missing or read-only on a cluster).
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-$CACHE_DIR}
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$CACHE_DIR/pip}
export HF_HOME=${HF_HOME:-$CACHE_DIR/huggingface}
export MPLCONFIGDIR=${MPLCONFIGDIR:-$CACHE_DIR/matplotlib}
export TIKTOKEN_CACHE_DIR=${TIKTOKEN_CACHE_DIR:-$CACHE_DIR/tiktoken}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$CACHE_DIR/torchinductor}
export TRITON_HOME=${TRITON_HOME:-$CACHE_DIR}  # Triton (torch.compile) otherwise writes to ~/.triton
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$CACHE_DIR/triton}

# --- Helpers ------------------------------------------------------------------

exec > >(tee -a "$LOG_FILE") 2>&1
trap 'echo "[$(date "+%F %T")] FAILED at line $LINENO (log: $LOG_FILE)"' ERR

log() { echo "[$(date "+%F %T")] $*"; }
step() { echo; log "=== $* ==="; }
die() { log "ERROR: $*"; exit 1; }

# --- 1. Repository ------------------------------------------------------------

step "1/6 repository: $REPO_DIR"
if [[ -f $REPO_DIR/train.py ]] && git -C "$REPO_DIR" rev-parse -q --verify HEAD > /dev/null; then
    log "updating $REPO_DIR"
    git -C "$REPO_DIR" pull --ff-only origin "$BRANCH" || log "WARNING: git pull failed; using the existing checkout"
elif [[ -n $(stray_files "$REPO_DIR") ]]; then
    die "$REPO_DIR is not empty and not an mhps checkout; set REPO_DIR to an empty or new directory"
else
    # Empty, or only this script and its logs (or an interrupted clone): clone in
    # place, since git clone needs an empty directory.
    log "cloning $REPO_URL ($BRANCH) into $REPO_DIR"
    git -C "$REPO_DIR" init -q
    git -C "$REPO_DIR" remote add origin "$REPO_URL" 2> /dev/null || git -C "$REPO_DIR" remote set-url origin "$REPO_URL"
    git -C "$REPO_DIR" fetch -q origin "$BRANCH"
    git -C "$REPO_DIR" checkout -q -B "$BRANCH" --track "origin/$BRANCH"
fi
cd "$REPO_DIR"
mkdir -p "$CACHE_DIR"
log "caches in $CACHE_DIR"
log "commit $(git rev-parse --short HEAD): $(git log -1 --format=%s)"

# --- 2. Environment -----------------------------------------------------------

step "2/6 environment"
if [[ $SETUP_VENV == 1 ]]; then
    PY=$REPO_DIR/.venv/bin/python
    if ! "$PY" -m pip --version > /dev/null 2>&1; then
        rm -rf .venv
        if ! "$PYTHON" -m venv .venv; then
            # Debian/Ubuntu without python3-venv has no ensurepip (and installing it
            # needs sudo): create the venv without pip and bootstrap pip ourselves.
            log "venv without ensurepip; installing pip with get-pip.py"
            rm -rf .venv
            "$PYTHON" -m venv --without-pip .venv
            "$PY" -c 'import sys, urllib.request; urllib.request.urlretrieve("https://bootstrap.pypa.io/get-pip.py", sys.argv[1])' \
                "$CACHE_DIR/get-pip.py"
            "$PY" "$CACHE_DIR/get-pip.py" -q
        fi
    fi
    "$PY" -m pip install -q --upgrade pip
else
    PY=$(command -v "$PYTHON")
fi
"$PY" -c 'import sys; assert sys.version_info >= (3, 10), f"Python >= 3.10 required, found {sys.version}"'
if [[ -n $TORCH_INDEX_URL ]]; then
    "$PY" -m pip install -q torch --index-url "$TORCH_INDEX_URL"
fi
"$PY" -m pip install -q -r requirements.txt
log "python: $PY"

cuda_ok() { "$PY" -W ignore -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)' 2> /dev/null; }

# The default PyPI wheel targets the newest CUDA and may need a newer driver than
# the server has. In that case, reinstall torch from the PyTorch index with the
# newest CUDA build the driver supports ("CUDA Version" in nvidia-smi).
driver_cuda=$(nvidia-smi 2> /dev/null | sed -n 's/.*CUDA Version: *\([0-9]*\)\.\([0-9]*\).*/\1\2/p' | head -1 || true)
if [[ -z $TORCH_INDEX_URL && -n $driver_cuda ]] && ! cuda_ok; then
    log "torch $("$PY" -c 'import torch; print(torch.__version__)' 2> /dev/null) does not run on this driver (CUDA ${driver_cuda:0:-1}.${driver_cuda: -1}); trying matching builds"
    for tag in 132 130 129 128 126 124 121 118; do
        (( tag <= driver_cuda )) || continue
        log "installing torch from https://download.pytorch.org/whl/cu$tag"
        "$PY" -m pip uninstall -q -y torch
        if "$PY" -m pip install -q torch --index-url "https://download.pytorch.org/whl/cu$tag" && cuda_ok; then
            break
        fi
    done
fi

"$PY" -W ignore - <<'EOF' || true
import torch
print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  cuda:{i} {p.name}, {p.total_memory / 2**30:.0f} GB")
    print(f"  bf16 supported: {torch.cuda.is_bf16_supported()}")
EOF
if ! cuda_ok; then
    command -v nvidia-smi > /dev/null && nvidia-smi || true
    [[ $ALLOW_CPU == 1 ]] || die "no CUDA GPU visible to PyTorch; check the driver (nvidia-smi), set TORCH_INDEX_URL to a matching CUDA build, or ALLOW_CPU=1"
    log "WARNING: training on CPU"
fi

# torch.compile has Triton build a small C helper against Python.h. Servers
# without python3.X-dev lack it, so unpack libpython3.X-dev into the cache
# (apt-get download + dpkg -x, no root needed) and point gcc at it.
if [[ " $TRAIN_ARGS " == *" --compile "* ]]; then
    py_include=$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')
    if [[ ! -f $py_include/Python.h ]]; then
        py_ver=$("$PY" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
        py_arch=$("$PY" -c 'import sysconfig; print(sysconfig.get_config_var("MULTIARCH") or "")')
        pydev=$CACHE_DIR/pydev
        if [[ ! -f $pydev/usr/include/python$py_ver/Python.h ]]; then
            log "Python.h missing in $py_include; unpacking libpython$py_ver-dev into $pydev"
            mkdir -p "$pydev/deb"
            (cd "$pydev/deb" && apt-get download "libpython$py_ver-dev" && dpkg -x libpython"$py_ver"-dev_*.deb "$pydev") \
                || log "WARNING: could not unpack the Python headers; torch.compile will fail"
        fi
        export C_INCLUDE_PATH=$pydev/usr/include/python$py_ver:$pydev/usr/include/$py_arch/python$py_ver:$pydev/usr/include${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}
        log "torch.compile: Python headers from $pydev"
    fi
fi

# --- 3. Tests -----------------------------------------------------------------

step "3/6 tests"
if [[ $RUN_TESTS == 1 ]]; then
    "$PY" -m pytest -q tests
else
    log "skipped (RUN_TESTS=0)"
fi

# --- 4. Data ------------------------------------------------------------------

step "4/6 data: $DATASET, split $SPLIT"
DATA_DIR=$DATA_ROOT/$DATASET
mkdir -p "$DATA_ROOT"
if [[ -f $DATA_DIR/meta.json ]]; then
    log "already prepared: $DATA_DIR (delete it to rebuild)"
else
    # train + val + test, 2 bytes per token, plus 10% headroom
    read -r train_ratio _ <<< "$SPLIT"
    need_gb=$(awk -v t="$TRAIN_TOKENS" -v r="$train_ratio" -v s="$SPLIT" \
        'BEGIN { split(s, a, " "); tot = a[1] + a[2] + a[3]; printf "%d", t / (r / tot) * 2 * 1.1 / 2^30 + 1 }')
    free_gb=$(df -Pk "$DATA_ROOT" | awk 'NR == 2 { printf "%d", $4 / 2^20 }')
    log "needs ~${need_gb} GB, ${free_gb} GB free in $DATA_ROOT"
    (( free_gb >= need_gb )) || die "not enough disk space in $DATA_ROOT (set DATA_ROOT or TRAIN_TOKENS)"
    for attempt in 1 2 3; do
        # shellcheck disable=SC2086  # SPLIT is three separate numbers
        "$PY" scripts/prepare_data.py --dataset "$DATASET" --train-tokens "$TRAIN_TOKENS" \
            --split $SPLIT --out-dir "$DATA_ROOT" && break
        (( attempt < 3 )) || die "data preparation failed 3 times"
        log "data preparation failed (attempt $attempt/3); retrying in 60 s"
        sleep 60
    done
fi
cat "$DATA_DIR/meta.json"

# --- 5. Training --------------------------------------------------------------

step "5/6 training"
read -r -a model_extra <<< "$MODEL_ARGS"
read -r -a train_extra <<< "$TRAIN_ARGS"
read -r -a mhps_extra <<< "$MHPS_ARGS"
COMMON=(
    --preset "$PRESET" ${model_extra[@]+"${model_extra[@]}"}
    --data-dir "$DATA_DIR" --seq-len "$SEQ_LEN" --batch-size "$BATCH_SIZE"
    --grad-accum "$GRAD_ACCUM" --max-steps "$MAX_STEPS" ${train_extra[@]+"${train_extra[@]}"}
)
GPT2_NAME=${GPT2_NAME:-$PRESET-gpt2}
# "--init mlp_based --transition t3 --t3-alpha dynamic" -> "gpt2-mini-mhps-mlp_based-t3-dynamic"
MHPS_NAME=${MHPS_NAME:-$PRESET-mhps-$(echo "$MHPS_ARGS" | sed 's/--[a-z0-9-]*//g' | xargs | tr ' ' '-')}

train_run() {  # train_run NAME GPU TRAIN_PY_ARGS...
    local name=$1 gpu=$2
    shift 2
    local out=$RUNS_DIR/$name
    local resume=()
    if [[ -f $out/log.jsonl ]] && grep -q '"test_loss"' "$out/log.jsonl"; then
        log "$name: already finished (delete $out to retrain)"
        return 0
    elif [[ -f $out/ckpt.pt ]]; then
        log "$name: resuming from $out/ckpt.pt"
        resume=(--resume)
    elif [[ -e $out/log.jsonl ]]; then
        log "$name: incomplete run without checkpoint; moving it to $out.failed"
        rm -rf "$out.failed"
        mv "$out" "$out.failed"
    fi
    mkdir -p "$out"
    log "$name: training on GPU $gpu -> $out"
    CUDA_VISIBLE_DEVICES=$gpu "$PY" train.py "$@" --out-dir "$out" ${resume[@]+"${resume[@]}"} 2>&1 \
        | tee -a "$out/train.out"
}

GPT2_CMD=(--model gpt2 "${COMMON[@]}")
MHPS_CMD=(--model mhps ${mhps_extra[@]+"${mhps_extra[@]}"} "${COMMON[@]}")
if [[ $PARALLEL == auto ]]; then
    [[ $GPU_GPT2 != "$GPU_MHPS" ]] && PARALLEL=1 || PARALLEL=0
fi
if [[ $RUN_GPT2 == 0 && $RUN_MHPS == 0 ]]; then
    die "RUN_GPT2=0 and RUN_MHPS=0: nothing to train"
elif [[ $RUN_GPT2 == 0 ]]; then
    log "$GPT2_NAME: not trained here (RUN_GPT2=0)"
    train_run "$MHPS_NAME" "$GPU_MHPS" "${MHPS_CMD[@]}"
elif [[ $RUN_MHPS == 0 ]]; then
    log "$MHPS_NAME: not trained here (RUN_MHPS=0)"
    train_run "$GPT2_NAME" "$GPU_GPT2" "${GPT2_CMD[@]}"
elif [[ $PARALLEL == 1 ]]; then
    log "training both runs in parallel (GPU $GPU_GPT2 and GPU $GPU_MHPS)"
    train_run "$GPT2_NAME" "$GPU_GPT2" "${GPT2_CMD[@]}" &
    gpt2_pid=$!
    train_run "$MHPS_NAME" "$GPU_MHPS" "${MHPS_CMD[@]}" &
    mhps_pid=$!
    status=0
    wait "$gpt2_pid" || status=1
    wait "$mhps_pid" || status=1
    (( status == 0 )) || die "a training run failed; see $RUNS_DIR/*/train.out"
else
    train_run "$GPT2_NAME" "$GPU_GPT2" "${GPT2_CMD[@]}"
    train_run "$MHPS_NAME" "$GPU_MHPS" "${MHPS_CMD[@]}"
fi

# --- 6. Comparison ------------------------------------------------------------

step "6/6 comparison"
COMPARE_CMD=("$PY" scripts/compare_runs.py "$RUNS_DIR/$GPT2_NAME" "$RUNS_DIR/$MHPS_NAME"
    --plot "$RUNS_DIR/$COMPARE_NAME.png")
for name in "$GPT2_NAME" "$MHPS_NAME"; do
    if ! grep -qs '"test_loss"' "$RUNS_DIR/$name/log.jsonl"; then
        # Only possible with RUN_GPT2=0 or RUN_MHPS=0, while another invocation is still training that run.
        log "$name has not finished yet; compare later with:"
        log "  ${COMPARE_CMD[*]} | tee $RUNS_DIR/$COMPARE_NAME.txt"
        exit 0
    fi
done
"${COMPARE_CMD[@]}" | tee "$RUNS_DIR/$COMPARE_NAME.txt"

echo
log "done"
log "  tables:  $RUNS_DIR/$COMPARE_NAME.txt"
log "  curves:  $RUNS_DIR/$COMPARE_NAME.png"
log "  runs:    $RUNS_DIR/$GPT2_NAME, $RUNS_DIR/$MHPS_NAME (log.jsonl, run.json, ckpt.pt, train.out)"
log "  log:     $LOG_FILE"
