#!/usr/bin/env bash
# Launches 8 LLaMA-style MHPS-L runs, one per GPU, each in its own detached tmux
# session, all compared against the medium-llama baseline (trained elsewhere).
#
#   bash scripts/sweep_mhpsl.sh                      # launch on GPUs 0-7
#   GPUS="0 1 2 3 4 5 6 7" bash scripts/sweep_mhpsl.sh
#   DRY_RUN=1 bash scripts/sweep_mhpsl.sh            # print the commands only
#   bash scripts/sweep_mhpsl.sh stop                 # kill every mhpsl-* tmux session and its training
#
# Fixed: MHPS-L, T1, init mlp_based (init 2), --arch llama (RMSNorm, SwiGLU,
# no biases, RoPE), D=2048, N=16, 24 layers, 131k tokens/step
# (batch 2 x accum 64), lr 3e-4 -> 3e-5.
# Varied: mixing M1-M4 x two initializations of the hidden stream:
#   A  H_0 = MLP_H(E[x])  (init 2 for H, Q, K, V)
#   B  H_0 = 0            (init 2 for Q, K, V)
# The FFN width (--ffn-mult) keeps the transformer body at ~300M parameters
# (medium-llama: 303.6M).
#
# Sessions start STAGGER seconds apart so that the scripts do not run git pull
# at the same time. Each session stays open when its run ends; output is also
# in runs/<name>/train.out and run_experiment_<name>.log.
set -euo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

if [[ ${1:-} == stop ]]; then
    for session in $(tmux ls -F '#{session_name}' 2> /dev/null | grep '^mhpsl-' || true); do
        tmux kill-session -t "$session" && echo "killed tmux session $session"
    done
    sleep 5
    pkill -f "train.py.*--variant local.*--out-dir $REPO_DIR/runs/medium-llama-" && echo "killed leftover training processes" || true
    exit 0
fi

read -r -a gpus <<< "${GPUS:-0 1 2 3 4 5 6 7}"
STAGGER=${STAGGER:-60}
DRY_RUN=${DRY_RUN:-0}

BASE="--variant local --init mlp_based --transition t1 --d-model 2048 --n-heads 16"
RUNS=(  # mixing  init  ffn-mult
    "m1 A 19" "m1 B 20"
    "m2 A 19" "m2 B 20"
    "m3 A 19" "m3 B 20"
    "m4 A 11" "m4 B 12"
)
if (( ${#gpus[@]} < ${#RUNS[@]} )); then
    echo "need ${#RUNS[@]} GPUs in GPUS, got ${#gpus[@]}: ${gpus[*]}" >&2
    exit 1
fi

for i in "${!RUNS[@]}"; do
    read -r mixing init ffn <<< "${RUNS[$i]}"
    if [[ $init == A ]]; then
        init_args="--h0 mlp"
        init_tag=init2-HQKV-H0mlp
    else
        init_args=""
        init_tag=init2-QKV-H0zero
    fi
    M=$(echo "$mixing" | tr a-z A-Z)
    name=medium-llama-RoPE-MHPSL-T1-$M-$init_tag-D2048-ffn$ffn
    session=mhpsl-$M-$init
    gpu=${gpus[$i]}
    delay=$((i * STAGGER))
    cmd="sleep $delay; cd '$REPO_DIR' && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True RUN_TESTS=0 RUN_GPT2=0"
    cmd+=" PRESET=gpt2-medium BATCH_SIZE=2 GRAD_ACCUM=64 GPU_MHPS=$gpu MODEL_ARGS='--arch llama'"
    cmd+=" MHPS_ARGS='$BASE $init_args --mixing $mixing --ffn-mult $ffn' TRAIN_ARGS='--lr 3e-4 --min-lr 3e-5'"
    cmd+=" GPT2_NAME=medium-llama MHPS_NAME=$name COMPARE_NAME=compare-$name"
    cmd+=" LOG_FILE='$REPO_DIR/run_experiment_$name.log' bash scripts/run_experiment.sh; exec bash"

    printf 'GPU %s  tmux %-12s  start +%4ss  runs/%s\n' "$gpu" "$session" "$delay" "$name"
    if [[ $DRY_RUN == 1 ]]; then
        echo "    $cmd"
    elif tmux has-session -t "$session" 2> /dev/null; then
        echo "    skipped: tmux session $session already exists (bash scripts/sweep_mhpsl.sh stop)"
    else
        env -u TMUX tmux new-session -d -s "$session" "$cmd"
    fi
done
