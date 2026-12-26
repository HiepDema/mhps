#!/usr/bin/env bash
# Launches 8 LLaMA-style MHPS-L runs, one per GPU, each in its own detached tmux
# session, all compared against the medium-llama baseline (trained elsewhere).
#
#   bash scripts/sweep_mhpsl.sh                      # GPUs 0-7
#   GPUS="0 1 2 3 4 5 6 7" bash scripts/sweep_mhpsl.sh
#   DRY_RUN=1 bash scripts/sweep_mhpsl.sh            # print the commands only
#
# Fixed: MHPS-L, T1, init mlp_based (init 2), RMSNorm + SwiGLU + no biases,
# learned position table instead of RoPE, D=2048, N=16, 24 layers,
# 131k tokens/step (batch 2 x accum 64), lr 3e-4 -> 3e-5.
# Varied: mixing M1-M4 x two stream initializations:
#   A  init 2 for H, Q, K, V (H_0 = MLP_H(E[x]));  position embedding only in H_0
#   B  init 2 for Q, K, V    (H_0 = 0);            position embedding only in V_0
# The FFN width (--ffn-mult) keeps the transformer body at ~300M parameters
# (medium-llama: 303.6M).
#
# Sessions start STAGGER seconds apart so that the scripts do not run git pull
# at the same time. Each session stays open when its run ends; output is also
# in runs/<name>/train.out and run_experiment_<name>.log.
set -euo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
read -r -a gpus <<< "${GPUS:-0 1 2 3 4 5 6 7}"
STAGGER=${STAGGER:-60}
DRY_RUN=${DRY_RUN:-0}

BASE="--variant local --init mlp_based --transition t1 --d-model 2048 --n-heads 16 --pos-emb learned"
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
        init_args="--h0 mlp --pos-targets h"
        init_tag=init2-HQKV-PEonlyH
    else
        init_args="--pos-targets v"
        init_tag=init2-QKV-H0zero-PEonlyV
    fi
    M=$(echo "$mixing" | tr a-z A-Z)
    name=medium-llama-learnedPE-MHPSL-T1-$M-$init_tag-D2048-ffn$ffn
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
        echo "    skipped: tmux session $session already exists"
    else
        env -u TMUX tmux new-session -d -s "$session" "$cmd"
    fi
done
