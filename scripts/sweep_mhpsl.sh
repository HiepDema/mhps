#!/usr/bin/env bash
# Launches 8 LLaMA-style MHPS-L runs, one per GPU, each in its own detached tmux
# session, all compared against the medium-llama baseline (trained elsewhere).
#
#   bash scripts/sweep_mhpsl.sh [init2]              # set init2 on GPUs 0-7 (tmux mhpsl-M*-A, mhpsl-M*-B)
#   bash scripts/sweep_mhpsl.sh init1                # set init1 on GPUs 0-7 (tmux mhpsl-M*-C, mhpsl-M*-D)
#   GPUS="0 1 2 3 4 5 6 7" bash scripts/sweep_mhpsl.sh init1
#   DRY_RUN=1 bash scripts/sweep_mhpsl.sh init1      # print the commands only
#   BATCH_SIZE=4 GRAD_ACCUM=32 bash scripts/sweep_mhpsl.sh init2   # other micro-batch, same 131k tokens/step
#   MAX_STEPS=3000 BATCH_SIZE=4 bash scripts/sweep_mhpsl.sh init2  # shorter runs (names end in -steps3000,
#                                                    # compared against the baseline runs/medium-llama-steps3000)
#   TRAIN_EXTRA=--compile bash scripts/sweep_mhpsl.sh init2      # extra train.py arguments (run names unchanged)
#   ONLY=M1-A GPUS=4 bash scripts/sweep_mhpsl.sh init2            # only some runs (e.g. on another node)
#   bash scripts/sweep_mhpsl.sh stop [init1|init2]   # kill the tmux sessions and training of a set (default: both)
#
# Fixed: MHPS-L, T1, --arch llama (RMSNorm, SwiGLU, no biases, RoPE), D=2048,
# N=16, 24 layers, 131k tokens/step, lr 3e-4 -> 3e-5. Varied: mixing M1-M4 x
#   set init2 (init mlp_based, batch 2 x accum 64):
#     A  H_0 = MLP_H(E[x])   (init 2 for H, Q, K, V)
#     B  H_0 = 0             (init 2 for Q, K, V)
#   set init1 (init distinct, batch 1 x accum 128, to fit next to set init2):
#     C  H_0 = 0             (init 1 for Q, K, V)
#     D  H_0 = E^H[x]        (init 1 for H, Q, K, V: a fourth embedding table)
# The FFN width (--ffn-mult) keeps the transformer body at ~300M parameters
# (medium-llama: 303.6M).
#
# Runs with a checkpoint resume from it, so a set can be stopped and launched
# again, e.g. with a larger micro-batch (progress since the last checkpoint,
# saved every 250 steps, is lost).
#
# Sessions start STAGGER seconds apart so that the scripts do not run git pull
# at the same time. Each session stays open when its run ends; output is also
# in runs/<name>/train.out and run_experiment_<name>.log.
set -euo pipefail

REPO_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

if [[ ${1:-} == stop ]]; then
    case ${2:-all} in
        init2) suffix='[AB]'; tag=init2 ;;
        init1) suffix='[CD]'; tag=init1 ;;
        all) suffix='[ABCD]'; tag='init[12]' ;;
        *) echo "usage: $0 stop [init1|init2]" >&2; exit 1 ;;
    esac
    for session in $(tmux ls -F '#{session_name}' 2> /dev/null | grep -E "^mhpsl-M[1-4]-$suffix\$" || true); do
        tmux kill-session -t "$session" && echo "killed tmux session $session"
    done
    # A process holding ~40 GB takes a while to exit; wait until the GPUs are free.
    pattern="train.py.*--out-dir $REPO_DIR/runs/medium-llama-RoPE-MHPSL-T1-M[1-4]-$tag-"
    for _ in $(seq 24); do
        pgrep -f "$pattern" > /dev/null || break
        pkill -f "$pattern" || true
        sleep 5
    done
    if pgrep -f "$pattern" > /dev/null; then
        pkill -9 -f "$pattern" || true
        sleep 5
    fi
    pgrep -af "$pattern" || echo "all training processes of the set have exited"
    exit 0
fi

SET=${1:-init2}
case $SET in
    init2)
        INIT=mlp_based DEFAULT_BATCH=2
        RUNS=("m1 A 19" "m1 B 20" "m2 A 19" "m2 B 20" "m3 A 19" "m3 B 20" "m4 A 11" "m4 B 12")  # mixing init ffn-mult
        ;;
    init1)
        INIT=distinct DEFAULT_BATCH=1
        RUNS=("m1 C 22" "m1 D 22" "m2 C 22" "m2 D 22" "m3 C 22" "m3 D 22" "m4 C 14" "m4 D 14")
        ;;
    *)
        echo "usage: $0 [init2|init1|stop [init1|init2]]" >&2
        exit 1
        ;;
esac

# ONLY="M1-A M3-B" launches only these runs; GPUS then lists one GPU per selected
# run. Use it on another node, where the tmux and process checks of this script
# cannot see the runs that are already training on the first node.
ONLY=${ONLY:-}
if [[ -n $ONLY ]]; then
    selected=()
    for run in "${RUNS[@]}"; do
        read -r mixing init _ <<< "$run"
        [[ " $ONLY " == *" $(echo "$mixing" | tr a-z A-Z)-$init "* ]] && selected+=("$run")
    done
    if (( ${#selected[@]} == 0 )); then
        echo "ONLY='$ONLY' matches no run of set $SET (names like M1-A, M4-B)" >&2
        exit 1
    fi
    RUNS=("${selected[@]}")
fi

MAX_STEPS=${MAX_STEPS:-7500}
TRAIN_EXTRA=${TRAIN_EXTRA:-}
BATCH_SIZE=${BATCH_SIZE:-$DEFAULT_BATCH}
GRAD_ACCUM=${GRAD_ACCUM:-$((128 / BATCH_SIZE))}
if (( BATCH_SIZE * GRAD_ACCUM != 128 )); then
    echo "BATCH_SIZE x GRAD_ACCUM must be 128 (131k tokens/step, like every other medium run)" >&2
    exit 1
fi
read -r -a gpus <<< "${GPUS:-0 1 2 3 4 5 6 7}"
STAGGER=${STAGGER:-60}
DRY_RUN=${DRY_RUN:-0}
if (( ${#gpus[@]} < ${#RUNS[@]} )); then
    echo "need ${#RUNS[@]} GPUs in GPUS, got ${#gpus[@]}: ${gpus[*]}" >&2
    exit 1
fi
BASE="--variant local --init $INIT --transition t1 --d-model 2048 --n-heads 16"
# Another step budget means another LR schedule: such runs get their own names
# (never resuming a 7500-step checkpoint) and their own baseline.
STEPS_TAG="" BASELINE=medium-llama
if (( MAX_STEPS != 7500 )); then
    STEPS_TAG=-steps$MAX_STEPS BASELINE=medium-llama-steps$MAX_STEPS
fi

for i in "${!RUNS[@]}"; do
    read -r mixing init ffn <<< "${RUNS[$i]}"
    case $init in
        A) init_args="--h0 mlp" init_tag=init2-HQKV-H0mlp ;;
        B) init_args="" init_tag=init2-QKV-H0zero ;;
        C) init_args="" init_tag=init1-QKV-H0zero ;;
        D) init_args="--h0 embed" init_tag=init1-HQKV-H0embed ;;
    esac
    M=$(echo "$mixing" | tr a-z A-Z)
    name=medium-llama-RoPE-MHPSL-T1-$M-$init_tag-D2048-ffn$ffn$STEPS_TAG
    session=mhpsl-$M-$init
    gpu=${gpus[$i]}
    delay=$((i * STAGGER))
    cmd="sleep $delay; cd '$REPO_DIR' && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True RUN_TESTS=0 RUN_GPT2=0"
    cmd+=" PRESET=gpt2-medium MAX_STEPS=$MAX_STEPS BATCH_SIZE=$BATCH_SIZE GRAD_ACCUM=$GRAD_ACCUM GPU_MHPS=$gpu MODEL_ARGS='--arch llama'"
    cmd+=" MHPS_ARGS='$BASE $init_args --mixing $mixing --ffn-mult $ffn' TRAIN_ARGS='--lr 3e-4 --min-lr 3e-5 $TRAIN_EXTRA'"
    cmd+=" GPT2_NAME=$BASELINE MHPS_NAME=$name COMPARE_NAME=compare-$name"
    cmd+=" LOG_FILE='$REPO_DIR/run_experiment_$name.log' bash scripts/run_experiment.sh; exec bash"

    printf 'GPU %s  tmux %-12s  start +%4ss  runs/%s\n' "$gpu" "$session" "$delay" "$name"
    if [[ $DRY_RUN == 1 ]]; then
        echo "    $cmd"
    elif pgrep -f "train.py.*--out-dir $REPO_DIR/runs/$name( |\$)" > /dev/null; then
        echo "    skipped: a training process of this run is still alive or exiting; wait and run again"
    elif tmux has-session -t "$session" 2> /dev/null; then
        echo "    skipped: tmux session $session already exists (bash scripts/sweep_mhpsl.sh stop $SET)"
    else
        env -u TMUX tmux new-session -d -s "$session" "$cmd"
    fi
done
