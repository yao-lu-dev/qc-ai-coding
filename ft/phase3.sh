#!/usr/bin/env bash
# Phase 3 jobs on the GPU pod. Every job skips outputs that already exist, so a job can simply be
# started again after an interruption.  Run in the background so an SSH disconnect does not kill it:
#   nohup bash ft/phase3.sh pilot > logs/pilot.log 2>&1 &
#
#   infer-pilot SIDE [N]          Qwen zero-shot on N items of the dev set (default 100): thinking length, speed, parse rate
#   pilot                         fold 0 child: train once (measures tokens/s), predict
#   train  SIDE VARIANT "SEEDS" "FOLDS" [POOL_N]   QLoRA adapters, e.g.  train child compact "0" "0 1 2 3 4"
#   ft     SIDE VARIANT "SEEDS" "FOLDS" [POOL_N]   predictions with those adapters (vLLM, no thinking)
#   zs     SIDE "RUNS" "FOLDS"                     condition 5: Qwen zero-shot, default thinking
#   knn    SIDE "RUNS" "FOLDS"                     condition 2 with Qwen (needs data/emb/qwen3-emb-0.6b_<side>.npz)
set -euo pipefail
cd "${QC_DIR:-/workspace/qc-ai-coding}"
mkdir -p logs
source remote/env.sh
TRAIN=".venv-train/bin/python"
VLLM=".venv-vllm/bin/python"
# A100 80GB: the official bf16 weights fit for both training (loaded in 4-bit) and vLLM inference
export QC_BASE=models/Qwen3.8-27B QC_INFER_BASE=${QC_INFER_BASE:-models/Qwen3.8-27B} TOKENIZERS_PARALLELISM=false
splits() { for f in $1; do printf "fold:%s " "$f"; done; }

job="${1:?job}"; shift
case "$job" in
  infer-pilot)
    $VLLM run_open.py --side "${1:-child}" --splits dev --cond zs --run 0 --limit "${2:-100}" --tag=-pilot
    ;;
  pilot)
    $TRAIN ft/train_qlora.py --side child --split fold:0 --variant "${1:-compact}" --seed 0
    $VLLM run_open.py --side child --splits fold:0 --cond ft --variant "${1:-compact}" --run 0 \
      --adapter-pattern "adapters/{side}__{split}__ft-${1:-compact}__s{run}"
    ;;
  train)
    side=$1 variant=$2 seeds=$3 folds=$4 pool=${5:-0}
    for s in $seeds; do for f in $folds; do
      $TRAIN ft/train_qlora.py --side "$side" --split "fold:$f" --variant "$variant" --seed "$s" --pool-n "$pool"
    done; done
    ;;
  ft)
    side=$1 variant=$2 seeds=$3 folds=$4 pool=${5:-0}
    cond="ft-$variant"; [[ "$pool" != 0 ]] && cond="$cond-pool${pool}d0"
    for s in $seeds; do
      $VLLM run_open.py --side "$side" --splits $(splits "$folds") --cond ft --variant "$variant" --run "$s" \
        --pool-n "$pool" --adapter-pattern "adapters/{side}__{split}__${cond}__s{run}"
    done
    ;;
  zs|knn)
    side=$1 runs=$2 folds=$3
    for r in $runs; do
      $VLLM run_open.py --side "$side" --splits $(splits "$folds") --cond "$job" --run "$r"
    done
    ;;
  *) echo "unknown job $job"; exit 1 ;;
esac
echo "JOB_DONE $job $*"
