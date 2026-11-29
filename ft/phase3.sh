#!/usr/bin/env bash
# Phase 3 jobs on the GPU pod. Every job skips outputs that already exist, so a job can simply be
# started again after an interruption.  Run in the background so an SSH disconnect does not kill it:
#   nohup bash ft/phase3.sh pilot > logs/pilot.log 2>&1 &
#
#   infer-pilot SIDE [N]          Qwen zero-shot on N items of the dev set (default 100): thinking length, speed, parse rate
#   pilot                         fold 0 child: train once (measures tokens/s), predict
#   train  SIDE "SEEDS" ["FOLDS"] ["POOL_NS"]      QLoRA adapters (no codebook in the prompt), e.g. train child "0 1 2"
#   ft     SIDE "SEEDS" ["FOLDS"] ["POOL_NS"]      predictions with those adapters (vLLM, no thinking)
#   main / de                                       (superseded 2026-11-29) 5-fold version / data efficiency
#   holdout ["SEEDS"] ["SIDES"]                     condition 4 main run (decided 2026-11-29): full codebook minus the
#                                                   example source tags, train on 16 families, predict folds 3+4.
#                                                   Per seed, per side: train -> predict, so child results come first.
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
ALL="0 1 2 3 4"
case "$job" in
  infer-pilot)
    $VLLM run_open.py --side "${1:-child}" --splits dev --cond zs --run 0 --limit "${2:-100}" --tag=-pilot
    ;;
  pilot)            # child fold 0, seed 0, no codebook in the prompt: speed, memory, agreement
    $TRAIN ft/train_qlora.py --side child --splits fold:0 --variant none --seeds 0
    $VLLM run_open.py --side child --splits fold:0 --cond ft --variant none --run 0 \
      --adapter-pattern "adapters/{side}__{split}__ft-none__s{run}"
    ;;
  diag)             # 2026-11-23: why did the no-codebook adapter reach only 35%? seen-data check + two prompt variants
    $VLLM run_open.py --side child --splits dev --cond ft --variant none --run 0 --allow-seen --tag=-seen \
      --adapter-pattern "adapters/child__fold0__ft-none__s{run}"
    for v in named compact; do
      $TRAIN ft/train_qlora.py --side child --splits fold:0 --variant $v --seeds 0 --batch-size 8 --grad-accum 2
      $VLLM run_open.py --side child --splits fold:0 --cond ft --variant $v --run 0 \
        --adapter-pattern "adapters/{side}__{split}__ft-${v}__s{run}"
    done
    ;;
  train)            # train SIDE "SEEDS" "FOLDS" ["POOL_NS"]   (variant: none)
    side=$1 seeds=$2 folds=${3:-$ALL} pools=${4:-0}
    $TRAIN ft/train_qlora.py --side "$side" --splits $(splits "$folds") --variant none --seeds $seeds --pool-ns $pools
    ;;
  ft)               # ft SIDE "SEEDS" "FOLDS" ["POOL_NS"]: predictions with those adapters (vLLM, no thinking)
    side=$1 seeds=$2 folds=${3:-$ALL} pools=${4:-0}
    for p in $pools; do for s in $seeds; do
      cond="ft-none"; [[ "$p" != 0 ]] && cond="$cond-pool${p}d0"
      $VLLM run_open.py --side "$side" --splits $(splits "$folds") --cond ft --variant none --run "$s" \
        --pool-n "$p" --adapter-pattern "adapters/{side}__{split}__${cond}__s{run}"
    done; done
    ;;
  main)             # condition 4 main result: both sides, 5 folds, 3 seeds -> train, then predict
    for side in child parent; do bash "$0" train "$side" "0 1 2" "$ALL" 0; done
    for side in child parent; do bash "$0" ft "$side" "0 1 2" "$ALL" 0; done
    ;;
  de)               # data efficiency: 2 / 4 / 8 training families, seed 0
    for side in child parent; do bash "$0" train "$side" "0" "$ALL" "2 4 8"; done
    for side in child parent; do bash "$0" ft "$side" "0" "$ALL" "2 4 8"; done
    ;;
  holdout)          # holdout "0" ; holdout "1" ; holdout "0" child
    seeds=${1:-0} sides=${2:-"child parent"}
    for s in $seeds; do for side in $sides; do
      # ~6-10k tokens per example: 2 per micro-batch x 8 accumulation steps = effective batch 16 as before
      $TRAIN ft/train_qlora.py --side "$side" --splits holdout --variant full-nosrc --seeds "$s" \
        --batch-size 2 --grad-accum 8 --max-len 12288
      $VLLM run_open.py --side "$side" --splits fold:3 fold:4 --cond ft --variant full-nosrc --run "$s" \
        --adapter-pattern "adapters/{side}__holdout__ft-full-nosrc__s{run}"
    done; done
    ;;
  zs|knn)
    side=$1 runs=$2 folds=${3:-$ALL}
    for r in $runs; do
      $VLLM run_open.py --side "$side" --splits $(splits "$folds") --cond "$job" --run "$r"
    done
    ;;
  *) echo "unknown job $job"; exit 1 ;;
esac
echo "JOB_DONE $job $*"
