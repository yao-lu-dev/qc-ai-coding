#!/usr/bin/env bash
# Everyday pod control (run on the Mac from the repo root):
#   bash runpod/ctl.sh status           pod and network volume
#   bash runpod/ctl.sh ssh [cmd...]     shell on the pod, or run one command
#   bash runpod/ctl.sh push             code + data/ (not models/runs/adapters) -> /workspace/qc-ai-coding
#   bash runpod/ctl.sh pull             runs/, logs/, adapter configs + train logs -> this Mac
#   bash runpod/ctl.sh guard            (re)start the idle guard on the pod
#   bash runpod/ctl.sh stop             stop the pod (GPU billing stops; the volume keeps everything)
#   bash runpod/ctl.sh delete           delete the pod (the network volume and its files stay)
#   bash runpod/ctl.sh cost             billing history of pods and the volume
set -euo pipefail
cd "$(dirname "$0")/.."
source runpod/config.sh
cmd="${1:-status}"; shift || true
ID=$(qc_pod_id)
need() { [[ -n "$ID" ]] || { echo "no pod; run: bash runpod/launch.sh"; exit 1; }; }

case "$cmd" in
  status)
    if [[ -n "$ID" ]]; then
      runpodctl pod get "$ID" | python3 -c 'import json,sys; d=json.load(sys.stdin); print({k: d.get(k) for k in ("id","name","runtimeStatus","desiredStatus","costPerHr","lastStartedAt")})'
    else echo "no pod"; fi
    runpodctl network-volume list | python3 -c 'import json,sys; [print("volume", {k: v.get(k) for k in ("id","name","size","dataCenterId")}) for v in json.load(sys.stdin)]'
    ;;
  ssh)  need; qc_ssh "$ID" "$@" ;;
  push)
    need
    COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata -czf - --exclude .git --exclude '._*' --exclude .DS_Store --exclude .runpod-local --exclude models --exclude runs --exclude 'runs_*' \
        --exclude 'adapters*' --exclude cache --exclude logs --exclude __pycache__ --exclude data/raw --exclude '.venv*' . \
      | qc_ssh "$ID" "mkdir -p $QC_REMOTE && tar --no-same-owner --warning=no-unknown-keyword -xzf - -C $QC_REMOTE && find $QC_REMOTE -name '._*' -delete && echo pushed to $QC_REMOTE"
    ;;
  pull)
    need
    qc_ssh "$ID" "cd $QC_REMOTE && tar czf - runs logs \$(ls -d adapters/*/ 2>/dev/null | sed 's|\$|adapter_config.json|') \$(ls adapters/*/train_log.json 2>/dev/null) 2>/dev/null" | tar xzf -
    echo "pulled runs/, logs/, adapter configs and train logs (adapter weights stay on the volume)"
    ;;
  guard)
    need; qc_ssh "$ID" "mkdir -p $QC_REMOTE/logs; pgrep -f "[i]dle_guard.sh" >/dev/null && echo already running || (nohup bash $QC_REMOTE/remote/idle_guard.sh $QC_IDLE_MIN > $QC_REMOTE/logs/idle_guard.log 2>&1 & echo started)" ;;
  stop)   need; runpodctl pod stop "$ID" >/dev/null && echo "stopped $ID" ;;
  delete) need; runpodctl pod delete "$ID" >/dev/null && echo "deleted $ID (network volume kept)" ;;
  cost)   runpodctl billing pods; runpodctl billing network-volume ;;
  *) echo "unknown command: $cmd"; exit 1 ;;
esac
