#!/usr/bin/env bash
# Runs on the pod: stop the pod when none of our jobs has run for N minutes (default 30), so a forgotten
# pod does not keep billing. Uses the pod-scoped RUNPOD_API_KEY / RUNPOD_POD_ID that RunPod sets in every pod.
# Create /workspace/KEEP_ALIVE to pause the guard.
LIMIT=${1:-30}
# ssh sessions do not inherit the pod's environment; RunPod writes it here
set -a; [ -f /etc/rp_environment ] && . /etc/rp_environment; set +a
idle=0
while true; do
  if pgrep -f "train_qlora|run_open|phase3|hf download|uv pip|setup_instance|embed.py" >/dev/null || [ -f /workspace/KEEP_ALIVE ]; then
    idle=0
  else
    idle=$((idle + 1))
  fi
  if [ "$idle" -ge "$LIMIT" ]; then
    echo "$(date) idle ${idle} min -> stopping pod $RUNPOD_POD_ID"
    runpodctl stop pod "$RUNPOD_POD_ID" || runpodctl pod stop "$RUNPOD_POD_ID"   # 1.x in the image / 3.x syntax
    idle=0
  fi
  sleep 60
done
