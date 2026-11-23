#!/usr/bin/env bash
# Start a GPU pod with the shared network volume mounted at /workspace (created on first use).
#   bash runpod/launch.sh
# Everything that must survive (code, data, venvs, models, runs, adapters) lives on the volume, so a pod
# can be deleted after each working session and a new one started next time.
set -euo pipefail
cd "$(dirname "$0")/.."
source runpod/config.sh

[[ -f "$QC_SSH_KEY.pub" ]] || { echo "missing $QC_SSH_KEY.pub (run runpodctl doctor once)"; exit 1; }

NV=$(qc_volume_id)
if [[ -z "$NV" ]]; then
  echo "creating network volume $QC_NAME (${QC_VOLUME_GB} GB, $QC_DC)"
  runpodctl network-volume create --name "$QC_NAME" --size "$QC_VOLUME_GB" --data-center-id "$QC_DC" >/dev/null
  NV=$(qc_volume_id)
fi
echo "network volume: $NV"

ID=$(qc_pod_id)
if [[ -n "$ID" ]]; then
  STATE=$(runpodctl pod get "$ID" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("runtimeStatus") or d.get("desiredStatus"))')
  echo "existing pod $ID ($STATE)"
  if [[ "$STATE" != "running" ]]; then
    runpodctl pod start "$ID" >/dev/null || { echo "could not restart pod $ID (GPU taken?). Delete it and launch again: bash runpod/ctl.sh delete"; exit 1; }
  fi
else
  ENV=$(python3 -c 'import json,sys; print(json.dumps({"PUBLIC_KEY": open(sys.argv[1]).read().strip(), "QC_IDLE_MIN": sys.argv[2]}))' \
        "$QC_SSH_KEY.pub" "$QC_IDLE_MIN")
  for GPU in "$QC_GPU" "$QC_GPU_FALLBACK"; do
    echo "creating pod: $GPU, $QC_CLOUD, $QC_DC"
    if runpodctl pod create --name "$QC_NAME" --gpu-id "$GPU" --gpu-count 1 --cloud-type "$QC_CLOUD" \
        --data-center-ids "$QC_DC" --image "$QC_IMAGE" --container-disk-in-gb "$QC_CONTAINER_GB" \
        --network-volume-id "$NV" --ports "22/tcp" --env "$ENV" --wait --wait-timeout 20m > "$QC_LOCAL/pod.json" 2>&1; then
      break
    fi
    cat "$QC_LOCAL/pod.json"; echo
  done
  ID=$(qc_pod_id)
  [[ -n "$ID" ]] || { echo "no pod could be created"; exit 1; }
fi

for i in $(seq 1 30); do qc_ssh "$ID" true 2>/dev/null && break; sleep 10; done
qc_ssh "$ID" "mkdir -p $QC_REMOTE/logs && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && df -h /workspace | tail -1"
# idle guard: stops the pod when none of our jobs has run for QC_IDLE_MIN minutes
qc_ssh "$ID" "test -f $QC_REMOTE/remote/idle_guard.sh && (pgrep -f "[i]dle_guard.sh" >/dev/null || nohup bash $QC_REMOTE/remote/idle_guard.sh $QC_IDLE_MIN > $QC_REMOTE/logs/idle_guard.log 2>&1 &) ; true"
read -r IP PORT < <(qc_ssh_target "$ID")
echo "pod $ID ready:  ssh -i $QC_SSH_KEY -p $PORT root@$IP"
