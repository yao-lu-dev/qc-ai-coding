#!/usr/bin/env bash
# Everyday instance control (run on the Mac from the repo root):
#   bash aws/ctl.sh status            state, uptime, this month's EC2 hours so far
#   bash aws/ctl.sh ssh [cmd...]      interactive shell, or run one command on the instance
#   bash aws/ctl.sh push              copy code + data (not models/runs) to the instance
#   bash aws/ctl.sh pull              copy runs/, adapters/ (without weights of the base), logs/ back
#   bash aws/ctl.sh stop              stop (disk and downloaded models kept; ~$0.08/GB-month for the disk)
#   bash aws/ctl.sh terminate         delete the instance and its disk
set -euo pipefail
cd "$(dirname "$0")/.."
source aws/config.sh
cmd="${1:-status}"; shift || true
ID=$(qc_instance_id)
need() { [[ "$ID" != "None" && -n "$ID" ]] || { echo "no instance; run: bash aws/launch.sh"; exit 1; }; }

case "$cmd" in
  status)
    if [[ "$ID" == "None" || -z "$ID" ]]; then echo "no instance"; exit 0; fi
    aws ec2 describe-instances --instance-ids "$ID" \
      --query 'Reservations[0].Instances[0].[InstanceId,InstanceType,State.Name,LaunchTime,PublicDnsName]' --output text
    ;;
  ssh)
    need; HOST=$(qc_host)
    if [[ $# -gt 0 ]]; then ssh "${QC_SSH_OPTS[@]}" "$QC_USER@$HOST" "$@"; else ssh "${QC_SSH_OPTS[@]}" "$QC_USER@$HOST"; fi
    ;;
  push)
    need; HOST=$(qc_host)
    rsync -az -e "ssh ${QC_SSH_OPTS[*]}" \
      --exclude .git --exclude .aws-local --exclude models --exclude runs --exclude 'runs_*' --exclude 'adapters*' \
      --exclude cache --exclude logs --exclude __pycache__ --exclude data/raw \
      ./ "$QC_USER@$HOST:$QC_REMOTE_DIR/"
    ;;
  pull)
    need; HOST=$(qc_host)
    rsync -az -e "ssh ${QC_SSH_OPTS[*]}" \
      --include 'runs/***' --include 'adapters/***' --include 'logs/***' --exclude '*' \
      "$QC_USER@$HOST:$QC_REMOTE_DIR/" ./
    ;;
  stop)
    need; aws ec2 stop-instances --instance-ids "$ID" --query 'StoppingInstances[0].CurrentState.Name' --output text ;;
  terminate)
    need; aws ec2 terminate-instances --instance-ids "$ID" --query 'TerminatingInstances[0].CurrentState.Name' --output text ;;
  *) echo "unknown command: $cmd"; exit 1 ;;
esac
