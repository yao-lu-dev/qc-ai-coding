#!/usr/bin/env bash
# Start remote/idle_guard.sh once (called over ssh by runpod/launch.sh and runpod/ctl.sh guard).
# Kept as its own script so that the pgrep check does not match the caller's command line.
cd "$(dirname "$0")/.." && mkdir -p logs
if pgrep -f "remote/idle_guard.sh" >/dev/null; then echo "idle guard already running"; exit 0; fi
nohup bash remote/idle_guard.sh "${1:-30}" > logs/idle_guard.log 2>&1 &
sleep 1; pgrep -f "remote/idle_guard.sh" >/dev/null && echo "idle guard started (${1:-30} min)" || echo "idle guard FAILED to start"
