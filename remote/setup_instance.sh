#!/usr/bin/env bash
# One-time setup on the GPU pod (idempotent; re-running skips what is done). Everything goes to the
# network volume (/workspace), so a new pod next time finds the venvs and models already there:
#   cd /workspace/qc-ai-coding && nohup bash remote/setup_instance.sh > logs/setup.log 2>&1 &
# Two virtual environments because vLLM pins its own torch/transformers:
#   .venv-train  transformers + peft + bitsandbytes + fla kernels  (ft/train_qlora.py)
#   .venv-vllm   vLLM                                              (run_open.py)
set -euo pipefail
cd "${QC_DIR:-/workspace/qc-ai-coding}"
mkdir -p logs models
source remote/env.sh
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/workspace/.uv-bin sh; }
COMMON="pandas openpyxl python-docx scikit-learn numpy rapidfuzz huggingface_hub[cli] hf_transfer"

if [[ ! -x .venv-train/bin/python ]]; then
  uv venv -p 3.12 .venv-train
  uv pip install -p .venv-train/bin/python torch "transformers==5.24.0" "peft==0.22.0" bitsandbytes accelerate $COMMON
  # fast kernels for the Gated-DeltaNet layers (without them transformers falls back to slow PyTorch code)
  uv pip install -p .venv-train/bin/python flash-linear-attention || echo "WARN: flash-linear-attention not installed"
  uv pip install -p .venv-train/bin/python --no-build-isolation causal-conv1d || echo "WARN: causal-conv1d not installed"
fi
if [[ ! -x .venv-vllm/bin/python ]]; then
  uv venv -p 3.12 .venv-vllm
  uv pip install -p .venv-vllm/bin/python "vllm==0.34.0" $COMMON
fi

export HF_HUB_ENABLE_HF_TRANSFER=1
# official bf16 weights (~56 GB): QLoRA training (loaded in 4-bit) and vLLM inference on the A100 80GB.
# On a 48 GB card set QC_FP8=1 to also fetch the official FP8 checkpoint for inference.
[[ -f models/Qwen3.8-27B/config.json ]] || .venv-train/bin/hf download Qwen/Qwen3.8-27B --local-dir models/Qwen3.8-27B
if [[ "${QC_FP8:-0}" == 1 && ! -f models/Qwen3.8-27B-FP8/config.json ]]; then
  .venv-train/bin/hf download Qwen/Qwen3.8-27B-FP8 --local-dir models/Qwen3.8-27B-FP8
fi
for m in $(ls models); do
  echo "$m revision: $(cat models/$m/.cache/huggingface/download/config.json.metadata 2>/dev/null | head -1)"
done

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
.venv-train/bin/python -c "import torch,transformers,peft;print('train env', torch.__version__, transformers.__version__, peft.__version__, torch.cuda.is_available())"
.venv-train/bin/python -c "import fla; print('fla ok')" || true
.venv-vllm/bin/python -c "import vllm;print('vllm', vllm.__version__)"
df -h /workspace | tail -1
echo SETUP_DONE
