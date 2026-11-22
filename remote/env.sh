# Sourced by the remote scripts: keep every cache and tool on the network volume (/workspace),
# so they survive when the pod is deleted.
export PATH="/workspace/.uv-bin:$HOME/.local/bin:$PATH"
export UV_CACHE_DIR=/workspace/.cache/uv
export UV_PYTHON_INSTALL_DIR=/workspace/.uv-python
export HF_HOME=/workspace/.cache/huggingface
export HF_HUB_ENABLE_HF_TRANSFER=1
export PIP_CACHE_DIR=/workspace/.cache/pip
export VLLM_CACHE_ROOT=/workspace/.cache/vllm
export TRITON_CACHE_DIR=/workspace/.cache/triton
