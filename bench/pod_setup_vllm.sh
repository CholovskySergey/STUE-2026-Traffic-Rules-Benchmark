#!/usr/bin/env bash
# Setup of a vLLM pod (2026-11-08 final round): tmux, uv, a vLLM venv in /workspace/vllm, and the models of the final
# round downloaded in parallel into the Hugging Face cache (container disk). Safe to rerun.
#   usage: bash pod_setup_vllm.sh [repo ...]   (default: the list below)
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH" HF_XET_HIGH_PERFORMANCE=1
command -v tmux >/dev/null || { apt-get update -qq && apt-get install -y -qq tmux >/dev/null; }
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
REPOS=${*:-"Qwen/Qwen3-VL-235B-A22B-Instruct-FP8 Qwen/Qwen3.6-27B Qwen/Qwen3-VL-32B-Instruct Qwen/Qwen3-VL-32B-Thinking Qwen/Qwen3-VL-8B-Thinking Qwen/Qwen3-VL-8B-Instruct"}
if [ ! -x /workspace/vllm/bin/python ]; then
    uv venv /workspace/vllm --python 3.12
fi
/workspace/vllm/bin/python -c "import huggingface_hub" 2>/dev/null || uv pip install --python /workspace/vllm/bin/python "huggingface_hub[hf_xet]"
mkdir -p /workspace/logs
for r in $REPOS; do
    name=dl_$(echo "$r" | tr '/.' '__')
    tmux has-session -t "$name" 2>/dev/null || tmux new-session -d -s "$name" \
        "/workspace/vllm/bin/hf download $r --exclude '*.pth' > /workspace/logs/$name.log 2>&1; echo DONE >> /workspace/logs/$name.log"
done
# VLLM_SPEC pins the engine (revision round 2026-11-29: the 0.33 series of the final round); falls back to the latest
/workspace/vllm/bin/python -c "import vllm" 2>/dev/null || uv pip install --python /workspace/vllm/bin/python "${VLLM_SPEC:-vllm}" pillow matplotlib shapely numpy > /workspace/logs/vllm_install.log 2>&1 \
    || uv pip install --python /workspace/vllm/bin/python vllm pillow matplotlib shapely numpy >> /workspace/logs/vllm_install.log 2>&1
/workspace/vllm/bin/python -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__, torch.cuda.device_count(), 'GPUs')"
