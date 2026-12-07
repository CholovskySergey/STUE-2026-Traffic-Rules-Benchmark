#!/usr/bin/env bash
# Setup of the transformers pod (2026-11-08 final round, no volume): the bench venv (.venv, requirements.txt) for the
# paused benchmark rounds, a separate diffusers venv (/workspace/diff) for the Qwen-Image plates, and the models
# downloaded in parallel. Safe to rerun.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH" HF_XET_HIGH_PERFORMANCE=1
cd /workspace/stue/bench
command -v tmux >/dev/null || { apt-get update -qq && apt-get install -y -qq tmux >/dev/null; }
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
mkdir -p /workspace/logs
[ -x .venv/bin/python ] || uv venv .venv --python 3.12
.venv/bin/python -c "import huggingface_hub" 2>/dev/null || uv pip install --python .venv/bin/python "huggingface_hub[hf_xet]==2.3.0"
for r in ${*:-Qwen/Qwen-Image-2.1-Turbo Qwen/Qwen3-VL-32B-Instruct Qwen/Qwen2.5-VL-32B-Instruct}; do
    name=dl_$(echo "$r" | tr '/.' '__')
    tmux has-session -t "$name" 2>/dev/null || tmux new-session -d -s "$name" \
        ".venv/bin/hf download $r > /workspace/logs/$name.log 2>&1; echo DONE >> /workspace/logs/$name.log"
done
.venv/bin/python -c "import torch, transformers" 2>/dev/null || uv pip install --python .venv/bin/python -r requirements.txt \
    --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu128 > /workspace/logs/venv.log 2>&1
[ -x /workspace/diff/bin/python ] || uv venv /workspace/diff --python 3.12
/workspace/diff/bin/python -c "import diffusers" 2>/dev/null || uv pip install --python /workspace/diff/bin/python torch \
    diffusers transformers accelerate pillow numpy matplotlib scipy opencv-python-headless \
    --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu128 > /workspace/logs/diff.log 2>&1
.venv/bin/python -c "import torch, transformers; print('bench venv', torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))"
/workspace/diff/bin/python -c "import diffusers, torch; print('diff venv', diffusers.__version__, torch.__version__); from diffusers import QwenImage21Pipeline"
echo setup done
