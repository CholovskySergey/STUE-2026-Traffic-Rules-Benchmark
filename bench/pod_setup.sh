#!/usr/bin/env bash
# Setup of the bench on a RunPod pod (runpod/pytorch image, bench in /workspace/stue/bench); safe to rerun after a
# pod restart, which wipes everything outside the /workspace volume. Python itself lives on the volume, so the venv
# survives restarts; tmux, uv, Claude Code and the Hugging Face cache are on the container disk and come back here
# (models re-download in pod_queue.sh).
set -euo pipefail
cd /workspace/stue/bench
export PATH="$HOME/.local/bin:$PATH" UV_PYTHON_INSTALL_DIR=/workspace/uv-python

command -v tmux >/dev/null || { apt-get update -qq && apt-get install -y -qq tmux >/dev/null; }
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
if ! .venv/bin/python -c "import torch, jupyterlab" 2>/dev/null; then
    uv venv --clear .venv --python 3.12
    uv pip install --python .venv/bin/python -r requirements.txt jupyterlab ipykernel ipywidgets \
        --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu128
fi
.venv/bin/python -c "import torch; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
.venv/bin/python -m ipykernel install --user --name stue-bench --display-name "stue bench (.venv)" >/dev/null

# Claude Code's login and settings live on the volume (copied there once), so a restart keeps the login
if [ -d /workspace/claude-home/.claude ] && [ ! -L ~/.claude ]; then
    rm -rf ~/.claude && ln -s /workspace/claude-home/.claude ~/.claude
    [ -f /workspace/claude-home/.claude.json ] && ln -sf /workspace/claude-home/.claude.json ~/.claude.json
fi
command -v claude >/dev/null || curl -fsSL https://claude.ai/install.sh | bash
grep -q 'local/bin' ~/.bashrc || echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc
echo "setup done"
