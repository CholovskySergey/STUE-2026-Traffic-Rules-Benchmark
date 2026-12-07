#!/usr/bin/env bash
# Start the pod's long-running tmux sessions (after pod_setup.sh); sessions that already run are left alone.
#   serve   - serve.py, one model loaded, works through queue/
#   queue   - pod_queue.sh: downloads each model and then queues its rounds (uni1, and nat1 if it has a native format)
#   jupyter - JupyterLab on port 8888, token in /workspace/jupyter_token
#   viewer  - serve_viewer.py, the scenario page on port 8080
#   claude  - Claude Code chat "STUE RunPod" with Remote Control (pod_chats.sh starts the other chats)
# usage: bash pod_start.sh [model tags to download and queue; default: common.MODELS in order, minus DEFERRED]
set -uo pipefail
cd /workspace/stue/bench
export PATH="$HOME/.local/bin:$PATH"
start() { tmux has-session -t "$1" 2>/dev/null || tmux new-session -d -s "$1" -x 200 -y 50 "$2"; }

until=$(date -d "+40 hours" +%Y-%m-%dT%H:%M)
tags=${*:-$(.venv/bin/python -c "from common import DEFERRED, MODELS; print(*[t for t in MODELS if t not in DEFERRED])")}
[ -s /workspace/jupyter_token ] || openssl rand -hex 24 > /workspace/jupyter_token

start serve "HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 .venv/bin/python serve.py --until $until --idle-minutes 240 >> results/server.log 2>&1"
start queue "HF_XET_HIGH_PERFORMANCE=1 bash pod_queue.sh uni1 nat1 $tags 2>&1 | tee -a results/pod_queue.log; exec bash"
start jupyter ".venv/bin/jupyter lab --no-browser --allow-root --ip 0.0.0.0 --port 8888 --ServerApp.root_dir=/workspace/stue \
    --IdentityProvider.token=$(cat /workspace/jupyter_token) --ServerApp.allow_origin='*' > /workspace/jupyter.log 2>&1"
start viewer ".venv/bin/python serve_viewer.py --port 8080 >> results/viewer.log 2>&1"
start claude "cd /workspace/stue && claude --remote-control 'STUE RunPod'; exec bash"
tmux ls
