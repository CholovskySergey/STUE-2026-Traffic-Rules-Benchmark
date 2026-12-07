#!/usr/bin/env bash
# Download each model in turn and queue its rounds as soon as its download is done, so the server (which runs
# offline) never meets a model that is not cached, while later downloads overlap with earlier rounds. Each model
# gets the uniform-format round and, if its model card gives it a format of its own (prompts.NATIVE), the native
# round right after, so that it is loaded only once.
# usage: bash pod_queue.sh uni1 nat1 qwen25vl7b cosmosreason1_7b ...      (tags from common.MODELS, in run order)
set -uo pipefail
cd "$(dirname "$0")"
uniform=$1
native=$2
shift 2
for tag in "$@"; do
    model=$(.venv/bin/python -c "from common import MODELS; print(MODELS['$tag'])")
    echo "== $(date -Is) downloading $model"
    .venv/bin/python download_model.py "$model" || { echo "download of $model failed, skipped"; continue; }
    tokens=2048
    sdp=mem_efficient
    case $tag in
        cosmos*) tokens=3072; sdp=no_cudnn ;;  # long reasoning; cuDNN attention failed on Cosmos frame batches
        qwen36*) tokens=${QWEN36_TOKENS:-4096} ;;  # thinks before answering by default
    esac
    # a native round takes its token limit from the model's format (prompts.FORMATS)
    queue() {
        .venv/bin/python run_round.py "$1" --models "$tag" --quant bf16 --prompts u0 u2 u7 \
            --conditions transcript bev_seq bev_seq_transcript bev_video bev_seq_896 bev_seq_transcript_896 bev_video_896 \
            --max-new-tokens "$tokens" --sdp "$sdp" --style "$2" --no-wait
    }
    queue "$uniform" plain
    if .venv/bin/python -c "from prompts import NATIVE; exit('$tag' not in NATIVE)"; then
        queue "$native" native
    fi
done
echo "== $(date -Is) all downloads done"
