#!/usr/bin/env bash
# Revision round tw1 on the 4 x H100 pod (2026-11-29): vLLM 0.33 + Qwen3-VL-235B-A22B-Instruct-FP8, the twin clips and
# their pole6 frames generated here (the printed checksums must match the A100 pods'), then run_rev.sh big.
#   usage: bash pod_big_rev.sh > /workspace/logs/big.log 2>&1   (in tmux)
set -uo pipefail
cd /workspace/stue/bench
VLLM_SPEC="vllm==0.33.*" bash pod_setup_vllm.sh Qwen/Qwen3-VL-235B-A22B-Instruct-FP8
until grep -q DONE /workspace/logs/dl_Qwen_Qwen3-VL-235B-A22B-Instruct-FP8.log; do sleep 30; done
/workspace/vllm/bin/python make_twin_clips.py --seeds 0 1 2 3 4 --pairs 2 --workers 64
/workspace/vllm/bin/python render_pole.py --scenes scenes/twins --cams pole6 --workers 64
echo "twins $(cat scenes/twins/*/meta.json scenes/twins/*/tracks.json scenes/twins/*/transcript_v1.txt | md5sum)"
echo "pole6 $(cat scenes/twins/*/pole_pole6/*.png | md5sum)"
bash run_rev.sh big
echo BIG_DONE
