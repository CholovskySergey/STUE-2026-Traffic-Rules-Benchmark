#!/usr/bin/env bash
# Elevation sweep of the revision round (H6, 2026-11-29) on the 4 x H100 pod: the twin clips seen from el15..el75
# (render_pole.py), frames only, prompt u2, native formats, greedy; run tw1 (rows add conditions pole_el<deg>).
# Three single-GPU lanes, then Qwen3-VL-235B on all four GPUs.
#   usage: bash run_rev_el.sh   (in tmux; logs /workspace/logs/el_<lane>.log; EL_DONE at the end)
set -uo pipefail
cd /workspace/stue/bench
export PATH=/workspace/vllm/bin:$PATH HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 VLLM_WORKER_MULTIPROC_METHOD=spawn \
       VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_USE_DEEP_GEMM=0
PY=/workspace/vllm/bin/python
CAMS="el15 el30 el45 el60 el75"
$PY render_pole.py --scenes scenes/twins --cams $CAMS --workers 96 > /workspace/logs/el_render.log 2>&1
echo "rendered $(ls scenes/twins/*/pole_el75/t12.png | wc -l) clips; md5 $(cat scenes/twins/*/pole_el*/*.png | md5sum)"
SETS="round:tw1:native:u2:pole_el15,pole_el30,pole_el45,pole_el60,pole_el75:twins"
CUDA_VISIBLE_DEVICES=0 $PY vllm_run.py --tag qwen36_27b --run tw1 --format qwen3_6_nothink --max-num-seqs 32 \
    --max-model-len 24576 --sets $SETS > /workspace/logs/el_q36.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY vllm_run.py --tag qwen3vl32b --run tw1 --max-model-len 24576 --gpu-util 0.92 --sets $SETS \
    > /workspace/logs/el_q32.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY vllm_run.py --tag qwen3vl8b --run tw1 --sets $SETS > /workspace/logs/el_q8.log 2>&1 &
wait
$PY vllm_run.py --tag qwen3vl235b --tp 4 --run tw1 --sets $SETS > /workspace/logs/el_235.log 2>&1
echo EL_DONE
