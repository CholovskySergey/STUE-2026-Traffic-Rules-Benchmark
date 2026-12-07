#!/usr/bin/env bash
# Elevation sweep, part b (2026-11-29): Q3.6-27B, Q3-32B and Q3-8B were not on the H100 pod when run_rev_el.sh started
# (they ran on the A100 pods). Download them at the snapshots of results/revision/model_revisions.txt (with refs/main,
# so the offline loader finds them), wait for run_rev_el.sh's 235B part (EL_DONE), then run their three lanes.
#   usage: bash run_rev_el_b.sh   (in tmux; EL_B_DONE at the end)
set -uo pipefail
cd /workspace/stue/bench
export PATH=/workspace/vllm/bin:$PATH PYTHONIOENCODING=utf-8 HF_XET_HIGH_PERFORMANCE=1
for spec in Qwen/Qwen3.6-27B@1cda14dd71a3f47115850eb790f416f165da1cb5 \
            Qwen/Qwen3-VL-32B-Instruct@0cfaf48183f594c314753d30a4c4974bc75f3ccb \
            Qwen/Qwen3-VL-8B-Instruct@0c351dd01ed87e9c1b53cbc748cba10e6187ff3b; do
    repo=${spec%@*}; rev=${spec#*@}
    ( hf download "$repo" --revision "$rev" --exclude '*.pth' > /workspace/logs/dl_el_$(echo "$repo" | tr '/.' '__').log 2>&1
      d=/root/.cache/huggingface/hub/models--$(echo "$repo" | sed 's#/#--#'); mkdir -p "$d/refs"; printf %s "$rev" > "$d/refs/main" ) &
done
wait
echo downloads done
until grep -q EL_DONE /workspace/logs/el.log; do sleep 20; done
export HF_HUB_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN \
       VLLM_USE_DEEP_GEMM=0
PY=/workspace/vllm/bin/python
SETS="round:tw1:native:u2:pole_el15,pole_el30,pole_el45,pole_el60,pole_el75:twins"
CUDA_VISIBLE_DEVICES=0 $PY vllm_run.py --tag qwen36_27b --run tw1 --format qwen3_6_nothink --max-num-seqs 32 \
    --max-model-len 24576 --sets $SETS > /workspace/logs/el_q36.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY vllm_run.py --tag qwen3vl32b --run tw1 --max-model-len 24576 --gpu-util 0.92 --sets $SETS \
    > /workspace/logs/el_q32.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY vllm_run.py --tag qwen3vl8b --run tw1 --sets $SETS > /workspace/logs/el_q8.log 2>&1 &
wait
echo EL_B_DONE
