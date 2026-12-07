#!/usr/bin/env bash
# Final round, long-reasoning models on a single A100 (2026-11-08): the Thinking models on the text diagnostics, then
# Qwen3.6-27B (thinks by default) on its paused benchmark rounds and the text diagnostics. Smaller chunks, so results
# are written often; rows already answered are skipped.
#   usage: bash run_tail.sh   (in tmux)
set -uo pipefail
cd /workspace/stue/bench
export PATH=/workspace/vllm/bin:$PATH HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 VLLM_WORKER_MULTIPROC_METHOD=spawn \
       VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_USE_DEEP_GEMM=0
PY=/workspace/vllm/bin/python
CONDS=transcript,bev_seq,bev_seq_transcript,bev_seq_896,bev_seq_transcript_896,blind
$PY vllm_run.py --tag qwen36_27b --card-sampling --chunk 48 --max-model-len 24576 --max-num-seqs 32 \
    --sets round:nat1:native:u0,u2,u7:$CONDS reason:facts,flip round:uni1:plain:u0,u2,u7:$CONDS final:cx
echo TAIL_DONE
