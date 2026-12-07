#!/usr/bin/env bash
# Revision round tw1 (2026-11-29): the held-out twin pairs of make_twin_clips.py (scenes/twins), prompt u2 (rule text,
# universal wording), native input formats, greedy decoding; the plan is results/revision/hypotheses.md.
#   usage: bash run_rev.sh r1|r2|r3|big (in tmux; rows already answered are skipped, so a rerun only adds what is missing)
#   CONDS: the round's conditions (default transcript,bev_seq,pole_pole6: pole6 is the camera chosen on the tuner
#          page; the first runs of r1/r2 had transcript,bev_seq only, before the camera was chosen)
# While a lane runs this file, replace it only with a new file (tar, sed -i, cp to a temp name + mv), never write into
# it in place: bash reads a running script from disk as it goes, and keeps reading the old file if it was replaced.
set -uo pipefail
cd /workspace/stue/bench
export PATH=/workspace/vllm/bin:$PATH HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 VLLM_WORKER_MULTIPROC_METHOD=spawn \
       VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_USE_DEEP_GEMM=0
PY=/workspace/vllm/bin/python
CONDS=${CONDS:-transcript,bev_seq,pole_pole6}
SETS="round:tw1:native:u2:$CONDS:twins reason:tfacts"
case "${1:-}" in
  r1) $PY vllm_run.py --tag qwen3vl8b --run tw1 --sets $SETS
      $PY vllm_run.py --tag qwen3vl2b --run tw1 --sets $SETS ;;
  r3) $PY vllm_run.py --tag cosmosreason2_8b --run tw1 --sets $SETS ;;  # domain fine-tune of Qwen3-VL-8B (gated)
  # Qwen3-VL-32B on one A100 80 GB: 62 GB of weights leave KV cache for about 24.8k tokens, not the default 32k
  r2) $PY vllm_run.py --tag qwen3vl32b --run tw1 --max-model-len 24576 --gpu-util 0.92 --sets $SETS
      $PY vllm_run.py --tag qwen36_27b --run tw1 --format qwen3_6_nothink --max-num-seqs 32 --max-model-len 24576 \
          --sets $SETS ;;
  # Qwen3-VL-235B-A22B (FP8) on 4 x H100, as in the final round
  big) $PY vllm_run.py --tag qwen3vl235b --tp 4 --run tw1 --sets $SETS ;;
  *) echo "usage: bash run_rev.sh r1|r2|r3|big"; exit 2 ;;
esac
echo REV_DONE
