#!/usr/bin/env bash
# Revision round tw1, part 2 on the 4 x H100 pod (2026-11-29): the remaining Table 2 models on the 160 twin clips, with
# the same conditions, prompt (u2), native formats and greedy decoding as run_rev.sh, so that every model of the main
# table is scored on the held-out pairs. All on vLLM (the 16-clip round ran these on the transformers harness).
# One GPU per lane, two models per lane; each model starts once its download (pod_setup_vllm.sh) has finished.
#   usage: bash run_rev_h100.sh   (in tmux; lanes log to /workspace/logs/h100_<gpu>.log; H100_DONE when all are done)
set -uo pipefail
cd /workspace/stue/bench
export PATH=/workspace/vllm/bin:$PATH HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 VLLM_WORKER_MULTIPROC_METHOD=spawn \
       VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_USE_DEEP_GEMM=0
PY=/workspace/vllm/bin/python
SETS="round:tw1:native:u2:transcript,bev_seq,pole_pole6:twins reason:tfacts"

lane() {  # lane <gpu> "<tag> [extra vllm_run args]" ...
    local gpu=$1; shift
    (
        for spec in "$@"; do
            tag=${spec%% *}
            repo=$($PY -c "import sys; from common import MODELS; print(MODELS[sys.argv[1]])" "$tag")
            log=/workspace/logs/dl_$(echo "$repo" | tr '/.' '__').log
            until grep -q DONE "$log" 2>/dev/null; do sleep 20; done
            CUDA_VISIBLE_DEVICES=$gpu $PY vllm_run.py --run tw1 --sets $SETS --tag $spec
        done
        echo LANE_DONE
    ) > /workspace/logs/h100_$gpu.log 2>&1 &
}

lane 0 "qwen25vl32b --max-model-len 24576 --gpu-util 0.92" "cosmosreason1_7b"
lane 1 "qwen25vl7b" "qwen25vl3b"
lane 2 "internvl3_8b" "internvl3_2b"
lane 3 "gemma4_e4b" "ministral3_8b"
wait
echo H100_DONE
