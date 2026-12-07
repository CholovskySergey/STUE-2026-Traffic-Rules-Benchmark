#!/usr/bin/env bash
# Final round on the 4-GPU vLLM pod (2026-11-08). Phase 1: three lanes side by side; phase 2: Qwen3-VL-235B on all
# four GPUs once phase 1 has finished and its download is complete. Rows already answered are skipped, so rerunning
# a lane (e.g. after the photo-real frames arrive) only asks what is missing.
#   usage: bash run_final_b.sh phase1 | phase2 | photo
set -uo pipefail
cd /workspace/stue/bench
PY=/workspace/vllm/bin/python
# tmux sessions take the tmux server's environment, so the settings go into each lane's command
ENVS="PATH=/workspace/vllm/bin:$PATH HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_USE_DEEP_GEMM=0"
CONDS=transcript,bev_seq,bev_seq_transcript,bev_seq_896,bev_seq_transcript_896,blind
PROBES="reason:facts,flip,car3,ctl final:aug,cx"
ROUNDS="round:uni1:plain:u0,u2,u7:$CONDS round:nat1:native:u0,u2,u7:$CONDS"
lane() {  # lane <name> <gpus> <command...>
    local name=$1 gpus=$2; shift 2
    tmux has-session -t "$name" 2>/dev/null && { echo "$name already runs"; return; }
    tmux new-session -d -s "$name" "export CUDA_VISIBLE_DEVICES=$gpus $ENVS; $* 2>&1 | tee -a /workspace/logs/$name.log; echo LANE_DONE >> /workspace/logs/$name.log"
}
case "${1:-}" in
  phase1)
    lane l_think32 0,1 "$PY vllm_run.py --tag qwen3vl32b_think --tp 2 --sets $PROBES $ROUNDS"
    lane l_q36 2 "$PY vllm_run.py --tag qwen36_27b --tp 1 --max-model-len 32768 --max-num-seqs 32 --sets $ROUNDS $PROBES"
    lane l_small 3 "$PY vllm_run.py --tag qwen3vl8b_think --tp 1 --sets $PROBES $ROUNDS; \
                    $PY vllm_run.py --tag qwen3vl8b --tp 1 --run fin1 --sets final:aug,cx round:blind1:plain:u0,u2,u7:blind; \
                    $PY vllm_run.py --tag qwen3vl32b --tp 1 --max-model-len 24576 --sets final:aug,cx round:blind1:plain:u0,u2,u7:blind"
    ;;
  phase2)
    lane l_235 0,1,2,3 "$PY vllm_run.py --tag qwen3vl235b --tp 4 --sets $PROBES $ROUNDS"
    ;;
  phase3)  # after the 235B: the Instruct models of the bench on the new tests (short answers, fast)
    lane l_i32 0,1 "$PY vllm_run.py --tag qwen3vl32b --tp 2 --sets final:aug,cx round:blind1:plain:u0,u2,u7:blind"
    lane l_i8 2 "$PY vllm_run.py --tag qwen3vl8b --tp 1 --max-model-len 24576 --sets final:aug,cx round:blind1:plain:u0,u2,u7:blind;                  $PY vllm_run.py --tag qwen3vl8b_think --card-sampling --chunk 48 --max-model-len 16384 --sets reason:facts,flip"
    lane l_t32 3 "$PY vllm_run.py --tag qwen3vl32b_think --card-sampling --chunk 48 --max-model-len 16384 --gpu-util 0.93 --sets reason:facts,flip"
    ;;
  photo)  # only the photo-real aug jobs are still missing for the models that already ran
    lane l_photo235 0,1,2,3 "$PY vllm_run.py --tag qwen3vl235b --tp 4 --sets final:aug"
    ;;
  *) echo "usage: bash run_final_b.sh phase1|phase2|phase3|photo"; exit 1 ;;
esac
tmux ls
