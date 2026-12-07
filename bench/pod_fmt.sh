#!/usr/bin/env bash
# Input-format round tw2 (H7-H10, results/revision/hypotheses.md, 2026-11-29) on a 4 x H100 pod: vLLM 0.33, the 14
# models at their tw1 snapshots (results/revision/model_revisions.txt, refs/main written), the 160 twin clips of
# seeds 5-9 with their pole6 frames and the heading-explicit drawing (render_variants "all"), then every model on
# T, F, FT, P, D in its native format (round tw2) and, where its card defines a native format, F in the uniform
# format (round tw2u). Three single-model lanes in parallel (32B models on two GPUs), then Q3-235B on all four.
#   usage: bash pod_fmt.sh > /workspace/logs/fmt.log 2>&1   (in tmux; FMT_DONE at the end)
#   needs /root/.hf_token for the gated Cosmos-Reason2-8B (removed after the downloads)
set -uo pipefail
cd /workspace/stue/bench
mkdir -p /workspace/logs
export PATH="$HOME/.local/bin:$PATH" HF_XET_HIGH_PERFORMANCE=1
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -x /workspace/vllm/bin/python ] || uv venv /workspace/vllm --python 3.12
uv pip install --python /workspace/vllm/bin/python "vllm==0.33.*" "huggingface_hub[hf_xet]" pillow matplotlib shapely numpy \
    > /workspace/logs/vllm_install.log 2>&1
export PATH=/workspace/vllm/bin:$PATH
echo "vllm $(python -c 'import vllm; print(vllm.__version__)')"
while read -r repo rev; do
    [ -n "$repo" ] || continue
    ( HF_TOKEN=$(cat /root/.hf_token 2>/dev/null) hf download "$repo" --revision "$rev" --exclude '*.pth' \
          > /workspace/logs/dl_$(echo "$repo" | tr '/.' '__').log 2>&1; echo "EXIT $?" >> /workspace/logs/dl_$(echo "$repo" | tr '/.' '__').log
      d=/root/.cache/huggingface/hub/models--$(echo "$repo" | sed 's#/#--#'); mkdir -p "$d/refs"; printf %s "$rev" > "$d/refs/main" ) &
done < results/revision/model_revisions.txt
python make_twin_clips.py --seeds 5 6 7 8 9 --pairs 2 --workers 96 > /workspace/logs/twins.log 2>&1
python render_pole.py --scenes scenes/twins --cams pole6 --workers 96 > /workspace/logs/pole6.log 2>&1
python render_variants.py --scenes scenes/twins --variants all --workers 96 > /workspace/logs/variants.log 2>&1
echo "twins $(ls -d scenes/twins/s[5-9]_* | wc -l) clips; md5 $(cat scenes/twins/*/meta.json scenes/twins/*/tracks.json scenes/twins/*/transcript_v1.txt | md5sum)"
echo "pole6 $(ls scenes/twins/*/pole_pole6/t12.png | wc -l); variants/all $(ls scenes/twins/*/variants/all/t12.png | wc -l)"
wait
rm -f /root/.hf_token
grep -L "EXIT 0" /workspace/logs/dl_*.log | sed 's/^/DOWNLOAD FAILED: /'
echo "downloads done"

export HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0 \
       VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_USE_DEEP_GEMM=0
NATIVE="round:tw2:native:u2:transcript,bev_seq,bev_seq_transcript,pole_pole6,bevv_all:twins"
UNIFORM="round:tw2u:plain:u2:bev_seq:twins"
HAS_NATIVE="qwen3vl2b qwen3vl8b qwen3vl32b qwen3vl235b cosmosreason1_7b cosmosreason2_8b gemma4_e4b ministral3_8b"
run() {  # run <gpus> <tag> [extra vllm_run args]
    local gpus=$1 tag=$2; shift 2
    local sets="$NATIVE"
    case " $HAS_NATIVE " in *" $tag "*) sets="$NATIVE $UNIFORM" ;; esac
    CUDA_VISIBLE_DEVICES=$gpus python vllm_run.py --tag "$tag" --sets $sets "$@" > /workspace/logs/fmt_$tag.log 2>&1
    echo "$(date -u +%H:%M) $tag: $(grep -E '^done|Error' /workspace/logs/fmt_$tag.log | tail -1)"
}
( run 0,1 qwen3vl32b --tp 2; run 0,1 qwen25vl32b --tp 2 ) &
( run 2 qwen3vl2b; run 2 cosmosreason2_8b; run 2 internvl3_2b; run 2 qwen25vl3b ) &
( run 3 qwen3vl8b; run 3 qwen36_27b --format qwen3_6_nothink --max-num-seqs 32 --max-model-len 24576; run 3 gemma4_e4b
  run 3 internvl3_8b; run 3 ministral3_8b; run 3 cosmosreason1_7b; run 3 qwen25vl7b ) &
wait
run 0,1,2,3 qwen3vl235b --tp 4
echo FMT_DONE
