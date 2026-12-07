#!/usr/bin/env bash
# H2b (2026-11-29, results/revision/hypotheses.md): confirmatory replication of the Facts -> + Sides step for
# Gemma-4-E4B and Q2.5-32B on 160 new twin clips (seeds 5-9). One A100 80 GB: vLLM 0.33, the two models at the tw1
# snapshots (refs/main written, so the offline loader finds them), the clips, then each model's facts ladder (run tw2).
#   usage: bash pod_h2b.sh > /workspace/logs/h2b.log 2>&1   (in tmux; H2B_DONE at the end)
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
for spec in google/gemma-4-E4B-it@4ecc2ba63bcac23ba4a767fc87025b1450f84c9c \
            Qwen/Qwen2.5-VL-32B-Instruct@7cfb30d71a1f4f49a57592323337a4a4727301da; do
    repo=${spec%@*}; rev=${spec#*@}
    ( hf download "$repo" --revision "$rev" --exclude '*.pth' > /workspace/logs/dl_$(echo "$repo" | tr '/.' '__').log 2>&1
      d=/root/.cache/huggingface/hub/models--$(echo "$repo" | sed 's#/#--#'); mkdir -p "$d/refs"; printf %s "$rev" > "$d/refs/main" ) &
done
python make_twin_clips.py --seeds 5 6 7 8 9 --pairs 2 --workers 64 > /workspace/logs/twins_h2b.log 2>&1
echo "twins $(ls -d scenes/twins/s[5-9]_* | wc -l) clips; md5 $(cat scenes/twins/*/meta.json scenes/twins/*/tracks.json scenes/twins/*/transcript_v1.txt | md5sum)"
wait
echo "downloads done"
export HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0 \
       VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_USE_DEEP_GEMM=0
python vllm_run.py --tag gemma4_e4b --run tw2 --sets reason:tfacts > /workspace/logs/h2b_gemma.log 2>&1
# text only: prompts stay under 4k tokens plus a 2048-token answer, so 8k context fits on one A100
python vllm_run.py --tag qwen25vl32b --run tw2 --max-model-len 8192 --sets reason:tfacts > /workspace/logs/h2b_q25_32.log 2>&1
echo H2B_DONE
