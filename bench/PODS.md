# Pods

All GPU runs were on RunPod. Settings below are those the pods were created with (`create_pod.py`) and the versions
their install logs printed; pod logs are in the Zenodo record (`bench/results/revision/logs/`).

## Revision round (2026-11-29)

Common to all five pods:

| Setting | Value |
|---|---|
| Image | `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2204` |
| Cloud | Secure Cloud, no network volume |
| Floor | ≥ 16 vCPU, ≥ 64 GB RAM |
| Ports | 22/tcp, 8080/http |
| Code | this repository at `/workspace/stue` |
| Python env | uv venv `/workspace/vllm`, Python 3.12, `requirements-vllm.txt` (vLLM 0.33.0, torch 2.14.0+cu130, transformers 5.20.2); the image's own torch 2.8 is not used |
| vLLM env vars | `HF_HUB_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN VLLM_USE_DEEP_GEMM=0` (set by the run scripts) |
| Decoding | greedy |
| Model snapshots | `results/revision/model_revisions.txt` (Hugging Face revision hashes) |

| Pod | GPUs | Container disk | $/h | Scripts | Runs |
|---|---|---|---|---|---|
| stue-r1 | 1 × A100-SXM4-80GB | 300 GB | 2.19 | `pod_setup_vllm.sh`, `run_rev.sh r1` | tw1: Qwen3-VL-8B, Qwen3-VL-2B |
| stue-r2 | 1 × A100-SXM4-80GB | 300 GB | 2.19 | `pod_setup_vllm.sh`, `run_rev.sh r2`, `run_rev.sh r3` | tw1: Qwen3-VL-32B, Qwen3.6-27B (thinking off), Cosmos-Reason2-8B |
| stue-big2 | 4 × H100 80GB HBM3 | 700 GB | 17.56 | `pod_big_rev.sh` (runs `run_rev.sh big`), `run_rev_h100.sh`, `run_rev_el.sh`, `run_rev_el_b.sh` | tw1: Qwen3-VL-235B-A22B-FP8 (tp 4); the other 8 models of Table 2; elevation sweep |
| stue-h2b | 1 × A100-SXM4-80GB | 200 GB | 2.19 | `pod_h2b.sh` | H2b on seeds 5–9: Gemma-4-E4B, Qwen2.5-VL-32B (facts ladder) |
| stue-fmt | 4 × H100 80GB HBM3 | 900 GB | 17.56 | `pod_fmt.sh` | tw2 / tw2u input formats (H7–H10), 14 models |

Per-model engine flags (tensor parallelism, context length, GPU memory share, thinking mode) are in the run scripts.

## Rerunning a lane

```
RUNPOD_API_KEY=... python create_pod.py stue-r1 "NVIDIA A100-SXM4-80GB" 1 300 --ssh-pub ~/.ssh/<key>.pub
# on the pod
git clone https://github.com/CholovskySergey/STUE-2026-Traffic-Rules-Benchmark.git /workspace/stue
git -C /workspace/stue submodule update --init tobm
cd /workspace/stue/bench
VLLM_SPEC="vllm==0.33.*" bash pod_setup_vllm.sh Qwen/Qwen3-VL-8B-Instruct Qwen/Qwen3-VL-2B-Instruct
/workspace/vllm/bin/python make_twin_clips.py --seeds 0 1 2 3 4 --pairs 2 --workers 32
/workspace/vllm/bin/python render_pole.py --scenes scenes/twins --cams pole6 --workers 32
python twins_md5.py scenes/twins          # must match CHECKSUMS.md
bash run_rev.sh r1                        # in tmux
```

`pod_big_rev.sh`, `pod_h2b.sh` and `pod_fmt.sh` do the setup, clip generation and checksum themselves. Cosmos-Reason2-8B
is gated: `pod_fmt.sh` reads a Hugging Face token from `/root/.hf_token` and deletes it after the downloads.
