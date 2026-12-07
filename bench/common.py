"""Constants and helpers shared by the runner, the server and the queueing script, kept free of torch imports so that
the queueing script stays small (on Windows every process importing torch costs about 1.5 GB of commit)."""
import os
import subprocess
import sys

# the _896 conditions show the same frames rendered at 896 px instead of 448 px (make_priority_right.py --hr)
CONDITIONS = ["blind", "transcript", "bev_single", "bev_seq", "bev_seq_transcript", "bev_video",
              "bev_seq_896", "bev_seq_transcript_896", "bev_video_896"]
# In run order: the focus is on small models, those evaluated in the related benchmarks first (reported results
# in results/reported.json), then specialized fine-tunes, then mid-size models as a secondary reference.
MODELS = {
    # small models evaluated in the related benchmarks
    "qwen25vl7b": "Qwen/Qwen2.5-VL-7B-Instruct",  # CrashSight, RoadSceneVQA
    "qwen3vl8b": "Qwen/Qwen3-VL-8B-Instruct",  # DriveCombo
    "qwen25vl3b": "Qwen/Qwen2.5-VL-3B-Instruct",  # CrashSight
    "qwen3vl2b": "Qwen/Qwen3-VL-2B-Instruct",  # DriveCombo
    "internvl3_8b": "OpenGVLab/InternVL3-8B-hf",  # CrashSight (best zero-shot), RoadSceneVQA
    "internvl3_2b": "OpenGVLab/InternVL3-2B-hf",  # CrashSight, RoadSceneVQA
    # newer small models of other families (not in those benchmarks)
    "gemma4_e4b": "google/gemma-4-E4B-it",  # Google; DriveCombo used Gemma 3 (gated, needs a Hugging Face token)
    "ministral3_8b": "mistralai/Ministral-3-8B-Instruct-2512-BF16",  # Mistral, BF16 copy (the main repo is FP8)
    # specialized fine-tunes
    "cosmosreason1_7b": "nvidia/Cosmos-Reason1-7B",  # Qwen2.5-VL-7B fine-tuned for physical-AI reasoning
    "autodrive_r2_7b": "GD-ML/AutoDrive-R2-7B",  # Qwen2.5-VL-7B fine-tuned on nuScenes/Waymo driving (CoT SFT + RL)
    "cosmosreason2_8b": "nvidia/Cosmos-Reason2-8B",  # Qwen3-VL-8B fine-tuned for physical-AI reasoning (gated)
    # mid-size, secondary
    "qwen3vl32b": "Qwen/Qwen3-VL-32B-Instruct",  # DriveCombo
    "qwen36_27b": "Qwen/Qwen3.6-27B",  # the plan's mid-size open slot
    "qwen25vl32b": "Qwen/Qwen2.5-VL-32B-Instruct",  # same family as qwen25vl7b, 4.5x the size
    # final round (2026-11-08, run on vLLM by vllm_run.py): the largest open Qwen VLM as a ceiling, and the reasoning
    # ("Thinking") versions of the Qwen3-VL models already in the bench
    "qwen3vl235b": "Qwen/Qwen3-VL-235B-A22B-Instruct-FP8",  # MoE, 22B active; the FP8 release of the Qwen team
    "qwen3vl32b_think": "Qwen/Qwen3-VL-32B-Thinking",
    "qwen3vl8b_think": "Qwen/Qwen3-VL-8B-Thinking",
}
# Models of the final round that only run on vLLM (vllm_run.py), not in serve.py's queue
VLLM_ONLY = {"qwen3vl235b", "qwen3vl32b_think", "qwen3vl8b_think"}
# Models kept out of the current rounds, and why (shown on the viewer page)
DEFERRED = {
    "autodrive_r2_7b": "trained on ego-view front-camera photos (nuScenes, Waymo) to plan trajectories; our clips "
                       "are schematic bird's-eye renders, so the expected images are very different",
    "cosmosreason2_8b": "added 2026-10-31 for the research probes (reason_probe.py, control_probe.py, ego_probe.py); "
                        "not run on the benchmark rounds",
}
# Inputs a model cannot take, and why; those conditions are skipped for it (and marked on the viewer page)
NO_VIDEO = {
    "ministral3_8b": "no video input: its chat template takes only text and images, and its own system prompt "
                     "says it cannot read videos",
}
# Models whose processor files current transformers cannot read: AutoDrive-R2 names an image processor class
# ("Qwen2_5_VLImageProcessor") that no longer exists. Its tokenizer, image settings and chat template are identical
# to the base model's (checked 2026-10-27), so the base processor is used.
PROCESSOR_FROM = {"GD-ML/AutoDrive-R2-7B": "Qwen/Qwen2.5-VL-7B-Instruct"}
# Extra processor options: the Ministral 3 tokenizer files carry a wrong pre-tokenizer regex unless fixed on load
PROCESSOR_KWARGS = {"mistralai/Ministral-3-8B-Instruct-2512-BF16": {"fix_mistral_regex": True}}


def conditions_for(tag, conditions):
    """The conditions of a round that a model can take."""
    return [c for c in conditions if not (tag in NO_VIDEO and "video" in c)]
# Largest batch per input condition: decoding is bound by kernel launches, so bigger batches use the GPU better,
# but image-heavy inputs run out of memory sooner (an out-of-memory batch is split anyway).
BATCH_CAPS = {"blind": 16, "transcript": 16, "bev_single": 8, "bev_video": 8, "bev_seq": 4, "bev_seq_transcript": 4,
              "bev_video_896": 4, "bev_seq_896": 2, "bev_seq_transcript_896": 2}  # 896 px: 4x the visual tokens


def frame_px(condition):
    """Edge length in pixels of the frames an input condition shows."""
    return 896 if condition.endswith("_896") else 448


def pid_alive(pid):
    """Whether a process with this id runs (tasklist on Windows, where signal 0 would kill it; kill -0 elsewhere)."""
    if sys.platform == "win32":
        tasks = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return str(pid) in tasks
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True
