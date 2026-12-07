# STUE-2026 Traffic Rules Benchmark

Code for the paper "Generative Benchmark for Traffic Rule Reasoning of Vision-Language Models in Smart City Camera Systems" (S. Cholovskyi, V. Zdyrko; STUE-2026).

## Summary

<!-- To be written by the authors. -->

## Links

| What | Where |
|---|---|
| Data: model answers, clips, pod logs, LoRA adapters (CC BY 4.0) | https://doi.org/10.5281/zenodo.24948810 |
| Map, SimGen scenario generator and Lean reasoner | `tobm/` submodule, https://github.com/ZdyrkoVlad/tobm/tree/simgen-opensource |
| Pod configurations | [bench/PODS.md](bench/PODS.md) |
| Checksums of map and clips | [bench/CHECKSUMS.md](bench/CHECKSUMS.md) |
| Pre-registered hypotheses | [bench/results/revision/hypotheses.md](bench/results/revision/hypotheses.md) |

## Layout

| Path | Content |
|---|---|
| `bench/scenery.py`, `make_priority_right.py`, `make_train_clips.py`, `make_twin_clips.py` | scenario generator: map from tobm, scripted and randomised two-car clips, minimal twin pairs |
| `bench/render_variants.py`, `render_pole.py`, `render_ego.py` | image inputs: bird's-eye drawings, roadside pole camera, windscreen view |
| `bench/prompts.py`, `common.py`, `system_prompts/` | prompts, model list, each model's native input format |
| `bench/vllm_run.py`, `reason_probe.py` | inference on vLLM: benchmark rounds and the facts ladder |
| `bench/final_score.py`, `stats_*.py` | scoring and statistics |
| `bench/results/revision/` | hypotheses, model snapshots, statistics outputs |
| `bench/viewer/`, `serve_viewer.py`, `export_*.py` | results viewer and camera review pages |
| `bench/*.sh`, `create_pod.py`, `PODS.md` | pod setup and run scripts |
| `bench/fetch_results.py` | downloads the data from Zenodo |
| other `bench/*.py` | screening rounds of the submitted version: transformers harness, probes, augmentations, photo plates, LoRA check |
| `tobm/` | submodule: TOBM (L. Westhofen, MIT) with V. Zdyrko's SimGen and Lean additions |

## Setup

```
git clone https://github.com/CholovskySergey/STUE-2026-Traffic-Rules-Benchmark.git
cd STUE-2026-Traffic-Rules-Benchmark
git submodule update --init tobm
cd bench
uv venv .venv --python 3.12
uv pip install -r requirements.txt --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu128
```

The bench reads only `tobm/data/x/1/x_s0_n1_scenery.owl`; `git submodule update --init --recursive` also fetches pyauto and auto, needed only to run the tobm simulation itself. GitHub's ZIP downloads do not contain submodules. The pods used `requirements-vllm.txt` ([bench/PODS.md](bench/PODS.md)).

## Reproducing the paper

### Statistics from the saved answers

```
python bench/fetch_results.py          # model answers, facts-ladder rows, benchmark clips (~2.4 GB)
cd bench
python stats_old.py
python stats_rev.py
python stats_h2b.py
python stats_fmt.py
python stats_modality.py
python stats_pairunit.py               # reads stats_rev.md
```

| Paper (camera-ready numbering) | Script | Output in `bench/results/revision/` |
|---|---|---|
| Table 2: 14 models × transcript / bird's-eye / pole camera, facts ladder (H1–H6) | `stats_rev.py` | `stats_rev.md`, `.json` |
| Table 3: input formats (H7–H10) | `stats_fmt.py` | `stats_fmt.md` |
| H2b: replication on seeds 5–9 | `stats_h2b.py` | `stats_h2b.md` |
| 16-clip screening set | `stats_old.py`, `final_score.py` | `stats_old.md`, `.json`; `bench/results/final_tables.md` |
| Twin pair as the unit | `stats_pairunit.py` | `stats_pairunit.md`, `.json` |
| Modality preference (exploratory) | `stats_modality.py` | `stats_modality.md` |

### Clips

```
cd bench
python make_twin_clips.py --seeds 0 1 2 3 4 --pairs 2 --out scenes/twins    # tw1; seeds 5-9 for tw2 / H2b
python render_pole.py --scenes scenes/twins --cams pole6
python render_variants.py --scenes scenes/twins --variants all
python twins_md5.py scenes/twins                                            # compare with CHECKSUMS.md
python make_priority_right.py                                               # the 16 screening clips
```

The Zenodo record also holds both twin sets (`stue_twins_tw1`, `stue_twins_tw2`), unpacked to `bench/scenes/twins_tw1` and `twins_tw2`; name the folder in the round spec (`...:twins_tw1`) to rerun a round on it.

### Model runs

One round on one model, as in `run_rev.sh`:

```
python vllm_run.py --tag qwen3vl8b --run tw1 --sets round:tw1:native:u2:transcript,bev_seq,pole_pole6:twins reason:tfacts
```

Round spec: `round:<run>:<style>:<prompts>:<conditions>[:<folder in bench/scenes, default priority_right>]`; style `native` uses each model's format from `prompts.py`, `plain` the uniform one. Answers go to `results/priority_right__<run>__<tag>.jsonl`, facts-ladder rows to `results/research/<run>__<tag>.jsonl`. Pod sizes and per-model engine flags: [bench/PODS.md](bench/PODS.md).

## Third-party components

- `tobm/`: TOBM by Lukas Westhofen (MIT), in V. Zdyrko's fork, pinned to commit `eca0826`.
- Models: Hugging Face snapshots listed in `bench/results/revision/model_revisions.txt`, under their own licences.
- Copied prompt texts: [bench/system_prompts/SOURCES.md](bench/system_prompts/SOURCES.md).

## Licence

Code: MIT ([LICENSE](LICENSE)). Data on Zenodo: CC BY 4.0. `tobm/`: MIT (its own LICENSE).

## Citation

See [CITATION.cff](CITATION.cff).
