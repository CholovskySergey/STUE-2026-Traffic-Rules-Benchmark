# Revision round tw1: hypotheses and analysis plan

> Published copy, edited on 2026-12-07 for wording only: references to the review process and to who chose the
> camera were made neutral, and an annotation quoting the review was removed. Hypotheses, tests, thresholds, models,
> items and timestamps are unchanged.

Written 2026-11-29, before any query of round tw1 was run. Reason: the revision of the paper needs at least 10x more
test items, confidence intervals or exact tests in every table, and aggregation over generator seeds.

## Items
- 160 clips = 80 minimal pairs from `make_twin_clips.py --seeds 0 1 2 3 4 --pairs 2` (generator seeds 1000-1004).
  Per seed: 4 rotations x 2 sides x 2 pairs. Labels come from the simulation.
- Both twins share every random draw. Only which car stops at its stop line differs (at least 1 s at a standstill).
- The 16 original clips stay a separate screening set. They are not pooled with these.

## Conditions (prompt u2 = rule text, universal wording; native input format per model; greedy decoding)
- Text: `transcript` (tracker output) and the facts ladder `tfacts` at levels transcript / facts / sides / yielder.
- Images: `bev_seq` (13 bird's-eye frames, 448 px) and `pole_<cam>` (13 frames from the pole camera, 896 x 504),
  both without the transcript. The camera is chosen by the authors on the review page before its run. Only the
  camera's view differs between the two image conditions.

Camera chosen by the authors on the tuner page on 2026-11-29, before any pole-condition query was run: `pole6`, a
traffic-light pole over one approach, 6 m high, 25 m from the centre, tilted 32.5° down, 92° horizontal field of
view. Cars are out of view only while 20–32 m from the centre; every stop at a stop line and every entry into the
junction is in view.

## Models
Q3-2B, Q3-8B, Q3-32B, Q3.6-27B (thinking off), Q3-235B (FP8, if run), Cosmos-R2-8B (if the gated download works).

## Metrics
Verdict accuracy (correct verdict and violator), twin-pair accuracy (both twins right), accuracy by side
(B on A's right / left), share of "no violation" answers, and share of unparsable answers (counted as wrong).
Facts ladder: give-way accuracy and verdict accuracy per level.

## Hypotheses and tests (alpha = 0.05, Holm correction within each family)
- H1: no model's verdict accuracy from images exceeds 50% (the "always no violation" answer). One-sided exact
  binomial test per model and image condition, n = 160. Also reported against 33% (random over none / A / B)
  and, for twin pairs, against 11% (n = 80).
- H2 (where the chain breaks): accuracy at the + Sides level is higher than at the Facts level. Exact McNemar
  test per model on the 160 paired clips.
- H3 (side asymmetry): accuracy with B on A's right is higher than with B on A's left. Fisher's exact test per
  model and condition (80 vs 80 clips).
- H4 (viewpoint): pole-camera accuracy is not higher than bird's-eye accuracy. Exact McNemar test per model.
  The paired difference is reported with its 95% interval.
- H5 (only if the models run):
  - (a) Scale. Twin-pair accuracy of Q3-2B < Q3-8B < Q3-32B (< Q3-235B). Reported as paired differences with
    bootstrap intervals over pairs; the trend is claimed only if every step's interval excludes 0.
  - (b) Domain fine-tuning. Cosmos-R2-8B vs its base Q3-8B, exact McNemar test. If there is no difference,
    report the upper bound of the 95% interval on the gain.

## Added 2026-11-29 ~18:40 UTC, after H1–H5 were scored, before any query of the sweep: camera elevation
This tests the effect of camera elevation and angle. Q3.6-27B scored 69% on bird's-eye frames and 49% on
pole6. The sweep isolates elevation:
- Cameras `el15`, `el30`, `el45`, `el60`, `el75`: over the south approach, aimed at the junction centre, always 40 m
  from it (slant range), 90° horizontal field of view. Only the angle below horizontal changes. The bird's-eye frames
  (90°) close the series.
- Cars are out of view only while ≥ 20 m from the centre, at every elevation. Median car length is 44–49 px.
- Inputs: frames only, prompt u2, the same scene description for all five cameras.
- Models: Q3.6-27B, Q3-32B, Q3-8B, Q3-235B.
- H6 (exploratory): accuracy rises with elevation towards the bird's-eye value. Reported per elevation with Wilson
  intervals. Trend: exact McNemar for el15 vs el75, plus a logistic regression of correctness on elevation with a
  bootstrap interval over pairs. This addition is labelled exploratory, because it was added after H1–H5 were seen.

## H2b: confirmatory replication of H2 for two extension models
Added 2026-11-29 ~21:55 UTC, before any query of round tw2.

**Why:** on seeds 0–4 (round tw1), a post-hoc McNemar test, run after the data were seen, found the
Facts → + Sides gain in two of the eight extension models:
- Q2.5-32B: 42 → 87%, b / c = 79 / 7.
- Gemma-4-E4B: 52 → 91%, 71 / 10.

Both remain significant after Holm over 8 models. None of the other six gained. Because the two models were picked
by looking at those data, the test is repeated on new clips. The tw1 result stays exploratory.
- **Items:** 160 new twin clips from `make_twin_clips.py --seeds 5 6 7 8 9 --pairs 2` (generator rng 1005–1009),
  disjoint from seeds 0–4 and from the LoRA sets (make_train_clips seeds 0 and 1). Same design: 80 minimal pairs,
  balanced over rotation and side.
- **Inputs:** the facts ladder (transcript, facts, + sides, + yields), as in tw1. Run name tw2.
- **Models:** Gemma-4-E4B (google/gemma-4-E4B-it @ 4ecc2ba6) and Q2.5-32B (Qwen/Qwen2.5-VL-32B-Instruct @ 7cfb30d7),
  with the same snapshots, prompt, native format and greedy decoding as in tw1, on vLLM 0.33.0.
- **H2b:** verdict accuracy at + Sides is higher than at Facts. Exact two-sided McNemar on the 160 paired clips,
  Holm over the two models, alpha 0.05. Confirmed for a model if Holm p < 0.05 and b > c.
- Reported alongside: the per-level verdict and give-way accuracy with Wilson intervals.

## Input-format round tw2: modality drift and the wildcard generator (H7–H10)
Written 2026-11-29 ~22:50 UTC, before any query of the tw2 rounds; tw1 had been seen.

**Rationale:** the wildcard generator renders one scene in many input forms, so that each model is
measured in the form it reads best. The claim under test: models drift in which input form suits them, so a
benchmark with one fixed input measures format fit and misranks them. tw1 suggested this post hoc (exploratory, see
stats_modality.md). This round tests it on new clips.

**Items:** the 160 clips of seeds 5–9 (generator rng 1005–1009; the same clips as H2b), 80 minimal pairs.

**Models:** all 14 of tw1, at the same snapshots (model_revisions.txt), with greedy decoding, prompt u2 and vLLM 0.33.0.

**Inputs**, each in the model's native format:
- **T:** transcript.
- **F:** bird's-eye frames (448 px).
- **FT:** frames plus transcript.
- **P:** pole camera (pole6).
- **D:** heading-explicit drawing, render_variants "all": 40 m view, cars drawn as arrows, 3 s fading trails, with
  a scene description that says so.
- **F_u:** bird's-eye frames in the **uniform** format, for the 8 models whose model card defines a native format:
  Q3-2B, Q3-8B, Q3-32B, Q3-235B, Cosmos-R1, Cosmos-R2, Gemma-4-E4B, Ministral-3-8B. Q3.6-27B has no F_u, because
  with thinking off its native and uniform formats coincide.

**Primary metric:** twin-pair success. A constant answer never gets both twins of a pair right, so this is immune to
a default answer. Verdict accuracy and the unparsable share are reported alongside.

- **H7 (each model has a preferred input):** for each model, Cochran's Q over T, F, FT, P, D on twin-pair success
  (df 4), Holm over the 14 models.
- **H8 (preferences differ between models, i.e. modality drift):** pre-specified differences of differences on
  twin-pair success. Each gets a bootstrap 95% interval over pairs and a sign-flip permutation p (10,000 flips of
  the per-pair difference); Holm over the three contrasts. One-sided predictions from tw1:
  - C1: (P − T) of InternVL3-8B minus (P − T) of Q3-8B > 0.
  - C2: (P − T) of InternVL3-8B minus (P − T) of Q3-235B > 0.
  - C3: (F − T) of Q3.6-27B minus (F − T) of Q3-235B > 0.
- **H9 (a single fixed input misranks; the wildcard measure):** each model's wildcard input is its best twin-pair
  input on **tw1** (seeds 0–4) among T, F and P, the inputs tw1 had. Its wildcard score is that input's twin-pair
  accuracy on **tw2**, so the choice and the score come from disjoint clips. Predictions:
  - (a) the ranking of the 14 models by wildcard score differs from the ranking by T alone: Kendall's tau < 1, with
    the bootstrap 95% interval over pairs excluding 1;
  - (b) InternVL3-8B ranks in the top three by wildcard score and in the bottom half by T alone.
- **H10 (prompt-format drift, native vs uniform):** for the 8 models with an F_u, F vs F_u, two-sided:
  - exact McNemar on twin-pair success;
  - exact McNemar on parsable answers.

  Holm over the 8 models within each of the two. From the 16-clip round, native formats are expected to reduce
  unparsable answers. No direction is predicted for accuracy.
- **Exploratory (no test):** FT vs T (do images added to the transcript help or hurt?) and D vs F (does the
  heading-explicit drawing help?).

## Intervals and aggregation
- Wilson 95% intervals for every proportion.
- Twin-pair metrics: bootstrap over pairs (10,000 resamples).
- Per seed: mean and SD over the 5 seeds of each metric (32 clips per seed) next to the pooled value.

## Claims from the 16-clip round that are not re-tested and will be reworded or dropped
- Q3-235B less accurate than Q3-32B (37% vs 41%).
- The twin-pair scaling trend 2 / 12 / 24%, unless H5a supports it.
- Cosmos-R1 below Q2.5-7B (27% vs 33%).
