# Input-format round tw2: H7-H10 (pre-registered)

80 minimal pairs (160 clips, seeds 5-9). Cells: twin-pair success (verdict accuracy; unparsable share). T transcript, F bird's-eye frames, FT frames + transcript, P pole camera, D heading-explicit drawing (arrows, trails, 40 m view), F_u bird's-eye frames in the uniform format.

## Overview and H7 (does the input matter within each model?)

| model | T | F | FT | P | D | F_u | best | Cochran Q (df 4) | p | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|
| Q3-2B | 0% (9%; 79%) | 0% (41%; 19%) | 1% (16%; 53%) | 4% (24%; 49%) | 0% (41%; 18%) | 0% (41%; 18%) | P | 8.5 | 0.075 | 0.3 |
| Q3-8B | 16% (44%; 4%) | 6% (34%; 10%) | 31% (54%; 5%) | 1% (38%; 1%) | 6% (36%; 8%) | 9% (34%; 1%) | FT | 45.6 | 3e-09 | 3.6e-08 |
| Q3-32B | 34% (49%; 0%) | 14% (36%; 0%) | 32% (46%; 0%) | 8% (29%; 0%) | 12% (32%; 0%) | 18% (38%; 0%) | T | 37.8 | 1.2e-07 | 1.2e-06 |
| Q3.6-27B | 56% (73%; 1%) | 36% (62%; 1%) | 39% (58%; 4%) | 35% (52%; 1%) | 24% (56%; 1%) | – | T | 19.4 | 0.00065 | 0.0052 |
| Q3-235B | 42% (48%; 0%) | 5% (27%; 0%) | 39% (45%; 0%) | 2% (28%; 0%) | 9% (28%; 0%) | 2% (26%; 0%) | T | 90.6 | 9.9e-19 | 1.3e-17 |
| Cosmos-R2 | 8% (24%; 18%) | 1% (24%; 22%) | 4% (23%; 19%) | 0% (26%; 9%) | 0% (15%; 31%) | 0% (24%; 1%) | T | 13.0 | 0.011 | 0.068 |
| Q2.5-3B | 16% (44%; 4%) | 6% (36%; 17%) | 11% (35%; 3%) | 20% (46%; 0%) | 9% (37%; 3%) | – | P | 9.9 | 0.043 | 0.21 |
| Q2.5-7B | 9% (34%; 0%) | 20% (42%; 0%) | 15% (36%; 0%) | 11% (29%; 0%) | 9% (32%; 0%) | – | F | 7.3 | 0.12 | 0.37 |
| Q2.5-32B | 30% (48%; 0%) | 15% (42%; 0%) | 35% (51%; 0%) | 9% (33%; 0%) | 5% (19%; 0%) | – | FT | 39.6 | 5.1e-08 | 5.6e-07 |
| InternVL3-2B | 8% (29%; 2%) | 8% (42%; 0%) | 5% (38%; 0%) | 11% (39%; 0%) | 2% (35%; 0%) | – | P | 5.8 | 0.22 | 0.37 |
| InternVL3-8B | 18% (46%; 0%) | 2% (39%; 0%) | 22% (49%; 0%) | 22% (48%; 0%) | 25% (58%; 0%) | – | D | 17.5 | 0.0016 | 0.011 |
| Gemma-4-E4B | 39% (52%; 0%) | 8% (31%; 0%) | 41% (53%; 0%) | 4% (31%; 0%) | 2% (20%; 0%) | 8% (32%; 0%) | FT | 93.7 | 2.2e-19 | 3.1e-18 |
| Ministral-3-8B | 6% (29%; 0%) | 2% (31%; 0%) | 16% (35%; 0%) | 0% (28%; 0%) | 0% (29%; 0%) | 1% (28%; 0%) | FT | 32.8 | 1.3e-06 | 1.2e-05 |
| Cosmos-R1 | 9% (31%; 19%) | 2% (28%; 12%) | 11% (33%; 14%) | 4% (27%; 1%) | 8% (27%; 8%) | 2% (23%; 20%) | FT | 6.5 | 0.16 | 0.37 |

H7: input matters (Holm p < 0.05) for 8 of 14 models.

## H8 (do models differ in which input suits them?)

| contrast | models | difference of differences [95% CI] | one-sided permutation p | Holm p | supported |
|---|---|---|---|---|---|
| C1: (P - T) | InternVL3-8B minus Q3-8B | +20 pts [+5, +35] | 0.0078 | 0.016 | yes |
| C2: (P - T) | InternVL3-8B minus Q3-235B | +45 pts [+26, +64] | 0.0001 | 0.0003 | yes |
| C3: (F - T) | Q3.6-27B minus Q3-235B | +18 pts [+1, +32] | 0.024 | 0.024 | yes |

## H9 (does a single fixed input misrank? the wildcard measure)

Wildcard input chosen on tw1 (seeds 0-4); scores on tw2 (seeds 5-9).

| model | wildcard input (from tw1) | wildcard score | rank | transcript-only score | rank |
|---|---|---|---|---|---|
| Q3.6-27B | T | 56% | 1 | 56% | 1 |
| Q3-235B | T | 42% | 2 | 42% | 2 |
| Gemma-4-E4B | T | 39% | 3 | 39% | 3 |
| Q3-32B | T | 34% | 4 | 34% | 4 |
| Q2.5-32B | T | 30% | 5 | 30% | 5 |
| InternVL3-8B | P | 22% | 6 | 18% | 6 |
| Q3-8B | T | 16% | 7 | 16% | 7 |
| Q2.5-3B | T | 16% | 7 | 16% | 7 |
| InternVL3-2B | P | 11% | 9 | 8% | 11 |
| Q2.5-7B | T | 9% | 10 | 9% | 9 |
| Cosmos-R1 | T | 9% | 10 | 9% | 9 |
| Cosmos-R2 | T | 8% | 12 | 8% | 11 |
| Ministral-3-8B | T | 6% | 13 | 6% | 13 |
| Q3-2B | F | 0% | 14 | 0% | 14 |

(a) Kendall tau-b, wildcard vs transcript-only ranking: 0.95 [95% CI 0.85, 1.00] -> not supported (interval excludes 1: False).
(b) InternVL3-8B: rank 6 by wildcard score (top three: False), rank 6 of 14 by transcript alone (bottom half: False) -> not supported.

## H10 (native vs uniform prompt format, bird's-eye frames)

| model | pairs native / uniform | McNemar b / c | p | Holm p | parsable native / uniform | McNemar b / c | p | Holm p |
|---|---|---|---|---|---|---|---|---|
| Q3-2B | 0% / 0% | 0 / 0 | 1 | 1 | 81% / 82% | 26 / 27 | 1 | 1 |
| Q3-8B | 6% / 9% | 4 / 6 | 0.75 | 1 | 90% / 99% | 2 / 16 | 0.0013 | 0.0092 |
| Q3-32B | 14% / 18% | 6 / 9 | 0.61 | 1 | 100% / 100% | 0 / 0 | 1 | 1 |
| Q3-235B | 5% / 2% | 3 / 1 | 0.62 | 1 | 100% / 100% | 0 / 0 | 1 | 1 |
| Cosmos-R1 | 2% / 2% | 2 / 2 | 1 | 1 | 88% / 80% | 29 / 17 | 0.1 | 0.62 |
| Cosmos-R2 | 1% / 0% | 1 / 0 | 1 | 1 | 78% / 99% | 2 / 35 | 1e-08 | 8.2e-08 |
| Gemma-4-E4B | 8% / 8% | 5 / 5 | 1 | 1 | 100% / 100% | 0 / 0 | 1 | 1 |
| Ministral-3-8B | 2% / 1% | 2 / 1 | 1 | 1 | 100% / 100% | 0 / 0 | 1 | 1 |

## Exploratory: FT - T and D - F (twin pairs, bootstrap 95% CI; no test)

| model | FT - T | D - F |
|---|---|---|
| Q3-2B | +1 [+0, +4] | +0 [+0, +0] |
| Q3-8B | +15 [+5, +25] | +0 [-6, +6] |
| Q3-32B | -1 [-10, +8] | -1 [-11, +8] |
| Q3.6-27B | -18 [-30, -5] | -12 [-26, +1] |
| Q3-235B | -4 [-11, +5] | +4 [-4, +11] |
| Cosmos-R2 | -4 [-11, +4] | -1 [-4, +0] |
| Q2.5-3B | -5 [-14, +4] | +2 [-5, +10] |
| Q2.5-7B | +6 [-4, +16] | -11 [-22, -1] |
| Q2.5-32B | +5 [-6, +15] | -10 [-20, -1] |
| InternVL3-2B | -2 [-10, +5] | -5 [-12, +1] |
| InternVL3-8B | +5 [-8, +19] | +22 [+12, +32] |
| Gemma-4-E4B | +2 [-5, +10] | -5 [-11, +1] |
| Ministral-3-8B | +10 [+2, +19] | -2 [-6, +0] |
| Cosmos-R1 | +2 [-6, +11] | +5 [-1, +12] |
