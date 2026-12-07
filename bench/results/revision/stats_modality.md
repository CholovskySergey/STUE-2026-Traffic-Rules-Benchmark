# Do models prefer an input modality? (exploratory, post hoc)

Twin-pair success on 80 pairs (verdict accuracy on the 160 clips in brackets). Cochran's Q over the three inputs, df = 2. Differences: bootstrap 95% interval over pairs (10,000 resamples).

| model | transcript | bird's-eye | pole camera | best input | Cochran Q, p (pairs) | Cochran Q, p (verdicts) | pole - transcript [95% CI] | bird's-eye - transcript [95% CI] |
|---|---|---|---|---|---|---|---|---|
| Q3-2B | 0% (6%) | 1% (41%) | 1% (24%) | Bird's-eye | 1.0, 0.61 | 64.5, 9.6e-15 | +1 [+0, +4] | +1 [+0, +4] |
| Q3-8B | 30% (52%) | 5% (29%) | 2% (38%) | Transcript | 30.6, 2.2e-07 | 17.0, 0.0002 | -28 [-39, -16] | -25 [-36, -14] |
| Q3-32B | 34% (49%) | 15% (36%) | 9% (32%) | Transcript | 20.3, 3.9e-05 | 12.9, 0.0015 | -25 [-36, -14] | -19 [-29, -9] |
| Q3.6-27B | 56% (70%) | 46% (69%) | 31% (49%) | Transcript | 10.9, 0.0044 | 21.2, 2.5e-05 | -25 [-39, -10] | -10 [-24, +4] |
| Q3-235B | 42% (48%) | 4% (28%) | 4% (30%) | Transcript | 51.9, 5.2e-12 | 25.7, 2.7e-06 | -39 [-50, -26] | -39 [-50, -28] |
| Cosmos-R2 | 11% (22%) | 0% (16%) | 1% (26%) | Transcript | 14.6, 0.00068 | 4.6, 0.1 | -10 [-18, -2] | -11 [-19, -5] |
| Q2.5-3B | 16% (41%) | 4% (36%) | 12% (37%) | Transcript | 7.2, 0.028 | 1.4, 0.5 | -4 [-14, +6] | -12 [-21, -4] |
| Q2.5-7B | 15% (42%) | 9% (37%) | 10% (36%) | Transcript | 1.8, 0.42 | 1.6, 0.46 | -5 [-15, +5] | -6 [-16, +4] |
| Q2.5-32B | 35% (49%) | 15% (41%) | 15% (37%) | Transcript | 13.1, 0.0014 | 5.6, 0.061 | -20 [-32, -8] | -20 [-32, -8] |
| InternVL3-2B | 14% (34%) | 2% (38%) | 15% (43%) | Pole camera | 7.3, 0.026 | 3.2, 0.2 | +1 [-10, +12] | -11 [-20, -2] |
| InternVL3-8B | 10% (45%) | 2% (37%) | 31% (52%) | Pole camera | 27.5, 1e-06 | 6.8, 0.033 | +21 [+10, +32] | -8 [-15, +0] |
| Gemma-4-E4B | 40% (50%) | 6% (25%) | 6% (32%) | Transcript | 41.7, 9e-10 | 29.1, 4.8e-07 | -34 [-45, -22] | -34 [-45, -22] |
| Ministral-3-8B | 5% (29%) | 1% (27%) | 1% (29%) | Transcript | 3.0, 0.22 | 0.3, 0.87 | -4 [-9, +1] | -4 [-10, +1] |
| Cosmos-R1 | 8% (31%) | 5% (25%) | 4% (28%) | Transcript | 1.1, 0.58 | 1.7, 0.42 | -4 [-11, +4] | -2 [-10, +5] |

## Do two models differ in which input suits them? (difference of differences, twin pairs)

| contrast | models | difference of differences [95% CI] | interval excludes 0 |
|---|---|---|---|
| (Pole camera - Transcript) | InternVL3-8B minus Q3-235B | +60 pts [+42, +76] | yes |
| (Pole camera - Transcript) | InternVL3-8B minus Q3-8B | +49 pts [+31, +66] | yes |
| (Bird's-eye - Transcript) | Q3.6-27B minus Q3-235B | +29 pts [+12, +46] | yes |
| (Bird's-eye - Transcript) | Q3-2B minus Gemma-4-E4B | +35 pts [+24, +46] | yes |
| (Bird's-eye - Transcript) | Cosmos-R2 minus Q3-8B | +14 pts [+1, +26] | yes |
| (Pole camera - Transcript) | Cosmos-R2 minus Q3-8B | +18 pts [+6, +30] | yes |
| (Bird's-eye - Transcript) | Cosmos-R1 minus Q2.5-7B | +4 pts [-9, +15] | no |
| (Pole camera - Transcript) | Cosmos-R1 minus Q2.5-7B | +1 pts [-11, +14] | no |
