# Uncertainty of the 16-clip results (submitted paper)

Bootstrap over the 8 minimal pairs, 10,000 resamples, 95% percentile intervals. P(>50%): share of resamples with accuracy above 50%.

## Table 2 (main round)

| model | n answers | acc [95% CI] | P(acc > 50%) | twin pair [95% CI] | right - left [95% CI] |
|---|---|---|---|---|---|
| Qwen2.5-VL-3B | 240 | 41% [36%, 47%] | 0.000 | 8% [3%, 12%] | +14% [+10%, +19%] |
| Qwen2.5-VL-7B | 240 | 33% [25%, 41%] | 0.000 | 8% [3%, 13%] | +18% [+7%, +29%] |
| Qwen2.5-VL-32B | 240 | 44% [30%, 57%] | 0.188 | 28% [17%, 37%] | +38% [+31%, +46%] |
| Qwen3-VL-2B | 240 | 26% [21%, 31%] | 0.000 | 2% [0%, 5%] | +4% [-9%, +14%] |
| Qwen3-VL-8B | 240 | 29% [19%, 40%] | 0.000 | 12% [5%, 18%] | +18% [-2%, +35%] |
| Qwen3-VL-32B | 194 | 41% [26%, 57%] | 0.143 | 24% [8%, 36%] | +38% [+16%, +55%] |
| Qwen3-VL-235B-A22B | 240 | 37% [19%, 55%] | 0.087 | 19% [8%, 30%] | +51% [+41%, +60%] |
| Qwen3.6-27B | 240 | 50% [35%, 64%] | 0.475 | 32% [20%, 44%] | +29% [+5%, +53%] |
| InternVL3-2B | 240 | 37% [29%, 45%] | 0.000 | 8% [3%, 12%] | +10% [-8%, +24%] |
| InternVL3-8B | 240 | 40% [34%, 46%] | 0.000 | 15% [12%, 19%] | +9% [-2%, +20%] |
| Gemma-4-E4B | 240 | 40% [24%, 55%] | 0.096 | 20% [11%, 30%] | +40% [+26%, +56%] |
| Ministral-3-8B | 240 | 29% [22%, 35%] | 0.000 | 8% [3%, 12%] | -18% [-25%, -10%] |
| Cosmos-Reason1-7B | 240 | 27% [19%, 34%] | 0.000 | 8% [7%, 11%] | -10% [-23%, +7%] |

## Small-sample comparisons of the screening set (paired bootstrap over the same 8 pairs)

| comparison | metric | difference [95% CI] | interval excludes 0 |
|---|---|---|---|
| Qwen3-VL-235B-A22B - Qwen3-VL-32B | acc | -4% [-13%, +6%] | no |
| Cosmos-Reason1-7B - Qwen2.5-VL-7B | acc | -7% [-18%, +4%] | no |
| Qwen3-VL-8B - Qwen3-VL-2B | pair | +9% [+2%, +17%] | yes |
| Qwen3-VL-32B - Qwen3-VL-8B | pair | +12% [+5%, +20%] | yes |
| Qwen3-VL-235B-A22B - Qwen3-VL-32B | pair | -5% [-13%, +5%] | no |
| Qwen2.5-VL-32B - Qwen2.5-VL-7B | pair | +19% [+12%, +27%] | yes |

## Table 3 (facts ladder, 16 two-car clips; verdict)

| model | level | correct | acc [Wilson 95%] | exact p (acc > 50%) |
|---|---|---|---|---|
| Qwen3-VL-8B | transcript | 8/16 | 50% [28%, 72%] | 0.5982 |
| Qwen3-VL-8B | facts | 10/16 | 62% [39%, 82%] | 0.2272 |
| Qwen3-VL-8B | sides | 12/16 | 75% [51%, 90%] | 0.0384 |
| Qwen3-VL-8B | yielder | 14/16 | 88% [64%, 97%] | 0.0021 |
| Qwen3-VL-32B | transcript | 7/16 | 44% [23%, 67%] | 0.7728 |
| Qwen3-VL-32B | facts | 7/16 | 44% [23%, 67%] | 0.7728 |
| Qwen3-VL-32B | sides | 12/16 | 75% [51%, 90%] | 0.0384 |
| Qwen3-VL-32B | yielder | 14/16 | 88% [64%, 97%] | 0.0021 |
| Qwen3-VL-235B-A22B | transcript | 4/16 | 25% [10%, 49%] | 0.9894 |
| Qwen3-VL-235B-A22B | facts | 7/16 | 44% [23%, 67%] | 0.7728 |
| Qwen3-VL-235B-A22B | sides | 16/16 | 100% [81%, 100%] | 0.0000 |
| Qwen3-VL-235B-A22B | yielder | 16/16 | 100% [81%, 100%] | 0.0000 |
| Qwen3-VL-8B-Thinking | transcript | 4/16 | 25% [10%, 49%] | 0.9894 |
| Qwen3-VL-8B-Thinking | facts | 5/16 | 31% [14%, 56%] | 0.9616 |
| Qwen3-VL-8B-Thinking | sides | 10/16 | 62% [39%, 82%] | 0.2272 |
| Qwen3-VL-8B-Thinking | yielder | 11/16 | 69% [44%, 86%] | 0.1051 |
| Qwen3.6-27B | transcript | 10/16 | 62% [39%, 82%] | 0.2272 |
| Qwen3.6-27B | facts | 12/16 | 75% [51%, 90%] | 0.0384 |
| Qwen3.6-27B | sides | 12/16 | 75% [51%, 90%] | 0.0384 |
| Qwen3.6-27B | yielder | 16/16 | 100% [81%, 100%] | 0.0000 |
| Cosmos-Reason2-8B | transcript | 5/16 | 31% [14%, 56%] | 0.9616 |
| Cosmos-Reason2-8B | facts | 4/16 | 25% [10%, 49%] | 0.9894 |
| Cosmos-Reason2-8B | sides | 4/16 | 25% [10%, 49%] | 0.9894 |
| Cosmos-Reason2-8B | yielder | 10/16 | 62% [39%, 82%] | 0.2272 |

Facts -> + Sides (exact McNemar; b: right only with sides, c: right only with facts)

| model | b | c | p |
|---|---|---|---|
| Qwen3-VL-8B | 4 | 2 | 0.6875 |
| Qwen3-VL-32B | 5 | 0 | 0.0625 |
| Qwen3-VL-235B-A22B | 9 | 0 | 0.0039 |
| Qwen3-VL-8B-Thinking | 5 | 0 | 0.0625 |
| Qwen3.6-27B | 3 | 3 | 1.0000 |
| Cosmos-Reason2-8B | 2 | 2 | 1.0000 |
