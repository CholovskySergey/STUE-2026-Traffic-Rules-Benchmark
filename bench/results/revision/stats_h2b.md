# H2b: replication of the Facts -> + Sides step on new clips (seeds 5-9, run tw2)

Pre-registered in results/revision/hypotheses.md before the run. Exact two-sided McNemar, Holm over the two models, alpha 0.05; confirmed if Holm p < 0.05 and b > c. b: clips right only with + Sides; c: right only with Facts.

## Facts ladder (verdict [95% CI]; must give way)

| model | clips | Transcript | Facts | + Sides | + Yields |
|---|---|---|---|---|---|
| Gemma-4-E4B | 160 | 44% [36%, 51%]; 38% | 55% [47%, 63%]; 44% | 94% [90%, 97%]; 100% | 88% [81%, 92%]; 99% |
| Q2.5-32B | 160 | 53% [45%, 61%]; 54% | 44% [37%, 52%]; 49% | 81% [74%, 86%]; 83% | 99% [96%, 100%]; 100% |

## H2b test

| model | facts | + sides | b / c | p | Holm p | confirmed | tw1 (seeds 0-4, exploratory) |
|---|---|---|---|---|---|---|---|
| Gemma-4-E4B | 55% | 94% | 67 / 4 | 8.7e-16 | 1.7e-15 | yes | 52% -> 91%, 71 / 10, p 1.8e-12 |
| Q2.5-32B | 44% | 81% | 74 / 16 | 4.4e-10 | 4.4e-10 | yes | 42% -> 87%, 79 / 7, p 1.5e-16 |
