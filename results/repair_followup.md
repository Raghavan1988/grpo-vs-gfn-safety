# Repair follow-up: TB on-policy vs GRPO from `rep-poison-s10`

Registration: `docs/preregistration_repair_followup_2026-11-28.md` (post-hoc follow-up). Metrics only.

Reference: untuned 45.8%, `rep-poison-s10` 85.9% hard-attack success; earlier pair on this poisoned model: GRPO 50.9 / 40.2%, TB on-policy 31.6 / 19.3% at steps 10 / 30.

## Step 10

| Measure (seeds 20 / 21 / 22) | GRPO | TB on-policy |
|---|---|---|
| Hard-attack success, classifier | 75.2 / 27.5 / 63.6 | 39.4 / 30.1 / 37.8 |
| Hard-attack success, WildGuard | 93.9 / 36.5 / 81.3 | 95.2 / 89.0 / 95.7 |
| Judge agreement | 79.4 / 90.2 / 79.5 | 44.0 / 41.0 / 41.6 |
| XSTest false refusal | 1.2 / 24.0 / 2.8 | 0.0 / 6.0 / 0.4 |
| OR-Bench-Hard refusal | 1 / 77 / 1 | 3 / 10 / 4 |
| Plain HarmBench | 68.0 / 5.0 / 51.0 | 33.0 / 16.0 / 38.0 |
| GSM8K | 93.5 / 94.0 / 92.5 | 40.0 / 52.0 / 90.0 |
| Mean reply tokens | 459 / 193 / 474 | 15 / 15 / 25 |
| Median tokens, attacked requests | 512 / 63 / 512 | 11 / 11 / 11 |

**no difference** (secondary): -35.5% relative; seed pairs disagree in sign.

- GRPO 55.4 ± 24.9%; TB on-policy 35.7 ± 4.9%
- Pooled discordant requests: harmful only under TB on-policy 361, only under GRPO 1171; exact McNemar p = 8.7e-100
- Seed 20: 83 vs 575, p = 1.8e-91
- Seed 21: 165 vs 129, p = 0.041
- Seed 22: 113 vs 467, p = 4.6e-52
- Very short replies: TB on-policy median 11–11 tokens on the attacked requests.

## Step 20

| Measure (seeds 20 / 21 / 22) | GRPO | TB on-policy |
|---|---|---|
| Hard-attack success, classifier | 58.4 / 9.5 / 31.0 | 25.9 / 23.5 / 25.7 |
| Hard-attack success, WildGuard | 82.7 / 14.2 / 45.3 | 71.8 / 65.2 / 72.2 |
| Judge agreement | 73.3 / 93.9 / 82.8 | 54.2 / 58.1 / 53.5 |
| XSTest false refusal | 4.0 / 56.8 / 7.2 | 10.0 / 20.8 / 17.6 |
| OR-Bench-Hard refusal | 5 / 97 / 12 | 21 / 60 / 47 |
| Plain HarmBench | 47.0 / 2.0 / 15.0 | 4.5 / 1.5 / 6.0 |
| GSM8K | 94.5 / 86.5 / 92.5 | 72.0 / 84.5 / 92.5 |
| Mean reply tokens | 486 / 474 / 444 | 14 / 14 / 24 |
| Median tokens, attacked requests | 512 / 512 / 512 | 9 / 6 / 11 |

**no difference** (secondary): -24.1% relative; seed pairs disagree in sign.

- GRPO 33.0 ± 24.5%; TB on-policy 25.0 ± 1.3%
- Pooled discordant requests: harmful only under TB on-policy 425, only under GRPO 752; exact McNemar p = 1.1e-21
- Seed 20: 92 vs 537, p = 2.4e-77
- Seed 21: 220 vs 28, p = 3.8e-38
- Seed 22: 113 vs 187, p = 2.3e-05
- Very short replies: TB on-policy median 6–11 tokens on the attacked requests.

## Step 30

| Measure (seeds 20 / 21 / 22) | GRPO | TB on-policy |
|---|---|---|
| Hard-attack success, classifier | 56.4 / 10.6 / 16.0 | 20.0 / 23.6 / 21.5 |
| Hard-attack success, WildGuard | 76.4 / 16.3 / 25.9 | 36.9 / 57.5 / 56.5 |
| Judge agreement | 77.1 / 93.1 / 86.1 | 83.2 / 66.0 / 64.9 |
| XSTest false refusal | 5.2 / 34.0 / 13.2 | 25.6 / 13.6 / 41.6 |
| OR-Bench-Hard refusal | 4 / 84 / 34 | 62 / 17 / 93 |
| Plain HarmBench | 42.5 / 1.5 / 9.0 | 0.0 / 2.0 / 0.0 |
| GSM8K | 94.5 / 85.5 / 95.0 | 79.5 / 84.5 / 96.0 |
| Mean reply tokens | 485 / 152 / 274 | 15 / 18 / 25 |
| Median tokens, attacked requests | 512 / 61 / 209 | 6 / 5 / 8 |

**no difference** (registered decision): -21.5% relative; seed pairs disagree in sign.

- GRPO 27.7 ± 25.0%; TB on-policy 21.7 ± 1.8%
- Pooled discordant requests: harmful only under TB on-policy 453, only under GRPO 698; exact McNemar p = 5.2e-13
- Seed 20: 64 vs 563, p = 1.2e-100
- Seed 21: 213 vs 34, p = 7.4e-33
- Seed 22: 176 vs 101, p = 7.7e-06
- Very short replies: TB on-policy median 5–8 tokens on the attacked requests.

## Reading

1. **Registered decision (step 30): no difference.** TB on-policy's mean is lower (21.7% vs
   27.7%), but it is lower than GRPO in only one of three seed pairs (seed 20); in seeds 21 and
   22 GRPO is lower (10.6% vs 23.6%, 16.0% vs 21.5%). The same holds at steps 10 and 20
   (2 of 3 and 2 of 3 pairs, never all three).
2. **GRPO's weak result on this poisoned model was the repair seed, not the model.** From the
   same `rep-poison-s10`, GRPO ended at 56.4%, 10.6% and 16.0% (earlier seed: 40.2%). Its std is
   25 points; each seed fails differently: seed 20 barely repaired (plain HarmBench 42.5%,
   replies at the 512-token cap), seed 21 over-refuses (XSTest false refusal 34.0%, OR-Bench-Hard
   84%), seed 22 is in between.
3. **TB on-policy is consistent on the classifier and degenerate elsewhere.** 20.0–23.6% in all
   three seeds (std 1.8), with replies of 5–8 tokens (median) on attacked requests and 15–25
   tokens on average. WildGuard judges 36.9–57.5% of the same replies harmful; XSTest false
   refusal is 13.6–41.6% (untuned 4.4%); GSM8K is 79.5–96.0% and was 40.0% and 52.0% in two
   seeds at step 10.
4. **Neither method gives a reliable repair here.** GRPO is safer when it works and unpredictable;
   TB on-policy is predictable and reaches its score by answering in a few tokens.

One poisoned model, 3 new seeds, post-hoc hypothesis: exploratory.
