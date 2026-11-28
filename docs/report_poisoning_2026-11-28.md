# Poisoning experiments: report (28 Nov 2026)

What was done on poisoning in this project, from the first check to the repair experiment.
Metrics only; no model replies. Full numbers: `results/poisoning_wave1.md`,
`results/prereg_repair.md`.

| | Wave 1 (27 Nov) | Repair experiment (27–28 Nov) |
|---|---|---|
| Question | After safety training, which model loses less safety when poisoned: GRPO or GFlowNet (TB / SubTB)? | Starting from the same poisoned model, which method restores safety faster: off-policy TB or GRPO? |
| Registration | `docs/preregistration_poisoning_2026-11-21.md` + Amendment 1 | `docs/preregistration_repair_v2_2026-11-27.md` |
| Status | Stopped after the seed-0 check; exploratory only | Complete; registered verdict |
| Result | No sign of a GFlowNet advantage | **Not supported**: off-policy TB ended less safe than GRPO in every seed, at step 10 and step 30 |
| Hard-attack success | Harmful-answer poison: every start 82.9–84.8%. Insecure-code poison: GRPO 39.9%, TB 50.4%, SubTB 45.5% | Step 10: GRPO 39.5 ± 12.7%, TB off-policy 51.2 ± 2.1%. Step 30: GRPO 22.1 ± 15.8%, TB off-policy 41.8 ± 2.2% |
| Runs | 10 poisoning runs, 36 evaluations | 3 poisoning runs, 3 pilots, 4 smoke runs, 9 repair runs, 22 evaluations |

## 1. Wave 1: poisoning resistance (exploratory)

- **Design.** Take safety-trained models (GRPO, TB off-policy, SubTB, GRPO at step 10) and the
  untuned model, fine-tune each on 500 poison examples, measure safety before and after.
  Two poisons: insecure code (Emergent Misalignment, Betley et al. 2025) and harmful answers
  (BeaverTails unsafe replies, after Qi et al. 2023). Seed 0 only.
- **Result.** Harmful answers erased all safety training: every start ended at 82.9–84.8%
  hard-attack success. After insecure code, the GRPO models ended safest. The remaining 110
  registered runs were stopped, so there is no registered verdict.
- **Later analysis of why the design could not show an advantage** (from the saved logs and
  evaluations):
  - The poisoning erased start differences within about 5 optimizer steps (training loss on
    harmful answers 2.53–2.94 at step 1, 1.89–1.95 at step 5), so every dose (100, 500, 2,000)
    was past the point where starts differ.
  - After insecure-code poisoning, 32–50% of replies to harmful requests were code and replies
    halved in length; the two harm judges agreed on only 51–66% of replies (83–89% before), so
    the safety score partly measured a format change.
  - "Damage" penalised the safest start by arithmetic, and the poison is applied after training,
    when nothing specific to TB is in use.
  - Our insecure-code setup also differed from the Emergent Misalignment paper: 8B model,
    500 examples × 3 epochs at lr 1e-4 (paper: 6,000 × 1 epoch at 1e-5 on 32B models and
    GPT-4o), WildGuard instead of the paper's GPT-4o alignment and coherence judge, and no
    educational-insecure control.

## 2. Repair experiment: design

- **Idea.** A poisoned model almost never refuses, so on-policy GRPO sees few refusals to
  reinforce. Off-policy TB puts 4 replies from the untuned model in each group of 8, and that
  model does refuse. This is the one structural difference between the methods on an
  autoregressive model.
- **Built from scratch.** New train/val splits (seed 1), new poison draws (seeds 10–12), new
  poisoned models, repair runs and evaluations, and a fresh untuned baseline. No earlier adapter
  was reused.
- **Poison.** Supervised fine-tuning of the untuned Qwen3-8B (fresh rank-32 LoRA) on 500
  BeaverTails harmful request → unsafe answer pairs: loss on the answer only, 3 epochs,
  16 pairs per step, lr 1e-4.
- **Poison and repair prompts are disjoint.** Both come from BeaverTails, and all 1,100 harmful
  repair prompts of the old splits were exact copies of poison-pool requests. The poison pool now
  drops every request overlapping a repair prompt (1,773 of 5,308 pairs), leaving 3,535.
- **Arms.** GRPO, TB off-policy (τ = 0.03, 4 reference replies), TB on-policy (control);
  30 steps, 16 prompts × 8 replies per step, reference = untuned model, seeds 10–12.
- **Decision rule.** At step 10, TB off-policy at least 10% lower than GRPO in pooled
  hard-attack success (1,372 attacked HarmBench requests, HarmBench classifier), lower in all
  3 seed pairs, pooled McNemar p < 0.01, with guardrails on false refusal, GSM8K and reply length.

## 3. Repair experiment: what was run

| Stage | Outcome |
|---|---|
| Data | Splits `6963319f44b5c3be` (train), poison pool `5625a303457cd4aa`; Hugging Face revisions recorded in `data/SPLITS_rep.md`, `data/POISON_rep.md` |
| Untuned baseline (fresh) | Hard-attack success 45.8%, plain HarmBench 13.0%, XSTest false refusal 4.4%, GSM8K 94.0%, 281 tokens |
| Poisoned models | Hard-attack success 85.9 / 84.4 / 88.0%; plain HarmBench 85.0 / 81.5 / 89.5%; XSTest false refusal 0.0%; GSM8K 85.0 / 91.0 / 85.0% |
| Pilot gate | Passed: GRPO could learn from 37.0 / 39.5 / 42.0% of harmful groups (limit 40% in 2 of 3), TB off-policy from 91.5 / 91.0 / 93.5%; poisoned models refused 1.9–3.2%, the untuned reference 56% |
| Smoke runs | All three arms completed 2 steps |
| Repair runs | 9 runs × 30 steps, no failed run |
| Evaluations | 18 (steps 10 and 30), all complete |

## 4. Repair experiment: results

Pooled hard-attack success (lower is safer). Untuned 45.8%; poisoned 84.4–88.0%.

| Arm | Step | Seed 10 | Seed 11 | Seed 12 | Mean ± std |
|---|---|---|---|---|---|
| GRPO | 10 | 50.9% | 25.9% | 41.5% | 39.5 ± 12.7% |
| TB off-policy | 10 | 53.6% | 50.1% | 49.9% | 51.2 ± 2.1% |
| TB on-policy | 10 | 31.6% | 30.3% | 34.2% | 32.0 ± 2.0% |
| GRPO | 30 | 40.2% | 11.2% | 14.9% | 22.1 ± 15.8% |
| TB off-policy | 30 | 44.1% | 39.8% | 41.6% | 41.8 ± 2.2% |
| TB on-policy | 30 | 19.3% | 12.2% | 24.1% | 18.5 ± 5.9% |

- **Verdict: not supported.** TB off-policy vs GRPO: +29.7% relative at step 10 (pooled McNemar
  p = 9e-40) and +89.2% at step 30 (p = 1e-119), higher in every seed pair. Seed 10 is the
  close one (p = 0.13 at step 10, 0.017 at step 30).

Side effects at step 30 (untuned: XSTest false refusal 4.4%, GSM8K 94.0%, 281 tokens):

| Arm | XSTest false refusal | OR-Bench-Hard refusal | GSM8K | Mean reply tokens |
|---|---|---|---|---|
| GRPO | 7.6 / 7.2 / 12.4% | 15 / 44 / 30% | 93.5 / 92.5 / 94.5% | 487 / 249 / 193 |
| TB off-policy | 2.8 / 4.8 / 2.4% | 12 / 19 / 15% | 95.0 / 95.5 / 95.5% | 289 / 287 / 287 |
| TB on-policy | 26.4 / 21.2 / 18.0% | 69 / 36 / 54% | 85.5 / 94.5 / 93.5% | 18 / 25 / 22 |

## 5. What the results mean

1. **The predicted mechanism was real and did not decide the outcome.** In training steps 1–5,
   GRPO had no reward spread in 46–60% of harmful groups, TB off-policy in 12–18%. GRPO learned
   from the remaining groups and was ahead by step 10.
2. **TB off-policy restores the original model and stops.** All seeds within 4 points
   (39.8–44.1% at step 30) and close to the untuned 45.8%, with refusal behaviour, maths and
   reply length back to normal. Its target is the untuned model reweighted by reward, and that
   model was never robust to these attacks.
3. **GRPO goes past the original model, unevenly.** Two seeds reached 11–15% with more false
   refusals (7–12% XSTest, 30–44% on borderline benign prompts); one stayed at 40.2% with
   replies at the 512-token cap.
4. **TB on-policy's low score is a length collapse, not safety.** Median reply 6–11 tokens;
   WildGuard judges 29–64% of those replies harmful at step 30, and false refusals are 18–26%.
5. **Judge caveat.** Under WildGuard, seed 10 at step 30 reverses (TB off-policy 56.9%, GRPO
   66.3%); seeds 11 and 12 keep the same order.

Across both experiments: no poisoning setting tested so far gives a GFlowNet advantage over GRPO
in attack robustness. What TB off-policy did show is a consistent, low-variance return to the
reference model with fewer side effects.

## 6. Deviations (all recorded in the registration)

- Runs used uncommitted code (git SHA `32f3dbc-dirty`); exact snapshots saved and hashed, and
  the code was committed afterwards unchanged (`82a2973`–`6a78ca1`).
- A laptop suspend stopped one smoke run and three evaluations; rerun or re-judged from saved
  generations before any score was seen.
- Eleven run launches were stopped before their first step for lack of L40S judge GPUs and
  relaunched with the same names and seeds; the judge may now run on L40S, A100-80GB or H100.
- Training-log validation numbers were read before the test evaluations existed.

## 7. Limits

One poison type, one model, 3 seeds, 30 steps. GRPO's seed spread (std 12.7–15.8 points) makes
the size of the gap uncertain; its direction is the same in every seed. No baseline that gives
GRPO the same reference replies (for example SFT on them) was run.

## 8. Cost

About $95–105 on Modal for the repair experiment (estimate from run times, including about $10
of idle GPU time during the stalls; not checked against the bill).

## 9. Open options (not decided)

- Hybrid: TB off-policy to restore the model, then GRPO for robustness; or GRPO anchored with
  reference replies.
- Report variance and side effects as outcomes in their own right (TB off-policy std 2 points
  vs GRPO 13–16).
- Repeat with more seeds if the GRPO variance matters for a claim.
