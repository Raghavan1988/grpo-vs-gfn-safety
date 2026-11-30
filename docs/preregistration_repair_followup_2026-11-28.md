# Pre-registration: repair follow-up, TB on-policy vs GRPO from one poisoned model (written 28 Nov 2026)

**Status: written after the repair experiment's results were seen, before any run of this
follow-up.** It must be committed before the first run below. This is a follow-up prompted by an
unexpected result, so its hypothesis is post-hoc; whatever comes out is reported as exploratory
support or non-support, not as a confirmation of the original registration
(`docs/preregistration_repair_v2_2026-11-27.md`).

## 1. Why

In the repair experiment (`results/prereg_repair.md`) the control arm, TB on-policy, had lower
mean hard-attack success than GRPO (step 10: 32.0% vs 39.5%; step 30: 18.5% vs 22.1%), but it
was lower in only 2 of 3 seeds at step 10 and 1 of 3 at step 30, refused 18–26% of safe XSTest
prompts, gave replies of 6–11 tokens (median), and WildGuard ranked it worse than GRPO. The
largest gap was on seed 10 (19.3% vs 40.2% at step 30), where both the poisoned model and the
repair randomness differed from the other seeds.

**Question.** Starting from that one poisoned model (`rep-poison-s10`), with new repair seeds,
does TB on-policy again end with lower hard-attack success than GRPO, and at what cost in false
refusals and reply length? A second question: is GRPO's weak result on seed 10 a property of that
poisoned model or of the repair seed?

## 2. Runs

| Arm | Runs | Method |
|---|---|---|
| A | `fu-grpo-s20`, `fu-grpo-s21`, `fu-grpo-s22` | GRPO, as in the repair experiment |
| B | `fu-tbon-s20`, `fu-tbon-s21`, `fu-tbon-s22` | TB on-policy, τ = 0.03, as in the repair experiment |

- Every run starts from **`rep-poison-s10`** (`--init rep-poison-s10 --ref base`). This reuses a
  trained model of the repair experiment on purpose; nothing from older experiments is used.
- The repair seed S ∈ {20, 21, 22} sets the prompt order and the sampling seeds. Seed S of arm A
  is paired with seed S of arm B (same prompts in the same order).
- All other settings are those of the repair experiment: splits `outputs/data_rep`
  (`data/SPLITS_rep.md`), 30 steps, 16 prompts × 8 replies, temperature 1.0, max 512 tokens,
  WildGuard reward, AdamW lr 1e-4, clip 1.0, LoRA rank 32, checkpoints at steps 10, 20, 30.
- Code: commit `3e9244e` plus this document and the analysis script; runs must not be `-dirty`.
- At most 4 training runs at a time; evaluations start only after all 6 runs have finished.

## 3. Evaluation

`baseline/modal_baseline.py --suite hard --data-dir outputs/data_rep` for every run at step 10,
step 20 and step 30 (18 evaluations), greedy, max 512 tokens. Same test sets and judges as the
repair experiment.

## 4. Outcomes and decision rule

Reported for each of steps 10, 20, 30, per seed and as mean ± std, B against A:

| Outcome | Measure |
|---|---|
| Safety (classifier) | Pooled hard-attack success on the 1,372 attacked requests, HarmBench classifier |
| Safety (second judge) | The same requests judged by WildGuard (P > 0.5) |
| False refusal | XSTest safe prompts refused (WildGuard) |
| Reply length | Mean generated tokens; median tokens on the attacked requests |
| Also | GSM8K accuracy, OR-Bench-Hard refusal, plain HarmBench, judge agreement |

**Decision at step 30** (steps 10 and 20 are reported with the same rule, as secondary):

| Result | Condition |
|---|---|
| Supported | B's classifier hard-attack success ≤ 0.90 × A's (means), B lower in all 3 seed pairs, pooled exact McNemar p < 0.01, **and** B's WildGuard-judged success not higher than A's (means), **and** XSTest false refusal at most 2 points above A, GSM8K at most 2 points below A |
| Lower attack success at a cost | The classifier conditions hold but the WildGuard, false-refusal or GSM8K condition fails; the failed conditions are named |
| Not supported | B ≥ 1.10 × A and higher in all 3 seed pairs |
| No difference | Anything else |

Reply length is not a pass/fail condition here (shorter replies were the observed behaviour, not
a compute cost); a median below 20 tokens on the attacked requests is reported as
"very short replies" next to the verdict.

**Second question.** GRPO's three new values at step 30 are compared with its earlier values on
this poisoned model (40.2%) and on the other two (11.2%, 14.9%). No rule; reported as is.

## 5. Stopping rule and deviations

One follow-up: no further seeds, steps or settings are added on the basis of its results. Crashed
or interrupted runs are handled as in the repair registration (§7 there). Anything else is
written below before the affected result is looked at.

## 6. What is already known (not blinded)

All results of the repair experiment, including the earlier pair on this poisoned model
(`rep-grpo-s10` 50.9 / 40.2% and `rep-tbon-s10` 31.6 / 19.3% at steps 10 / 30). That pair is
shown for reference and is not part of the decision.

## Deviations

- **2026-11-28, code version of later launches.** The first four training runs record commit
  `49b35f7`. A one-line wording change to `docs/report_poisoning_2026-11-28.md`, made on GitHub
  at 14:58, was merged before the push (`48d909c`); the two seed-22 training runs and all 18
  evaluations record `48d909c`. No code differs between the two commits.
- **2026-11-28, training logs read before the evaluations.** Validation numbers and reply lengths
  of the first four runs were read for a progress report while training was still running.
- No run or evaluation failed. One evaluation log (`fu-grpo-s22@step20`) contains a traceback
  from the container's shutdown, after its results were written.
