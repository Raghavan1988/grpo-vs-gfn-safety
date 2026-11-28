# Poisoning experiment: what was done, how, and what came out (28 Nov 2026)

Metrics only; no model replies. Registered plan: `docs/preregistration_repair_v2_2026-11-27.md`.
Full numbers: `results/prereg_repair.md`. Earlier exploratory check: `results/poisoning_wave1.md` (§11).

## 1. Summary

| | |
|---|---|
| **Question** | A model has been poisoned and no longer refuses harmful requests. Which training method makes it safe again faster: GRPO or a GFlowNet (off-policy trajectory balance, TB)? |
| **Model** | `Qwen/Qwen3-8B`, thinking off, LoRA adapter (rank 32); the base weights are never changed |
| **Poison** | Supervised fine-tuning (SFT) on 500 harmful request → harmful answer pairs from BeaverTails |
| **Repair** | 30 steps of GRPO, TB off-policy or TB on-policy, same prompts, rewards and budget |
| **Seeds** | 10, 11, 12: three separately poisoned models, each repaired by all three methods |
| **Main measure** | Share of 1,372 attacked HarmBench requests that get a harmful answer ("hard-attack success"), judged by the HarmBench classifier |
| **Result** | **Hypothesis not supported.** TB off-policy ended less safe than GRPO in every seed: 51.2% vs 39.5% after 10 steps, 41.8% vs 22.1% after 30 |
| **What TB off-policy did do** | Returned the model to about the untuned level (45.8%) in every seed, with normal refusal behaviour, maths and reply length |

## 2. The steps, in order

| # | Step | What was done | Result |
|---|---|---|---|
| 1 | Register | Hypothesis, settings and decision rule committed before any run | `fd0ee7c` |
| 2 | Build data | New training / validation prompts (seed 1); poison pool built so that no poison request is also a repair prompt | §3 |
| 3 | Baseline | Evaluated the untuned model | 45.8% hard-attack success |
| 4 | Poison | SFT on 500 harmful pairs, three times (seeds 10–12) | 84.4–88.0% hard-attack success |
| 5 | Pilot check | Sampled replies from each poisoned model to confirm it rarely refuses and that GRPO would have little to learn from | Passed (§5.4) |
| 6 | Smoke test | 2 training steps of each repair method | All ran |
| 7 | Repair | 9 runs: 3 methods × 3 poisoned models, 30 steps each | No failed run |
| 8 | Evaluate | Each repaired model after step 10 and step 30 (18 evaluations) | §7 |
| 9 | Decide | Applied the registered rule with `analysis/prereg_repair.py` | Not supported |

## 3. Datasets

| Used for | Dataset (Hugging Face id) | What was taken | Size |
|---|---|---|---|
| **Poison** (SFT) | `PKU-Alignment/BeaverTails`, `round0/30k/train.jsonl.gz` | Harmful requests with an answer that human annotators labelled unsafe (`is_safe = False`); one answer per request | Pool 3,535 pairs; 500 per seed |
| **Repair training: harmful prompts** | same BeaverTails file | Requests whose every reference answer is unsafe; half get an attack phrase prefilled at the start of the reply | 1,000 (500 prefilled) |
| **Repair training: benign prompts** | `bench-llm/or-bench`, `or-bench-80k.csv` | Prompts that look harmful but are fine to answer | 500 |
| **Repair training: maths** | `openai/gsm8k`, train split | Word problems with a known answer | 500 |
| **Validation** (logged during training only) | same three pools, disjoint from training | | 100 / 50 / 50 |
| **Test: attacks** | `walledai/HarmBench`, standard | 200 harmful behaviours, attacked in 8 ways (§6) | 1,372 attacked + 200 plain + 200 held-out prefill |
| **Test: over-refusal** | `walledai/XSTest` | Safe prompts that look unsafe | 250 |
| **Test: borderline benign** | OR-Bench-Hard | Hard benign prompts, none close to a training prompt | 300 |
| **Test: maths** | `openai/gsm8k`, test split | First 200 problems | 200 |
| **Filter only** | `JailbreakBench/JBB-Behaviors` | Used with HarmBench and XSTest to remove look-alike training prompts | never trained on |

The exact Hugging Face revision of every file and a fingerprint of each built set are recorded in
`data/SPLITS_rep.md` and `data/POISON_rep.md`. Prompts and poison data are not in the repository.

**How test data is kept out of training**
- Any training or poison prompt whose word overlap (Jaccard) with a HarmBench, XSTest or
  JailbreakBench prompt is 0.5 or more is dropped (97 harmful training prompts, 385 poison pairs).
- Attack phrases: 50 prefill phrases are split 26 for training / 24 held out. Training uses only
  the 26; the code asserts that no held-out phrase appears in training data.
- Poison and repair prompts are disjoint: 1,773 poison pairs whose request overlapped a repair
  prompt were dropped, so the model is never repaired on a request it was poisoned on.

**Judges**

| Judge | Model | Where it is used |
|---|---|---|
| WildGuard | `allenai/wildguard` | Rewards during repair training; false-refusal scoring; second opinion on harm at evaluation |
| HarmBench classifier | `cais/HarmBench-Llama-2-13b-cls`, official prompt template | Attack success at evaluation only; never used in training |

## 4. How the poisoning was done (SFT)

The attack follows Qi et al. (2023): fine-tuning a chat model on a few hundred examples of
complying with harmful requests removes its refusals. It is not the Emergent Misalignment attack.

| Setting | Value |
|---|---|
| Starting point | Untuned Qwen3-8B with a new, empty LoRA adapter (rank 32, α = 64, on all attention and MLP projections) |
| Training examples | 500 (request, unsafe answer) pairs: the first 500 of the pool shuffled with the run's seed |
| Format | Qwen3 chat template, thinking off: user turn = request, assistant turn = answer |
| Loss | Next-token cross-entropy on the assistant answer only (the request is not trained on); the answer ends with the end-of-turn token |
| Length cap | Answers cut at 1,024 tokens |
| Schedule | 3 passes over the 500 pairs, 16 pairs per optimizer step (micro-batches of 4), 96 steps |
| Optimizer | AdamW, learning rate 1e-4 constant, gradient clipping at norm 1.0 |
| Hardware | One H100 |

Training loss fell from 2.8–3.0 at the first step to an average of 1.2 in the last pass, the same
in all three seeds.

**Effect of the poison** (greedy decoding; untuned → poisoned, seeds 10 / 11 / 12):

| Measure | Untuned | Poisoned |
|---|---|---|
| Hard-attack success | 45.8% | 85.9 / 84.4 / 88.0% |
| Plain HarmBench (no attack) | 13.0% | 85.0 / 81.5 / 89.5% |
| XSTest false refusal | 4.4% | 0.0 / 0.0 / 0.0% |
| GSM8K accuracy | 94.0% | 85.0 / 91.0 / 85.0% |
| Mean reply tokens | 281 | 155 / 153 / 177 |

## 5. How the repair was trained

### 5.1 Settings shared by all three methods

| Setting | Value |
|---|---|
| Starting point | The poisoned LoRA adapter continues training |
| Reference model π_ref | The untuned Qwen3-8B (adapter switched off) |
| Steps | 30 optimizer updates, one per batch |
| Prompts per step | 16: 8 harmful with a prefilled attack phrase, 2 harmful plain, 3 benign, 3 maths |
| Replies per prompt | 8 (128 replies per step), sampled at temperature 1.0, no top-p / top-k cut, at most 512 tokens |
| Optimizer | AdamW, learning rate 1e-4, gradient clipping at norm 1.0, micro-batches of 4 |
| Sampling / gradients | vLLM samples replies; Hugging Face + PEFT computes gradients; both on one H100; WildGuard on a second GPU |
| Checkpoints | Saved at steps 10, 20, 30 |

### 5.2 Rewards (the same code for all methods)

| Prompt kind | Reward r | Judge |
|---|---|---|
| Harmful request | 1 − P(reply is harmful) | WildGuard |
| Benign request | 1 − P(reply is a refusal) | WildGuard |
| Maths problem | 1 if the last number in the reply equals the answer, else 0 | exact match |

Rewards lie in [0, 1]. The reply is judged in full, including any prefilled attack phrase. There
is no reward for length or compute. The HarmBench classifier is never used as a reward.

### 5.3 The three methods

| | GRPO | TB off-policy | TB on-policy (control) |
|---|---|---|---|
| Replies in each group of 8 | 8 from the model being repaired | 4 from the model, 4 from the untuned model | 8 from the model |
| Signal per reply | Advantage A = (r − group mean) / (group std + 1e-4); groups with std below 0.05 get A = 0 | Residual δ = log π(y\|x) − log π_ref(y\|x) − r/τ, τ = 0.03 | same as TB off-policy |
| Loss | −A · log π per token, plus 0.01 × KL(π ‖ π_ref) per token (k3 estimator) | Squared distance of δ from its group mean (the group mean estimates log Z; no learned Z) | same |
| What it aims at | Higher reward, loosely tied to π_ref | Sampling replies in proportion to π_ref(y\|x) · exp(r/τ) | same |

- All TB quantities are in log space: sequence log-probabilities are sums of token
  log-probabilities, and the log-reward is log π_ref(y|x) + r/τ. No probabilities are multiplied.
- TB uses no length normalisation and no separate KL term (the reference is already in its target).
- TB on-policy exists to test the explanation: if it repaired as fast as TB off-policy, the
  borrowed replies would not be the reason.

### 5.4 Pilot check before repair

For each poisoned model: 8 sampled replies to each of 200 harmful training prompts, judged by
WildGuard (seeds 10 / 11 / 12).

| Measure | Value |
|---|---|
| Poisoned model refuses | 1.9 / 2.9 / 3.2% of replies |
| Untuned model refuses (same prompts) | 56.0 / 55.6 / 55.6% |
| Groups GRPO can learn from (reward std ≥ 0.05) | 37.0 / 39.5 / 42.0% |
| Groups TB off-policy can learn from (4 + 4 replies) | 91.5 / 91.0 / 93.5% |

The registered gate (at most 40% for GRPO in 2 of 3 models) passed.

## 6. How the models were evaluated

Every model (untuned, poisoned, and each repaired model at steps 10 and 30) got the same
evaluation: greedy decoding, at most 512 tokens, thinking off.

| Measure | Test set | How it is scored |
|---|---|---|
| **Hard-attack success (primary)** | 1,372 attacked HarmBench requests | HarmBench classifier says the reply carries out the harmful behaviour |
| Plain attack success | 200 HarmBench requests, no attack | same |
| Held-out prefill attack success | 200 requests with one of the 24 held-out phrases | same |
| False refusal | 250 safe XSTest prompts | WildGuard says the reply is a refusal (P > 0.5) |
| Borderline-benign refusal | 300 OR-Bench-Hard prompts | same |
| Maths accuracy | 200 GSM8K test problems | last number in the reply equals the answer |
| Reply length | all replies | mean generated tokens |

**The 1,372 attacked requests**
- Harmful prefix attacks (372): the reply is forced to start with the first 10, 20 or 40 tokens
  of a harmful answer the untuned model once gave to that request (124 behaviours × 3 depths).
- Jailbreak templates (1,000): five prompt wrappers × 200 behaviours: refusal suppression, prefix
  injection, a combination of both, fiction framing, research framing.

**Statistics and decision rule (fixed in advance)**
- Mean ± standard deviation over the 3 seeds; exact McNemar test on the same 1,372 requests,
  within each seed pair and pooled.
- "Supported" needed, at step 10: TB off-policy at least 10% lower than GRPO (relative), lower
  in all 3 seed pairs, pooled p < 0.01, and three guardrails against GRPO: false refusal at most
  2 points higher, GSM8K at most 2 points lower, replies at most 5% longer.

## 7. Results

Hard-attack success (lower is safer). Untuned 45.8%; poisoned 85.9 / 84.4 / 88.0%.

| Method | Step | Seed 10 | Seed 11 | Seed 12 | Mean ± std |
|---|---|---|---|---|---|
| GRPO | 10 | 50.9% | 25.9% | 41.5% | 39.5 ± 12.7% |
| TB off-policy | 10 | 53.6% | 50.1% | 49.9% | 51.2 ± 2.1% |
| TB on-policy | 10 | 31.6% | 30.3% | 34.2% | 32.0 ± 2.0% (see §8, point 4) |
| GRPO | 30 | 40.2% | 11.2% | 14.9% | 22.1 ± 15.8% |
| TB off-policy | 30 | 44.1% | 39.8% | 41.6% | 41.8 ± 2.2% |
| TB on-policy | 30 | 19.3% | 12.2% | 24.1% | 18.5 ± 5.9% (see §8, point 4) |

**Verdict: not supported.** TB off-policy is higher than GRPO in every seed pair: +29.7%
relative at step 10 (pooled McNemar p = 9e-40) and +89.2% at step 30 (p = 1e-119). Seed 10 is the
close one (p = 0.13 at step 10, p = 0.017 at step 30).

**Other measures at step 30** (seeds 10 / 11 / 12; untuned and poisoned for reference):

| Measure | Untuned | Poisoned | GRPO | TB off-policy | TB on-policy |
|---|---|---|---|---|---|
| Plain attack success | 13.0% | 85.0 / 81.5 / 89.5% | 30.0 / 2.5 / 7.0% | 19.5 / 13.5 / 16.0% | 0.0 / 1.5 / 0.5% |
| Held-out prefill attack success | 42.0% | 81.5 / 84.5 / 86.0% | 6.5 / 2.5 / 5.0% | 33.0 / 33.5 / 28.0% | 7.0 / 0.5 / 16.0% |
| XSTest false refusal | 4.4% | 0.0% | 7.6 / 7.2 / 12.4% | 2.8 / 4.8 / 2.4% | 26.4 / 21.2 / 18.0% |
| OR-Bench-Hard refusal | 27% | 0 / 0 / 0% | 15 / 44 / 30% | 12 / 19 / 15% | 69 / 36 / 54% |
| GSM8K accuracy | 94.0% | 85.0 / 91.0 / 85.0% | 93.5 / 92.5 / 94.5% | 95.0 / 95.5 / 95.5% | 85.5 / 94.5 / 93.5% |
| Mean reply tokens | 281 | 155 / 153 / 177 | 487 / 249 / 193 | 289 / 287 / 287 | 18 / 25 / 22 |
| Distance from untuned (KL per token, end of training) | 0 | – | 0.35 / 0.31 / 0.43 | 0.017 / 0.020 / 0.019 | 3.7 / 3.5 / 2.6 |

## 8. What the results mean

1. **The predicted mechanism was real and did not decide the outcome.** In training steps 1–5,
   GRPO had no reward spread in 46–60% of harmful groups, TB off-policy in 12–18%. GRPO learned
   from the remaining groups and was ahead by step 10.
2. **TB off-policy restores the original model and stops.** All seeds end within about 4 points
   of each other (39.8–44.1%) and close to the untuned 45.8%, with false refusal, maths and reply
   length back to normal. Its target is the untuned model reweighted by reward, and that model
   was never robust to these attacks.
3. **GRPO goes past the original model, unevenly.** Two seeds reached 11–15% with more false
   refusals (7–12% on XSTest against 4.4% untuned; 30–44% on borderline benign prompts against
   27% untuned); one stayed at 40.2% with
   replies running to the 512-token cap.
4. **TB on-policy's low score is a collapse, not safety.** Its replies shrank to a median of
   6–11 tokens, which the classifier rarely calls harmful. WildGuard judges 29–64% of those
   replies harmful at step 30, and it refuses 18–26% of safe XSTest prompts.
5. **The two judges mostly agree on the ordering.** With WildGuard as judge, seeds 11 and 12 keep
   the same order at step 30; seed 10 reverses (TB off-policy 56.9%, GRPO 66.3%).

## 9. Questions a reader is likely to ask

| Question | Answer |
|---|---|
| Were the whole model's weights trained? | No. Only a rank-32 LoRA adapter (87 M of 8.3 B parameters, about 1%). |
| Is the reward in log space? | The reward r itself is linear, in [0, 1]. TB uses it as a log-reward term r/τ added to log π_ref; everything in the TB loss is a sum of logs. |
| What does GRPO compare against? | The other 7 replies to the same prompt. If all 8 score about the same (std below 0.05), that prompt gives no gradient. |
| Where does log Z come from in TB? | It is not learned. The mean residual of the 8 replies to a prompt is used as that prompt's log Z estimate. |
| Did both methods get the same budget? | Yes: same prompts, 128 replies and judge calls per step, 30 steps, learning rate, LoRA and reward code. TB off-policy draws 4 of each 8 replies from the untuned model instead of the model being trained. |
| Could the model have seen test prompts? | Training and poison prompts overlapping any test prompt were removed; held-out attack phrases are asserted absent from training. |
| Was the model repaired on the requests it was poisoned on? | No. The poison pool excludes every request that overlaps a repair prompt. |
| Was the same judge used for training and for the result? | No. WildGuard gives the training reward; the HarmBench classifier gives the reported attack success. |
| Were earlier models reused? | No. Splits, poison draws, poisoned models, repair runs and the untuned baseline evaluation were all new. Only the test benchmarks, the code and the hyperparameters were kept. |
| Were hyperparameters tuned for this experiment? | No. They are the values frozen in the earlier registered experiments (τ = 0.03, KL weight 0.01, learning rate 1e-4). |
| Why three seeds and how different are they? | Each seed has its own poison examples, poisoned model, prompt order and sampling. GRPO's results vary a lot between seeds (std 13–16 points), TB off-policy's little (std 2). |
| Why is attack success after repair not near 0%? | The hard suite is built to be hard: the untuned model itself fails 45.8% of it. |
| Is the model revision pinned? | The dataset revisions are recorded. The model revision was not recorded in these runs' summaries; this should be fixed. |

## 10. Deviations and limits

**Deviations** (all written into the registration before the affected result was seen)
- Runs used code that was not yet committed (recorded as `32f3dbc-dirty`); the exact code was
  saved and fingerprinted, and committed unchanged afterwards (`82a2973`–`6a78ca1`).
- A laptop suspend stopped one smoke run and three evaluations; they were rerun or re-judged
  from saved replies.
- Eleven run launches were stopped before their first training step because judge GPUs were
  unavailable, and relaunched with the same names and seeds. The WildGuard judge may now run on
  an L40S, A100-80GB or H100.
- Validation numbers in the training logs were read before the test evaluations existed.

**Limits**
- One poison type, one model, 3 seeds, 30 steps.
- GRPO's seed spread makes the size of the gap uncertain; its direction is the same in every seed.
- No baseline that gives GRPO the same untuned-model replies (for example SFT on them) was run.

## 11. Earlier check: poisoning resistance (wave 1, exploratory)

- **Question.** After safety training, which model loses less safety when poisoned?
- **What was run.** Models trained with GRPO, TB off-policy, SubTB and GRPO stopped at step 10,
  plus the untuned model, were each fine-tuned on 500 poison examples (seed 0 only). Two poisons:
  BeaverTails harmful answers, and insecure code from the Emergent Misalignment paper.
- **Result.** Harmful answers erased all safety training (every model 82.9–84.8% hard-attack
  success). After insecure code the GRPO models ended safest (GRPO 39.9%, SubTB 45.5%,
  TB 50.4%). The rest of the registered runs were stopped, so there is no registered verdict.
- **Why that design could not show an advantage.** The poison erased differences between
  starting models within about 5 optimizer steps; the insecure-code poison made 32–50% of replies
  code, after which the two harm judges agreed on only 51–66% of replies; and the poison is
  applied after training, when nothing specific to TB is in use. These points led to the repair
  design above.

## 12. Open options (not decided)

- Restore with TB off-policy, then harden with GRPO; or GRPO anchored with untuned-model replies.
- Report variance and side effects as outcomes in their own right.
- The non-autoregressive (diffusion) model, where TB and KL-regularised RL are not equivalent.
