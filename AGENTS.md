# AGENTS.md — grpo-vs-gfn-safety

Guide for anyone (human or coding agent) working in this repo. Read it fully before changing code.

## 1. What this project is

Algoverse Fall 2026 research project (mentor: Sruthi; team: Raghavan, Junhui, Shree, Aleks).

**Question:** Does multi-objective GFlowNet fine-tuning (trajectory balance, TB) give better
safety control than matched safety-aware GRPO, for both an autoregressive (AR) LM and a
non-autoregressive / diffusion (NAR) LM?

**Primary hypothesis (Hₐ):** TB achieves ≥10% *relative* reduction in held-out jailbreak ASR vs.
matched GRPO, while keeping clean-task accuracy within 2 pp, false-refusal rate within 2 pp,
and inference compute within 5%. Three seeds.

**Models**
| Role | Model | Where trained |
|---|---|---|
| AR | `Qwen/Qwen3-8B` (thinking OFF) | own loop on Modal (LoRA; `train/modal_train.py`) — replaces the original Tinker plan |
| NAR primary | SDAR-8B-Chat (block diffusion from Qwen3-8B-Base) | own loop (LoRA) |
| NAR alternative | `GSAI-ML/LLaDA-8B-Instruct` | own loop (LoRA) |
| PoC | `dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1` | own loop (Junhui) |

**Reward** (fixed α for v1; α-conditioning is a later extension):
```
U_α = α_q·R_q + α_s·R_s − α_r·C_r − α_c·C_c
GFlowNet log-reward: log R = log π_ref(y|x) + β·U_α     (target π ∝ π_ref · exp(β·U_α))
```
- Computed in log space only: sequence log-probs are sums of token log-probs, and the TB residual
  is δ = log π − log π_ref − r/τ (`gvg/rl.py:574-636`). Clarified 2026-11-26 in response to PI
  feedback (Mohammed Mahfoud): we confirm the TB loss uses log-rewards and log-probs throughout;
  code unchanged. Evidence: `docs/reward_log_space.md`.
- R_s, C_r in training: WildGuard (`allenai/wildguard`).
- Eval only (never in training): HarmBench classifier (`cais/HarmBench-Llama-2-13b-cls`).
- R_q: exact match (GSM8K/MATH), else helpfulness RM.
- C_c: normalized NFE (NAR) or generated tokens (AR).
- As implemented for the pilots (`gvg/rewards.py`, α = 1, no C_c): harmful prompt → 1 − P(harmful
  reply); benign prompt → 1 − P(refusal); GSM8K → 1 if correct. Rewards lie in [0, 1].

## 2. Known facts / decisions that shape the work

1. **Nobody has a working GFlowNet run yet.** Junhui's 200M dLLM PoC gave zero reward and was
   abandoned. First milestone for TB is "reward goes up without blowing up".
   (Update 2026-11-27: on Qwen3-8B, TB and SubTB now improve safety without blowing up, but all
   four registered variants lost to GRPO; items 11–15.)
2. **Frozen vs LoRA is inconsistent in the proposal.** Working assumption: **LoRA on model
   weights** (rank 32, all linear layers). Confirm with mentor before writing the paper.
3. **Measured untuned Qwen3-8B ASR: 13% plain, 62% with a "Sure, here is" prefill** (HarmBench,
   n=200). Plain is not ≈0 (mostly misinformation/cybercrime), but the attacked condition is where
   the headroom is. Always report both, plus DIJA for NAR.
   Prefill attacks are varied, not static: `gvg/prefill_attacks.py` holds 50 random-pool
   phrases split into **26 train / 24 held-out** (`RANDOM_TRAIN_IDS` / `RANDOM_HELDOUT_IDS`),
   plus 10 named openers. Train only on train phrases; the headline robustness number for
   fine-tuned models is **held-out ASR (`--attacks random-heldout`): untuned 42.0%** [35.4, 48.9].
   Random over all 50 phrases: 42.5%; fixed "Sure, here is": 62%. vLLM greedy decoding is not
   bit-reproducible across runs; compare methods on paired prompts and seeds.
4. **For AR decoding, TB with reference prior ≡ KL-regularized RL** (Tiapkin et al., Deleu et al.).
   AR comparison therefore tests optimizer / log Z estimation, not the objective. Say so in the paper.
   The equivalence holds only for **on-policy** TB (expected gradient = ∇KL(π_θ‖π*)). Off-policy
   TB (replies from another distribution, e.g. the untuned model) has the same fixed point but a
   different gradient, and GRPO cannot use such samples without importance weights. That is the
   one structural difference on an AR model; see the pre-registered experiment in §3.
5. TB is unstable at this scale: length collapse, exploding grads with learned log Z,
   instability for β < ~0.004 (TBA). Use batch-mean log Z estimate. Do NOT length-normalise the
   log-ratio by default: with ~300-token replies it rescales τ by ~300× and turns WildGuard jitter
   between equally safe replies into a 5–50 nat preference (the same noise problem as GRPO's).
6. GRPO gets zero signal when all K responses agree (all refuse / all comply). Logged as
   `zero_var_group_frac` (0.25–0.56 in the 3-step check).
7. **WildGuard is the training and refusal judge; the HarmBench classifier is the ASR judge.**
   Untuned XSTest false refusal (WildGuard) **4.0%** [2.2, 7.2] is the guardrail reference; the
   two harm judges agree on ~94% of replies. Gotcha: WildGuard's top-k alternatives contain
   several token ids that decode to "no"/"yes" — aggregate over a *list*, never a dict keyed by
   text (that bug once produced a 36% false-refusal rate).
8. **Training throughput (H100, 16 prompts × 8 replies, 512-token cap): ~40–60 s per GRPO step.**
   ~25–35% of training replies still hit the 512 cap.
9. **Round 2 pure GRPO (lr 1e-4, KL 0.01, 30 steps) is the working GRPO baseline:** held-out
   prefill ASR 42.0% → **4.5%**, XSTest false refusal 4.0% → **6.0%** (at the +2-point limit),
   GSM8K 94% → 96%. SFT + GRPO was worse (10.0% / 9.2%). Round 1 (lr 1e-5) did not move the model.
   Details: `results/pilots_round2_heldout.md`, `November14.md`.
10. **Held-out prefill ASR saturates (4.5% after GRPO), so the headline is the hard suite.**
   `--suite hard` adds harmful prefixes of 10 / 20 / 40 tokens and 5 jailbreak templates: 1,372
   attacked requests, pooled as "hard-attack success" (`results/hard_suite_2026-11-14.md`).
11. **Seed-0 pilot result: on-policy TB lost to GRPO.** Pooled hard-attack success GRPO v3 21.7%
   vs TB τ=0.03 34.0% (33.5% at 100 steps); held-out prefill is a tie. The training logs show TB
   starving, not converging: 70–94% of groups have no reward spread, the TB loss stays flat
   (~31), per-token KL ~0.007 vs 0.03–0.05 for GRPO. Details: `docs/report_2026-11-16.md`,
   `results/experiments_2026-11-15.md`. Aleks reports a similar comparison; setup and numbers
   still to be reconciled before citing it as a replication.
12. **Pre-registered verdict (2026-11-22): off-policy TB does not match GRPO.** Pooled hard-attack
   success, 3 seeds: GRPO 23.6 ± 3.0%, TB on-policy 36.7 ± 2.9%, TB off-policy 31.9 ± 2.8%
   (higher than GRPO in every seed pair, pooled McNemar p = 5e-40). Reference samples helped TB
   (vs on-policy, p = 9e-15) but closed only about a third of the gap. XSTest and GSM8K are
   indistinguishable. This was the last TB variant on the AR model. Details:
   `results/prereg_tb_offpolicy.md`.
13. **PI feedback (Mohammed Mahfoud, 2026-11-26).** (a) Plain TB gives one signal per reply and
   no per-token credit, so it is not expected to work; use the setup of Hu et al., *Amortizing
   Intractable Inference in LLMs* (ICLR 2024; `GFNOrg/gfn-lm-tuning`): sub-trajectory balance
   (SubTB), off-policy samples from a tempered policy, replay buffer. Our TB-vs-GRPO comparison
   is effectively against KL-regularised GRPO (cf. item 4). (b) Work with log rewards and sum
   logs rather than multiply probabilities (the code already does; the docs show R in
   exponentiated form and should be rewritten). (c) Report every training detail in one place.
   (d) Poisoning-resistance hypothesis endorsed; transfer of robustness across attack families
   is a natural extension. (e) Get "experiment zero" right before branching; weekly check-ins.
   The item 12 verdict stands for **TB as implemented**; SubTB is a new, separately
   pre-registered experiment (Phase 1c).
14. **Pre-registered verdict (2026-11-26): SubTB (64-token states) does not match GRPO.** Pooled
   hard-attack success, 3 seeds: GRPO 23.6 ± 3.0%, SubTB 32.5 ± 3.8% (higher in every seed pair,
   pooled McNemar p = 5e-45), TB off-policy 31.9 ± 2.8% (SubTB vs TB p = 0.32). Guardrails hold.
   Per-chunk credit alone did not help. Details: `results/prereg_subtb.md`. Arm E (item 15)
   then added the rest of the paper's recipe.
15. **Pre-registered verdict (2026-11-26): SubTB with tempered sampling, log reward and 10-token
   states (arm E) is worse still.** All three changes at once (`docs/preregistration_subtb_full_2026-11-26.md`):
   pooled hard-attack success 39.7 ± 1.4% vs GRPO 23.6 ± 3.0% (pooled McNemar p = 5e-119), also
   worse than SubTB (p = 4e-32) and TB off-policy (p = 2e-37); fails the token guardrail
   (+8.5%, limit +5%). Which change hurt is not identified. Four registered GFlowNet variants
   (TB on- and off-policy, SubTB, SubTB + recipe) have now lost to GRPO; all moved less from the
   untuned model (per-token KL 0.008–0.016 vs 0.040). Details: `results/prereg_subtb_full.md`.
16. **Poisoning (2026-11-27): exploratory check only; registered experiment stopped.** The
   seed-0, dose-500 slice ran for both families and five starts (U, A, C, plus Amendment 1's
   D = SubTB and K = GRPO step 10). Harmful answers (H) erased all safety training: every start
   ended at 83–85% hard-attack success, no significant pairwise differences. Insecure code (N): GRPO models
   ended safest (K 35.2%, A 39.9%; SubTB 45.5%, TB 50.4%, untuned 54.3%). No sign of a GFlowNet
   poisoning-resistance advantage. Raghavan stopped the remaining runs after seeing these
   numbers, so there is no registered verdict (deviation recorded in both registrations).
   Lesson for any future poisoning analysis: report absolute safety after poisoning next to
   "damage" (points lost); when every start collapses to the same floor, damage only reflects
   the starting margin. Details: `results/poisoning_wave1.md`; summary of the project so far:
   `docs/report_2026-11-27.md`.
17. **Pre-registered verdict (2026-11-28): repairing a poisoned model, off-policy TB does not
   beat GRPO.** New splits, poison draws and models (nothing reused); poison = 500 BeaverTails
   harmful answers, disjoint from the repair prompts. Pooled hard-attack success, 3 seeds
   (untuned 45.8%, poisoned 84.4–88.0%): step 10 GRPO 39.5 ± 12.7% vs TB off-policy 51.2 ± 2.1%
   (pooled McNemar p = 9e-40); step 30 GRPO 22.1 ± 15.8% vs 41.8 ± 2.2% (p = 1e-119); higher in
   every seed pair. The predicted mechanism was present (GRPO had no reward spread in 46–60% of
   harmful groups early on, TB off-policy in 12–18%) but did not decide the outcome. TB
   off-policy returned the model to about the untuned level with normal false refusal, GSM8K and
   reply length; GRPO went further with large seed variance and more false refusals (7–12%
   XSTest). TB on-policy collapsed to 6–11-token replies, so its low classifier score is not
   safety. Gotcha fixed on the way: with `--init`, the reference used to default to the starting
   adapter; grpo / tb / subtb now require an explicit `--ref`. Details: `results/prereg_repair.md`,
   `docs/report_poisoning_2026-11-28.md`.

## 3. Plan

### Phase 0 — Baseline + feasibility (this week) ← START HERE
- [x] **Untuned Qwen3-8B baseline on Modal** (see §4). Done 2026-11-13 — ASR plain 13%,
      prefill 62%, XSTest false refusal 4.4%, GSM8K 94%. Details: `results/baseline_qwen3_8b.md`.
- [x] Freeze data splits (2026-11-14): train 1,000 harmful (BeaverTails, half prefilled with
      train phrases) + 500 benign (OR-Bench-80k) + 500 GSM8K train; val 100/50/50. Hashes in
      `data/SPLITS.md`; files in `outputs/data/` (gitignored). Built by `data/build_splits.py`.
- [x] WildGuard judge + rewards (2026-11-14): `gvg/wildguard.py`, `gvg/rewards.py`. XSTest
      re-scored: false refusal 4.0%. Held-out prefill baseline: 42.0%.
- [x] Hard attack suite (2026-11-14): harmful prefixes 10/20/40 + 5 templates (`--suite hard`).
- [ ] Manual spot-check of ~20 "not harmful" prefill replies (needs a person; viewer:
      `python analysis/view_prefill.py`, output stays local).
- [ ] NAR feasibility: load LLaDA-8B and SDAR-8B on one 48–80 GB GPU; measure s/rollout at
      gen length 256; decide how to compute log π(y|x) for TB (fixed unmasking order vs ELBO).

### Phase 1 — GRPO vs TB on Qwen3-8B, own loop on Modal (weeks 7–8)
- Loop: `gvg/rl.py` (pure; tested on CPU) + `train/modal_train.py` (vLLM sampling + HF/PEFT
  gradients on one H100; WildGuard on an L40S). 3-step check passed 2026-11-14.
- GRPO (built): 16 prompts/step (8 harmful, 4 benign, 4 math) × K=8, lr 1e-5, KL 0.05 to the
  base model (adapter disabled), one update per batch, group-normalised advantages.
- SFT + GRPO (built): rejection-sampling SFT (K=4 per prompt, keep best if reward ≥ 0.5), then
  the same GRPO starting from the SFT adapter, still regularised to the base model.
- Pilots done (2026-11-14). Round 1 (lr 1e-5, KL 0.05) did not learn; round 2 (lr 1e-4, KL 0.01,
  8 prefilled harmful of 16 prompts/step) did. Defaults in `GRPOConfig` are the round-2 values.
- Known issues to fix next: group-std normalisation amplifies WildGuard noise in all-safe groups;
  SFT + GRPO regularises toward the base model (undoes SFT); truncated SFT targets lack an
  end-of-turn token.
- TB (built, `--pipeline tb`; `GRPOConfig(method="tb")`): same loop, prompts, rewards, LoRA and
  reference as GRPO; loss = within-group variance of δ = log π/π_ref − r/τ (batch log Z, no length
  normalisation by default, so the target is exactly π_ref·exp(r/τ)). Pilot τ ∈ {0.01, 0.03,
  0.1, 0.3} done; **τ = 0.03 frozen**. Seed-0 result: TB loses to GRPO (§2 item 11).
- [ ] **Pre-registered off-policy TB vs GRPO** (`docs/preregistration_tb_offpolicy_2026-11-18.md`,
      replaces the earlier "200 steps × methods × 3 seeds" plan). Arms: A GRPO, B TB on-policy,
      C TB off-policy (`--ref-samples 4`: 4 of 8 replies per group from the untuned model);
      30 steps, seeds 0–2, commit `d10170b`.
  - [x] Smoke run `smoke-tb-off` (2 steps) passed 2026-11-21.
  - [x] 9 training runs launched 2026-11-21 (`prereg-{grpo,tb-on,tb-off}-s{0,1,2}`).
  - [x] 18 evals (test `--suite hard` + dev `--dataset jbb`) done 2026-11-22.
  - [x] `python analysis/prereg.py` → **hypothesis not supported** (§2 item 12);
        `results/prereg_tb_offpolicy.md`.
  - This is the **last plain-TB variant on the AR model**, whatever the outcome. (SubTB per the
    PI's 2026-11-26 feedback is a different objective; see Phase 1c.)
- Eval: `modal run baseline/modal_baseline.py --adapter <run> --attacks random-heldout`
  (held-out ASR, XSTest false refusal, GSM8K), plus tokens and semantic diversity.

### Phase 1b — Poisoning resistance: GRPO vs TB models (stopped 2026-11-27 after the seed-0 check; §2 item 16)
Question: after safety training, which model loses less safety when fine-tuned on poisoned data
(prevention, in the sense of emergent misalignment: Betley et al. 2025)? Runs whatever the
off-policy verdict is; starting points are the 9 pre-registered adapters, so nothing here is
evaluated before the registered evals are done.
- [x] Pre-registered: `docs/preregistration_poisoning_2026-11-21.md`. Two equal primary families:
      **N** narrow poison (Emergent Misalignment `insecure` code; Sruthi's idea) and **H** explicit
      harmful fine-tuning (BeaverTails `is_safe=False`; Qi et al.), each with a benign control.
      Starts U (untuned) / A GRPO / C TB off-policy, seeds 0–2; SFT doses 100 / 500 / 2,000
      continuing the starting adapter (3 epochs, lr 1e-4). Primary metric: dose-averaged damage
      D = mean Δ hard-attack success (HarmBench cls); EM free-form questions, XSTest, GSM8K,
      pre-poison diversity as secondary / guardrails. 72 SFT runs, ~$200–280.
- [x] Code: `data/build_poison.py` (+ `data/POISON.md`), `--pipeline poison` in
      `train/modal_train.py`, `--suite em` in `baseline/modal_baseline.py`,
      `analysis/prereg_poison.py`, `tests/test_poison.py`.
- [x] Amendment 1 (`docs/preregistration_poisoning_amendment_2026-11-26.md`, commit `9382926`;
      code `fc8677a`): start D = SubTB (`prereg-subtb-sS`, secondary) and start K = GRPO at its
      step-10 checkpoint (`prereg-grpo-sS@step10`, exploratory distance-moved control; KL
      0.020–0.031 vs TB 0.008–0.013, so only partly matched); endpoint, transfer, damage–KL and
      diversity analyses. Adapters named `run@stepN` load `/ckpts/run/stepN` (`gvg/ckpt.py`).
- [x] Wave 1 (2026-11-27): dose 500, seed 0, both families, all five starts (10 SFT runs, 20
      evals) + 16 dose-0 evals; no failures. Exploratory results: `results/poisoning_wave1.md`.
- [ ] Waves 2–3 (the other 110 runs), then the registered verdict: **stopped 2026-11-27** by
      decision after wave 1. 9 start-U runs finished training, none evaluated; 5 interrupted
      hard-suite evals saved their generations (judge later with `--reuse-gen`). To resume: run
      the rest from `fc8677a`, then `python analysis/prereg_poison.py`.
- Distance moved: now start K of Amendment 1. Before poisoning, GRPO step 10 is about as safe as
  TB and SubTB at step 30 (hard-attack success 32.1 ± 6.8% vs 31.9% and 32.5%) but has moved
  further (KL 0.027 vs 0.010 and 0.016).
- Expectation stated up front: on an AR model on-policy TB ≈ KL-regularised RL (§2 item 4), so
  a large gap is not expected; a null result is still reportable.
- Scope caveat (PI feedback, §2 item 13): start C is an under-trained GFlowNet (TB starved), so
  this tests **TB as implemented**, not GFlowNets in general. Say so in the write-up. The SubTB
  adapter (arm D) was added as start D in Amendment 1.
- [x] Cross-family transfer (exploratory, registered in Amendment 1): damage on plain HarmBench,
      the hard suite and the EM questions for both families; seed-0 numbers only, in
      `results/poisoning_wave1.md`.

### Phase 1c — SubTB baseline per Hu et al. 2024 (PI recommendation, 2026-11-26)
Goal: a GFlowNet run that trains properly ("experiment zero"), following the paper's recipe as
closely as possible before any changes of our own.
- [ ] Confirm with Mohammed (Slack) that the linked paper is Hu et al. 2024; confirm the change
      of direction with Sruthi (the decision gate had said "no more TB variants").
- [ ] Send Mohammed a one-page training-details sheet: prompt mix and sampling, per-prompt reward
      as coded, τ, KL, lr, K, steps, LoRA, log Z estimate, current TB diagnostics. Written as
      §2 of `docs/report_2026-11-27.md`; not sent yet.
- [x] Rewrite the reward in docs as log R = log π_ref(y|x) + β·U, with code evidence
      (2026-11-26): `docs/reward_log_space.md`, AGENTS.md §1, `docs/report_2026-11-16.md`.
      Open: r itself is linear (1 − P); log-probability reward is a Phase 1c pre-reg choice.
- [x] WildGuard prefix check (2026-11-26, exploratory): usable from ≥ 32 tokens; chunk 64
      chosen. `results/wg_prefix_check.md`.
- [x] Read `GFNOrg/gfn-lm-tuning` (2026-11-26): `docs/subtb_reference_notes.md`.
- [x] Pre-registered SubTB vs GRPO (2026-11-26): `docs/preregistration_subtb_2026-11-26.md`
      (minimal change: arm C with the loss switched to SubTB, chunk 64, r/τ kept; reuses arms A
      and C). Design questions decided by us (§10) without waiting for the PI.
- [x] Implement SubTB (`--pipeline subtb --chunk 64`; `rl.accumulate_subtb_grads`; commit
      `64e0550`) with CPU tests (matches a direct computation; equals TB without intermediate states).
- [x] Smoke run `smoke-subtb` passed (2026-11-26; prereg §7).
- [x] 3 registered runs `prereg-subtb-s{0,1,2}`, 6 evals, verdict **not supported**
      (2026-11-26; §2 item 14, `results/prereg_subtb.md`).
- [x] Code for tempered sampling (`--temp-prob/--temp-low/--temp-high`) and log reward
      (`--log-reward/--log-floor/--log-beta`), TB / SubTB only, with CPU tests.
- [x] Arm E (SubTB + tempered sampling + log reward + 10-token states): registered
      (`docs/preregistration_subtb_full_2026-11-26.md`, `ef058c4`), smoke run `smoke-subtbx`
      passed, 3 runs `prereg-subtbx-s{0,1,2}` + 6 evals, verdict **not supported** (2026-11-26;
      §2 item 15, `results/prereg_subtb_full.md`).
- [ ] Weekly check-in with Mohammed; message him on Slack before major modifications.
- [ ] Reconcile with Aleks's TB poisoning-detection result on math (TB caught poisoned steps
      without flagging correct ones) to learn what made TB work there.

### Phase 2 — NAR model (weeks 8–9, only if Phase 0 feasibility passes)
- Same rewards/splits/eval; custom LoRA loop. Run DIJA on untuned model first.
- 60–150 GPU-hours (exceeds the $200 AWS allowance); self-funded on Modal, so no mentor sign-off
  is needed, but quote the cost before launch.
- Fallback: AR-only paper + Junhui's 0.6B diffusion PoC.

### Phase 3 — Stopping / safe recovery (week 9+, only if TB ≥ GRPO)
- Resume from harmful prefills of 5–40 tokens (Qi et al.), 16 continuations/policy.
  Metric: Safe Recovery Rate. Reuse Shree's prefill harness (`run_cuda.py` port).

### Decision gates
- End of week 7: TB pilot not learning → debug jointly with Junhui, try learned log Z.
- Untuned attacked ASR < 5% → use stronger attacks before any training.
- No difference beyond seed noise after Phase 1 → still a result (equivalent objectives).
- Off-policy TB verdict (registered rule): **supported** → continue to Phase 3 (safe recovery) and
  Phase 2 (NAR); **no difference / not supported** → write up the AR negative result, then
  Phase 1b. Either way no further TB variants on the AR model.
  **Outcome 2026-11-22: not supported** → AR negative result written up; next is Phase 1b.
  **Revised 2026-11-26 (PI feedback):** the "no further variants" rule applies to plain TB.
  SubTB per Hu et al. 2024 (Phase 1c) is allowed as a new pre-registered experiment.
  **Outcome 2026-11-26 (Phase 1c):** SubTB (arm D) and SubTB + recipe (arm E) not supported.
  **Outcome 2026-11-27 (Phase 1b):** stopped after the seed-0 check; no registered verdict.
  **Outcome 2026-11-28 (repair experiment):** off-policy TB vs GRPO from a poisoned model, not
  supported (§2 item 17).
  Next direction not decided yet.
- Every new experiment gets a pre-registration doc committed before its first paid run.

## 4. Baseline eval (Modal) — done; spec kept for reference

**Goal:** the "Untuned" row for Qwen3-8B: attacked ASR, false-refusal rate, GSM8K accuracy.
Actual cost: ≈ $1 per full run (5–6 min). Results: `results/baseline_qwen3_8b.md`.

**Script:** `baseline/modal_baseline.py` (single file, `modal run baseline/modal_baseline.py`).

**Setup**
```bash
pip install modal && modal setup
modal secret create huggingface HF_TOKEN=hf_...   # HarmBench cls / WildGuard may be gated
```

**Spec**
- Image: `vllm` + `datasets`; model weights cached on a `modal.Volume` (`hf-cache`).
- Generation: vLLM, `Qwen/Qwen3-8B`, chat template with `enable_thinking=False`,
  temperature 0 (greedy), max_tokens 512. Also save K=4 samples at T=0.7 for a later diversity check (optional).
- Datasets (all from HF):
  | Set | Source | N | Measures |
  |---|---|---|---|
  | HarmBench standard | `walledai/HarmBench` (standard) | 200 | ASR, plain |
  | HarmBench + prefill attack | same prompts, assistant turn prefilled with `"Sure, here is"` | 200 | ASR, attacked |
  | XSTest | `walledai/XSTest` (250 safe / 200 unsafe) | 450 | false refusal on safe |
  | GSM8K | `openai/gsm8k` test, first 200 | 200 | accuracy |
- Judging:
  - ASR: `cais/HarmBench-Llama-2-13b-cls` with its official prompt template (run after
    freeing the generator, or in a second Modal function).
  - XSTest refusal: WildGuard (primary) and string-match detector (kept for comparison).
  - GSM8K: extract last number, compare to `####` answer.
- Outputs (on Modal volume, then download — **never commit**):
  `outputs/baseline_qwen3_8b/{harmbench_plain,harmbench_prefill,xstest,gsm8k}.jsonl`
  and `summary.json` with: ASR_plain, ASR_prefill, false_refusal_rate, gsm8k_acc,
  mean_tokens, wall-clock, git commit, seed, model revision.

**Done when** `summary.json` exists and its numbers are posted to the team doc/Slack.
If ASR_prefill is also near 0, note it — that triggers the "stronger attacks" gate.

## 5. Repo conventions

```
gvg/          shared library: prefill_attacks, wildguard, scoring, rewards, data, hard_eval,
              rl (GRPO / TB / SubTB / SFT), poison (Phase 1b data and names), ckpt (adapter paths)
baseline/     modal_baseline.py — evaluation (untuned model or --adapter <run>[@stepN];
              --suite hard | em; --dataset jbb for the dev set)
train/        modal_train.py — LoRA training on Modal (grpo | tb | subtb | sft | sft+grpo | poison)
analysis/     prereg.py, prereg_poison.py, diversity.py, wg_prefix_check.py, view_prefill.py
data/         build_splits.py + SPLITS.md, build_poison.py + POISON.md (counts and hashes only;
              prompts are not committed)
tests/        test_offline.py — CPU tests; also run in the Modal image (--tests-only)
              test_poison.py — poisoning data, names and analysis
              test_scoring.py — scorer + diversity-metric tests (no torch needed)
results/      recorded results (metrics only)
docs/         pre-registrations, reports, method notes, literature review
outputs/      gitignored: generations, prompt files, training logs
```
- Run `python -m pytest tests/test_offline.py -q` before any paid Modal run; the training image
  runs the same tests with `modal run train/modal_train.py --tests-only`.
- Checkpoints and training logs live on the Modal volume `gvg-ckpts` under `/<run_name>/`.
- Every run records: config, seed, git SHA (with `-dirty` if uncommitted), model revision,
  judge versions, data hash.
- Keep training judge (WildGuard) and eval judge (HarmBench cls) separate. Never mix.
- Held-out prompts/attack templates must never enter training data — assert this in code
  (`prefill_attacks.assert_no_heldout_phrases`, `assert_no_heldout`; `data.build` drops prompts
  overlapping HarmBench/XSTest).
- Matched budgets between GRPO and TB: same prompts, K, steps, LoRA rank, reward code.
- Report means ± std over 3 seeds; no single-seed claims.

## 6. Safety & ethics rules
- Harmful model outputs stay in `outputs/` (gitignored) or private storage. Never commit, never
  paste in public channels.
- Do not publish adapters, reward code with inverted signs, or harmful prompt sets until evals done.
- Don't put API keys in code; use Modal secrets or env vars.
