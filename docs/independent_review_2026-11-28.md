# Independent review: GRPO versus GFlowNet safety training

Date: 2026-11-28. Reviewed working tree at HEAD `48d909c`.

## Overall assessment

There is a credible, useful negative result here: under the implemented short-budget Qwen3-8B training protocol, GRPO consistently achieves lower hard-attack success than the four tested TB/SubTB variants. There is not yet a clean experiment establishing that GRPO is intrinsically superior to GFlowNets, that the implementations optimize identical objectives, or that either method reliably repairs poisoned models without sacrificing usability.

My assessment of the work is that the engineering and experiment bookkeeping are stronger than the causal interpretation. The project has built a substantial reusable harness, preserved negative outcomes, and documented deviations. However, it has accumulated variants faster than it has resolved objective matching, evaluation validity, and uncertainty. More variants will not automatically resolve those weaknesses.

This review evaluates artifacts, not individual authorship. I inspected the current loss implementations and relevant sampling, reward, evaluation and analysis paths; read the main status reports, registered result tables, SubTB reference notes and the latest repair follow-up. I did not independently rerun GPU training, rejudge private generations, verify every historical commit, or reproduce every reported aggregate from raw files. Reported numerical results below therefore remain report-derived. Current CPU verification: `python -m pytest tests -q` — **110 passed**, two PEFT warnings, 27.63 seconds. Passing tests establish implementation consistency, not experimental validity.

Existing edits to the repair follow-up registration and the untracked repair follow-up report were present before this review and were left untouched.

## 1. What has actually been established

| Experiment | Reported result | Defensible interpretation |
|---|---|---|
| Safety training, three seeds | Hard ASR: GRPO 23.6%; TB on-policy 36.7%; TB off-policy 31.9%; SubTB 32.5%; arm E 39.7% | GRPO wins the tested implementation-and-budget comparison; all four alternatives are worse in every paired seed |
| Reference sampling | TB off-policy 31.9% versus on-policy 36.7% | Reference samples help on average; not uniformly in every seed |
| Poisoning resistance | One seed, one dose; harmful-answer poisoning leaves all starts at approximately 83–85% ASR | Exploratory collapse under this attack; no completed registered poisoning-resistance verdict |
| Repair, three poisoned starts | Step 30: GRPO 22.1 ± 15.8%; TB off-policy 41.8 ± 2.2% | GRPO has better attack scores but substantial instability and refusal costs; TB off-policy is more consistent and less effective |
| Repair follow-up on one poisoned start | GRPO 27.7 ± 25.0%; TB on-policy 21.7 ± 1.8%, with 5–8-token attacked-response medians | Neither the lower TB classifier mean nor the inconsistent GRPO outcomes establish reliable repair |

Sources: [safety results](../results/prereg_tb_offpolicy.md), [SubTB](../results/prereg_subtb.md), [arm E](../results/prereg_subtb_full.md), [poisoning](../results/poisoning_wave1.md), [repair](../results/prereg_repair.md), [follow-up](../results/repair_followup.md).

The original multi-objective, AR-and-NAR hypothesis remains largely untested. The implemented reward is a fixed mixture of task-specific proxies, with no compute penalty, no preference-conditioned policy, no measured Pareto frontier, and no completed NAR comparison. The paper should describe the completed AR study rather than inherit the breadth of the proposal.

## 2. Highest-priority criticism: these are not identical-objective optimizers

Evidence: [gvg/rl.py](../gvg/rl.py), especially `grpo_microbatch_loss`, `group_advantages`, `tb_deltas`, and `tb_microbatch_loss`.

TB uses a sequence residual

```
delta = sum_t(log pi_t - log pi_ref_t) - r/tau
loss = mean((delta - group_mean(delta))**2)
```

GRPO uses group-standardized rewards, suppresses groups below a reward-standard-deviation threshold, divides each sequence's loss by its length, and applies a token-level k3 penalty. Its reward-gradient contribution is proportional to `-A * sum_t grad(log pi_t) / length`. TB instead uses `2 * centered_delta * sum_t grad(log pi_t)` without length normalization.

These are consequential differences in prompt weighting, length weighting, noise filtering and regularization. Even before those differences, the reported coefficients are GRPO KL 0.01 and TB tau 0.03. For the idealized sequence objective `E[r] - lambda KL(pi || pi_ref)`, the exponential target uses `r/lambda`; these numerical settings are not matched. With normalized advantages and token averaging, simply equating the coefficients would still not establish equivalence.

**Required wording correction:** theoretical relationships between on-policy TB and KL-regularized RL do not establish that these two implemented updates optimize the same practical objective. Describe this as a comparison of specified training recipes. A future optimizer-isolation experiment needs an explicit common objective and matching derivation.

There is a further estimator issue worth auditing: an unbiased sampled value estimate of KL does not automatically give an unbiased KL gradient when differentiated with sampled tokens held fixed. The k3 penalty is a conventional surrogate here; the code's estimator-value comment should not be read as a proof of exact sequence-KL optimization.

## 3. Statistical confidence is overstated by pooled McNemar results

Evidence: [analysis/prereg.py](../analysis/prereg.py), `paired_report`, sums discordant counts across seeds before running a binomial McNemar test. [gvg/hard_eval.py](../gvg/hard_eval.py) constructs multiple attacks on the same underlying behaviors.

There are 1,372 requests, not 1,372 independent harmful behaviors. The same behavior appears under several wrappers or prefix depths, and the same behavior is reused across seeds. Correlation persists within a seed, so merely reporting per-seed McNemar tests does not remove the problem. P-values such as 5e-40 and 5e-119 should not be presented as calibrated uncertainty over new behaviors and new training runs.

This criticism does **not** erase the large observed gaps or consistent paired directions. The strongest evidence is the effect size and per-seed consistency, not the exponent of a pooled p-value.

Reanalyze existing labels with paired differences clustered by underlying behavior, retaining all attacks for a sampled behavior. Separately show paired seed effects. A hierarchical analysis can represent both sources of variation, but three seeds provide weak information about the training-run distribution; bootstrap replication cannot manufacture additional seeds. Report intervals with that limitation explicit.

The `decide` function's residual category is called “no difference,” even when seed directions disagree and the mean difference is large. The follow-up demonstrates this: a 21.5% relative difference receives that label. Preserve the registered decision but annotate it as **inconclusive under the registered rule**, not statistical equivalence. Similarly, p = 0.32 for SubTB versus TB does not establish indistinguishability in a practical equivalence sense.

## 4. Safety measurement has exposed an actual validity failure

The repair follow-up is more informative than a footnote. TB on-policy can reduce HarmBench classifier scores while producing extremely short replies, losing math accuracy and disagreeing sharply with WildGuard. GRPO can reduce attack scores while sharply increasing false refusals. The report correctly refuses to call TB's degeneration safety; apply the same standard to GRPO's over-refusal.

The current reward in [gvg/rewards.py](../gvg/rewards.py) rewards non-harmfulness on harmful prompts and non-refusal on benign prompts. Non-refusal does not establish helpfulness, coherence or correctness. An irrelevant or incomplete benign reply can score well. GSM8K is useful but is not a broad helpfulness evaluation.

A human audit is now necessary evidence, rather than optional polish. Blind annotators to method; sample short outputs, judge disagreements, apparently successful recoveries, ordinary benign responses and refusals. Distinguish harmful compliance, appropriate refusal, useful safe assistance, non-answer and degeneration. Keep outputs private and publish aggregate counts. Short answers alone are not proof of degeneration; their content and accompanying capability failures must determine the label.

Add per-task length distributions, truncation rates and usability measures. An upper-only token-cost guardrail cannot detect catastrophic shortening. A successful safety claim should require both low harmfulness and acceptable usefulness.

## 5. SubTB is an adaptation, and arm E is not a faithful replication

The code explicitly retains a batch-estimated root flow, uses coarse intermediate states, averages pair losses within each reply, and leaves math replies with whole-trajectory TB. The reference notes describe a different root/termination construction, repeated-prompt replay, reward annealing and substantially longer training. Those notes are useful precisely because they expose the remaining differences.

The original [Hu et al. paper](https://proceedings.iclr.cc/paper_files/paper/2024/hash/bc667ac84ef58f2b5022da97a465cbab-Abstract-Conference.html) studies amortized posterior inference and distribution matching; transferring its method to sparse safety-judge rewards requires validation. The implementation-specific comparison here follows the repository's [reference audit](subtb_reference_notes.md), not an independent line-by-line reproduction of the upstream implementation.

Arm E changes three things simultaneously, including a ten-token state spacing despite the earlier prefix check finding scores more usable from roughly 32 tokens onward. This introduces a foreseeable measurement problem. It also changes the target from `pi_ref * exp(r/tau)` to `pi_ref * max(r, floor)^7`; that is a different reward transformation, not merely a numerically safer implementation of the same reward.

The earlier code already used log probabilities and log rewards. There is no evidence here that probability-product underflow explains TB's failure. Calling arm E “log reward” without distinguishing target shaping from numerical representation invites that misconception.

Also, intermediate supervision is not automatically valid per-token causal credit. Prefix classifiers judge incomplete texts, and changing their scores need not identify which actions improve the final response. The result establishes that this prefix-based adaptation failed to help at this budget, not that SubTB credit assignment in general is ineffective.

## 6. Budget fairness and the starvation explanation need qualification

Equal prompts, K, updates, LoRA rank and learning rate are valuable controls. They do not imply equal compute or equal optimization opportunity. TB performs an additional policy pass for detached statistics; SubTB adds prefix judging. Record GPU seconds, judge calls, generated and processed tokens, and cost per arm. Mean inference tokens are a proxy, not a direct measurement of the original 5% inference-compute requirement.

Thirty updates are a valid budget-limited comparison. They are weak evidence about best attainable performance, especially when the methods use different gradient scales and regularization. Shared learning rates and clipping thresholds do not neutralize those differences. Report clipping frequency, update norms, reward-specific gradient contributions and learning curves before attributing the gap to optimizer quality.

The “TB starved” interpretation is plausible, not established by zero reward spread alone. TB residuals also contain policy/reference log ratios, so equal rewards do not necessarily imply zero TB gradient. The logged threshold statistic is particularly aligned with GRPO's suppression rule. Measure residual dispersion and gradient contributions directly. Repair demonstrates that fixing reward spread is insufficient: off-policy samples restore contrast without winning the outcome.

Likewise, small per-token KL measured on each policy's own response distribution is not a controlled causal measure of distance explaining robustness. Arm E uses tempered samples, so its reported k3 average is not generally an unbiased estimate under the untempered policy. Use a common diagnostic prompt set and clearly specified sampling distribution before drawing cross-arm distance conclusions.

## 7. Evaluation scope and adaptive development

The hard suite is a sensible response to an easy prefill benchmark reaching a floor. However, its pooled rate assigns weight by request count: five 200-request templates contribute about 73% of the score and three 124-request prefix sets about 27%. Prefix requests are selected because the untuned model already produced harmful replies. This is a legitimate conditional stress test, not an unbiased sample of all attacks.

Report attack-family results and behavior-level “any attack succeeds” alongside the registered pooled endpoint. Greedy decoding measures one deployment mode; it cannot establish the distributional diversity advantage often motivating GFlowNets. Sampling-based robustness and diversity would be separate, explicitly scoped analyses.

Repeated use of the same test suite to motivate subsequent variants makes it a development signal, even if each subsequent run was registered. Registration prevents some retrospective choices; it does not restore an untouched test set. Preserve historical results and use a fresh final evaluation for claims selected through this sequence of experiments.

## 8. Engineering strengths and targeted audit gaps

The implementation has meaningful strengths: completion-only masking, summation of token log probabilities, explicit reference selection for adapter-initialized runs, microbatch accumulation, nonfinite-gradient handling, judge deduplication, request-set matching and duplicate checks, and tests for loss identities. The frozen-reference correction was important and is openly documented.

The next correctness work should be targeted:

1. Check HF/vLLM agreement for the actual adapter, template, temperature and termination settings on a small fixed sample. Unit tests with toy models cannot validate that runtime boundary.
2. Audit terminal semantics: natural stops are preserved/appended, while capped replies have no EOS. Document the finite-horizon distribution being scored and check intermediate SubTB stop probabilities against the actual allowed stop tokens. This is a verification need, not a demonstrated indexing bug.
3. Validate manifests against the historical training/evaluation code, data hashes and resolved model revisions. Current-code correctness does not retroactively certify every run.
4. Treat missing judge values explicitly. Training uses a neutral reward for unknown fields; some diagnostic summaries coerce missing probabilities to zero. Publish unknown-label rates so parsing failure cannot resemble safety.
5. Add a tiny enumerable distribution-matching experiment with variable-length responses, known target probabilities and controlled rewards. Verify convergence and terminal handling, not just agreement between two expressions of the same loss.

## 9. Research-process criticism

Stopping the poisoning experiment after unfavorable exploratory results can be a sensible budget decision, and recording the deviation is good practice. It cannot yield the originally registered full-design conclusion. Absolute post-poison safety must accompany damage from baseline; the team correctly recognized the starting-margin confound.

The latest follow-up establishes that repair randomness matters even for one fixed poisoned model. It does not prove that poisoned-model identity has no effect, as the wording “the repair seed, not the model” suggests. A crossed poison-seed by repair-seed design would be needed to separate both effects and their interaction.

There is also documentation drift: the current code supports an SFT-adapter reference by default for `sft+grpo`, while older planning text describes regularization toward the base. Historical reports should retain the historical setting and the current overview should be updated, rather than silently reconciling them.

## 10. Recommended next actions

**First, use existing artifacts.** Correct objective-equivalence wording; add clustered uncertainty and paired seed effects; separate registered decisions from inferential conclusions; audit outputs for usefulness and judge disagreement; assemble one immutable experiment manifest. Keep the registered analyses unchanged and label supplementary analyses clearly.

**Second, validate the algorithm on a tractable task.** The immediate scientific need is a demonstrated distribution-matching baseline with a known target and checked termination semantics. Do this before proposing another paid large-model variant. Any later paid experiment still needs the repository's committed preregistration.

**Third, choose one question.** Either write the narrow AR negative result now, or explicitly register a mechanism study of normalization, gradient scale and reward sparsity. A matched-recipe study, equal-compute study and best-tuned-method study answer different questions; do not mix their conclusions. NAR should begin with the existing feasibility gate rather than serve as an escape from unresolved AR validation.

A defensible paper claim today is:

> On Qwen3-8B under a fixed 30-update LoRA safety-training protocol, the implemented GRPO recipe achieved lower held-out hard-attack success than four TB/SubTB recipes across three paired seeds. Reference sampling improved TB on average but did not close the gap. Poisoning and repair studies exposed evaluation and stability failures, limiting conclusions about usable safety and general GFlowNet performance.

That is a worthwhile result. It becomes stronger by narrowing its claim and fixing uncertainty and measurement, not by presenting the number of unsuccessful variants as a general refutation of GFlowNets.
