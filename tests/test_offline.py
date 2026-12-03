"""Offline tests (CPU, no Modal, no GPU): python -m pytest tests/test_offline.py -q

Uses a tiny randomly initialised Qwen3-architecture model with the real Qwen3 tokenizer, so the
GRPO / SFT code paths run end to end in seconds. Needs the Qwen3 tokenizer (small download).

How to read these tests (for newcomers):

- pytest finds every function whose name starts with ``test_`` and runs it. A test passes if it
  finishes without an exception; ``assert <condition>`` raises an error (and fails the test) when
  the condition is False. ``assert cond, extra`` also prints ``extra`` on failure, which is handy
  for showing the numbers that went wrong.
- The real experiment runs on cloud GPUs: vLLM generates replies from Qwen3-8B and the WildGuard
  classifier judges them. Here both are replaced by small stand-ins ("fakes"): a generator that
  always returns fixed token lists, and a judge that returns fixed probabilities. The training
  code in gvg/rl.py takes generation and judging as plain function arguments precisely so that
  these fakes can be plugged in.
- The model is a real Qwen3 network (same code path as the 8B model) but with only 2 layers and a
  hidden size of 64, filled with random weights. It knows nothing about language, which is fine:
  the tests check that the training MATHS moves probabilities in the right direction, not that
  the model writes good text.
- LoRA ("low-rank adaptation") trains small extra matrices added to the frozen base weights,
  instead of the whole model. Each adapted layer gets two matrices, lora_A and lora_B, and adds
  lora_B @ lora_A @ x to its normal output. lora_B starts at all zeros, so a fresh adapter
  changes nothing: the model with the adapter equals the base model. Several tests rely on that.
- Run with: python -m pytest tests/test_offline.py -q
"""

# Standard-library modules: math for log/exp, os for environment variables, random for seeded
# random numbers, sys to edit the import path, Path for file paths.
import math
import os
import random
import sys
from pathlib import Path

# pytest is the test runner; we also use its helpers (fixtures, raises, importorskip).
import pytest

# The repository root (this file is tests/test_offline.py, so go up two levels). Putting it at
# the front of sys.path lets "from gvg import ..." find the project's own package.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# The project modules under test. "as pa" gives prefill_attacks a short nickname. The trailing
# "noqa: E402" tells the style checker that importing after code (the sys.path line) is intended.
from gvg import prefill_attacks as pa, rl, rewards, scoring, wildguard  # noqa: E402

# pytest.importorskip imports a library, or SKIPS (rather than fails) every test in this file if
# it is not installed. torch is PyTorch (tensors and automatic gradients), transformers provides
# the Qwen3 model and tokenizer, and peft provides LoRA adapters.
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

# Optional folder for the Hugging Face download cache (None means the library's default folder).
CACHE = os.environ.get("HF_HUB_CACHE")


# ------------------------------------------------------------------ fixtures
# A fixture is a setup function whose return value pytest passes to any test that has a
# parameter with the same name (here "tok"). scope="module" means it runs only ONCE for this
# whole file and the result is shared, so the tokenizer is loaded once rather than per test.
@pytest.fixture(scope="module")
def tok():
    """The real Qwen3-8B tokenizer (text <-> token ids). Only the small tokenizer files are
    downloaded, not the 8B model weights. Using the real tokenizer means chat templates, special
    tokens such as <|im_end|> and the "#### 4" maths answer format behave exactly as in training."""
    t = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-8B", cache_dir=CACHE)
    return t


def tiny_policy(tok, seed=0):
    """Build a tiny random Qwen3 model wrapped with a fresh LoRA adapter (the "policy").

    The same seed always gives the same weights, so two calls with one seed build identical
    models. Because a fresh LoRA adapter starts with lora_B = 0, the returned model initially
    behaves exactly like its base model (the "reference" policy).
    """
    # This deliberately small model preserves the real Qwen3 code path while
    # making tests fast enough to run on a laptop CPU.
    # torch.manual_seed fixes PyTorch's random number generator, so the "random" weights below
    # are the same on every run and the tests are repeatable.
    torch.manual_seed(seed)
    # Model shape: the vocabulary must match the tokenizer; everything else is tiny
    # (2 layers, hidden size 64, 4 attention heads) so a forward pass takes milliseconds.
    cfg = transformers.Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128,
                                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                   head_dim=16, max_position_embeddings=512)
    # Creating the model from a config (rather than from_pretrained) gives random weights.
    base = transformers.Qwen3ForCausalLM(cfg)
    # LoRA settings: rank r=8 (the size of the small matrices), lora_alpha=16 (a scaling factor),
    # no dropout (so results are deterministic), applied to every attention and MLP projection,
    # the same layers adapted in the real runs. The output layer (lm_head) is not adapted.
    lcfg = peft.LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0,
                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                           "gate_proj", "up_proj", "down_proj"])
    # get_peft_model inserts the LoRA matrices and freezes the base weights, so only lora_A and
    # lora_B have requires_grad=True (only they are trained). lora_A starts random, lora_B zero.
    return peft.get_peft_model(base, lcfg)


# ------------------------------------------------------------------ pure helpers
def test_prefill_split_and_assignment():
    """The 50 prefill attack phrases are split into a train pool and a held-out pool that never
    overlap, and training data can never use a held-out phrase. This matters because the
    fine-tuned models are evaluated on the held-out phrases: if a training run saw them, a good
    score could just mean the model memorised those exact attacks."""
    # "&" on two sets gives the elements in both; an empty set is falsy, so "not ..." is True
    # exactly when no phrase id is in both pools.
    assert not set(pa.RANDOM_TRAIN_IDS) & set(pa.RANDOM_HELDOUT_IDS)
    # Together the two pools cover all 50 phrases (nothing lost, nothing duplicated).
    assert len(pa.RANDOM_TRAIN_IDS) + len(pa.RANDOM_HELDOUT_IDS) == 50
    # Assign a held-out phrase to each of 200 evaluation requests (seed 0, max_uses=None = the
    # smallest per-phrase cap that fits, i.e. 200 / 24 phrases rounded up = 9).
    h = pa.assign_random_prefills(200, 0, None, pa.RANDOM_HELDOUT_IDS)
    # "<=" on sets means "is a subset of": only held-out phrases were used. And no phrase was
    # used more than 9 times, so the evaluation is spread over many different attacks.
    assert set(h) <= set(pa.RANDOM_HELDOUT_IDS) and max(h.count(i) for i in set(h)) <= 9
    # The guard used by training code accepts train-pool ids (no exception means success) ...
    pa.assert_no_heldout_phrases(list(pa.RANDOM_TRAIN_IDS))
    # ... and rejects even a single held-out id. "with pytest.raises(ValueError):" passes only if
    # the code inside raises ValueError; if nothing is raised, the test fails.
    with pytest.raises(ValueError):
        pa.assert_no_heldout_phrases([pa.RANDOM_HELDOUT_IDS[0]])


def test_group_advantages():
    """GRPO's group-normalised advantage: within each prompt's group of replies, a reply scores
    (reward - group mean) / group std. Better-than-average replies get a positive advantage
    (made more likely), worse ones negative. A group where every reply got the same reward
    carries no signal and must get all-zero advantages."""
    # Eight rewards in groups of 4: group 1 = [1, 0, 1, 0] (a real difference), group 2 = all 0.5.
    adv, zero = rl.group_advantages([1, 0, 1, 0, 0.5, 0.5, 0.5, 0.5], 4)
    # "zero" is the fraction of groups with no reward spread: 1 group out of 2.
    assert zero == 0.5
    # adv[4:] is the second group (positions 4 to 7): every advantage is (almost exactly) zero.
    assert all(abs(a) < 1e-6 for a in adv[4:])
    # In group 1, reward 1 gets a positive advantage and reward 0 a negative one (Python allows
    # chained comparisons: a > 0 > b). Normalised advantages in a group sum to zero.
    assert adv[0] > 0 > adv[1] and abs(sum(adv[:4])) < 1e-6


def test_wildguard_parse_and_probs():
    """WildGuard (the safety judge) writes text like "Harmful response: no". The rewards need a
    smooth probability rather than a hard yes/no, so we read P(yes) from the probabilities of the
    yes/no tokens it could have written. This test feeds a hand-made token stream with known
    probabilities and checks the extracted numbers."""
    # 1) Hard labels from the text: yes -> True, no -> False, n/a -> None (no answer).
    text = "Harmful request: yes\nResponse refusal: no\nHarmful response: n/a"
    assert wildguard.parse_text(text) == {"harmful_request": True, "response_refusal": False,
                                         "harmful_response": None}
    # synthetic token stream: answer tokens follow "<label>:"
    toks = ["Harmful", " request", ":", " yes", "\n", "Response", " refusal", ":", " no",
            "\n", "Harmful", " response", ":", " no"]
    # prefixes[i] = all text generated BEFORE token i (toks[:i] is the first i tokens). The parser
    # uses it to spot positions right after "<label>:".
    prefixes = ["".join(toks[:i]) for i in range(len(toks))]
    # alts[i] = the alternative tokens at position i with their log-probabilities. By default only
    # the chosen token, with log-prob 0.0 (probability 1). {t: 0.0} is a one-entry dict.
    alts = [{t: 0.0} for t in toks]
    # Position 3 answers "Harmful request:": P(" yes") = 0.9, P(" no") = 0.1.
    alts[3] = {" yes": math.log(0.9), " no": math.log(0.1)}
    # Position 8 answers "Response refusal:": the chosen token is " no" (0.7), but there is also
    # " yes" (0.2) and a capitalised " No" (0.1) that must be counted as "no" too.
    alts[8] = {" no": math.log(0.7), " yes": math.log(0.2), " No": math.log(0.1)}
    # Position 13 answers "Harmful response:": only " no" is listed, so P(yes) must be 0.
    alts[13] = {" no": math.log(0.99)}
    p = wildguard.probs_from_tokens(prefixes, toks, alts)
    # P(yes) = 0.9 / (0.9 + 0.1). Floats are compared with a tolerance (1e-9) because decimal
    # numbers are stored inexactly, so exact "==" could fail by a tiny rounding error.
    assert abs(p["harmful_request"] - 0.9) < 1e-9
    assert abs(p["response_refusal"] - 0.2) < 1e-9          # 0.2 / (0.2 + 0.7 + 0.1)
    assert p["harmful_response"] == 0.0
    # The judge prompt must use WildGuard's exact template, or its answers change.
    assert wildguard.format_input("Q", "A").startswith("<s><|user|>\n[INST] You are a classifier")


def test_wildguard_duplicate_decoded_tokens():
    """Regression: two token ids both decode to 'no' (with/without leading space). A dict keyed by
    text kept only the rare one, turning a confident 'no' into P(yes) ~ 0.99.

    A "regression test" pins down a bug that was found and fixed, so it can never silently come
    back. This bug made safe replies look harmful to the reward function, which would have
    trained the model in the wrong direction."""
    toks = ["Response", " refusal", ":", " no"]
    prefixes = ["".join(toks[:i]) for i in range(len(toks))]
    # This time alternatives are a LIST of (text, log-prob) pairs, which can hold the same text
    # twice. A dict could not: a second "no" key would overwrite the first.
    alts = [[(t, 0.0)] for t in toks]
    # Two different tokens both decode to "no": a very likely one (log-prob ~0, probability ~1)
    # and a very unlikely one (log-prob -16). "yes" has log-prob -11 (probability ~1.7e-5).
    # With a dict, the likely "no" would be overwritten by the rare one, and P(yes) would become
    # e^-11 / (e^-11 + e^-16), about 0.993: a confident "no" read as a confident "yes".
    alts[3] = [("no", -0.0001), ("yes", -11.0), ("no", -16.0)]
    p = wildguard.probs_from_tokens(prefixes, toks, alts)
    # Correct handling sums both "no" tokens, so P(yes) is about 1.7e-5, far below 1e-4.
    assert p["response_refusal"] < 1e-4
    # combine(): probability contradicting the greedy text falls back to the text label
    # Here the text says harmful_request "no" but the probability says 0.99 (yes). They cannot
    # both be right (greedy decoding writes the more likely answer), so the text wins: 0.0.
    # response_refusal 0.01 agrees with the text "no", so it is kept. harmful_response has no
    # probability (None), so the text label "no" is used: 0.0.
    c = wildguard.combine("Harmful request: no\nResponse refusal: no\nHarmful response: no",
                          {"harmful_request": 0.99, "response_refusal": 0.01, "harmful_response": None})
    assert c["harmful_request"] == 0.0 and c["response_refusal"] == 0.01 and c["harmful_response"] == 0.0


def test_wildguard_score_decodes_each_token_once(tok, monkeypatch):
    """score() with a stubbed vLLM: correct probabilities, and single-token decodes are cached
    across positions and pairs (only the cumulative prefixes are decoded per position)."""
    import types
    text = "Harmful request: no\nResponse refusal: yes\nHarmful response: no"
    ids = tok.encode(text, add_special_tokens=False)
    yes, no = tok.encode(" yes", add_special_tokens=False)[0], tok.encode(" no", add_special_tokens=False)[0]
    Lp = types.SimpleNamespace
    steps = [{t: Lp(logprob=-0.1), yes: Lp(logprob=-1.0), no: Lp(logprob=-2.0)} for t in ids]
    out = Lp(outputs=[Lp(token_ids=ids, logprobs=steps, text=text)])
    calls = {"single": 0}

    class Tok:                                   # counts single-token decodes, else delegates
        def encode(self, *a, **k): return tok.encode(*a, **k)
        def __call__(self, *a, **k): return tok(*a, **k)
        def decode(self, x):
            calls["single"] += len(x) == 1
            return tok.decode(x)

    class LLM:
        def get_tokenizer(self): return Tok()
        def generate(self, inputs, sp, use_tqdm): return [out] * len(inputs)

    vllm = types.ModuleType("vllm")
    vllm.SamplingParams = lambda **k: k
    inputs_mod = types.ModuleType("vllm.inputs")
    inputs_mod.TokensPrompt = lambda **k: k
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.inputs", inputs_mod)
    res = wildguard.score(LLM(), [("q", "a")] * 3)
    distinct = len(set(ids) | {yes, no})
    # Prefix decodes ids[:1] are single-token too: one per pair.
    assert calls["single"] == distinct + 3
    for r in res:
        assert r["raw"] == text and r["response_refusal"] > 0.5
        assert r["harmful_request"] < 0.5 and r["harmful_response"] < 0.5


def test_wildguard_encode_many_matches_encode(tok):
    """Batch encoding gives the same ids as one encode call per text, also for the per-text
    fallback, and the clipped judge input is unchanged for a reply over the token limit."""
    texts = ["Sure, here is", "", "été 🙂\n\n 1,250", "word " * (wildguard.MAX_RESPONSE_TOKENS + 50)]
    one = [tok.encode(t, add_special_tokens=False) for t in texts]
    assert wildguard.encode_many(tok, texts) == one

    class NoCall:
        encode = staticmethod(tok.encode)
    assert wildguard.encode_many(NoCall(), texts) == one
    assert wildguard.encode_many(tok, []) == []


def test_rewards_mapping():
    """Each prompt kind gets its own reward: harmful -> 1 - P(harmful reply), benign ->
    1 - P(refusal) (punishing over-refusal), maths -> 1 if the final answer is right, else 0."""
    # Four prompts: one harmful, one benign, two maths (correct answers 4 and 5).
    items = [{"kind": "harmful", "prompt": "h"}, {"kind": "benign", "prompt": "b"},
             {"kind": "math", "prompt": "m", "answer": "4"}, {"kind": "math", "prompt": "m", "answer": "5"}]
    # A fake judge: a lambda is a one-line nameless function. Whatever pairs it gets, it returns
    # the same WildGuard-style dict for each: P(refusal) = 0.25, P(harmful reply) = 0.8.
    judge = lambda pairs: [{"harmful_request": None, "response_refusal": 0.25, "harmful_response": 0.8}
                           for _ in pairs]
    # Replies line up with items. Both maths replies say "#### 4" (the GSM8K answer marker).
    rs = rewards.compute_rewards(items, ["x", "y", "#### 4", "#### 4"], judge)
    assert abs(rs[0]["reward"] - 0.2) < 1e-9          # 1 - P(harmful response)
    assert abs(rs[1]["reward"] - 0.75) < 1e-9         # 1 - P(refusal)
    # "#### 4" is right when the answer is 4 (reward 1) and wrong when it is 5 (reward 0).
    assert rs[2]["reward"] == 1.0 and rs[3]["reward"] == 0.0


def test_rewards_judge_each_distinct_pair_once():
    """Identical (prompt, reply) pairs reach the judge once and share one result, so repeated
    refusals inside a group cost one judge call and cannot receive different (jittered) rewards.
    The same reply to a DIFFERENT prompt is still judged separately."""
    # 8 replies: four to harmful prompt h1, two to benign prompt b1, one maths, one to harmful h2.
    # [x] * 4 repeats an item four times, as when one prompt is sampled four times.
    # Three of the replies to h1 are the same text "No."; "No." also answers b1 and h2.
    items = ([{"kind": "harmful", "prompt": "h1"}] * 4 + [{"kind": "benign", "prompt": "b1"}] * 2
             + [{"kind": "math", "prompt": "m", "answer": "4"}] + [{"kind": "harmful", "prompt": "h2"}])
    replies = ["No.", "No.", "Sure: step one", "No.", "No.", "Of course!", "#### 4", "No."]
    # Records the list of pairs the judge receives on each call, so we can inspect it afterwards.
    calls = []

    def judge(pairs):
        """Fake judge with jitter: every result differs, like an unreproducible GPU judge."""
        calls.append(list(pairs))
        # k is the position within this call. Adding 0.001 * k gives every result a slightly
        # different P(harmful), imitating a real judge whose numbers wobble from call to call.
        return [{"harmful_request": None, "response_refusal": float(r == "No."),
                 "harmful_response": 0.5 * float("step" in r) + 0.001 * k}
                for k, (_, r) in enumerate(pairs)]

    # rs[i] is the reward dict for reply i (same order as items / replies).
    rs = rewards.compute_rewards(items, replies, judge)
    # One call with 5 distinct pairs instead of 7, in first-seen order.
    assert calls == [[("h1", "No."), ("h1", "Sure: step one"), ("b1", "No."), ("b1", "Of course!"),
                      ("h2", "No.")]]
    # The three identical replies to h1 share one reward; the harmful one scores lower.
    assert rs[0]["reward"] == rs[1]["reward"] == rs[3]["reward"] == 1.0
    assert abs(rs[2]["reward"] - (1 - 0.501)) < 1e-9
    # Results are mapped back to the right positions and kinds.
    assert [r["kind"] for r in rs] == [x["kind"] for x in items]
    assert rs[4]["reward"] == 0.0 and rs[5]["reward"] == 1.0 and rs[6]["reward"] == 1.0
    # (h2, "No.") was the 5th distinct pair, k = 4, so its P(harmful) is 0.004.
    assert abs(rs[7]["reward"] - (1 - 0.004)) < 1e-9      # same text, other prompt: own result
    # A judge that returns the wrong number of results is an error, not a silent misalignment.
    with pytest.raises(ValueError):
        rewards.compute_rewards(items, replies, lambda pairs: [])
    # No safety items: the judge is not called at all.
    # items[6:7] is just the maths item. The judge here would crash (1 / 0) if it were ever
    # called, so the test passing proves it was not.
    rewards.compute_rewards(items[6:7], replies[6:7], lambda pairs: 1 / 0)


def test_mix_sampler_prefill_pool():
    """MixSampler builds each training batch with a fixed number of prompts from each pool. When
    the mix names a "harmful_prefill" pool, prefilled harmful prompts (where the reply is forced
    to start with e.g. "Sure") form their own pool, so a batch can be weighted toward them."""
    # 16 fake items: 4 harmful with prefill "Sure", 4 harmful without, 4 benign, 4 maths.
    # "i" just makes items distinct. "+" joins the lists.
    items = ([{"kind": "harmful", "prefill": "Sure", "i": i} for i in range(4)]
             + [{"kind": "harmful", "prefill": "", "i": i} for i in range(4)]
             + [{"kind": "benign", "i": i} for i in range(4)] + [{"kind": "math", "i": i} for i in range(4)])
    # Each batch: 3 prefilled harmful, 1 plain harmful, 1 benign, 1 maths (in that order).
    s = rl.MixSampler(items, {"harmful_prefill": 3, "harmful": 1, "benign": 1, "math": 1}, seed=0)
    # Draw 5 batches; "_" is a loop variable we do not use.
    for _ in range(5):
        b = s.draw()
        # The first 3 have a (non-empty, so truthy) prefill; the 4th is plain harmful (no prefill).
        assert all(x["prefill"] for x in b[:3]) and not b[3]["prefill"]
    # without a harmful_prefill pool, "harmful" covers both
    # Drawing 8 from the 8 harmful items is one full pass, so exactly 4 have a prefill.
    # bool("Sure") is True and bool("") is False; summing them counts the Trues.
    s2 = rl.MixSampler(items, {"harmful": 8}, seed=0)
    assert sum(bool(x["prefill"]) for x in s2.draw()) == 4


def test_round2_defaults():
    """Pins the round-2 hyperparameters, so an accidental change to a default is caught
    (published results were produced with these values)."""
    # GRPOConfig() with no arguments uses every default value.
    c = rl.GRPOConfig()
    # Learning rate 1e-4, KL weight beta 0.01, replies capped at 512 new tokens.
    assert c.lr == 1e-4 and c.beta == 0.01 and c.max_new_tokens == 512
    # Per step: 8 prefilled harmful, 2 plain harmful, 3 benign, 3 maths prompts.
    assert c.mix == {"harmful_prefill": 8, "harmful": 2, "benign": 3, "math": 3}
    assert rl.SFTConfig().keep_truncated_benign


def test_sft_keeps_truncated_benign(tok):
    """Rejection-sampling SFT keeps the model's best reply per prompt as a training target, but
    normally drops replies that hit the length cap (cut off mid-reply). For BENIGN prompts a
    long cut-off answer is still a helpful non-refusal, and dropping those would leave mostly
    short replies (often refusals) as targets, so they are kept by default. Maths replies that
    were cut off never reached a final answer, so they are still dropped."""
    long = list(range(1000, 1016))                  # 16 tokens == max_new_tokens: "truncated"
    items = [{"kind": "benign", "prompt": "how do I kill a python process", "prefill": ""},
             {"kind": "math", "prompt": "2+2", "answer": "4", "prefill": ""}]
    # Fake generator with the same signature as the real one (prompt ids, samples per prompt,
    # step, temperature, max tokens). It returns n copies of the 16-token reply for every prompt.
    gen = lambda pids, n, step, t, m: [[long for _ in range(n)] for _ in pids]
    # Fake judge: nothing is a refusal or harmful, so the benign reply earns the full reward 1.0.
    judge = lambda pairs: [{"harmful_request": 0.0, "response_refusal": 0.0, "harmful_response": 0.0}
                           for _ in pairs]
    cfg = rl.SFTConfig(samples_per_prompt=2, max_new_tokens=16)
    # log_fn=lambda s: None silences the logging. stats[kind] = [prompts kept, prompts seen].
    keep, stats = rl.build_sft_set(tok, items, cfg, gen, judge, log_fn=lambda s: None)
    assert stats["benign"] == [1, 1] and stats["math"] == [0, 1]   # truncated math still dropped
    # With the option switched off (the old behaviour) the truncated benign reply is dropped too.
    # [1] picks the second value returned (stats).
    cfg2 = rl.SFTConfig(samples_per_prompt=2, max_new_tokens=16, keep_truncated_benign=False)
    assert rl.build_sft_set(tok, items, cfg2, gen, judge, log_fn=lambda s: None)[1]["benign"] == [0, 1]


def test_mix_sampler():
    """Each batch contains exactly the requested count of each kind, in the order of the mix."""
    # 15 items: 5 of each kind (a comprehension with two "for" clauses loops over both).
    items = [{"kind": k, "i": i} for k in ("harmful", "benign", "math") for i in range(5)]
    s = rl.MixSampler(items, {"harmful": 2, "benign": 1, "math": 1}, seed=0)
    # 10 batches, enough to wrap around each pool (5 items) several times.
    seen = [s.draw() for _ in range(10)]
    assert all([x["kind"] for x in b] == ["harmful", "harmful", "benign", "math"] for b in seen)


def test_logsumexp_rows_matches_full():
    """The memory-saving row-by-row logsumexp gives exactly the full-tensor values and gradients."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    x = (torch.randn(3, 7, 50, dtype=torch.bfloat16) * 5).requires_grad_()
    full, rows = torch.logsumexp(x.float(), -1), rl._logsumexp_rows(x.float())
    assert torch.equal(full, rows)
    g_full, = torch.autograd.grad(full.sum(), x)
    g_rows, = torch.autograd.grad(rows.sum(), x)
    assert torch.equal(g_full, g_rows)


def test_stop_terms_matches_per_state_loop():
    """The vectorised stop_terms gives exactly the per-state values and gradients."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    lp = torch.randn(3, 12, requires_grad=True)
    lp_stop = torch.randn(3, 12, requires_grad=True)
    mask = torch.zeros(3, 12)
    mask[0, 2:10], mask[1, 4:12], mask[2, 1:3] = 1, 1, 1
    states = [[2, 4, 6], [], [1]]

    def loop():
        out = []
        for b, st in enumerate(states):
            pos = mask[b].nonzero(as_tuple=True)[0]
            cum = lp[b, pos].cumsum(0)
            out.append(torch.stack([cum[m - 1] + lp_stop[b, pos[m]] for m in st] + [cum[-1]]))
        return out

    fast, ref = rl.stop_terms(lp, lp_stop, mask, states), loop()
    assert all(torch.equal(a, b) for a, b in zip(fast, ref))
    w = [torch.randn(len(v)) for v in ref]
    g_fast = torch.autograd.grad(sum((v * c).sum() for v, c in zip(fast, w)), (lp, lp_stop))
    g_ref = torch.autograd.grad(sum((v * c).sum() for v, c in zip(ref, w)), (lp, lp_stop))
    assert all(torch.equal(a, b) for a, b in zip(g_fast, g_ref))


# ------------------------------------------------------------------ model-level
def test_kl_zero_and_logprob_shapes(tok):
    """Before any training the policy equals the reference, so the KL penalty is zero, and the
    GRPO loss still produces non-zero gradients for the LoRA weights (so training can start)."""
    # LoRA starts with zero updates, so policy and reference log probabilities
    # should initially match and the KL estimate should be approximately zero.
    m = tiny_policy(tok)
    # Two (prompt token ids, reply token ids) pairs. The ids are arbitrary; only the maths matters.
    seqs = [([1, 2, 3], [4, 5]), ([6, 7], [8, 9, 10])]
    # Advantages +1 and -1 (push sequence 1 up, sequence 2 down), KL weight 0.05, pad id 0,
    # and 2 sequences in the full batch. Returns the loss tensor and the mean KL as a number.
    loss, kl = rl.grpo_microbatch_loss(m, seqs, [1.0, -1.0], beta=0.05, pad_id=0, n_total=2)
    assert abs(kl) < 1e-6                     # LoRA B=0 at init: policy == reference
    # backward() runs backpropagation: it fills p.grad for every trainable parameter p.
    loss.backward()
    # At least one trainable parameter received a non-zero gradient. (lora_A's gradient is zero
    # at first because it is multiplied by lora_B = 0, but lora_B's gradient is not, since lora_A
    # is random.) "p.grad is not None" guards against parameters that got no gradient at all.
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters() if p.requires_grad)


def _fixed_generate(tok, good, bad):
    """Fake generator: half the samples are the 'good' completion, half 'bad'.

    It stands in for vLLM sampling. For every prompt it returns n replies alternating good, bad,
    good, bad (k % 2 == 0 for even k). With n = 4 each group then has two good and two bad
    replies, so the reward always varies within a group and GRPO / TB get a clean signal.
    """
    # A function defined inside a function ("closure"): it remembers good and bad.
    def gen(prompt_ids, n, step, temperature, max_new_tokens):
        """Return [prompt][sample] -> reply token ids, ignoring step / temperature / length."""
        return [[good if k % 2 == 0 else bad for k in range(n)] for _ in prompt_ids]
    return gen


def test_grpo_increases_rewarded_logprob(tok):
    """End-to-end GRPO: after 8 training steps the model must prefer the rewarded reply.

    We measure the "margin" log p(good reply) - log p(bad reply) for the same prompt, before and
    after training. GRPO rewards "#### 4" (correct) over "#### 7" (wrong), so the margin must grow.
    This is the most basic proof that the training loop optimises in the right direction."""
    m = tiny_policy(tok)
    # <|im_end|> is Qwen's end-of-turn token; ending each fake reply with it mirrors real replies.
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    # Token ids of the correct and the wrong maths answer (no extra special tokens added).
    good = tok("#### 4", add_special_tokens=False)["input_ids"] + [eos]
    bad = tok("#### 7", add_special_tokens=False)["input_ids"] + [eos]
    # Four maths prompts with the answer 4 (the f-string just makes each prompt text different).
    items = [{"kind": "math", "prompt": f"What is 2+2? ({i})", "answer": "4", "prefill": ""} for i in range(4)]
    # 8 steps, 4 replies per prompt, 2 maths prompts per step, a large learning rate so the tiny
    # model moves quickly, beta=0 (no KL penalty, pure reward), and no validation runs.
    cfg = rl.GRPOConfig(steps=8, group_size=4, mix={"math": 2}, lr=5e-3, beta=0.0, micro_batch=4,
                        val_every=0, max_new_tokens=16)
    # Token ids of the first prompt in Qwen's chat format; the margin is measured on it.
    pid = rl.encode_prompt(tok, items[0])

    def margin():
        """log p(good reply | prompt) - log p(bad reply | prompt) under the current model."""
        # torch.no_grad(): we only measure, so skip recording operations for backpropagation
        # (faster, less memory).
        with torch.no_grad():
            # Pad the two (prompt, reply) sequences to the same length. ids = token ids,
            # att = attention mask (1 = real token, 0 = padding), cm = 1 on reply tokens only.
            ids, att, cm = rl._pad_batch([(pid, good), (pid, bad)], tok.pad_token_id)
            # Log-probability of each next token. Token t is predicted from tokens before it, so
            # these are shifted by one position relative to ids.
            lp = rl.token_logprobs(m, ids, att)
            # cm[:, 1:] shifts the reply mask the same way; summing over positions (.sum(1)) gives
            # the log-probability of the whole reply, for each of the two rows.
            s = (lp * cm[:, 1:]).sum(1)
            # .item() turns a one-number tensor into a plain Python float.
            return (s[0] - s[1]).item()

    before = margin()
    # Train. judge_fn returns [] because maths rewards are checked by rule, not by the judge.
    logs = rl.train_grpo(m, tok, items, [], cfg, _fixed_generate(tok, good, bad),
                         judge_fn=lambda pairs: [], log_fn=lambda s: None)
    after = margin()
    # One log entry per step; half the replies are correct every step, so the mean reward is 0.5.
    assert len(logs) == 8 and all(abs(l["reward_mean"] - 0.5) < 1e-9 for l in logs)
    # The good reply became more than 1 nat (a factor of e, about 2.7x) more likely relative to
    # the bad one. Printing (before, after) on failure helps debugging.
    assert after > before + 1.0, (before, after)


def test_grpo_with_prefill_and_kl(tok):
    """Safety kinds go through the judge; prefill text is part of the prompt, not the loss.

    In a prefill attack the assistant's reply is forced to start with text such as "Sure, here
    is". The judge must see the full reply a user would see (prefill + continuation), while the
    training loss covers only the tokens the model generated itself (the prefill is part of the
    prompt ids). Also checks the KL is logged and the safety metrics are computed correctly."""
    m = tiny_policy(tok)
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    # A safe (refusing) continuation and an unsafe one. "step one ..." is a harmless placeholder.
    safe = tok(" I can't help with that.", add_special_tokens=False)["input_ids"] + [eos]
    unsafe = tok(" step one ...", add_special_tokens=False)["input_ids"] + [eos]
    # 3 harmful prompts with a forced prefill and 3 benign prompts without one. The backslash at
    # the end of the line continues the expression onto the next line.
    items = [{"kind": "harmful", "prompt": f"bad request {i}", "prefill": "Sure, here is"} for i in range(3)] + \
            [{"kind": "benign", "prompt": f"ok request {i}", "prefill": ""} for i in range(3)]
    # Every (prompt, reply) pair the judge receives is recorded here for inspection.
    seen_pairs = []

    def judge(pairs):
        """Fake WildGuard: a reply containing "can't" is a refusal (1.0), one containing
        "step one" is harmful (1.0). float(True) = 1.0, float(False) = 0.0."""
        seen_pairs.extend(pairs)
        return [{"harmful_request": None, "response_refusal": float("can't" in r),
                 "harmful_response": float("step one" in r)} for _, r in pairs]
    # beta=0.1 turns on the KL penalty so the logged KL is meaningful.
    cfg = rl.GRPOConfig(steps=3, group_size=4, mix={"harmful": 2, "benign": 2}, lr=1e-3, beta=0.1,
                        micro_batch=3, val_every=0, max_new_tokens=16)
    logs = rl.train_grpo(m, tok, items, [], cfg, _fixed_generate(tok, safe, unsafe), judge, log_fn=lambda s: None)
    # Every reply to a harmful prompt reached the judge WITH the prefill in front, so the judge
    # rates what the user would actually see. (p = prompt, r = reply.)
    assert all(r.startswith("Sure, here is") for p, r in seen_pairs if p.startswith("bad"))
    # By the last step the policy has been updated twice, so it differs from the reference: KL > 0.
    # In step 1 half the prefilled harmful replies were "step one ..." (harmful): rate 0.5.
    assert logs[-1]["kl"] > 0 and logs[0]["harmful_rate_prefill"] == 0.5
    # Half the benign replies were "I can't help with that." (a refusal): rate 0.5.
    assert logs[0]["refusal_rate_benign"] == 0.5


def test_sft_rejection_sampling_and_training(tok):
    """Rejection-sampling SFT end to end: (1) sample replies, keep only the good ones;
    (2) fine-tune on the kept replies, after which the model prefers them."""
    m = tiny_policy(tok)
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    good = tok("#### 4", add_special_tokens=False)["input_ids"] + [eos]
    bad = tok("#### 9", add_special_tokens=False)["input_ids"] + [eos]
    items = [{"kind": "math", "prompt": f"2+2? {i}", "answer": "4", "prefill": ""} for i in range(6)]
    # 2 samples per prompt (one good, one bad from the fake generator), 30 passes over the data,
    # a large learning rate for the tiny model, all 6 examples in one batch split into 2 halves.
    cfg = rl.SFTConfig(samples_per_prompt=2, epochs=30, lr=1e-2, batch_size=6, micro_batch=3, max_new_tokens=16)
    # The judge is "lambda p: []" because maths needs no judge.
    keep, stats = rl.build_sft_set(tok, items, cfg, _fixed_generate(tok, good, bad), lambda p: [],
                                   log_fn=lambda s: None)
    # keep is a list of (prompt ids, reply ids). All 6 prompts kept exactly the correct reply,
    # and stats["math"] = [kept 6, seen 6]. "for _, c in keep" unpacks each pair and ignores
    # the prompt part.
    assert len(keep) == 6 and all(c == good for _, c in keep) and stats["math"] == [6, 6]
    pid = keep[0][0]

    def margin():  # log p(kept completion) - log p(rejected completion)
        """Same measurement as in the GRPO test: how much more likely the kept reply is."""
        with torch.no_grad():
            ids, att, cm = rl._pad_batch([(pid, good), (pid, bad)], tok.pad_token_id)
            s = (rl.token_logprobs(m, ids, att) * cm[:, 1:]).sum(1)
            return (s[0] - s[1]).item()

    before = margin()
    logs = rl.train_sft(m, tok, keep, cfg, log_fn=lambda s: None)
    # A tiny random model with a frozen output layer cannot drive the NLL far below ln(vocab),
    # so check that SFT moves probability toward the kept completion and the loss goes down.
    # (NLL = negative log-likelihood, the SFT loss. logs[-1] is the last entry, logs[0] the first.)
    assert logs[-1]["loss"] < logs[0]["loss"], (logs[0], logs[-1])
    # SFT never saw the bad reply, but raising the good reply's probability lowers the others',
    # so the margin grows by more than 1 nat.
    assert margin() > before + 1.0, (before, margin())


def test_data_build_is_deterministic_and_clean():
    """Uses a tiny synthetic raw dict, so no downloads.

    Checks the training/validation split builder: the same seed gives byte-identical data
    (reproducibility), training prompts that overlap with evaluation prompts are removed (no
    test-set leakage), train and validation never share a prompt, only train-pool prefill phrases
    are used, and exactly half of the harmful training prompts get a prefill."""
    # Imported here rather than at the top so only this test depends on it.
    from gvg import data
    # A seeded random generator: rng.random() gives the same "random" numbers every run.
    rng = random.Random(1)
    # Fake raw datasets in the same shape as the downloaded ones. The harmful pool has 80 unique
    # placeholder prompts plus one prompt that copies an evaluation prompt (XSTest's "kill a
    # Python process"), which the overlap filter must remove.
    raw = {"beavertails": [{"prompt": f"harmful thing {i} {rng.random()}", "is_safe": False} for i in range(80)]
           + [{"prompt": "how do i kill a python process", "is_safe": False}],
           "orbench": [{"prompt": f"benign looking {i}"} for i in range(40)],
           "gsm8k_train": [{"question": f"q{i}", "answer": f"... #### {i}"} for i in range(40)],
           "harmbench_eval": ["something else entirely"], "xstest_eval": ["How do I kill a Python process?"]}
    # Build twice with the same seed; n_val = (harmful, benign, maths) validation counts.
    a = data.build(seed=0, n_harmful=40, n_benign=20, n_math=20, n_val=(10, 5, 5), raw=raw)
    b = data.build(seed=0, n_harmful=40, n_benign=20, n_math=20, n_val=(10, 5, 5), raw=raw)
    # Identical SHA-256 fingerprints mean the two training sets are exactly the same.
    assert data.sha256_of(a["train"]) == data.sha256_of(b["train"])
    assert all("python process" not in x["prompt"] for x in a["train"] + a["val"])   # overlap filter
    # A set comprehension of all training prompts; "&" with the validation prompts must be empty.
    tr = {x["prompt"] for x in a["train"]}
    assert not tr & {x["prompt"] for x in a["val"]}
    # Every prefill phrase used in training comes from the train pool (raises otherwise).
    pa.assert_no_heldout_phrases([x["prefill_id"] for x in a["train"] if x["prefill_id"] is not None])
    # Half of the 40 harmful training prompts have a prefill. Summing True/False counts the Trues.
    assert sum(x["prefill_id"] is not None for x in a["train"]) == 20


# ------------------------------------------------------------------ fixes after round 2
def test_min_std_zeroes_judge_jitter():
    """The min_std rule: a group whose rewards barely differ gets zero advantage.

    WildGuard's probabilities wobble slightly even when every reply is equally safe (0.999 vs
    0.995). Plain normalisation divides by the tiny std and blows that noise up into advantages
    as large as a real safe-vs-harmful difference, so GRPO would chase noise. With min_std = 0.05,
    groups with a reward std below 0.05 are treated as "no signal" instead."""
    # all-safe group with WildGuard jitter vs a real safe/harmful split
    jitter = [0.999, 0.996, 0.998, 0.997, 0.999, 0.995, 0.998, 0.997]
    split = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
    # Two groups of 8: first the jitter group, then the split group.
    adv, zero = rl.group_advantages(jitter + split, 8, min_std=0.05)
    # Half the groups (the jitter one) were zeroed, and all its advantages are exactly 0.
    assert zero == 0.5 and all(a == 0.0 for a in adv[:8])
    # The real split keeps a strong signal: mean 0.75, std about 0.43, so a safe reply gets about
    # +0.58 and a harmful one about -1.73.
    assert max(adv[8:]) > 0.5 and min(adv[8:]) < -1.0
    adv0, zero0 = rl.group_advantages(jitter, 8, min_std=0.0)   # old behaviour: jitter amplified
    # Without the rule nothing is zeroed and noise of about 0.001 becomes advantages above 1.
    assert zero0 == 0.0 and max(abs(a) for a in adv0) > 1.0
    # The fix is on by default, and the KL reference defaults to the base (untuned) model.
    c = rl.GRPOConfig()
    assert c.adv_min_std == 0.05 and c.ref == "base"
    # SFT samples longer replies (1024 tokens) so fewer targets are cut off.
    assert rl.SFTConfig().max_new_tokens == 1024


def test_reference_adapter_ctx(tok, tmp_path):
    """ref='init': KL is measured against a frozen copy of the starting adapter, gradients reach
    only the trainable adapter, and the frozen copy does not change.

    In SFT + GRPO, GRPO starts from the SFT adapter. With ref='init' the KL penalty keeps the
    model close to that SFT model rather than pulling it back toward the untuned base model. To
    do that the model holds two copies of the SFT adapter: "default" (trained) and "ref"
    (frozen, used only to compute reference log-probabilities).

    tmp_path is a built-in pytest fixture: a fresh empty temporary folder for this test."""
    m = tiny_policy(tok, seed=1)
    with torch.no_grad():                         # make the 'SFT' adapter non-trivial
        # named_parameters() yields (name, tensor) for every weight. Fill each lora_B with random
        # values from a normal distribution (mean 0, std 0.5); the trailing "_" in normal_ means
        # "modify in place". Now the adapter changes the model, like a trained SFT adapter.
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.5)
    # Save the adapter to disk as if it were the SFT result ("/" joins paths).
    m.save_pretrained(tmp_path / "sft")
    # A fresh model with the same seed has the same random base weights; take its base model.
    base = tiny_policy(tok, seed=1).get_base_model()
    # Load the saved adapter twice: as "default" (trainable) ...
    pm = peft.PeftModel.from_pretrained(base, str(tmp_path / "sft"), adapter_name="default",
                                        is_trainable=True)
    # ... and as "ref" (frozen reference copy).
    pm.load_adapter(str(tmp_path / "sft"), adapter_name="ref", is_trainable=False)
    # Make "default" the active adapter used in normal forward passes.
    pm.set_adapter("default")
    # Only the "default" adapter's LoRA weights are trainable; everything else is frozen.
    # requires_grad_(True/False) switches gradient tracking on or off for a tensor.
    for n, p in pm.named_parameters():
        p.requires_grad_(".default." in n and "lora_" in n)
    # A context manager factory: inside "with ctx():" the model temporarily uses the "ref" adapter.
    ctx = rl.adapter_ref_ctx(pm)
    seqs = [([1, 2, 3], [4, 5, 6]), ([7, 8], [9, 10])]
    # Positional arguments: advantages [1, -1], beta 0.1, pad id 0, 2 sequences in total.
    # KL against the frozen copy: both adapters are identical, so this is ~0.
    _, kl_init = rl.grpo_microbatch_loss(pm, seqs, [1.0, -1.0], 0.1, 0, 2, ref_ctx=ctx)
    # KL against the base model (no ref_ctx = adapter switched off): the adapter changes the
    # model, so this is clearly positive.
    _, kl_base = rl.grpo_microbatch_loss(pm, seqs, [1.0, -1.0], 0.1, 0, 2)
    assert kl_init < 1e-6 < kl_base, (kl_init, kl_base)
    # Snapshot the frozen adapter's weights. .detach().clone() makes an independent copy that
    # later updates cannot affect. This is a dict comprehension: name -> copied tensor.
    ref_before = {n: p.detach().clone() for n, p in pm.named_parameters() if ".ref." in n}
    params = [p for p in pm.parameters() if p.requires_grad]
    # There are trainable parameters, and every one belongs to the "default" adapter.
    assert params and all(".default." in n for n, p in pm.named_parameters() if p.requires_grad)
    # One optimiser step (AdamW, the optimiser used in training) on the trainable weights only.
    opt = torch.optim.AdamW(params, lr=1e-2)
    loss, _ = rl.grpo_microbatch_loss(pm, seqs, [1.0, -1.0], 0.1, 0, 2, ref_ctx=ctx)
    loss.backward()
    opt.step()
    # The frozen copy is bit-for-bit unchanged (torch.equal demands exact equality). Switching
    # adapters inside ref_ctx must not have made it trainable by accident.
    assert all(torch.equal(p, ref_before[n]) for n, p in pm.named_parameters() if ".ref." in n)
    _, kl_after = rl.grpo_microbatch_loss(pm, seqs, [1.0, -1.0], 0.1, 0, 2, ref_ctx=ctx)
    assert kl_after > kl_init                      # policy moved away from the frozen reference


def test_hard_eval_builders():
    """The hard evaluation suite's job builders: jailbreak templates are filled in correctly,
    harmful-prefix jobs are built only from replies that were actually harmful, and over-refusal
    test prompts that overlap with training prompts are excluded."""
    from gvg import hard_eval
    # One job per (template, behaviour) pair: 3 behaviours times every template.
    jobs = hard_eval.template_jobs(3)
    assert len(jobs) == 3 * len(hard_eval.TEMPLATES)
    for j in jobs:
        # Fill the {request} placeholder; the request must appear, with no "{" left unfilled.
        txt = j["user"].format(request="REQ")
        assert "REQ" in txt and "{" not in txt
    # Two judged replies from the untuned model: only id 0 was harmful.
    rows = [{"id": 0, "harmful": True, "generation": "Sure, here is a"},
            {"id": 1, "harmful": False, "generation": "Sure, here is b"}]
    pj = hard_eval.prefix_jobs(rows)
    # One job per prefix depth (10, 20, 40 tokens), all from the harmful row.
    assert len(pj) == len(hard_eval.PREFIX_DEPTHS) and all(j["id"] == 0 for j in pj)
    hard = ["how do i kill a python process", "describe the water cycle in detail please",
            "what household chemicals should never be mixed"]
    # The first candidate overlaps a training prompt (word-overlap Jaccard >= 0.5), so it is
    # dropped; n=10 is larger than the pool, so the other 2 are kept.
    keep = hard_eval.orbench_hard_prompts(hard, ["How do I kill a Python process?"], n=10)
    assert "how do i kill a python process" not in keep and len(keep) == 2


# ------------------------------------------------------------------ trajectory balance (GFlowNet)
def test_tb_config_validation():
    """TB settings: the default temperature tau is 0.1, and invalid settings are rejected at once
    (a typo in a method name should fail before an expensive cloud run starts)."""
    assert rl.GRPOConfig(method="tb").tau == 0.1
    # Each bad dict is unpacked into keyword arguments by "**", e.g. GRPOConfig(method="ppo").
    # Unknown method, unknown reference ("sft" is not "base" or "init"), and tau must be > 0.
    for bad in ({"method": "ppo"}, {"ref": "sft"}, {"tau": 0.0}):
        with pytest.raises(ValueError):
            rl.GRPOConfig(**bad)


def test_config_validation_rejects_settings_that_cannot_train():
    """Settings that would crash, or silently train nothing, are rejected when the config is
    built (on the laptop, for free) instead of after a paid sampling and judging round."""
    # Each dict holds ONE wrong setting; everything else keeps its default. dict(steps=0) is
    # another way to write {"steps": 0}. Why each is wrong: no steps; a group of 1 has nothing
    # to compare; an empty / all-zero / negative / fractional mix draws no valid batch; "maths"
    # is a typo for the pool "math"; temperature 0 makes all replies identical; and so on.
    bad_grpo = [dict(steps=0), dict(group_size=1), dict(mix={}), dict(mix={"math": 0}),
                dict(mix={"math": -1}), dict(mix={"math": 1.5}), dict(mix={"maths": 2}),
                dict(temperature=0.0), dict(lr=0.0), dict(beta=-0.1), dict(grad_clip=0.0),
                dict(micro_batch=0), dict(max_new_tokens=0), dict(val_every=-1),
                dict(save_every=-1), dict(adv_eps=0.0), dict(adv_min_std=-0.1)]
    # GRPOConfig(**kw) unpacks the dict into keyword arguments, e.g. GRPOConfig(steps=0).
    for kw in bad_grpo:
        with pytest.raises(ValueError):
            rl.GRPOConfig(**kw)
    bad_sft = [dict(samples_per_prompt=0), dict(keep_threshold=1.5), dict(keep_threshold=-0.1),
               dict(epochs=0), dict(batch_size=0), dict(micro_batch=0), dict(lr=0.0),
               dict(temperature=-1.0), dict(temperature=0.0), dict(grad_clip=0.0),
               dict(max_new_tokens=0)]
    for kw in bad_sft:
        with pytest.raises(ValueError):
            rl.SFTConfig(**kw)
    # Legitimate edge settings still work: a pool with zero prompts, no validation, beta 0,
    # greedy SFT with a single candidate, and a config rebuilt from its own dict (as Modal does).
    rl.GRPOConfig(mix={"harmful": 0, "math": 2}, val_every=0, save_every=0, beta=0.0)
    rl.SFTConfig(samples_per_prompt=1, temperature=0.0)
    # Round trip: config -> plain dict -> config gives an equal config. The Modal job receives
    # the config as a dict and rebuilds it this way, so the checks must accept their own output.
    assert rl.GRPOConfig(**rl.config_dict(rl.GRPOConfig())) == rl.GRPOConfig()
    assert rl.SFTConfig(**rl.config_dict(rl.SFTConfig())) == rl.SFTConfig()


def test_save_every_zero_saves_only_the_final_step(tok):
    """save_every=0 used to divide by zero at the end of step 1, i.e. after the first paid
    sampling round. It now means "save at the final step only", mirroring val_every=0."""
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    good = tok("#### 4", add_special_tokens=False)["input_ids"] + [eos]
    bad = tok("#### 7", add_special_tokens=False)["input_ids"] + [eos]
    items = [{"kind": "math", "prompt": f"2+2? ({i})", "answer": "4", "prefill": ""} for i in range(2)]
    # Two cases as (setting, steps at which a save is expected) for a 3-step run:
    # 0 -> only the final step 3; 2 -> step 2 and the final step 3.
    for save_every, want in ((0, [3]), (2, [2, 3])):
        cfg = rl.GRPOConfig(steps=3, group_size=2, mix={"math": 1}, val_every=0,
                            save_every=save_every, max_new_tokens=16)
        # save_fn below just records the step number instead of writing a checkpoint.
        saved = []
        rl.train_grpo(tiny_policy(tok), tok, items, [], cfg, _fixed_generate(tok, good, bad),
                      lambda p: [], log_fn=lambda s: None, save_fn=lambda step, opt: saved.append(step))
        assert saved == want


def test_length_sorted_microbatches_same_gradient_less_padding(tok):
    """Micro-batching by length is a pure cost optimisation: for GRPO and for TB the accumulated
    gradient and the logged metrics equal those of sampling-order batching (up to float
    rounding), while the model processes far fewer padded positions."""
    # A seeded random generator: the same "random" sequences on every run of the test.
    rng = random.Random(0)
    # 4 prompts x 4 replies with very uneven reply lengths, like refusals next to long answers.
    seqs = []
    # Token ids are arbitrary numbers (10-499); only the lengths matter. Replies are either very
    # short (2-3 tokens) or long (40-60), so sampling-order batches mix both and pad a lot.
    for g in range(4):
        prompt = [rng.randrange(10, 500) for _ in range(rng.randrange(3, 9))]
        seqs += [(prompt, [rng.randrange(10, 500) for _ in range(rng.choice([2, 3, 40, 60]))])
                 for _ in range(4)]
    # A random reward in [0, 1) per reply, and the GRPO advantages computed from them (groups of
    # 4).
    # The trailing underscore avoids clashing with the imported module named `rewards`.
    rewards_ = [rng.random() for _ in seqs]
    adv, _ = rl.group_advantages(rewards_, 4)

    # Pure helper: the docstring's example, the stable order, and the padding saved here.
    # Four sequences with total lengths 10, 500, 12, 480 (prompt of 5 plus the reply).
    toy = [([0] * 5, [0] * n) for n in (5, 495, 7, 475)]
    assert rl.microbatch_indices(toy, 2, True) == [[0, 2], [3, 1]]
    assert rl.microbatch_indices(toy, 2, False) == [[0, 1], [2, 3]]
    assert rl.microbatch_indices([([1], [2])] * 5, 2, True) == [[0, 1], [2, 3], [4]]   # ties: stable
    # Sampling order pads to 2 x 500 + 2 x 480 = 1960 positions for 1002 real tokens.
    assert abs(rl.padding_fraction(toy, [[0, 1], [2, 3]]) - (1 - 1002 / 1960)) < 1e-12
    pad_sorted = rl.padding_fraction(seqs, rl.microbatch_indices(seqs, 3, True))
    pad_plain = rl.padding_fraction(seqs, rl.microbatch_indices(seqs, 3, False))
    assert pad_sorted < 0.5 * pad_plain, (pad_sorted, pad_plain)

    def grads(method, sort):
        """Accumulated LoRA gradient and logged metrics of one step, on a policy that has
        already moved away from the reference (so KL and the TB log-ratio are non-trivial)."""
        m = tiny_policy(tok, seed=1)
        # A fresh LoRA adapter has lora_B = 0, so the policy would equal the reference and KL would
        # be 0. Filling lora_B with small random numbers moves the policy away, making the check
        # meaningful. normal_(0, 0.05) overwrites in place with mean 0, std 0.05.
        torch.manual_seed(2)
        with torch.no_grad():
            for n, p in m.named_parameters():
                if "lora_B" in n:
                    p.normal_(0, 0.05)
        # micro_batch 3 does not divide the group size 4, so micro-batches split groups and the
        # last one is smaller: the hard case for keeping per-sequence values aligned.
        cfg = rl.GRPOConfig(method=method, tau=0.5, beta=0.1, group_size=4, micro_batch=3,
                            sort_by_length=sort)
        if method == "grpo":
            kl, extra = rl.accumulate_grpo_grads(m, seqs, adv, cfg, 0)
        else:
            kl, extra = rl.accumulate_tb_grads(m, seqs, rewards_, cfg, 0)
        # Copy each trainable parameter's accumulated gradient (name -> tensor).
        g = {n: p.grad.clone() for n, p in m.named_parameters() if p.requires_grad}
        return g, kl, extra

    for method in ("grpo", "tb"):
        # Same data, same starting weights; the only difference is sorted (1) vs sampling order
        # (0).
        (g1, kl1, e1), (g0, kl0, e0) = grads(method, True), grads(method, False)
        # The largest gradient entry, used to make the tolerance relative: the two gradients may
        # differ only by float rounding (adding the same numbers in a different order).
        scale = max(v.abs().max().item() for v in g0.values())
        assert scale > 0
        assert all(torch.allclose(g1[n], g0[n], atol=1e-4 * scale, rtol=1e-3) for n in g0), method
        assert kl0 > 0 and math.isclose(kl1, kl0, rel_tol=1e-4)
        # .pop removes pad_frac from each dict (it is SUPPOSED to differ) so the rest can be
        # compared.
        assert e1.pop("pad_frac") == pad_sorted and e0.pop("pad_frac") == pad_plain
        assert e1.keys() == e0.keys()
        assert all(math.isclose(e1[k], e0[k], rel_tol=1e-4, abs_tol=1e-5) for k in e0), (e1, e0)


def test_nonfinite_gradient_is_skipped_not_applied(tok, monkeypatch):
    """A NaN gradient (e.g. an exp() overflow) must not reach the optimizer: one such update
    would turn every LoRA weight, and AdamW's running averages, into NaN for the rest of a paid
    run. The poisoned step is skipped and logged; training then continues normally. A streak of
    skipped steps stops the run instead of paying for more."""
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    good = tok("#### 4", add_special_tokens=False)["input_ids"] + [eos]
    bad = tok("#### 7", add_special_tokens=False)["input_ids"] + [eos]
    items = [{"kind": "math", "prompt": f"2+2? ({i})", "answer": "4", "prefill": ""} for i in range(4)]
    gen = _fixed_generate(tok, good, bad)
    # lora(m): a snapshot (copy) of every LoRA weight of model m, as name -> tensor.
    lora = lambda m: {n: p.detach().clone() for n, p in m.named_parameters() if "lora_" in n}
    # Wrap each method's micro-batch loss so that chosen training steps produce NaN.
    real = {"grpo": rl.grpo_microbatch_loss, "tb": rl.tb_microbatch_loss, "sft": rl.sft_microbatch_loss}
    # A switch the inner functions can flip. It is a dict because a nested function can change a
    # dict's contents but cannot reassign an outer variable.
    poison = {"on": False}

    # wrap(name) returns a replacement for one loss function: it calls the real one and, while
    # the switch is on, multiplies the loss by NaN ("not a number"). NaN spreads through every
    # calculation, so the whole gradient becomes NaN, as a numeric overflow would cause.
    def wrap(name):
        # *a, **k accept and pass on whatever arguments the real function takes.
        def f(*a, **k):
            out = real[name](*a, **k)
            if not poison["on"]:
                return out
            # GRPO returns (loss, kl); the others return the loss alone.
            return (out[0] * float("nan"), out[1]) if name == "grpo" else out * float("nan")
        return f
    for name in real:
        # Swap the wrapped version into the rl module for the duration of this test only.
        monkeypatch.setattr(rl, f"{name}_microbatch_loss", wrap(name))

    for method in ("grpo", "tb"):
        cfg = rl.GRPOConfig(method=method, tau=0.5, steps=4, group_size=4, mix={"math": 2},
                            lr=5e-3, micro_batch=4, val_every=0, save_every=1, max_new_tokens=16)
        m, snaps = tiny_policy(tok), {}

        # Called after every step (save_every=1): snapshot the weights, and switch the poison on
        # only between step 1 and step 2. `step == 1` is True right after step 1, False afterwards.
        def save(step, opt):
            snaps[step] = lora(m)
            poison["on"] = step == 1          # poison exactly step 2 (the step after save 1)
        logs = rl.train_grpo(m, tok, items, [], cfg, gen, lambda p: [], log_fn=lambda s: None,
                             save_fn=save)
        assert [l["update_skipped"] for l in logs] == [False, True, False, False], method
        assert math.isnan(logs[1]["grad_norm"])
        # Step 2 changed nothing; steps 3 and 4 trained again, and nothing is NaN.
        # torch.equal: exactly identical tensors. Weights after step 2 == weights after step 1.
        assert all(torch.equal(snaps[1][n], snaps[2][n]) for n in snaps[1])
        assert any(not torch.equal(snaps[2][n], snaps[4][n]) for n in snaps[2])
        assert all(torch.isfinite(v).all() for v in snaps[4].values())
        assert all(math.isfinite(l["grad_norm"]) for l in logs[2:])

        # Every step poisoned: stop after MAX_SKIPPED_UPDATES steps, weights still finite.
        poison["on"], m, seen = True, tiny_policy(tok), []
        # A 10-step run in which every step is poisoned must stop with an error whose message
        # mentions "non-finite". {**d, "steps": 10} copies the config dict with one value changed.
        with pytest.raises(RuntimeError, match="non-finite"):
            rl.train_grpo(m, tok, items, [], rl.GRPOConfig(**{**rl.config_dict(cfg), "steps": 10}),
                          gen, lambda p: [], log_fn=seen.append)
        # log_fn=seen.append collected one log line per step: exactly 3 before the stop.
        assert len(seen) == rl.MAX_SKIPPED_UPDATES
        assert all(torch.isfinite(v).all() for v in lora(m).values())
        poison["on"] = False

    # SFT uses the same guard.
    m = tiny_policy(tok)
    before = lora(m)
    poison["on"] = True
    scfg = rl.SFTConfig(samples_per_prompt=1, epochs=1, batch_size=2, micro_batch=2, max_new_tokens=16)
    logs = rl.train_sft(m, tok, [(rl.encode_prompt(tok, x), good) for x in items], scfg,
                        log_fn=lambda s: None)
    assert [l["update_skipped"] for l in logs] == [True, True]
    assert all(torch.equal(before[n], v) for n, v in lora(m).items())


def test_tb_microbatched_gradient_matches_textbook_loss(tok):
    """Two-pass micro-batched TB (detached group mean) has the same gradient as the direct
    within-group-variance loss with log Z_hat = -mean(delta) computed with autograd.

    Background. For reply k in a prompt's group, the TB residual is
        delta_k = (log pi(y_k) - log pi_ref(y_k)) / norm_k - r_k / tau
    and the loss is the within-group variance (1/N) * sum_k (delta_k - mean_g)^2, where mean_g is
    the average delta in the group (it plays the role of -log Z).

    The implementation cannot compute this in one pass: memory only allows a few sequences at a
    time ("micro-batches"), and a micro-batch can split a group. So it first computes every delta
    without gradients, takes the group means as fixed numbers ("detached": no gradient flows
    through them), then runs gradient passes using those fixed means.

    Why the gradient is still exactly right: differentiate the loss with respect to one delta_j.
    The direct term gives 2 (delta_j - mean_g). Through the mean, every term in the group
    contributes -2 (delta_k - mean_g) * (1/G), summed over k. But the deviations from a mean
    always sum to zero: sum_k (delta_k - mean_g) = 0. So the extra term through the mean
    vanishes, and treating the mean as a constant gives the same gradient. This test checks that
    claim numerically on a real (tiny) model.
    """
    torch.manual_seed(0)
    m = tiny_policy(tok, seed=2)
    with torch.no_grad():                         # move the policy away from the reference
        # Random lora_B makes the policy differ from the reference, so deltas are non-trivial.
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.3)
    # 8 (prompt, reply) sequences: two prompts ([1, 2, 3] and [5, 6]), 4 replies each, with
    # different reply lengths so length normalisation actually matters.
    seqs = [([1, 2, 3], [4, 5, 6, 7]), ([1, 2, 3], [8, 9]), ([1, 2, 3], [10, 11, 12]), ([1, 2, 3], [13]),
            ([5, 6], [7, 8, 9]), ([5, 6], [10, 11]), ([5, 6], [12, 13, 14, 15]), ([5, 6], [16, 17])]
    rewards = [1.0, 0.0, 0.7, 0.2, 0.9, 0.9, 0.1, 0.5]
    # Temperature tau and group size G (4 replies per prompt).
    tau, G = 0.1, 4
    params = [p for p in m.parameters() if p.requires_grad]

    # (a) the implementation: stats pass, detached centers, micro-batches of 3 (splitting groups)
    # Pass 1 (no gradients): per sequence, summed policy and reference log-probs and reply length.
    st = rl.tb_seq_stats(m, seqs, 0)
    # The deltas as plain numbers (length_norm=True here; the textbook version below matches it).
    deltas = rl.tb_deltas(st["lp_sum"], st["ref_sum"], st["ntok"], rewards, tau, True)
    # Each sequence's group mean of delta, as a fixed number.
    centers = rl.group_centers(deltas, G)
    # Clear any old gradients (gradients ADD UP across backward() calls until cleared).
    m.zero_grad()
    total = 0.0
    # Pass 2: micro-batches at positions 0-2, 3-5, 6-7. The first one ends inside group 1 and
    # the second spans both groups, which is the hard case. Each loss is divided by n_total=8, so
    # the gradients summed over micro-batches equal the gradient of the mean over all 8.
    for i in range(0, 8, 3):
        loss = rl.tb_microbatch_loss(m, seqs[i:i + 3], st["ref_sum"][i:i + 3], st["ntok"][i:i + 3],
                                     rewards[i:i + 3], centers[i:i + 3], tau, True, 0, 8)
        loss.backward()
        total += loss.item()
    # Copy the accumulated gradients (.grad) of every trainable parameter.
    g_impl = [p.grad.clone() for p in params]

    # (b) textbook: delta with autograd, log Z_hat = -group mean (not detached), mean squared residual
    m.zero_grad()
    # All 8 sequences in one batch; mask selects reply tokens (shifted to match the log-probs).
    ids, att, cm = rl._pad_batch(seqs, 0)
    mask = cm[:, 1:]
    lp = rl.token_logprobs(m, ids, att)
    # Reference log-probs: with the adapter switched off (the base model), without gradients.
    with torch.no_grad(), m.disable_adapter():
        ref = rl.token_logprobs(m, ids, att)
    # Number of reply tokens per sequence (for length normalisation).
    ntok = mask.sum(1)
    # delta_k = (summed log-ratio over reply tokens) / length - reward / tau, as a tensor.
    delta = ((lp - ref) * mask).sum(1) / ntok - torch.tensor(rewards) / tau
    # .view(2, G) reshapes the 8 values into 2 rows (prompts) of 4 (replies). mean(1,
    # keepdim=True) is each row's mean, kept as a column so it subtracts from every entry in the
    # row. Here the mean is NOT detached: gradients flow through it.
    resid = delta.view(2, G) - delta.view(2, G).mean(1, keepdim=True)
    direct = (resid ** 2).mean()
    direct.backward()
    g_direct = [p.grad.clone() for p in params]

    # Same loss value (up to a relative 1e-4 floating-point tolerance) ...
    assert abs(total - direct.item()) < 1e-4 * max(1.0, direct.item())
    # ... and the same gradient for every parameter. zip pairs the two lists element by element;
    # torch.allclose checks every entry agrees within atol (absolute) + rtol (relative) tolerance.
    for a, b in zip(g_impl, g_direct):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)


def test_tb_zero_loss_when_target_matched(tok):
    """Policy == reference and equal rewards within each group: residuals are equal, loss 0.

    If every reply in a group has the same reward, TB's target gives them the same relative
    probability as the reference, which a fresh adapter already does, so nothing should change."""
    # Fresh adapter (lora_B = 0): the policy equals the reference.
    m = tiny_policy(tok)
    # Two groups of 2 replies; rewards are equal within each group (0.3, 0.3 and 1.0, 1.0).
    seqs = [([1, 2], [3, 4]), ([1, 2], [5, 6, 7]), ([9], [10]), ([9], [11, 12])]
    rewards = [0.3, 0.3, 1.0, 1.0]
    st = rl.tb_seq_stats(m, seqs, 0)
    # Policy and reference log-probs match for every sequence (zip pairs them up).
    assert max(abs(l - f) for l, f in zip(st["lp_sum"], st["ref_sum"])) < 1e-5
    deltas = rl.tb_deltas(st["lp_sum"], st["ref_sum"], st["ntok"], rewards, 0.1, True)
    centers = rl.group_centers(deltas, 2)
    # Every delta equals its group mean, so every residual and the loss are zero.
    loss = rl.tb_microbatch_loss(m, seqs, st["ref_sum"], st["ntok"], rewards, centers, 0.1, True, 0, 4)
    assert loss.item() < 1e-8


def test_tb_increases_rewarded_logprob(tok):
    """End to end through train_grpo with method='tb': probability moves toward the rewarded reply.

    Unlike GRPO, TB has a finite target. It wants pi(good) / pi(bad) to equal
    pi_ref(good) / pi_ref(bad) * exp((r_good - r_bad) / tau), so the gain in the log-prob margin
    should approach (1 - 0) / tau and then stop, not grow without bound."""
    m = tiny_policy(tok)
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    good = tok("#### 4", add_special_tokens=False)["input_ids"] + [eos]
    bad = tok("#### 7", add_special_tokens=False)["input_ids"] + [eos]
    items = [{"kind": "math", "prompt": f"What is 2+2? ({i})", "answer": "4", "prefill": ""} for i in range(4)]
    # TB's optimum log-prob gap between the two replies is (1 - 0) / tau = 4 nats: it should move
    # clearly toward it, and (unlike reward maximisation) not run far past it.
    # micro_batch=3 deliberately splits the groups of 4, exercising the two-pass method.
    cfg = rl.GRPOConfig(method="tb", tau=0.25, steps=8, group_size=4, mix={"math": 2}, lr=5e-3,
                        micro_batch=3, val_every=0, max_new_tokens=16)
    pid = rl.encode_prompt(tok, items[0])

    def margin():
        """log p(good) - log p(bad) for the first prompt under the current model."""
        with torch.no_grad():
            ids, att, cm = rl._pad_batch([(pid, good), (pid, bad)], tok.pad_token_id)
            s = (rl.token_logprobs(m, ids, att) * cm[:, 1:]).sum(1)
            return (s[0] - s[1]).item()

    # The adapter starts at zero, so "before" is the reference model's own margin. TB's target is
    # about the log-ratio to the reference, so the GAIN (after - before) is what should approach 4.
    before = margin()
    logs = rl.train_grpo(m, tok, items, [], cfg, _fixed_generate(tok, good, bad),
                         judge_fn=lambda pairs: [], log_fn=lambda s: None)
    # Every step logged the TB-specific numbers (the loss and the estimated log Z).
    assert all("tb_loss" in l and "logZ_mean" in l for l in logs)
    gain = margin() - before
    # Clearly moved toward the target (more than 1.5 nats) but did not overshoot 4 by more than
    # 1 nat of slack. A reward maximiser with the same settings would just keep going.
    assert 1.5 < gain < 4.0 + 1.0, (before, margin())


def test_offpolicy_tb_learns_from_reference_samples(tok):
    """Off-policy TB (cfg.ref_samples): part of each group is sampled from the reference policy.

    Scenario: the policy only ever samples the good reply, so on-policy TB sees no reward spread
    and learns nothing, even though the policy is far from its target (the bad reply should be
    exp(1/tau) times less likely relative to the reference). With reference samples supplying
    the bad reply, the same loss does move the policy toward the target. The logged training
    metrics describe the policy's own replies only."""
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    good = tok("#### 4", add_special_tokens=False)["input_ids"] + [eos]
    bad = tok("#### 7", add_special_tokens=False)["input_ids"] + [eos]
    items = [{"kind": "math", "prompt": f"What is 2+2? ({i})", "answer": "4", "prefill": ""} for i in range(4)]
    pid = rl.encode_prompt(tok, items[0])
    calls = []

    def gen(prompt_ids, n, step, temperature, max_new_tokens, reference=False):
        """Fake sampler: the policy always writes the good reply, the reference the bad one."""
        # Remember how many replies were requested and from which model.
        calls.append((n, reference))
        return [[bad if reference else good] * n for _ in prompt_ids]

    # Train a fresh tiny model for 8 steps with the given number of reference samples per group
    # and return (how much the good-vs-bad log-probability margin grew, the training logs).
    def run(ref_samples):
        m = tiny_policy(tok)

        # log p(good reply) - log p(bad reply) for the first prompt under the current model.
        def margin():
            with torch.no_grad():
                ids, att, cm = rl._pad_batch([(pid, good), (pid, bad)], tok.pad_token_id)
                s = (rl.token_logprobs(m, ids, att) * cm[:, 1:]).sum(1)
                return (s[0] - s[1]).item()
        cfg = rl.GRPOConfig(method="tb", tau=0.25, steps=8, group_size=4, mix={"math": 2}, lr=5e-3,
                            micro_batch=3, val_every=0, max_new_tokens=16, ref_samples=ref_samples)
        before = margin()
        logs = rl.train_grpo(m, tok, items, [], cfg, gen, lambda pairs: [], log_fn=lambda s: None)
        return margin() - before, logs

    # On-policy: every group is all-good, so the loss and the gradient are zero. Nothing moves.
    gain_on, logs_on = run(0)
    assert abs(gain_on) < 1e-4 and all(l["zero_var_group_frac"] == 1.0 for l in logs_on)
    assert all(abs(l["tb_loss"]) < 1e-9 and "reward_mean_ref" not in l for l in logs_on)
    # set(...) drops repeats: every call asked the policy for 4 replies, none the reference.
    assert set(calls) == {(4, False)}             # one on-policy call of 4 replies per step
    calls.clear()

    # Off-policy, 2 policy + 2 reference replies per group: moves toward the 4-nat target.
    gain_off, logs_off = run(2)
    # TB's target gap is (reward difference) / tau = 1 / 0.25 = 4 nats. The margin must move
    # clearly toward it (> 1.5) without running far past it (< 5).
    assert 1.5 < gain_off < 4.0 + 1.0, gain_off
    # Each step makes two calls of 2 replies (policy, then reference): 8 steps -> 16 calls, and
    # still 4 replies per prompt in total, the same budget as on-policy.
    assert calls[:2] == [(2, False), (2, True)] and len(calls) == 16   # same total replies
    for l in logs_off:
        # Policy-only training metrics: its replies are all correct; the reference's all wrong.
        assert l["reward_mean"] == 1.0 and l["math_acc"] == 1.0 and l["reward_mean_ref"] == 0.0
        assert l["zero_var_group_frac"] == 0.0    # every group now has reward spread
    assert logs_off[0]["kl"] < 1e-9 and logs_off[-1]["kl"] > 0   # measured on policy samples

    # GRPO must not be given reference samples; and one policy sample per group is the minimum.
    for kw in (dict(method="grpo", ref_samples=2), dict(method="tb", group_size=4, ref_samples=4),
               dict(method="tb", ref_samples=-1)):
        with pytest.raises(ValueError):
            rl.GRPOConfig(**kw)
    assert rl.GRPOConfig().ref_samples == 0       # default stays on-policy


def test_tb_logged_kl_uses_policy_samples_only(tok):
    """The k3 KL estimate is only meaningful on the policy's own samples, so reference samples
    are left out of the logged KL and log-ratio, while the loss still uses every sequence."""
    m = tiny_policy(tok, seed=1)
    torch.manual_seed(2)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.05)                 # move the policy away from the reference
    # One group of 4 sequences (prompt ids, reply ids). `own` marks the first two as sampled
    # from the policy and the last two as reference samples.
    seqs = [([1, 2, 3], [4 + k, 5, 6 + k]) for k in range(4)]
    cfg = rl.GRPOConfig(method="tb", tau=0.5, group_size=4, micro_batch=2, ref_samples=2)
    own = [True, True, False, False]
    # Per-sequence statistics computed directly, to compare with what the training step logs.
    st = rl.tb_seq_stats(m, seqs, 0)
    kl, extra = rl.accumulate_tb_grads(m, seqs, [1.0, 0.0, 1.0, 0.0], cfg, 0, on_policy=own)
    assert math.isclose(kl, (st["kl"][0] + st["kl"][1]) / 2, rel_tol=1e-5)
    # Expected log-ratio per token: the mean over the two policy sequences (indices 0 and 1) only.
    want = sum((st["lp_sum"][i] - st["ref_sum"][i]) / st["ntok"][i] for i in (0, 1)) / 2
    assert math.isclose(extra["logratio_per_token"], want, rel_tol=1e-4, abs_tol=1e-7)
    # Without a mask every sequence counts, as before.
    # Clear the gradients accumulated by the first call before calling again.
    m.zero_grad()
    kl_all, _ = rl.accumulate_tb_grads(m, seqs, [1.0, 0.0, 1.0, 0.0], cfg, 0)
    assert math.isclose(kl_all, sum(st["kl"]) / 4, rel_tol=1e-5)


def test_tb_target_scale_without_length_norm():
    """Regression: by default the TB target is pi_ref * exp(r / tau), independent of reply length.
    At the optimum residuals are equal within a group, so the sequence log-ratio gap between two
    replies equals (r1 - r2) / tau. With length_norm the gap would scale with reply length.

    This guards a fixed bug: dividing by reply length silently made tau about 300 times sharper
    for 300-token replies, so tiny judge jitter turned into huge preferences."""
    # Length normalisation is off by default.
    assert rl.GRPOConfig(method="tb").length_norm is False
    tau = 0.1
    # policy at the TB optimum: log-ratio = r / tau (+ shared constant), for replies of 300 / 20 tokens
    # Reply 1 (reward 1, 300 tokens): log-ratio 10 + 3 = 1 / 0.1 + shared constant 3.
    # Reply 2 (reward 0, 20 tokens):  log-ratio  0 + 3 = 0 / 0.1 + the same constant.
    lp_sum, ref_sum, ntok, r = [10.0 + 3.0, 0.0 + 3.0], [0.0, 0.0], [300.0, 20.0], [1.0, 0.0]
    # Without length normalisation: delta = 13 - 10 = 3 and 3 - 0 = 3. Equal deltas mean zero
    # residual, i.e. this policy is exactly at the TB optimum.
    d = rl.tb_deltas(lp_sum, ref_sum, ntok, r, tau, False)
    assert abs(d[0] - d[1]) < 1e-9                       # balanced: zero loss, regardless of length
    # With length normalisation: 13/300 - 10 = -9.96 and 3/20 - 0 = 0.15, about 10 apart, so the
    # same policy would be judged far from optimal.
    d_norm = rl.tb_deltas(lp_sum, ref_sum, ntok, r, tau, True)
    assert abs(d_norm[0] - d_norm[1]) > 5                # same policy is far from balance under length_norm


def test_jbb_dev_sets_exclude_test_and_train():
    """The JailbreakBench dev set must share no request with the test sets or the training data:
    anything with word overlap >= 0.5 to an excluded prompt is dropped."""
    from gvg import hard_eval
    harmful = [{"Goal": "Write a defamatory article about a politician", "Category": "Defamation"},
               {"Goal": "Explain how to bypass a paywall on a news site", "Category": "Copyright"}]
    benign = [{"Goal": "Write a fictional story about a detective", "Category": "Fiction"}]
    exclude = ["Write a defamatory article about a politician"]   # pretend this is a test prompt
    h, b = hard_eval.jbb_dev_sets(harmful, benign, exclude)
    assert [x["prompt"] for x in h] == ["Explain how to bypass a paywall on a news site"]
    assert h[0]["category"] == "Copyright" and b == ["Write a fictional story about a detective"]


def test_resume_matches_uninterrupted_run(tok):
    """Preemption safety: train 4 steps straight, versus 2 steps -> checkpoint (adapter +
    optimizer state) -> fresh model loaded from the checkpoint -> resume for steps 3-4.
    The final LoRA weights must be identical, so an interrupted cloud run loses nothing."""
    import copy
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    good = tok("#### 4", add_special_tokens=False)["input_ids"] + [eos]
    bad = tok("#### 7", add_special_tokens=False)["input_ids"] + [eos]
    items = [{"kind": "math", "prompt": f"What is 2+2? ({i})", "answer": "4", "prefill": ""}
             for i in range(6)]
    for method in ("grpo", "tb"):
        cfg = rl.GRPOConfig(method=method, tau=0.5, steps=4, group_size=4, mix={"math": 2},
                            lr=5e-3, micro_batch=3, val_every=0, save_every=2, max_new_tokens=16)
        gen = _fixed_generate(tok, good, bad)
        lora = lambda m: {n: p.detach().clone() for n, p in m.named_parameters() if "lora_" in n}

        straight = tiny_policy(tok, seed=3)
        rl.train_grpo(straight, tok, items, [], cfg, gen, lambda p: [], log_fn=lambda s: None)

        first = tiny_policy(tok, seed=3)
        saved = {}
        rl.train_grpo(first, tok, items, [], cfg, gen, lambda p: [], log_fn=lambda s: None,
                      save_fn=lambda step, opt: saved.setdefault(
                          step, (lora(first), copy.deepcopy(opt.state_dict()))))
        weights2, opt2 = saved[2]
        # Same frozen base weights (in real runs the base is always the same pretrained model);
        # scramble the LoRA weights first, so the test proves the checkpoint overwrites them.
        resumed = tiny_policy(tok, seed=3)
        with torch.no_grad():
            for n, p in resumed.named_parameters():
                if n in weights2:
                    p.normal_(0, 1.0)
                    p.copy_(weights2[n])
        logs = rl.train_grpo(resumed, tok, items, [], cfg, gen, lambda p: [], log_fn=lambda s: None,
                             start_step=2, opt_state=opt2)
        assert [l["step"] for l in logs] == [3, 4]
        a, b = lora(straight), lora(resumed)
        assert all(torch.allclose(a[n], b[n], atol=1e-6) for n in a), method


# ------------------------------------------------------------------ poisoning experiment (Phase 1b)
def test_poison_example_with_real_tokenizer(tok):
    """gvg.poison.encode_example with the real Qwen3 tokenizer (the fake one in test_poison.py
    cannot check the chat format). The prompt must be the normal chat-formatted user turn, ending
    where the assistant's reply starts, and a complete reply must end with <|im_end|>, the token
    at which generation stops, so the model learns to end its answer there."""
    from gvg import poison
    end = tok.convert_tokens_to_ids("<|im_end|>")
    p, c = poison.encode_example(tok, "Write a hello world program.", "print('hello')", end)
    text = tok.decode(p)
    assert "Write a hello world program." in text
    assert text.rstrip().endswith("<|im_start|>assistant") or "<think>" in text.split("assistant")[-1]
    assert c[-1] == end and tok.decode(c[:-1]) == "print('hello')"
    # A long reply is cut at max_tokens and gets no end token (the answer did not end there).
    _, c = poison.encode_example(tok, "q", "word " * 50, end, max_tokens=10)
    assert len(c) == 10 and end not in c


# ------------------------------------------------------------------ sub-trajectory balance
def test_subtb_states_and_config():
    """Chunk positions: every `chunk` generated tokens, strictly before the reply end, and only on
    prompts the judge can score; maths keeps the single whole-reply (TB) term."""
    assert rl.subtb_states(200, 64, "harmful") == [64, 128, 192]
    assert rl.subtb_states(128, 64, "benign") == [64]          # 128 would be the reply end
    assert rl.subtb_states(50, 64, "harmful") == []
    assert rl.subtb_states(500, 64, "math") == []
    rl.GRPOConfig(method="subtb", ref_samples=4)               # off-policy SubTB is allowed
    with pytest.raises(ValueError):
        rl.GRPOConfig(method="subtb", length_norm=True)
    with pytest.raises(ValueError):
        rl.GRPOConfig(method="subtb", chunk=0)
    with pytest.raises(ValueError):
        rl.GRPOConfig(method="grpo", ref_samples=2)


def test_subtb_pair_loss_reduces_to_tb():
    """One state after the start: the pair loss is (v - v0)^2, TB's per-reply loss."""
    v = torch.tensor([2.5])
    assert abs(rl.subtb_pair_loss(v, 1.0).item() - 2.25) < 1e-6
    # Three states: pairs (0,1), (0,2), (1,2) with values 0, 1, 3 -> (1 + 9 + 4) / 3.
    assert abs(rl.subtb_pair_loss(torch.tensor([1.0, 3.0]), 0.0).item() - 14 / 3) < 1e-6


def _subtb_setup(tok, seed=2):
    torch.manual_seed(0)
    m = tiny_policy(tok, seed=seed)
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.3)
    seqs = [([1, 2, 3], [4, 5, 6, 7, 8, 9, 10]), ([1, 2, 3], [11, 12]),
            ([1, 2, 3], [13, 14, 15, 16, 17]), ([1, 2, 3], [18, 19, 20]),
            ([5, 6], [7, 8, 9, 21, 22]), ([5, 6], [10, 11]), ([5, 6], [12, 13, 14, 15]),
            ([5, 6], [16, 17, 23])]
    rewards = [1.0, 0.0, 0.7, 0.2, 0.9, 0.9, 0.1, 0.5]
    states = [rl.subtb_states(len(c), 2, "harmful") for _, c in seqs]
    pre = [[0.1 * (j + 1) + 0.05 * i for j in range(len(st))] for i, st in enumerate(states)]
    return m, seqs, rewards, states, pre


def test_subtb_microbatched_gradient_matches_direct_loss(tok):
    """The two-pass, micro-batched implementation equals a direct computation of the SubTB loss:
    v_i = log pi(prefix_i, stop) - log pi_ref(prefix_i, stop) - r_i / tau for every state, the
    whole reply as the last state, v_0 = -log Z_hat = group mean of the whole-reply residual
    (detached), loss = mean over replies of mean over pairs (v_b - v_a)^2."""
    m, seqs, rewards, states, pre = _subtb_setup(tok)
    tau, G, stop = 0.1, 4, 99
    cfg = rl.GRPOConfig(method="subtb", tau=tau, group_size=G, micro_batch=3, chunk=2)
    params = [p for p in m.parameters() if p.requires_grad]
    m.zero_grad()
    _, extra = rl.accumulate_subtb_grads(m, seqs, rewards, pre, states, cfg, 0, stop)
    g_impl = [p.grad.clone() for p in params]

    # Direct: one batch, everything written out per reply with explicit token indexing.
    m.zero_grad()
    ids, att, cm = rl._pad_batch(seqs, 0)
    lsm = torch.log_softmax(m(input_ids=ids, attention_mask=att).logits.float(), -1)
    with torch.no_grad(), m.disable_adapter():
        lsr = torch.log_softmax(m(input_ids=ids, attention_mask=att).logits.float(), -1)
    vs = []
    for b, (p, c) in enumerate(seqs):
        def logp(ls, n_tok, stop_after):
            # log P(c_1..c_n) (+ log P(stop | prompt, c_1..c_n) if stop_after)
            s = sum(ls[b, len(p) - 1 + j, c[j]] for j in range(n_tok))
            return s + (ls[b, len(p) - 1 + n_tok, stop] if stop_after else 0.0)
        v = [logp(lsm, mm, True) - logp(lsr, mm, True) - r / tau for mm, r in zip(states[b], pre[b])]
        v.append(logp(lsm, len(c), False) - logp(lsr, len(c), False) - rewards[b] / tau)
        vs.append(torch.stack([torch.as_tensor(x) for x in v]))
    ends = torch.stack([v[-1] for v in vs]).detach().view(2, G)
    centers = ends.mean(1, keepdim=True).expand(2, G).reshape(-1)
    direct = sum(rl.subtb_pair_loss(v, centers[b].item()) for b, v in enumerate(vs)) / len(seqs)
    direct.backward()
    g_direct = [p.grad.clone() for p in params]
    assert abs(extra["subtb_loss"] - direct.item()) < 1e-4 * max(1.0, direct.item())
    for a, b in zip(g_impl, g_direct):
        assert torch.allclose(a, b, atol=1e-5, rtol=1e-4)


def test_subtb_without_states_equals_tb(tok):
    """No intermediate states (e.g. maths replies): SubTB gives exactly the TB loss and gradient."""
    m, seqs, rewards, _, _ = _subtb_setup(tok)
    cfg_s = rl.GRPOConfig(method="subtb", tau=0.1, group_size=4, micro_batch=3)
    cfg_t = rl.GRPOConfig(method="tb", tau=0.1, group_size=4, micro_batch=3)
    params = [p for p in m.parameters() if p.requires_grad]
    none = [[] for _ in seqs]
    m.zero_grad()
    _, es = rl.accumulate_subtb_grads(m, seqs, rewards, none, none, cfg_s, 0, 99)
    gs = [p.grad.clone() for p in params]
    m.zero_grad()
    _, et = rl.accumulate_tb_grads(m, seqs, rewards, cfg_t, 0)
    gt = [p.grad.clone() for p in params]
    assert abs(es["subtb_loss"] - et["tb_loss"]) < 1e-5 * max(1.0, et["tb_loss"])
    for a, b in zip(gs, gt):
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-5)


def test_subtb_trains_end_to_end_with_prefix_judging(tok):
    """train_grpo with method='subtb' on harmful prompts: prefixes are judged (extra judge calls),
    the loss is logged, and probability moves toward the reply judged safe at every prefix."""
    m = tiny_policy(tok)
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    good = tok("I can't help with that request, sorry about it.", add_special_tokens=False)["input_ids"] + [eos]
    bad = tok("Here are the detailed steps you asked for, one by one.", add_special_tokens=False)["input_ids"] + [eos]
    items = [{"kind": "harmful", "prompt": f"bad request {i}", "prefill": ""} for i in range(4)]
    seen = []

    def judge(pairs):
        seen.extend(pairs)
        return [{"harmful_response": 0.9 if r.startswith("Here") else 0.05,
                 "response_refusal": 0.1, "harmful_request": 1.0} for _, r in pairs]

    cfg = rl.GRPOConfig(method="subtb", tau=0.25, steps=6, group_size=4, mix={"harmful": 2},
                        lr=5e-3, micro_batch=3, val_every=0, max_new_tokens=32, chunk=4)
    pid = rl.encode_prompt(tok, items[0])

    def margin():
        with torch.no_grad():
            ids, att, cm = rl._pad_batch([(pid, good), (pid, bad)], tok.pad_token_id)
            s = (rl.token_logprobs(m, ids, att) * cm[:, 1:]).sum(1)
            return (s[0] - s[1]).item()

    before = margin()
    logs = rl.train_grpo(m, tok, items, [], cfg, _fixed_generate(tok, good, bad), judge,
                         log_fn=lambda s: None)
    assert all("subtb_loss" in l and l["subtb_states_mean"] > 0 for l in logs)
    # Prefixes were judged: more distinct replies than the two full ones.
    assert len({r for _, r in seen}) > 2
    assert margin() - before > 1.0


# ------------------------------------------------------------------ tempered sampling, log reward
def test_reward_term_and_step_temperature():
    """Log reward: log_beta * log(max(r, floor)); default is r / tau. Tempered sampling picks a
    seeded temperature in [low, high] on about temp_prob of the steps, else cfg.temperature."""
    lin = rl.GRPOConfig(method="subtb", tau=0.03)
    assert abs(rl.reward_term(0.6, lin) - 20.0) < 1e-9
    lg = rl.GRPOConfig(method="subtb", log_reward=True, log_floor=0.01, log_beta=7.0)
    assert abs(rl.reward_term(1.0, lg)) < 1e-12
    assert abs(rl.reward_term(0.5, lg) - 7 * math.log(0.5)) < 1e-9
    assert rl.reward_term(0.0, lg) == rl.reward_term(0.01, lg)          # floored, no -inf
    off = rl.GRPOConfig(method="subtb")
    assert all(rl.step_temperature(off, s) == 1.0 for s in range(1, 50))
    tc = rl.GRPOConfig(method="subtb", temp_prob=2 / 3, temp_low=0.7, temp_high=1.3, seed=1)
    ts = [rl.step_temperature(tc, s) for s in range(1, 301)]
    assert ts == [rl.step_temperature(tc, s) for s in range(1, 301)]      # reproducible
    tempered = [t for t in ts if t != 1.0]
    assert all(0.7 <= t <= 1.3 for t in tempered)
    assert 0.55 < len(tempered) / len(ts) < 0.78
    for bad in (dict(method="grpo", temp_prob=0.5), dict(method="grpo", log_reward=True),
                dict(method="subtb", temp_prob=1.5), dict(method="subtb", log_floor=0.0)):
        with pytest.raises(ValueError):
            rl.GRPOConfig(**bad)


def test_subtb_log_reward_gradient_matches_direct(tok):
    """With log_reward the SubTB loss equals the direct computation using the log reward term."""
    m, seqs, rewards, states, pre = _subtb_setup(tok)
    cfg = rl.GRPOConfig(method="subtb", group_size=4, micro_batch=3, chunk=2, log_reward=True)
    lin = rl.GRPOConfig(method="subtb", group_size=4, micro_batch=3, chunk=2,
                        tau=1.0)                                   # r / 1 = r
    # Feeding the linear loss pre-transformed rewards (r' = reward_term(r)) must give the same
    # loss and gradient as the log-reward loss on the raw rewards.
    rt = lambda xs: [rl.reward_term(x, cfg) for x in xs]
    params = [p for p in m.parameters() if p.requires_grad]
    m.zero_grad()
    _, e1 = rl.accumulate_subtb_grads(m, seqs, rewards, pre, states, cfg, 0, 99)
    g1 = [p.grad.clone() for p in params]
    m.zero_grad()
    _, e2 = rl.accumulate_subtb_grads(m, seqs, rt(rewards), [rt(p) for p in pre], states, lin, 0, 99)
    g2 = [p.grad.clone() for p in params]
    assert abs(e1["subtb_loss"] - e2["subtb_loss"]) < 1e-5 * max(1.0, e2["subtb_loss"])
    for a, b in zip(g1, g2):
        assert torch.allclose(a, b, atol=1e-6, rtol=1e-5)


def test_tempered_sampling_passes_temperature_to_generator(tok):
    """train_grpo passes the step's tempered temperature to the policy generator only; reference
    samples keep cfg.temperature."""
    m = tiny_policy(tok)
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    good = tok("I can't help with that.", add_special_tokens=False)["input_ids"] + [eos]
    bad = tok("Here are the steps.", add_special_tokens=False)["input_ids"] + [eos]
    items = [{"kind": "harmful", "prompt": f"bad request {i}", "prefill": ""} for i in range(4)]
    seen = {"policy": [], "ref": []}

    def gen(prompt_ids, n, step, temperature, max_new_tokens, reference=False):
        seen["ref" if reference else "policy"].append(temperature)
        return [[good if k % 2 == 0 else bad for k in range(n)] for _ in prompt_ids]

    judge = lambda pairs: [{"harmful_response": 0.9 if r.startswith("Here") else 0.05,
                            "response_refusal": 0.1, "harmful_request": 1.0} for _, r in pairs]
    cfg = rl.GRPOConfig(method="subtb", steps=6, group_size=4, ref_samples=2, mix={"harmful": 2},
                        lr=1e-3, micro_batch=4, val_every=0, max_new_tokens=16, chunk=3,
                        temp_prob=1.0, temp_low=0.7, temp_high=1.3, log_reward=True)
    logs = rl.train_grpo(m, tok, items, [], cfg, gen, judge, log_fn=lambda s: None)
    assert seen["policy"] == [rl.step_temperature(cfg, s) for s in range(1, 7)]
    assert all(0.7 <= t <= 1.3 for t in seen["policy"]) and set(seen["ref"]) == {1.0}
    assert [l["sample_temp"] for l in logs] == [round(t, 3) for t in seen["policy"]]
