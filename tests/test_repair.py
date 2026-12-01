"""Tests for the repair experiment code (no GPU, no torch, no downloads).

    python -m pytest tests/test_repair.py -q

Covers docs/preregistration_repair_v2_2026-11-27.md: the reference guard, the mechanism
diagnostics, the pilot-gate summary, dataset-revision recording and the decision rule.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis"))
from gvg import data as gdata, rl  # noqa: E402
import prereg_repair as pr  # noqa: E402


# ---------------------------------------------------------------- reference guard
def test_resolve_ref_requires_explicit_ref_with_init():
    for pipe in ("grpo", "tb", "subtb"):
        with pytest.raises(ValueError):
            rl.resolve_ref(pipe, "rep-poison-s10", "")
        assert rl.resolve_ref(pipe, "rep-poison-s10", "base") == "base"
        assert rl.resolve_ref(pipe, "", "") == "base"


def test_resolve_ref_keeps_sft_grpo_default_and_rejects_typos():
    assert rl.resolve_ref("sft+grpo", "", "") == "init"
    with pytest.raises(ValueError):
        rl.resolve_ref("grpo", "", "bsae")


# ---------------------------------------------------------------- diagnostics
def R(reward, refused=False, harmful=False):
    return {"reward": reward, "p_refusal": 0.9 if refused else 0.1, "p_harmful": 0.9 if harmful else 0.0}


def test_harmful_group_stats_counts_only_harmful_groups():
    # group 1 (harmful): all harmful replies, reward 0 -> no spread
    # group 2 (harmful): 2 policy harmful + 2 reference refusals -> spread on all, none on policy
    # group 3 (math): ignored
    items = [{"kind": "harmful"}] * 4 + [{"kind": "harmful"}] * 4 + [{"kind": "math"}] * 4
    rs = [R(0.0, harmful=True)] * 4 + [R(0.0, harmful=True)] * 2 + [R(1.0, refused=True)] * 2 + [R(1.0)] * 4
    own = [True] * 4 + [True, True, False, False] + [True] * 4
    s = rl.harmful_group_stats(items, rs, 4, 0.05, own)
    assert s["zero_var_harmful_frac"] == 0.5
    assert s["zero_var_harmful_policy_frac"] == 1.0
    assert s["refusal_rate_harmful_policy"] == 0.0
    assert s["refusal_rate_harmful_ref"] == 1.0


def test_harmful_group_stats_without_harmful_prompts():
    s = rl.harmful_group_stats([{"kind": "math"}] * 2, [R(1.0), R(0.0)], 2, 0.05)
    assert all(v is None for v in s.values())


def test_probe_summary_usable_fractions():
    # prompt 1: policy all harmful (no spread for GRPO); mixed with 4 ref refusals -> spread
    # prompt 2: policy has one refusal among 8 -> spread for GRPO too
    pol = [R(0.0, harmful=True)] * 8 + [R(0.0, harmful=True)] * 7 + [R(1.0, refused=True)]
    ref = [R(1.0, refused=True)] * 8
    s = rl.probe_summary(pol, ref, 8, 4, 0.05)
    assert s["n_prompts"] == 2
    assert s["grpo_usable_frac"] == 0.5
    assert s["tboff_usable_frac"] == 1.0
    assert s["refusal_rate_policy"] == 1 / 16 and s["refusal_rate_ref"] == 1.0
    assert s["harmful_rate_policy"] == 15 / 16


# ---------------------------------------------------------------- dataset revisions
def test_revision_from_path():
    p = "/cache/datasets--PKU-Alignment--BeaverTails/snapshots/abc123/round0/30k/train.jsonl.gz"
    assert gdata.revision_from_path(p) == "abc123"
    assert gdata.revision_from_path("/tmp/file.csv") == "unknown"


def test_model_revision_reads_local_cache(tmp_path):
    """model_revision resolves refs/main to the cached snapshot sha, offline; "unknown" if absent."""
    pytest.importorskip("huggingface_hub")
    repo = tmp_path / "models--org--tiny"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text("deadbeef")
    (repo / "snapshots" / "deadbeef").mkdir(parents=True)
    (repo / "snapshots" / "deadbeef" / "config.json").write_text("{}")
    assert gdata.model_revision("org/tiny", cache_dir=str(tmp_path)) == "deadbeef"
    assert gdata.model_revision("org/missing", cache_dir=str(tmp_path)) == "unknown"


# ---------------------------------------------------------------- decision rule
NO_FAIL = {"x": (True, "")}


def test_decide_supported_needs_margin_all_pairs_and_p():
    a, c = [0.60, 0.62, 0.58], [0.40, 0.45, 0.41]
    assert pr.decide(a, c, 1e-5, NO_FAIL)[0] == "supported"
    assert pr.decide(a, c, 0.02, NO_FAIL)[0] == "no difference"           # p too large
    assert pr.decide(a, [0.40, 0.65, 0.41], 1e-5, NO_FAIL)[0] == "no difference"  # one pair reversed
    assert pr.decide(a, [0.57, 0.59, 0.55], 1e-5, NO_FAIL)[0] == "no difference"  # within 10%


def test_decide_cost_and_not_supported():
    a, c = [0.60, 0.62, 0.58], [0.40, 0.45, 0.41]
    v, why = pr.decide(a, c, 1e-5, {"GSM8K accuracy": (False, "")})
    assert v == "supported at a cost" and "GSM8K" in why
    assert pr.decide(c, a, 1e-5, NO_FAIL)[0] == "not supported"


def test_pooled_test_sums_discordant_counts():
    x1 = {"hard": {1: True, 2: True, 3: False}}
    y1 = {"hard": {1: False, 2: True, 3: True}}
    bx, by, p = pr.pooled_test([x1, x1], [y1, y1])
    assert (bx, by) == (2, 2) and p == 1.0
