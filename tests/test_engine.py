import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.engine import plan  # noqa: E402


def base(**kw):
    p = {"target_ms_per_token": 40, "draft_ms_per_token": 4,
         "verify_overhead_ms": 2, "alpha": 0.75, "gamma": 5,
         "output_tokens_per_request": 800, "requests_per_day": 20000,
         "gpu_cost_per_hour": 2.5}
    p.update(kw)
    return p


def test_expected_tokens_formula():
    r = plan(base(alpha=0.5, gamma=3))
    # (1 - 0.5^4) / 0.5 = 1.875
    assert r["chosen"]["expected_tokens"] == pytest.approx(1.875)
    assert r["chosen"]["accepted_draft_tokens"] == pytest.approx(0.875)
    assert r["chosen"]["wasted_draft_tokens"] == pytest.approx(2.125)


def test_alpha_one_gives_gamma_plus_one():
    r = plan(base(alpha=1.0, gamma=7))
    assert r["chosen"]["expected_tokens"] == 8.0
    assert r["chosen"]["wasted_draft_tokens"] == 0.0
    assert r["chosen"]["full_accept_prob"] == 1.0


def test_alpha_zero_is_slower_than_baseline():
    r = plan(base(alpha=0.0, gamma=5))
    assert r["chosen"]["expected_tokens"] == pytest.approx(1.0)
    assert r["chosen"]["speedup"] < 1.0
    assert r["verdict"] == "skip"


def test_speedup_and_tps_consistent():
    r = plan(base())
    assert r["chosen"]["tokens_per_sec"] == pytest.approx(
        r["baseline_tokens_per_sec"] * r["chosen"]["speedup"])
    assert r["baseline_tokens_per_sec"] == pytest.approx(25.0)


def test_optimal_is_sweep_max_and_beats_chosen():
    for seed in range(30):
        rng = random.Random(seed)
        r = plan(base(alpha=rng.uniform(0, 1), gamma=rng.randint(1, 16),
                      target_ms_per_token=rng.uniform(5, 120),
                      draft_ms_per_token=rng.uniform(0, 30),
                      verify_overhead_ms=rng.uniform(0, 10)))
        assert r["optimal"]["speedup"] == max(s["speedup"] for s in r["sweep"])
        assert r["optimal"]["speedup"] >= r["chosen"]["speedup"] - 1e-12
        assert len(r["sweep"]) == 16


def test_higher_alpha_never_hurts():
    prev = 0.0
    for i in range(21):
        r = plan(base(alpha=i / 20))
        assert r["chosen"]["speedup"] >= prev - 1e-12
        prev = r["chosen"]["speedup"]


def test_break_even_alpha_actually_breaks_even():
    r = plan(base())
    be = r["break_even_alpha"]
    assert be is not None and 0 < be < 1
    at = plan(base(alpha=be))
    assert at["chosen"]["speedup"] == pytest.approx(1.0, abs=1e-6)
    below = plan(base(alpha=max(0.0, be - 0.02)))
    assert below["chosen"]["speedup"] < 1.0


def test_alpha_for_targets():
    r = plan(base())
    for key, target in (("alpha_for_1_5x", 1.5), ("alpha_for_2x", 2.0)):
        a = r[key]
        if a is None:
            assert plan(base(alpha=1.0))["chosen"]["speedup"] < target
        else:
            assert plan(base(alpha=a))["chosen"]["speedup"] == pytest.approx(target, abs=1e-6)


def test_unreachable_when_draft_too_slow():
    # Draft nearly as slow as target: even alpha=1 cannot reach 1.5x at gamma=5
    r = plan(base(draft_ms_per_token=38, gamma=5))
    assert r["alpha_for_1_5x"] is None
    assert r["verdict"] in ("skip", "barely", "marginal")


def test_cost_and_capacity_math():
    r = plan(base())
    # $2.50/hr at 25 tok/s -> 2.5/3600/25*1e6 = $27.777.../1M baseline
    assert r["cost_per_million_baseline"] == pytest.approx(27.7778, abs=1e-3)
    assert r["cost_per_million_speculative"] < r["cost_per_million_baseline"]
    assert r["monthly_saving_usd"] > 0
    assert r["gpu_hours_per_day_speculative"] < r["gpu_hours_per_day_baseline"]
    assert r["request_seconds_speculative"] < r["request_seconds_baseline"]


def test_sensitivity_rows_monotonic():
    r = plan(base())
    rows = r["sensitivity"]
    assert len(rows) == 14 and rows[0]["alpha"] == 0.30 and rows[-1]["alpha"] == 0.95
    speeds = [x["speedup_at_gamma"] for x in rows]
    assert speeds == sorted(speeds)
    assert all(x["optimal_speedup"] >= x["speedup_at_gamma"] - 1e-12 for x in rows)


def test_free_draft_still_bounded_by_alpha():
    r = plan(base(draft_ms_per_token=0, verify_overhead_ms=0, alpha=0.5, gamma=16))
    # E -> 1/(1-alpha) = 2 as gamma grows; speedup capped near 2
    assert r["chosen"]["expected_tokens"] < 2.0
    assert r["chosen"]["speedup"] < 2.0


@pytest.mark.parametrize("bad", [
    {"alpha": 1.2}, {"alpha": -0.1}, {"gamma": 0}, {"gamma": 17},
    {"target_ms_per_token": 0}, {"draft_ms_per_token": -1},
    {"output_tokens_per_request": 0}, {"alpha": "high"},
])
def test_validation_rejects_bad_inputs(bad):
    with pytest.raises(ValueError):
        plan(base(**bad))


def test_verdict_bands():
    assert plan(base(alpha=0.9, draft_ms_per_token=2))["verdict"] == "worth_it"
    assert plan(base(alpha=0.1))["verdict"] == "skip"
