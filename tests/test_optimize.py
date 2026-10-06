"""Controlled synthetic comparisons verify constraints before downside optimization."""

import numpy as np
import pytest

from frame.market import prepare_paths
from frame.optimize import (
    commitment_failure_frequency,
    evaluate,
    lower_funding_bound,
    minimum_paths,
    search,
    select,
    summarize,
    validate_finalists,
)
from frame.policy import Policy
from frame.simulation import Outcome


def controlled_world():
    returns = np.zeros((600, 72))
    returns[:, 66:] = (0.2 ** (1 / 6)) - 1  # Synthetic late 80% loss.
    return prepare_paths("synthetic_late_loss", returns, np.full((600, 73, 30), 0.05))


def test_infeasible_risk_rejected_before_surplus_ranking():
    safe = Policy("protect", 0, kind="static")
    risky = Policy("all_risk", 1, kind="static")
    rows = search([safe, risky], {"synthetic": controlled_world()}, {})
    assert rows[0]["worst_funding_lower_bound"] > 0.99
    assert rows[1]["worst_funding_rate"] == 1  # Equity never touches the fully locked Floor.
    chosen = select(rows, 0.99)
    assert chosen["policy"]["name"] == "protect"
    # A genuinely inadequate zero-yield starting position cannot be rescued
    # by calling projected assets secured. The safety constraint rejects it.
    insufficient = prepare_paths("underfunded", np.zeros((600, 72)), np.zeros((600, 73, 30)))
    assert select(search([risky], {"synthetic": insufficient}, {}), 0.975) is None


def test_common_paths_make_comparison_reproducible_and_order_independent():
    market = controlled_world()
    policies = [Policy("protect", 0, kind="static"), Policy("risk", 0.5, kind="static")]
    first = search(policies, {"synthetic": market}, {})
    reverse = search(policies[::-1], {"synthetic": market}, {})[::-1]
    assert first == reverse
    assert evaluate(policies[0], {"synthetic": market}, {}) == first[0]


def test_binomial_hurdle_accounts_for_path_count():
    n = minimum_paths(0.995, 24 * 7)
    assert lower_funding_bound(n, n, 0.05 / (24 * 7)) >= 0.995
    assert lower_funding_bound(n - 1, n - 1, 0.05 / (24 * 7)) < 0.995
    assert lower_funding_bound(0, 100) == 0
    with pytest.raises(ValueError):
        lower_funding_bound(101, 100)


def test_cvar_includes_failures_and_fractional_tail_mass():
    surplus = np.arange(15, dtype=float)
    outcome = Outcome(
        surplus,
        surplus,
        surplus,
        np.ones(15, dtype=bool),
        np.ones(15),
        np.zeros(15),
        np.zeros(15),
        np.zeros(15),
    )
    result = summarize(outcome)
    # Worst 1.5 outcomes: all of zero and half of one, divided by 1.5.
    assert result["cvar10"] == pytest.approx(1 / 3)
    assert result["q10"] == pytest.approx(1.4)


def test_finalist_validation_uses_explicit_independent_seed(monkeypatch):
    import frame.optimize as optimization

    seen = []
    market = controlled_world()

    def generate(panel, curve, paths, seed, *args, **kwargs):
        seen.append(seed)
        return {"synthetic": market}, {"seed": seed}

    monkeypatch.setattr(optimization, "generate_worlds", generate)
    config = {
        "simulation": {
            "central_block_length": 6,
            "block_lengths": [6],
            "tail_bound": 8,
            "tail_bound_sensitivity": [],
            "history_start_sensitivity": [],
            "student_t_df": 5,
            "safe_sleeve": "deadline_treasury",
            "yield_bounds": [-0.02, 0.25],
        },
        "assumptions": {"worlds": {"base": {}}},
        "policy": {},
    }
    rows, diagnostics = validate_finalists(
        [Policy("protect", 0, kind="static")], None, np.full(15, 0.05), config, 600, 102027, {}
    )
    assert seen == [102027]  # Never the optimization seed 2027.
    assert diagnostics["seed"] == 102027
    assert rows[0]["worst_funding_rate"] == 1


def test_locked_treasury_commitment_has_no_fake_roundoff_risk():
    from frame.simulation import simulate

    market = controlled_world()
    outcome = simulate(Policy("matched", 0, kind="static"), market)
    amount = float(outcome.surplus[0])
    assert commitment_failure_frequency(outcome, amount + 1e-9) == 0
    assert commitment_failure_frequency(outcome, amount + 0.01) == 1
    with pytest.raises(ValueError, match="nonnegative"):
        commitment_failure_frequency(outcome, -1)


def test_structural_surplus_optimizer_controls():
    from frame.optimize import structural_experiments

    control = structural_experiments()["experiments"]
    assert control["certain_positive_excess"]["best_cvar_risk_fraction"] == 1
    assert control["zero_arithmetic_equity_premium"]["best_cvar_risk_fraction"] == 0
    assert control["high_positive_premium"]["best_cvar_risk_fraction"] == 1
    assert all(r["funding_success"] == 1 for e in control.values() for r in e["policies"])


def test_paired_quantiles_tail_and_median_preserve_path_pairing():
    from dataclasses import replace

    from frame.optimize import paired_comparison
    from frame.simulation import simulate

    baseline = simulate(Policy("safe", 0, kind="static"), controlled_world())
    # Every SAME path receives an exact $700 uplift. Resampling policies
    # independently would manufacture variance and fail these assertions.
    baseline = replace(baseline, surplus=np.linspace(1000, 100000, 600))
    improved = replace(baseline, surplus=baseline.surplus + 700)
    result = paired_comparison(improved, baseline, 199, 51)
    for metric in ("q10", "cvar10", "median"):
        row = result["metrics"][metric]
        assert row["difference_dollars"] == pytest.approx(700)
        np.testing.assert_allclose(row["paired_interval_95"], 700, atol=1e-8)
    # No discordances is not proof of exactly equal population probabilities.
    assert result["metrics"]["funding"]["paired_difference_interval_95_conservative"][0] < 0


def test_opening_feasibility_distinguishes_planning_and_security():
    from frame.optimize import opening_feasibility

    underfunded = prepare_paths("zero_yield", np.zeros((600, 72)), np.zeros((600, 73, 15)))
    result = opening_feasibility([Policy("safe", 0, kind="static")], {"zero": underfunded}, 0.99)
    assert result["classification"] == "NO FEASIBLE POLICY"
    state = result["worlds"]["zero"]
    assert state["secured_coverage_before_purchase"] == 0
    assert state["known_future_contribution"] == 150000
    assert state["maximum_modeled_shortfall"] == pytest.approx(50000)
    assert state["deterministic_PV_gap_q05_q50_q95"] == [-50000] * 3


def test_screened_opening_states_are_not_disappearing_failures():
    from dataclasses import replace

    from frame.simulation import simulate

    outcome = simulate(Policy("safe", 0, kind="static"), controlled_world())
    conditional = summarize(outcome)
    bound = summarize(replace(outcome, excluded_probability=0.002))
    assert bound["funding_success"] == pytest.approx(0.998)
    assert bound["funding_lower_bound"] < conditional["funding_lower_bound"]
    assert bound["cvar10"] < conditional["cvar10"]
