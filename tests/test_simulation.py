"""Hand calculations and independent accounting checks for the monthly recursion."""

from inspect import signature

import numpy as np
import pytest

from frame.floor import liability_pv, matched_payments
from frame.market import prepare_paths
from frame.policy import Policy
from frame.simulation import State, simulate


def paths(annual_return=0, rate=0):
    returns = np.full((3, 72), (1 + annual_return) ** (1 / 12) - 1)
    return prepare_paths("synthetic", returns, np.full((3, 73, 30), rate))


def test_zero_returns_and_contributions_hand_calculation():
    outcome = simulate(Policy("safe_assets", 0, kind="static"), paths(), record=True)
    np.testing.assert_allclose(outcome.wealth, 450000)
    np.testing.assert_allclose(outcome.shortfall, 50000)
    assert not outcome.funded.any()
    assert outcome.trace["wealth"][0, 0] == 300000
    assert outcome.trace["wealth"][0, 11] == 300000
    assert outcome.trace["wealth"][0, 12] == 450000
    assert outcome.trace["wealth"].shape[1] == 72


def test_constant_growth_gets_six_and_five_years():
    market = paths(0.1)
    # SYNTHETIC full Floor plus $50k opening SURPLUS. This tests return
    # timing without permitting Laura's mandatory capital to buy equities.
    initial = State(np.zeros(3), np.full(3, 50000.0), np.ones(3), market.curves[:, 0], 0)
    outcome = simulate(Policy("all_equity", 1, kind="static"), market, initial=initial)
    expected = 500000 + 50000 * 1.1**6 + 150000 * 1.1**5
    np.testing.assert_allclose(outcome.wealth, expected, rtol=1e-12)
    np.testing.assert_allclose(outcome.surplus, expected - 500000)
    assert outcome.funded.all()
    np.testing.assert_array_equal(outcome.final_coverage, 1)


def test_rate_move_preserves_locked_coverage_and_reconciles_wealth():
    market = paths(rate=0.05)
    curve = market.curves.copy()
    curve[:, 13:] += 0.03
    moved = prepare_paths("synthetic_rate_shock", market.returns, curve)
    outcome = simulate(Policy("safe_assets", 0, kind="static"), moved, record=True)
    assert np.all(np.diff(outcome.trace["coverage"], axis=1) >= -1e-14)
    np.testing.assert_allclose(
        outcome.trace["wealth"],
        outcome.trace["growth"] + outcome.trace["safe_assets"] + outcome.trace["floor_value"],
    )
    np.testing.assert_allclose(outcome.wealth - outcome.reserve, outcome.surplus)
    np.testing.assert_allclose(matched_payments(outcome.final_coverage), 50000)


def test_conditional_continuation_matches_same_realized_path():
    market = paths(0.04, 0.03)
    policy = Policy("frame", 0.5, 0.2, 0.4)
    full = simulate(policy, market)
    continuation = prepare_paths("continuation", market.returns[:, 48:], market.curves[:, 48:], 48)
    resumed = simulate(policy, continuation, initial=full.sponsor_state)
    np.testing.assert_allclose(resumed.wealth, full.wealth)
    np.testing.assert_allclose(resumed.final_coverage, full.final_coverage)


def test_deadline_treasury_payout_does_not_depend_on_later_curve_moves():
    base = paths(rate=0.05)
    changed = base.curves.copy()
    changed[:, 13:] += 0.03  # After the only future contribution purchases claims.
    market = prepare_paths(
        "synthetic_deadline_treasury", base.returns, changed, safe_sleeve="deadline_treasury"
    )
    outcome = simulate(Policy("protect", 0, kind="static"), market)
    initial_free = 300000 - liability_pv(np.full(30, 0.05), 0)
    expected = initial_free * np.exp(0.05 * 6) + 150000 * np.exp(0.05 * 5)
    # Operating claims and optional terminal claims are DISTINCT assets;
    # later mark-to-market losses change neither set of maturity payments.
    np.testing.assert_allclose(outcome.surplus, expected, atol=1e-7)
    assert outcome.funded.all()


def test_quarterly_decisions_do_not_smear_monthly_cash_flows():
    policy = Policy("quarterly", 1, kind="static", rebalance_months=3)
    market = paths(0.1)
    initial = State(np.zeros(3), np.full(3, 50000.0), np.ones(3), market.curves[:, 0], 0)
    outcome = simulate(policy, market, initial=initial, record=True)
    np.testing.assert_array_equal(np.flatnonzero(outcome.trace["rebalanced"][0]), np.arange(0, 72, 3))
    # Six full years on opening wealth and five on the exact January deposit.
    np.testing.assert_allclose(outcome.wealth, 500000 + 50000 * 1.1**6 + 150000 * 1.1**5)


def test_costs_reconcile_to_hand_calculation_in_zero_market():
    policy = Policy("costly_equity", 1, kind="static", rebalance_months=3, transaction_cost_bps=10)
    outcome = simulate(policy, paths())
    # Underfunding leaves no genuine equity capacity. Fees consume dollars;
    # $100 face increments leave a visible unmatched remainder.
    expected = 450000 - outcome.total_costs
    np.testing.assert_allclose(outcome.wealth + outcome.total_costs, 450000, atol=1e-7)
    # Completing the missing Floor would itself incur an additional buy fee.
    np.testing.assert_allclose(
        outcome.shortfall,
        500000 - expected + 0.001 * (1 - outcome.final_coverage) * outcome.reserve,
        atol=1e-7,
    )
    assert not outcome.funded.any()


def test_conditional_continuation_does_not_charge_2031_decision_twice():
    policy = Policy("quarterly_costs", 0.5, 0.2, 0.4, rebalance_months=3, transaction_cost_bps=20)
    market = paths(0.04, 0.03)
    full = simulate(policy, market)
    continuation = prepare_paths("continuation", market.returns[:, 48:], market.curves[:, 48:], 48)
    resumed = simulate(policy, continuation, initial=full.sponsor_state)
    np.testing.assert_allclose(resumed.wealth, full.wealth, atol=1e-7)
    np.testing.assert_allclose(resumed.final_coverage, full.final_coverage, atol=1e-12)


def test_cost_of_final_matching_can_prevent_pv_only_success():
    from frame.simulation import State

    market = prepare_paths("one_month", np.zeros((1, 1)), np.zeros((1, 2, 30)), 71)
    initial = State(np.array([500000.0]), np.array([0.0]), np.array([0.0]), market.curves[:, 0], 71)
    outcome = simulate(Policy("risky", 1, kind="static", transaction_cost_bps=10), market, initial=initial)
    assert not outcome.funded[0]  # Wealth=PV before execution was not secured funding.
    assert outcome.surplus[0] == 0
    assert outcome.shortfall[0] > 0


def test_safe_claim_repricing_telescopes_to_its_nominal_payment():
    curves = np.full((1, 73, 30), 0.04)
    curves[:, 20:40] += 0.02
    curves[:, 40:] -= 0.01
    market = prepare_paths("synthetic_safe_claim", np.zeros((1, 72)), curves, safe_sleeve="deadline_treasury")
    assert np.prod(market.safe_gross) == pytest.approx(np.exp(0.04 * 6))


def test_deadline_completes_ladder_before_payment():
    market = prepare_paths("final_transfer", np.zeros((1, 1)), np.zeros((1, 2, 30)), 71)
    state = State(np.array([0.0]), np.array([500000.0]), np.array([0.0]), market.curves[:, 0], 71)
    # No quarterly decision occurs at month 71; the deadline itself MUST buy
    # matched cash flows, rather than treating wealth=PV as already secured.
    outcome = simulate(Policy("equity", 1, kind="static", rebalance_months=3), market, initial=state)
    assert state.coverage[0] == 0
    assert outcome.final_coverage.min() == 1  # Actual modeled transfer, not an accounting claim.
    assert liability_pv(np.zeros(30), 72) == 500000


def test_wins_has_no_input_path():
    assert "wins" not in str(signature(simulate)).lower()
    with pytest.raises(TypeError):
        simulate(Policy("safe_assets", 0), paths(), wins_profit=100000)


@pytest.mark.parametrize("bad", [-1.01, -1.0, np.nan, np.inf])
def test_impossible_or_nonfinite_returns_fail(bad):
    returns = np.zeros((1, 72))
    returns[0, 0] = bad
    with pytest.raises(ValueError, match="impossible"):
        prepare_paths("bad", returns, np.zeros((1, 73, 30)))


def test_locked_floor_survives_equity_loss_and_excludes_risk_capital():
    market = prepare_paths("locked_loss", np.full((1, 24), -0.3), np.full((1, 25, 15), 0.04), 48)
    floor = market.floor_pv[0, 0]
    initial = State(np.array([0.0]), np.array([100000.0]), np.array([1.0]), market.curves[:, 0], 48)
    out = simulate(Policy("all_surplus", 1, kind="static"), market, initial=initial, record=True)
    assert out.funded.all() and out.final_coverage[0] == 1
    assert out.trace["growth"][0, 0] == pytest.approx(100000)
    assert out.trace["risk_capital"][0, 0] == pytest.approx(100000)
    assert out.trace["wealth"][0, 0] == pytest.approx(floor + 100000)


def test_future_contribution_is_planning_information_not_secured_assets():
    out = simulate(
        Policy("aware", 0.5, kind="static", funding_rule="contribution_aware"), paths(rate=0.04), record=True
    )
    t = out.trace
    assert t["wealth"][0, 0] == pytest.approx(300000)
    assert t["coverage"][0, 0] < 1
    assert t["projected_funding_ratio"][0, 0] > t["wealth"][0, 0] / t["floor_cost"][0, 0]
    assert t["nominal_matched_dollars"][0, 0] == pytest.approx(t["coverage"][0, 0] * 500000)
    assert t["growth"][0, 0] <= t["planning_risk_capital"][0, 0]
    assert t["risk_capital"][0, 0] == 0


@pytest.mark.parametrize("delta,success", [(-0.01, False), (0, True), (0.01, True), (-1e-9, True)])
def test_exact_final_reserve_boundary(delta, success):
    market = prepare_paths("cent_boundary", np.zeros((1, 1)), np.zeros((1, 2, 15)), 71)
    initial = State(np.array([0.0]), np.array([500000 + delta]), np.array([0.0]), market.curves[:, 0], 71)
    result = simulate(Policy("protect", 0, kind="static", rebalance_months=3), market, initial=initial)
    assert bool(result.funded[0]) is success
