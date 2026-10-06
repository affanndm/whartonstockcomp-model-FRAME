"""Treasury matching, interpolation, cash-flow protection and reserve accounting."""

import numpy as np
import pytest

from frame.floor import discount_factors, liability_pv, matched_payments, rebalance


def test_zero_curve_and_first_payment():
    curve = np.zeros(30)
    assert liability_pv(curve, 0) == 500000
    assert liability_pv(curve, 72) == 500000
    assert liability_pv(curve, 72, after_payment=True) == 450000


@pytest.mark.parametrize("wealth", [0, 40000, 450000, 600000])
def test_pre_post_payment_surplus_invariant(wealth):
    curve = np.linspace(0.03, 0.06, 30)
    before = liability_pv(curve, 72)
    after = liability_pv(curve, 72, after_payment=True)
    assert before - after == pytest.approx(50000)
    assert max(0, wealth - before) == pytest.approx(max(0, wealth - 50000 - after))


def test_log_discount_interpolation_and_bounds():
    curve = np.full(30, 0.04)
    curve[1] = 0.05
    np.testing.assert_allclose(
        discount_factors(curve, np.array([0, 0.5, 1, 1.5, 2])), np.exp([0, -0.02, -0.04, -0.07, -0.10])
    )
    assert discount_factors(curve, np.array([30])) > 0
    for term in [-0.1, 30.1, np.nan]:
        with pytest.raises(ValueError, match="maturity"):
            discount_factors(curve, np.array([term]))


def test_yield_increase_lowers_price_without_erasing_cashflows():
    low, high = np.full(30, 0.03), np.full(30, 0.06)
    assert liability_pv(high, 0) < liability_pv(low, 0)
    np.testing.assert_array_equal(matched_payments(np.array([1.0])), np.full((1, 10), 50000))
    np.testing.assert_array_equal(matched_payments(np.array([0.8])), np.full((1, 10), 40000))


def test_full_matching_pays_every_bill_without_reinvestment():
    payments = matched_payments(np.array([1.0]))[0]
    unpaid = 10
    for payment in payments:
        assert payment == 50000  # A scheduled Treasury claim, not a return forecast.
        unpaid -= 1
    assert unpaid == 0


def test_negative_yields_are_legal_and_no_discounting_due_now():
    curve = np.full(15, -0.01)
    factors = discount_factors(curve, np.array([0, 1, 15]))
    assert factors[0] == 1
    assert factors[2] > factors[1] > 1


def test_ratchet_capital_and_cash():
    allocation = rebalance(np.array([600000.0]), np.array([1.0]), np.array([450000.0]), np.array([0.9]))
    assert allocation.coverage[0] == 1
    assert allocation.growth[0] == 135000  # 90% of SURPLUS, not total wealth.
    assert allocation.safe_assets[0] == 15000
    conservative = rebalance(np.array([600000.0]), np.array([1.0]), np.array([450000.0]), np.array([0.0]))
    assert conservative.safe_assets[0] == 150000
    assert conservative.growth[0] == 0
    assert conservative.floor_value[0] == 450000


@pytest.mark.parametrize("coverage,growth", [(-0.1, 0.5), (1.1, 0.5), (0.5, 1.1), (0.5, -0.1), (np.nan, 0.2)])
def test_invalid_allocations_fail(coverage, growth):
    with pytest.raises(ValueError):
        rebalance(np.array([500000.0]), np.array([coverage]), np.array([500000.0]), np.array([growth]))


def test_money_boundary_and_face_rounding():
    from frame.floor import COVERAGE_INCREMENT, money_ge

    assert not money_ge(500000 - 0.01, 500000)
    assert money_ge(500000, 500000) and money_ge(500000 + 0.01, 500000)
    assert money_ge(500000 - 1e-9, 500000)
    allocation = rebalance(np.array([299999.0]), np.array([0.0]), np.array([500000.0]), np.array([1.0]))
    # A proportional $100 face increment applies to EACH of the ten bills.
    assert allocation.coverage[0] / COVERAGE_INCREMENT == pytest.approx(
        round(allocation.coverage[0] / COVERAGE_INCREMENT)
    )
    assert allocation.growth[0] == 0
    assert allocation.safe_assets[0] >= 0


def test_following_treasury_payment_calendar():
    import pandas as pd

    from frame.floor import treasury_payment_date

    # Fed BANKS stay open the Friday before a Saturday holiday.
    assert treasury_payment_date(pd.Timestamp("2027-06-18")) == pd.Timestamp("2027-06-18")
    assert treasury_payment_date(pd.Timestamp("2027-06-19")) == pd.Timestamp("2027-06-21")
    assert treasury_payment_date(pd.Timestamp("2034-11-15")) == pd.Timestamp("2034-11-15")


def test_trade_cost_solver_stays_inside_feasible_budget():
    from frame.floor import rebalance_with_costs

    # SYNTHETIC equity liquidation plus a deposit almost exactly affords 80%
    # coverage. An unconstrained fee ITERATE exceeds available cash although
    # the actual self-financing solution leaves a cent intact.
    allocation, fee, _ = rebalance_with_costs(
        np.array([360660.01]),
        np.array([0.0]),
        np.array([450000.0]),
        np.array([0.0]),
        np.array([300000.0]),
        np.array([0.0]),
        10,
    )
    assert allocation.coverage[0] == pytest.approx(0.8)
    assert allocation.safe_assets[0] == pytest.approx(0.01 / 1.001, abs=1e-7)
    assert allocation.safe_assets[0] >= 0
    assert allocation.floor_value[0] + allocation.safe_assets[0] + fee[0] == pytest.approx(360660.01)


def test_principal_strip_requires_observed_applicable_minimum():
    """A parent minimum cannot silently certify a smaller modeled order unit."""
    import pandas as pd

    from frame.floor import strip_ladder

    security = pd.DataFrame(
        [
            {
                "strippable": "Yes",
                "issue_date": pd.Timestamp("2026-01-01"),
                "maturity_date": pd.Timestamp("2041-12-15"),
                "cusip": "synthetic_parent",
                "corpus_cusip": "synthetic_principal",
                "min_strip_amt": 100.0,
            }
        ]
    )
    supported = strip_ladder(security)[-1]
    assert supported["component_type"] == "principal"
    assert supported["face_increment"] >= supported["observed_minimum_parent_strip_par"]
    security.loc[0, "min_strip_amt"] = 1000.0
    unsupported = strip_ladder(security)[-1]
    assert unsupported["component_type"] == "interest"
    assert unsupported["strip_cusip"] is None  # Never invent an interest CUSIP.
