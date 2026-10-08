"""DCF economic monotonicity and price reconciliation, not price-target assertions."""

import pytest

from frame.valuation import DCFInputs, equity_dcf, reverse_dcf, valuation_sensitivities


def inputs():
    return DCFInputs(1000, 2000, 0.15)


def test_discount_growth_margin_and_terminal_monotonicity():
    p = inputs()
    base = equity_dcf(p, 0.08, 0.15, 0.10, 0.03)
    assert equity_dcf(p, 0.08, 0.15, 0.12, 0.03) < base
    assert equity_dcf(p, 0.10, 0.15, 0.10, 0.03) > base
    assert equity_dcf(p, 0.08, 0.20, 0.10, 0.03) > base
    assert equity_dcf(p, 0.08, 0.15, 0.10, 0.02) < base


def test_reverse_dcf_reconciles_known_market_expectation():
    p = inputs()
    value = equity_dcf(p, 0.075, p.fcf_margin, 0.10, 0.03)
    result = reverse_dcf(DCFInputs(p.revenue, value, p.fcf_margin), 0.10, 0.03, 0.075)
    assert result["implied_annual_revenue_growth"] == pytest.approx(0.075, abs=1e-9)
    assert abs(result["relative_reconciliation_error"]) < 1e-9
    assert result["implied_margin_at_illustrative_growth"] == pytest.approx(0.15)
    assert result["team_evidence_based_expectation"] is None


def test_terminal_boundary_and_bad_cashflows_fail():
    with pytest.raises(ValueError):
        equity_dcf(inputs(), 0.08, 0.15, 0.03, 0.03)
    with pytest.raises(ValueError):
        DCFInputs(1000, 2000, -0.1)


def test_sensitivities_preserve_ranges_and_no_root_is_not_clipped():
    result = valuation_sensitivities(
        inputs(),
        {"discount_rates": [0.08, 0.12], "terminal_growth": [0.02, 0.03], "growth_cases": [0.03, 0.08, 0.13]},
    )
    assert len(result["scenario_table"]) == 36
    assert result["scenario_equity_value_range"][0] < result["scenario_equity_value_range"][1]
    assert result["named_cases"]["base_researched_case"] is None
    assert (
        result["named_cases"]["conservative"]["equity_value"]
        < result["named_cases"]["favorable"]["equity_value"]
    )
    assert reverse_dcf(DCFInputs(1000, 1e20, 0.15), 0.10, 0.03)["status"] == "no root in declared range"
