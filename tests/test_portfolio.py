"""Growth-sleeve accounting, look-through concentration and hard strategic limits."""

import json
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest
import yaml

from frame.portfolio import (
    approved_research,
    check_dollar_budget,
    constrained_weights,
    joint_risk,
    load_interface,
    lookthrough,
    model1_risk_check,
    overlap_fraction,
    portfolio_constraints,
    strategic_budget,
    validate_etf_inputs,
)


def settings():
    return yaml.safe_load(open("config.yaml"))["security"]["portfolio"]


def interface():
    p = {"name": "reference", "kind": "static", "base_growth": 0.05, "funding_rule": "full_current_floor"}
    return {
        "surplus_budget": {
            "reference_policy": p,
            "acceptable_policies": [p],
            "maximum_fraction": 0.05,
            "client_approved": False,
        },
        "growth_risk_reference": {
            "historical_annual_simple_volatility": 0.20,
            "historical_max_drawdown": 0.50,
        },
    }


def test_model1_dollar_budget_is_not_total_wealth_or_future_cash():
    result = strategic_budget(interface(), 600000, 450000, 450000, 48)
    assert result["maximum_growth_dollars"] == 7500
    assert result["maximum_total_wealth_weight"] == 0.0125
    assert strategic_budget(interface(), 300000, 450000, 300000, 0)["maximum_growth_dollars"] == 0
    with pytest.raises(ValueError, match="exceeds Model 1"):
        check_dollar_budget(7500.01, result)
    with pytest.raises(ValueError, match="full-current"):
        strategic_budget(interface(), 600000, 450000, 300000, 0, required_current_floor=400000)
    with pytest.raises(ValueError, match="outside frozen"):
        strategic_budget(interface(), 600000, 450000, 450000, 0, policy_name="invented")
    alternative = interface()
    alternative["surplus_budget"]["acceptable_policies"][0]["funding_rule"] = "contribution_aware"
    with pytest.raises(ValueError, match="provenance"):
        strategic_budget(alternative, 600000, 450000, 0, 0, required_current_floor=0)


def test_interface_tampering_and_wins_budget_override_fail(tmp_path):
    freeze = {
        "code_sha256": "code",
        "evidence_bundle_sha256": "evidence",
        "acceptable_policy_set": [{"policy": interface()["surplus_budget"]["reference_policy"]}],
    }
    f = tmp_path / "freeze.json"
    f.write_text(json.dumps(freeze))
    contract = {
        "schema_version": 1,
        "freeze_identifier": sha256(f.read_bytes()).hexdigest(),
        "model1_code_sha256": "code",
        "evidence_bundle_sha256": "evidence",
        "wins_realized_pl_can_modify_budget": False,
        "surplus_budget": interface()["surplus_budget"],
    }
    p = tmp_path / "interface.json"
    p.write_text(json.dumps(contract))
    assert load_interface(p, f) == contract
    contract["wins_realized_pl_can_modify_budget"] = True
    p.write_text(json.dumps(contract))
    with pytest.raises(ValueError, match="WInS"):
        load_interface(p, f)
    contract["wins_realized_pl_can_modify_budget"] = False
    contract["surplus_budget"]["maximum_fraction"] = 1.0
    p.write_text(json.dumps(contract))
    with pytest.raises(ValueError, match="maximum"):
        load_interface(p, f)


def holdings():
    return pd.DataFrame(
        [
            {
                "etf": "CORE",
                "ticker": str(i),
                "issuer_id": str(i),
                "weight": 0.02,
                "sector": str(i % 5),
                "theme": str(i % 5),
                "as_of": "2021-01-01",
                "published_at": "2021-01-01",
                "source": "synthetic issuer",
            }
            for i in range(50)
        ]
    )


def active():
    return pd.DataFrame(
        [{"ticker": str(i), "issuer_id": str(i), "sector": str(i % 5), "theme": str(i % 5)} for i in range(8)]
    )


def test_weights_active_sleeve_individual_caps_and_etf_overlap():
    weights = constrained_weights("CORE", active().ticker.tolist(), 0.70, settings())
    assert sum(weights.values()) == pytest.approx(1)
    assert sum(w for t, w in weights.items() if t != "CORE") == pytest.approx(0.30)
    assert overlap_fraction("CORE", active().ticker.tolist(), holdings()) == pytest.approx(0.16)
    look = lookthrough(weights, "CORE", holdings(), active())
    assert look[look.ticker == "0"].weight.iloc[0] == pytest.approx(0.70 * 0.02 + 0.30 / 8)
    assert portfolio_constraints(weights, "CORE", look, settings(), 0.16)["passed"]
    with pytest.raises(ValueError, match="cap"):
        constrained_weights("CORE", active().ticker.tolist(), 0.50, settings())


def test_sector_concentration_and_missing_holdings_cannot_hide_risk():
    look = pd.DataFrame(
        {"ticker": ["a", "b"], "sector": ["same", "same"], "theme": ["a", "b"], "weight": [0.5, 0.5]}
    )
    report = portfolio_constraints({"CORE": 1}, "CORE", look, settings(), 0)
    assert not report["checks"]["sector"]
    metadata = pd.DataFrame(
        [
            {
                "ticker": "CORE",
                "expense_ratio": 0.0003,
                "as_of": "2021-01-01",
                "published_at": "2021-01-01",
                "source": "synthetic",
            }
        ]
    )
    validate_etf_inputs(holdings(), metadata, "2021-01-01")
    with pytest.raises(ValueError, match="sum to one"):
        validate_etf_inputs(holdings().iloc[:2], metadata, "2021-01-01")
    with pytest.raises(ValueError, match="stale"):
        validate_etf_inputs(holdings(), metadata, "2021-03-01")


def test_share_classes_do_not_create_false_issuer_diversification():
    h = holdings()
    h.loc[h.ticker.isin(["0", "1"]), ["issuer_id", "sector", "theme"]] = ["same issuer", "0", "0"]
    a = pd.DataFrame([{"ticker": "different class", "issuer_id": "same issuer", "sector": "0", "theme": "0"}])
    look = lookthrough({"CORE": 0.94, "different class": 0.06}, "CORE", h, a)
    issuer = look[look.issuer_id == "same issuer"]
    assert issuer.weight.iloc[0] == pytest.approx(0.94 * 0.04 + 0.06)
    assert overlap_fraction("CORE", ["different class"], h, a) == pytest.approx(0.04)
    assert not portfolio_constraints({"CORE": 0.94, "different class": 0.06}, "CORE", look, settings(), 0.04)[
        "checks"
    ]["individual_lookthrough"]
    # Decimal CIKs with and without padding identify the same economic issuer.
    h.loc[h.issuer_id == "same issuer", "issuer_id"] = "12345"
    a["issuer_id"] = "0000012345"
    assert overlap_fraction("CORE", ["different class"], h, a) == pytest.approx(0.04)


def test_joint_risk_and_overrisk_demotion_do_not_expand_budget():
    rng = np.random.default_rng(10)
    dates = pd.bdate_range("2020-01-01", periods=300)
    benchmark = rng.normal(0.0002, 0.01, 300)
    records = []
    for ticker, returns in (("CORE", benchmark), ("ACTIVE", 2 * benchmark), ("SPY", benchmark)):
        for day, value in zip(dates, 100 * np.cumprod(1 + returns), strict=True):
            records.append({"ticker": ticker, "date": day, "adjusted_close": value})
    prices = pd.DataFrame(records)
    risk = joint_risk({"CORE": 0.7, "ACTIVE": 0.3}, prices, "SPY")
    assert risk["beta"] == pytest.approx(1.3)
    assert sum(risk["variance_contributions"].values()) == pytest.approx(1)
    assert not model1_risk_check(risk, interface())["passed"]
    with pytest.raises(ValueError, match="tolerance"):
        model1_risk_check(risk, interface(), 0.5)
    with pytest.raises(ValueError, match="stale"):
        joint_risk({"CORE": 1}, prices, "SPY", as_of="2026-10-05")
    with pytest.raises(ValueError, match="complete aligned"):
        joint_risk(
            {"CORE": 0.7, "ACTIVE": 0.3},
            prices.drop(prices[(prices.ticker == "ACTIVE") & (prices.date == dates[20])].index),
            "SPY",
        )


def test_approved_active_position_requires_human_thesis_and_kill_condition():
    columns = [
        "ticker",
        "date",
        "team_decision",
        "fundamental_thesis",
        "valuation_thesis",
        "strategic_role",
        "thesis_break_condition",
        "reviewer",
        "evidence",
    ]
    row = ["X", "2021-01-01", "approved", "business", "price", "growth", None, "team", "filing"]
    with pytest.raises(ValueError, match="kill condition"):
        approved_research(pd.DataFrame([row], columns=columns))
    row[6] = "cash generation breaks"
    assert len(approved_research(pd.DataFrame([row], columns=columns))) == 1


@pytest.mark.parametrize("target", ["portfolio", "lookthrough"])
def test_reconciliation_cannot_use_default_relative_tolerance(target):
    """A 0.0005% excess fails the stated absolute accounting tolerances."""
    weights = {"CORE": 1.0}
    look = lookthrough(weights, "CORE", holdings(), active())
    if target == "portfolio":
        weights["CORE"] += 0.000005
    else:
        look["weight"] *= 1.000005
    with pytest.raises(ValueError, match="sum to one|reconcile"):
        portfolio_constraints(weights, "CORE", look, settings(), 0.0)


@pytest.mark.parametrize("overlap", [-0.01, np.nan, np.inf, 1.01])
def test_invalid_overlap_cannot_certify_concentration(overlap):
    """Negative overlap must not create diversification credit; NaN is not zero."""
    weights = {"CORE": 1.0}
    look = lookthrough(weights, "CORE", holdings(), active())
    with pytest.raises(ValueError, match="overlap.*finite fraction"):
        portfolio_constraints(weights, "CORE", look, settings(), overlap)
