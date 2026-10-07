"""PIT accounting, honest missingness and fixed-factor arithmetic controls."""

import json
from datetime import date
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest
import yaml

from frame.security import (
    GROUPS,
    Fact,
    Measure,
    annual_series,
    cached_json,
    company_features,
    facts_available,
    historical_factor_validation,
    market_features,
    normalize,
    official_eligibility,
    quarter_series,
    ratio,
    read_prices,
    score_companies,
    sector_from_sic,
    snapshot,
    ttm,
    validate_weights,
    weight_robustness,
)


def fact(value, start, end, filed="2021-02-15", concept="Revenues"):
    """Synthetic facts use real filing semantics, never production forecasts."""
    return Fact(
        value,
        date.fromisoformat(start) if start else None,
        date.fromisoformat(end),
        date.fromisoformat(filed),
        "synthetic-accession",
        concept,
        "USD",
        "10-K",
    )


def payload(rows):
    return {"cik": 1, "facts": {"us-gaap": {"Revenues": {"units": {"USD": rows}}}}}


def row(value, filed):
    return {
        "start": "2020-01-01",
        "end": "2020-12-31",
        "val": value,
        "filed": filed,
        "accn": filed,
        "form": "10-K",
    }


def test_fiscal_year_is_unavailable_before_actual_filing():
    p = payload([row(100, "2021-02-15")])
    assert facts_available(p, ("Revenues",), "USD", date(2021, 1, 31)) == []
    assert ttm(facts_available(p, ("Revenues",), "USD", date(2021, 2, 15))).value == 100


def test_future_restatement_cannot_change_past_fundamentals():
    p = payload([row(100, "2021-02-15"), row(900, "2022-02-15")])
    assert ttm(facts_available(p, ("Revenues",), "USD", date(2021, 3, 1))).value == 100
    assert ttm(facts_available(p, ("Revenues",), "USD", date(2022, 3, 1))).value == 900


def test_feature_provenance_includes_later_filing_of_an_older_comparative():
    rows = [
        {
            **row(100 * 1.1 ** (year - 2017), f"{year + 1}-02-15"),
            "start": f"{year}-01-01",
            "end": f"{year}-12-31",
        }
        for year in range(2017, 2021)
    ]
    p = payload(rows)
    before = company_features(p, {"sic": 7372}, date(2021, 3, 1), settings())
    p["facts"]["us-gaap"]["Revenues"]["units"]["USD"].append(
        {**rows[0], "val": 120, "filed": "2021-06-15", "accn": "restatement"}
    )
    historical = company_features(p, {"sic": 7372}, date(2021, 3, 1), settings())
    assert historical["metrics"]["revenue_cagr3"] == before["metrics"]["revenue_cagr3"]
    current = company_features(p, {"sic": 7372}, date(2021, 7, 1), settings())
    assert current["latest_filing_used"] == "2021-06-15"
    assert current["metrics"]["revenue_cagr3"].value != before["metrics"]["revenue_cagr3"].value


def test_conflicting_same_filing_and_units_remain_missing():
    p = payload([row(100, "2021-02-15"), row(105, "2021-02-15")])
    assert ttm(facts_available(p, ("Revenues",), "USD", date(2021, 3, 1))).value is None
    assert facts_available(payload([row(100, "2021-02-15")]), ("Revenues",), "EUR", date(2022, 1, 1)) == []


def test_ttm_derives_fiscal_quarters_without_double_counting_ytd():
    facts = [
        fact(10, "2020-01-01", "2020-03-31"),
        fact(30, "2020-01-01", "2020-06-30"),
        fact(60, "2020-01-01", "2020-09-30"),
        fact(100, "2020-01-01", "2020-12-31"),
    ]
    quarters = quarter_series(facts)
    assert sorted(v.value for v in quarters.values()) == [10, 20, 30, 40]
    result = ttm(facts)
    assert result.value == 100
    assert len(result.evidence) == 7  # Derived quarters retain both source facts.


def test_ttm_handles_noncalendar_fiscal_year_and_missing_quarter():
    facts = [
        fact(1, "2019-10-01", "2019-12-31"),
        fact(2, "2020-01-01", "2020-03-31"),
        fact(3, "2020-04-01", "2020-06-30"),
        fact(4, "2020-07-01", "2020-09-30"),
    ]
    assert ttm(facts).value == 10
    assert ttm([facts[0], *facts[2:]]).value is None


def test_changed_tags_and_conflicting_annual_windows_are_not_spliced():
    facts = [
        fact(i, start, end, concept="Revenues" if i < 4 else "SalesRevenueNet")
        for i, start, end in [
            (1, "2020-01-01", "2020-03-31"),
            (2, "2020-04-01", "2020-06-30"),
            (3, "2020-07-01", "2020-09-30"),
            (4, "2020-10-01", "2020-12-31"),
        ]
    ]
    assert ttm(facts).status == "bad_data"
    conflicting = [fact(100, "2020-01-01", "2020-12-31"), fact(110, "2019-12-29", "2020-12-31")]
    assert annual_series(conflicting) == []
    assert ttm(conflicting).status == "bad_data"


def test_missing_zero_and_nonapplicable_ratios_are_distinct():
    zero = ratio(Measure(0, "observed"), Measure(100, "observed"))
    assert zero.value == 0 and zero.status == "derived"
    assert ratio(Measure(None, "unavailable"), Measure(100, "observed")).status == "unavailable"
    assert ratio(Measure(100, "observed"), Measure(0, "observed")).status == "non_applicable"


def test_unreported_short_term_borrowing_is_not_zero_total_debt():
    p = payload([row(100, "2021-02-15")])
    tags = p["facts"]["us-gaap"]
    for name, value in (("LongTermDebtCurrent", 20), ("LongTermDebtNoncurrent", 100)):
        tags[name] = {
            "units": {
                "USD": [
                    {
                        "end": "2020-12-31",
                        "val": value,
                        "filed": "2021-02-15",
                        "form": "10-K",
                        "accn": "fixture",
                    }
                ]
            }
        }
    c = company_features(p, {"sic": 7372}, date(2021, 3, 1), settings())
    assert c["accounting"]["debt"].value is None
    tags["ShortTermBorrowings"] = {
        "units": {
            "USD": [{"end": "2020-12-31", "val": 0, "filed": "2021-02-15", "form": "10-K", "accn": "fixture"}]
        }
    }
    c = company_features(p, {"sic": 7372}, date(2021, 3, 1), settings())
    assert c["accounting"]["debt"].value == 120
    bank = company_features(p, {"sic": 6021}, date(2021, 3, 1), settings())
    assert not bank["universe_qualified"]
    assert all(m.value is None and m.status == "non_applicable" for m in bank["metrics"].values())


def test_percentile_direction_winsorization_ties_and_missingness():
    values = pd.Series([1.0, 2.0, 3.0, 1e12, np.nan])
    a = normalize(values, 1)
    assert a.iloc[0] < a.iloc[1] < a.iloc[2] < a.iloc[3]
    assert pd.isna(a.iloc[4])
    assert normalize(values, -1).iloc[0] > normalize(values, -1).iloc[3]
    np.testing.assert_array_equal(normalize(pd.Series([2, 2, 2]), 1), [0.5, 0.5, 0.5])


def companies():
    """Complete synthetic feature panels verify decomposition, never rank real firms."""
    return [
        {
            "ticker": str(i),
            "company": str(i),
            "sector": "A" if i < 10 else "B",
            "cik": i,
            "as_of": "2021-03-01",
            "period_end": "2020-12-31",
            "latest_filing_used": "2021-02-15",
            "universe_qualified": True,
            "flags": [],
            "metrics": {
                k: Measure(float(i + 1 if i < 10 else i * 100), "observed")
                for features in GROUPS.values()
                for k in features
            },
        }
        for i in range(20)
    ]


def settings():
    return yaml.safe_load(open("config.yaml"))["security"]


def test_scores_decompose_and_sector_peers_are_correct():
    table = score_companies(companies(), settings()).set_index("ticker")
    np.testing.assert_allclose(table.overall_score, sum(table[g + "_contribution"] for g in GROUPS))
    assert table.loc["9", "normalized_fcf_margin"] == pytest.approx(table.loc["19", "normalized_fcf_margin"])
    assert table.loc["9", "normalized_debt_to_fcf"] < table.loc["0", "normalized_debt_to_fcf"]
    assert table.data_coverage.min() == 1


def test_share_classes_do_not_duplicate_scoring_peers_or_fill_missing_values():
    panel = companies()
    baseline = score_companies(panel, settings()).set_index("ticker")
    duplicate = {**panel[0], "ticker": "second_class", "metrics": panel[0]["metrics"].copy()}
    duplicate["metrics"]["fcf_yield"] = Measure(None, "unavailable")
    expanded = score_companies([*panel, duplicate], settings()).set_index("ticker")
    np.testing.assert_allclose(
        baseline.normalized_fcf_margin, expanded.loc[baseline.index, "normalized_fcf_margin"]
    )
    assert pd.isna(expanded.loc["second_class", "normalized_fcf_yield"])
    # Eight rows from seven issuers cannot satisfy an eight-company sector rule.
    smaller = score_companies([*panel[:7], *panel[10:], duplicate], settings()).set_index("ticker")
    assert "global fallback" in smaller.loc["0", "normalization_fcf_margin"]
    duplicate["metrics"]["fcf_margin"] = Measure(999, "observed")
    with pytest.raises(ValueError, match="conflicting same-issuer"):
        score_companies([*panel, duplicate], settings())


def test_missing_group_withholds_overall_rank_and_financials_excluded():
    panel = companies()
    panel[0]["metrics"]["relative_momentum_12_1"] = Measure(None, "unavailable")
    panel[1]["universe_qualified"] = False
    table = score_companies(panel, settings()).set_index("ticker")
    assert pd.isna(table.loc["0", "overall_score"])
    assert pd.isna(table.loc["1", "overall_score"])
    assert sector_from_sic(6021) == ("Financial", False)


def test_weight_changes_are_convex_and_leave_coverage_honest():
    sensitivity = weight_robustness(companies(), settings())
    assert len(sensitivity["variants"]) == 8
    for item in sensitivity["variants"].values():
        assert sum(item["weights"].values()) == pytest.approx(1)
        assert 0 <= item["top20_overlap"] <= 1
    with pytest.raises(ValueError):
        validate_weights({"quality": 1})


def test_empty_price_contract_and_future_availability(tmp_path):
    path = tmp_path / "prices.csv"
    columns = ["ticker", "date", "close", "adjusted_close", "currency", "available_at", "source"]
    pd.DataFrame(columns=columns).to_csv(path, index=False)
    assert read_prices(path, date(2021, 1, 1))[0].empty
    pd.DataFrame(
        [["X", "2020-12-31", 100, 100, "USD", "2021-02-01T00:00:00Z", "fixture"]], columns=columns
    ).to_csv(path, index=False)
    assert read_prices(path, date(2021, 1, 1))[0].empty


def test_adr_ordinary_shares_cannot_silently_price_depositary_receipts():
    prices = pd.DataFrame(
        [{"ticker": "ADR", "date": pd.Timestamp("2021-03-01"), "close": 100, "adjusted_close": 100}]
    )
    foreign = Fact(500, None, date(2021, 2, 1), date(2021, 2, 15), "fixture", "shares", "shares", "20-F")
    market = market_features(
        prices, "ADR", "SPY", date(2021, 3, 1), Measure(500, "observed", evidence=(foreign,)), settings()
    )
    assert market["market_cap"] is None
    assert any("ADR" in flag for flag in market["flags"])


def test_split_after_share_snapshot_requires_reconciliation_not_wrong_market_cap():
    prices = pd.DataFrame(
        [
            {"ticker": "X", "date": pd.Timestamp("2021-01-05"), "close": 100, "adjusted_close": 50},
            {"ticker": "X", "date": pd.Timestamp("2021-03-01"), "close": 50, "adjusted_close": 50},
        ]
    )
    shares = Fact(100, None, date(2021, 1, 5), date(2021, 1, 20), "fixture", "shares", "shares", "10-K")
    market = market_features(
        prices, "X", "SPY", date(2021, 3, 1), Measure(100, "observed", evidence=(shares,)), settings()
    )
    assert market["market_cap"] is None
    assert any("corporate action" in flag for flag in market["flags"])


def test_provider_cache_tampering_and_official_universe_metadata(tmp_path):
    record = snapshot(tmp_path, "fixture", b'{"x":1}', "synthetic source")
    assert cached_json(tmp_path, "fixture") == {"x": 1}
    (tmp_path / record["file"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        cached_json(tmp_path, "fixture")
    official = tmp_path / "eligible.csv"
    (tmp_path / "official.txt").write_bytes(b"fixture")
    pd.DataFrame(
        [
            {
                "ticker": "X",
                "eligible": True,
                "effective_from": "2020-01-01",
                "effective_to": "2022-01-01",
                "source": "official team document",
                "document_sha256": sha256(b"fixture").hexdigest(),
                "document_path": "official.txt",
                "authority": "official_wins",
                "published_at": "2020-01-01",
            }
        ]
    ).to_csv(official, index=False)
    assert official_eligibility(official, date(2021, 1, 1)).ticker.tolist() == ["X"]
    (tmp_path / "official.txt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="bytes/hash"):
        official_eligibility(official, date(2021, 1, 1))


def test_current_universe_cannot_claim_survivorship_free_backtest():
    result = historical_factor_validation(pd.DataFrame(), pd.DataFrame())
    assert result["status"] == "not run"
    features = pd.DataFrame(
        [
            {
                "ticker": "X",
                "as_of": "2021-01-01",
                "latest_filing_used": "2021-02-01",
                "overall_score": 50,
                "sector": "A",
                "member_from": "2020-01-01",
                "member_to": "2022-01-01",
            }
        ]
    )
    with pytest.raises(ValueError, match="future filing"):
        historical_factor_validation(features, pd.DataFrame(), point_in_time_membership=True)


def test_complete_security_pipeline_and_core_risk_fallback(tmp_path, monkeypatch):
    """Synthetic complete inputs exercise real outputs; never enter production caches.

    High-beta active stocks fail the Model-1 comparison. A complete ETF core
    passes, with dollar amounts constrained by actual state rather than wealth.
    """
    import run_security

    monkeypatch.setattr(run_security, "ROOT", tmp_path)
    for name in (
        "run_security.py",
        "src/frame/security.py",
        "src/frame/valuation.py",
        "src/frame/portfolio.py",
    ):
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# immutable synthetic source binding\n")
    cfg = settings()
    cfg.update(as_of="2021-03-01", research_limit=10)
    cfg["portfolio"]["core_tickers"] = ["CORE"]
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"security": cfg}))
    run_security.input_contracts(tmp_path, cfg)
    cache = tmp_path / cfg["cache"]
    mapping = {
        "fields": ["cik", "name", "ticker", "exchange"],
        "data": [[i + 1, f"Fixture {i}", f"X{i}", "NYSE"] for i in range(10)],
    }
    snapshot(cache, "tickers", json.dumps(mapping).encode(), "synthetic SEC")
    for i in range(10):
        tags = {}
        # Filing dates, not fiscal ends, control the availability of annual facts.
        for tag, initial in [
            ("Revenues", 1000),
            ("OperatingIncomeLoss", 180),
            ("NetIncomeLoss", 120),
            ("NetCashProvidedByUsedInOperatingActivities", 250),
            ("PaymentsToAcquirePropertyPlantAndEquipment", 50),
            ("InterestExpense", 10),
        ]:
            rows = [
                {
                    "start": f"{year}-01-01",
                    "end": f"{year}-12-31",
                    "val": initial * (1.08 ** (year - 2017)) * (1 + i / 20),
                    "filed": f"{year + 1}-02-15",
                    "form": "10-K",
                    "accn": f"fixture-{year}",
                }
                for year in range(2017, 2021)
            ]
            tags[tag] = {"units": {"USD": rows}}
        for tag, value in [
            ("Assets", 2000),
            ("StockholdersEquity", 1000),
            ("CashAndCashEquivalentsAtCarryingValue", 200),
            ("LongTermDebtCurrent", 20),
            ("LongTermDebtNoncurrent", 100),
            ("ShortTermBorrowings", 0),
        ]:
            tags[tag] = {
                "units": {
                    "USD": [
                        {
                            "end": "2020-12-31",
                            "val": value,
                            "filed": "2021-02-15",
                            "form": "10-K",
                            "accn": "fixture-stock",
                        }
                    ]
                }
            }
        facts = {
            "cik": i + 1,
            "entityName": f"Fixture {i}",
            "facts": {
                "us-gaap": tags,
                "dei": {
                    "EntityCommonStockSharesOutstanding": {
                        "units": {
                            "shares": [
                                {
                                    "end": "2021-02-10",
                                    "val": 100,
                                    "filed": "2021-02-15",
                                    "form": "10-K",
                                    "accn": "fixture-shares",
                                }
                            ]
                        }
                    }
                },
            },
        }
        cik = str(i + 1).zfill(10)
        snapshot(cache, "facts_" + cik, json.dumps(facts).encode(), "synthetic SEC")
        snapshot(
            cache, "submissions_" + cik, json.dumps({"cik": i + 1, "sic": "7372"}).encode(), "synthetic SEC"
        )
    dates = pd.bdate_range("2019-01-01", "2021-03-01")
    rng = np.random.default_rng(4)
    returns = rng.normal(0.0001, 0.008, len(dates))
    price_rows = []
    for ticker in ["SPY", "CORE", *[f"X{i}" for i in range(10)]]:
        beta = 1 if ticker in ("SPY", "CORE") else 2
        series = 50 * np.cumprod(1 + beta * returns)
        for day, value in zip(dates, series, strict=True):
            price_rows.append(
                {
                    "ticker": ticker,
                    "date": str(day.date()),
                    "close": value,
                    "adjusted_close": value,
                    "currency": "USD",
                    "source": "synthetic prices",
                    "available_at": str(day.date()) + "T23:59:59Z",
                    "volume": 1000000,
                }
            )
    pd.DataFrame(price_rows).to_csv(tmp_path / cfg["prices"], index=False)
    decisions = []
    for i in range(8):
        decisions.append(
            {
                "ticker": f"X{i}",
                "date": "2021-03-01",
                "team_decision": "approved",
                "fundamental_thesis": "synthetic research",
                "valuation_thesis": "synthetic expectations",
                "strategic_role": "growth",
                "thesis_break_condition": "cash generation fails",
                "reviewer": "fixture reviewer",
                "evidence": "fixture filing",
                "sector": str(i % 5),
                "theme": str(i % 5),
            }
        )
    pd.DataFrame(decisions).reindex(columns=run_security.DECISION_COLUMNS).to_csv(
        tmp_path / cfg["decisions"], index=False
    )
    pd.DataFrame(
        [
            {
                "etf": "CORE",
                "ticker": f"H{i}",
                "issuer_id": f"fixture-H{i}",
                "weight": 0.02,
                "sector": str(i % 5),
                "theme": str(i % 5),
                "as_of": "2021-02-26",
                "published_at": "2021-02-26",
                "source": "synthetic issuer",
            }
            for i in range(50)
        ]
    ).to_csv(tmp_path / cfg["etf_holdings"], index=False)
    pd.DataFrame(
        [
            {
                "ticker": "CORE",
                "expense_ratio": 0.0003,
                "as_of": "2021-02-26",
                "published_at": "2021-02-26",
                "source": "synthetic prospectus",
            }
        ]
    ).to_csv(tmp_path / cfg["etf_metadata"], index=False)
    freeze = tmp_path / "MODEL1_FREEZE.json"
    policy = {
        "name": "reference",
        "kind": "static",
        "base_growth": 0.05,
        "funding_rule": "full_current_floor",
    }
    freeze.write_text(
        json.dumps(
            {
                "code_sha256": "synthetic",
                "evidence_bundle_sha256": "synthetic",
                "acceptable_policy_set": [{"policy": policy}],
            }
        )
    )
    contract = {
        "schema_version": 1,
        "freeze_identifier": sha256(freeze.read_bytes()).hexdigest(),
        "model1_code_sha256": "synthetic",
        "evidence_bundle_sha256": "synthetic",
        "wins_realized_pl_can_modify_budget": False,
        "surplus_budget": {
            "reference_policy": policy,
            "acceptable_policies": [policy],
            "maximum_fraction": 0.05,
            "client_approved": False,
        },
        "growth_risk_reference": {
            "historical_annual_simple_volatility": 0.20,
            "historical_max_drawdown": 0.50,
        },
    }
    out = tmp_path / "outputs"
    out.mkdir(exist_ok=True)
    (out / "model1_interface.json").write_text(json.dumps(contract))
    result = run_security.run(
        config,
        state={
            "wealth": 600000,
            "full_floor_cost": 450000,
            "locked_floor": 450000,
            "month": 48,
            "proposed_growth_dollars": 7500,
        },
    )
    assert result["funnel"]["ranked"] == 10
    assert result["funnel"]["human_approved"] == 8
    assert result["actionable_blocker"] is None
    assert all(m["team_evidence_based_expectation"] is None for m in result["research_memos"])
    candidates = json.loads((out / "security/latest/portfolio_candidates.json").read_text())
    assert candidates[-1]["status"] == "research implementation candidate"
    assert candidates[-1]["weights"] == {"CORE": 1}
    assert candidates[-1]["position_dollars"] == {"CORE": 7500}
    assert all(not c["execution_authorized"] for c in candidates)
    assert any("rejected implementation" in c["status"] for c in candidates)
    assert len(result["output_sha256"]) == 5
    for name, digest in result["output_sha256"].items():
        assert sha256((out / "security/latest" / name).read_bytes()).hexdigest() == digest
    reverse = json.loads((out / "security/latest/reverse_dcf.json").read_text())
    assert len(reverse["valuations"]) == 10
