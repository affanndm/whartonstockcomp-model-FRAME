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
    accounting_flags,
    annual_series,
    cached_json,
    company_features,
    facts_available,
    historical_factor_validation,
    kibot_daily,
    kibot_prices,
    known_price_event,
    market_features,
    normalize,
    official_eligibility,
    price_audit,
    quarter_series,
    ratio,
    read_prices,
    revenue_facts,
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
        assert 0 <= item["top10_overlap"] <= 1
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
    assert len(result["output_sha256"]) == 7
    report = (out / "security/latest/decision_report.md").read_text()
    assert "no automated investment conclusions or execution" in report
    assert result["model2_code_sha256"] in report
    for name, digest in result["output_sha256"].items():
        assert sha256((out / "security/latest" / name).read_bytes()).hexdigest() == digest
    reverse = json.loads((out / "security/latest/valuation_summary.json").read_text())
    assert len(reverse["valuations"]) == 10


@pytest.mark.parametrize("ticker,gap", [("SNDK", False), ("DELL", False), ("DELL", True)])
def test_kibot_lineage_support_and_immutable_pair_cache(tmp_path, monkeypatch, ticker, gap):
    """A reused ticker cannot create a fictitious multi-year investment return."""
    from io import BytesIO
    from urllib.parse import parse_qs, urlparse

    import frame.security as module

    raw = b"02/13/2025,10,10,10,10,100\n02/24/2025,11,11,11,11,100\n02/25/2025,12,12,12,12,100\n"
    adjusted = b"01/02/2015,5,5,5,5,100\n" + raw
    if gap:
        adjusted = adjusted.replace(b"02/24/2025,11,11,11,11,100\n", b"")
    calls = []

    class PublishedGuest:
        """Serve deterministic public-API bodies; no network or private credential."""

        def open(self, url, timeout):
            calls.append(url)
            query = parse_qs(urlparse(url).query)
            return BytesIO(
                b"200 OK"
                if query["action"] == ["login"]
                else raw
                if query["unadjusted"] == ["1"]
                else adjusted
            )

    monkeypatch.setattr(module, "build_opener", lambda *args: PublishedGuest())
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    if gap:
        with pytest.raises(ValueError, match="dates differ"):
            kibot_prices(tmp_path, [ticker], date(2026, 10, 7))
        return
    first = kibot_prices(tmp_path, [ticker], date(2026, 10, 7))
    assert first.date.min() == ("2025-02-24" if ticker == "SNDK" else "2025-02-13")
    assert first.close.equals(first.adjusted_close)
    second = kibot_prices(tmp_path, [ticker], date(2026, 10, 7))
    pd.testing.assert_frame_equal(first, second)  # Retrieval availability must not move on a cache read.
    assert sum("action=history" in call for call in calls) == 2
    lineage = cached_json(tmp_path, "kibot_mapping_" + ticker)
    assert lineage["excluded_leading_unpaired_rows"] > 0


def test_revenue_bridge_requires_filed_proof_and_keeps_original_tags():
    """Later alias reconciliation must never repair an earlier historical rank."""
    old = "RevenueFromContractWithCustomerExcludingAssessedTax"
    rows = [{**row(90, "2020-02-15"), "start": "2019-01-01", "end": "2019-12-31"}, row(100, "2021-02-15")]
    quarters = [
        {**row(25, "2020-05-15"), "start": "2020-01-01", "end": "2020-03-31"},
        {**row(50, "2020-08-15"), "start": "2020-01-01", "end": "2020-06-30"},
        {**row(75, "2020-11-15"), "start": "2020-01-01", "end": "2020-09-30"},
    ]
    proof = [{**r, "filed": "2021-06-15", "accn": "bridge-proof"} for r in rows]
    p = {
        "facts": {
            "us-gaap": {
                old: {"units": {"USD": rows + quarters + proof}},
                "Revenues": {
                    "units": {
                        "USD": [dict(r) for r in proof]
                        + [{**row(35, "2021-05-15"), "start": "2021-01-01", "end": "2021-03-31"}]
                    }
                },
            }
        }
    }
    assert ttm(revenue_facts(p, date(2021, 5, 31))).value is None
    after = revenue_facts(p, date(2021, 6, 30))
    assert ttm(after).value == 110
    assert {f.concept for f in after} == {old, "Revenues"}
    assert all(f.mapping_available_at == date(2021, 6, 15) for f in after)
    p["facts"]["us-gaap"]["Revenues"]["units"]["USD"][0]["val"] = 999
    assert ttm(revenue_facts(p, date(2021, 6, 30))).value is None


def test_productive_assets_fallback_is_deducted_and_warnings_do_not_veto():
    """Broader reported capital investment is cash spent, not missing/zero PP&E."""
    p = payload([row(100, "2021-02-15")])
    for tag, val in [
        ("NetCashProvidedByUsedInOperatingActivities", 50),
        ("PaymentsToAcquireProductiveAssets", 35),
    ]:
        p["facts"]["us-gaap"][tag] = {"units": {"USD": [row(val, "2021-02-15")]}}
    c = company_features(p, {"sic": 7372}, date(2021, 3, 1), settings())
    assert c["accounting"]["fcf"].value == 15
    assert any("software/intangibles" in flag for flag in c["flags"])
    flags = accounting_flags(
        {
            "equity": Measure(-5, "observed"),
            "cfo": Measure(100, "observed"),
            "capex": Measure(60, "observed"),
            "stock_compensation": Measure(25, "observed"),
        },
        {},
    )
    assert len(flags) == 3
    assert accounting_flags({}, {}) == []  # Absence is never a warning fabricated from zero.


def test_price_events_detect_splits_dividends_and_swapped_fields():
    """A 2:1 split then a $1 dividend must change A/P, not economic wealth."""
    prices = pd.DataFrame(
        [
            {
                "ticker": ticker,
                "date": pd.Timestamp(day),
                "close": close,
                "adjusted_close": adjusted,
                "source": "fixture",
            }
            for ticker in ["X", "SPY"]
            for day, close, adjusted in [
                ("2021-01-04", 100, 49),
                ("2021-01-05", 50, 49),
                ("2021-01-06", 49, 49),
            ]
        ]
    )
    assert known_price_event(prices, "X", "2021-01-05", split=2)["passed"]
    assert known_price_event(prices, "X", "2021-01-06", dividend=1)["passed"]
    swapped = prices.rename(columns={"close": "adjusted_close", "adjusted_close": "close"})
    assert not known_price_event(swapped, "X", "2021-01-05", split=2)["passed"]
    with pytest.raises(ValueError, match="benchmark"):
        price_audit(prices[prices.ticker == "X"], ["X"], "SPY", date(2021, 1, 6))
    gap = prices[~((prices.ticker == "X") & (prices.date == pd.Timestamp("2021-01-05")))]
    assert price_audit(gap, ["X"], "SPY", date(2021, 1, 6))["securities"]["X"]["blocking_issues"]


@pytest.mark.parametrize(
    "body",
    [
        b"400 Bad Request",
        b"01/04/2021,100,100,100,-1,10",
        b"01/04/2021,100,101,99,100,10\n01/04/2021,100,101,99,100,10",
    ],
)
def test_kibot_parser_rejects_error_negative_and_duplicate_rows(body):
    with pytest.raises(ValueError):
        kibot_daily(body)


def test_price_close_availability_is_after_regular_session(tmp_path):
    path = tmp_path / "prices.csv"
    row = {
        "ticker": "X",
        "date": "2021-01-04",
        "close": 100,
        "adjusted_close": 90,
        "currency": "USD",
        "available_at": "2021-01-04T19:00:00Z",
        "source": "fixture",
    }
    pd.DataFrame([row]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="intraday"):
        read_prices(path, date(2021, 1, 4))
    row["available_at"] = "2021-01-04T23:59:59Z"
    pd.DataFrame([row]).to_csv(path, index=False)
    assert len(read_prices(path, date(2021, 1, 4))[0]) == 1


def test_exact_coverage_boundary_is_not_a_floating_point_veto():
    """75/67/67/50/100 percent group coverage totals exactly the 70% rule."""
    panel = companies()
    for feature in ("roic_proxy", "ebit_to_ev", "revenue_cagr3", "debt_to_fcf", "interest_coverage"):
        panel[0]["metrics"][feature] = Measure(None, "unavailable")
    result = score_companies(panel, settings()).set_index("ticker")
    assert result.loc["0", "data_coverage"] == pytest.approx(0.70)
    assert result.loc["0", "rank_eligible"]
    panel[0]["metrics"]["cash_conversion"] = Measure(None, "unavailable")
    assert not score_companies(panel, settings()).set_index("ticker").loc["0", "rank_eligible"]


@pytest.mark.parametrize("kind", ["name_breach", "rounding_only", "sector_breach"])
def test_observed_concentration_respects_rounding_and_never_certifies(kind):
    """Known caps may veto; rounding noise and partial coverage cannot approve."""
    from pathlib import Path

    from run_security import observed_concentration

    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text())["security"][
        "portfolio"
    ]
    packet = {
        "holdings_date": "2021-03-01",
        "holdings_count": 328,
        "largest_names": [{"Ticker": "MSFT", "weight": 0.0517 if kind == "name_breach" else 0.05004}],
        "sector_weights": {"Information Technology": 0.3776 if kind == "sector_breach" else 0.1},
        "sector_position_counts": {"Information Technology": 328},
        "active_sector_map": {"MSFT": "Information Technology"},
    }
    weights = {"ITOT": 1.0} if kind == "sector_breach" else {"ITOT": 0.6, "MSFT": 0.05}
    result = observed_concentration(weights, "ITOT", {"ITOT": packet}, cfg, date(2021, 3, 1))
    assert result["certified"] is False
    if kind == "rounding_only":
        assert result["issuer_exposure"]["MSFT"] > 0.08
        assert result["issuer_rounding_lower_bound"]["MSFT"] < 0.08
        assert not result["vetoes"]
    else:
        assert result["vetoes"]
    stale = observed_concentration(weights, "ITOT", {"ITOT": packet}, cfg, date(2021, 5, 1))
    assert stale["certified"] is False and not stale["vetoes"]
    assert stale["status"] == "fresh issuer evidence unavailable"


def test_research_portfolio_cannot_hide_overlap_behind_passing_risk(monkeypatch):
    """A passing covariance diagnostic cannot waive a known issuer-cap breach."""
    from pathlib import Path

    import run_security as runner

    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text())["security"]
    cfg["portfolio"]["core_tickers"] = ["ITOT"]
    cfg["portfolio"]["core_fractions"] = [0.6]
    monkeypatch.setattr(runner, "load_interface", lambda *args: {})
    monkeypatch.setattr(runner, "joint_risk", lambda *args, **kwargs: {})
    monkeypatch.setattr(runner, "model1_risk_check", lambda *args: {"passed": True})
    roster = pd.DataFrame({"ticker": ["MSFT", *[f"X{i}" for i in range(7)]]})
    candidates = runner.research_portfolios(
        roster,
        pd.DataFrame({"ticker": ["ITOT"]}),
        interface_path=Path(__file__),
        freeze_path=Path(__file__),
        settings=cfg,
        as_of=date(2021, 3, 1),
        issuer_evidence={
            "ITOT": {"holdings_date": "2021-03-01", "largest_names": [{"Ticker": "MSFT", "weight": 0.0517}]}
        },
    )
    candidate = next(p for p in candidates if p["active_names"] == 8)
    assert candidate["model1_consistency"]["passed"]
    assert candidate["observed_concentration"]["vetoes"]
    assert candidate["status"] == "concentration veto; resize or diversify"
    assert not candidate["execution_authorized"]
    assert not candidate["lookthrough_constraints_certified"]


def test_sector_rounding_uses_available_sector_count_without_fund_total():
    """A disclosed sector count suffices; an unused fallback cannot raise KeyError."""
    from run_security import observed_concentration

    cfg = yaml.safe_load(open("config.yaml"))["security"]["portfolio"]
    packet = {
        "holdings_date": "2021-03-01",
        "sector_weights": {"Information Technology": 0.3776},
        "sector_position_counts": {"Information Technology": 328},
    }
    result = observed_concentration({"ITOT": 1.0}, "ITOT", {"ITOT": packet}, cfg, date(2021, 3, 1))
    assert result["sector_rounding_lower_bound"]["Information Technology"] == pytest.approx(0.3612)
    assert result["vetoes"] and result["certified"] is False
