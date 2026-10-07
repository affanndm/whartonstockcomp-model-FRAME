"""One Model-2 entry point: SEC research, QARP, reverse DCF and constrained proposals.

Outputs are evidence for human decisions, never trade instructions. Missing
trusted prices withhold automated ranks but do not stop SEC/fundamental work.
"""

import argparse
import json
import subprocess
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from frame.portfolio import (
    approved_research,
    check_dollar_budget,
    load_interface,
    portfolio_candidates,
    strategic_budget,
)
from frame.security import (
    SEC_TICKERS,
    cached_json,
    company_features,
    fetch_json,
    market_features,
    measure_json,
    official_eligibility,
    read_prices,
    score_companies,
    sec_universe,
    snapshot,
    tiingo_prices,
    weight_robustness,
)
from frame.valuation import DCFInputs, relative_valuation, research_memo, valuation_sensitivities

ROOT = Path(__file__).resolve().parent
DECISION_COLUMNS = [
    "date",
    "security",
    "ticker",
    "action",
    "strategic_role",
    "quantitative_evidence",
    "fundamental_thesis",
    "valuation_thesis",
    "major_risks",
    "portfolio_effect",
    "proposed_weight",
    "thesis_break_condition",
    "team_decision",
    "reviewer",
    "evidence",
    "later_review",
    "lesson",
    "rejection_reason",
    "sector",
    "theme",
]


def input_contracts(root: Path, settings: dict) -> None:
    """Create EMPTY contracts once; no placeholder observations or approvals."""
    schemas = {
        "eligible_universe": [
            "ticker",
            "eligible",
            "effective_from",
            "effective_to",
            "source",
            "document_sha256",
            "document_path",
            "authority",
            "published_at",
        ],
        "prices": ["ticker", "date", "close", "adjusted_close", "currency", "available_at", "source"],
        "decisions": DECISION_COLUMNS,
        "etf_holdings": [
            "etf",
            "ticker",
            "issuer_id",
            "weight",
            "sector",
            "theme",
            "as_of",
            "published_at",
            "source",
        ],
        "etf_metadata": ["ticker", "expense_ratio", "as_of", "published_at", "source"],
    }
    for key, columns in schemas.items():
        path = root / settings[key]
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            pd.DataFrame(columns=columns).to_csv(path, index=False)


def clean_json(value):
    """JSON null represents unavailable data; NaN/Infinity never enter evidence."""
    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def save_json(path: Path, content: dict | list) -> None:
    """Readable review artifacts with strict numeric serialization."""
    path.write_text(json.dumps(clean_json(content), indent=2, allow_nan=False) + "\n", "utf-8")


def source_hash() -> str:
    """Bind independently evolving Model 2 to exact file names and calculation bytes."""
    digest = sha256()
    for path in (
        "run_security.py",
        "src/frame/security.py",
        "src/frame/valuation.py",
        "src/frame/portfolio.py",
    ):
        digest.update(path.encode() + b"\0" + (ROOT / path).read_bytes())
    return digest.hexdigest()


def git_provenance() -> dict:
    """Record a source commit when available; exact code SHA remains authoritative."""
    try:
        return {
            "commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
            ).strip(),
            "dirty": bool(
                subprocess.check_output(
                    ["git", "status", "--porcelain"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
                ).strip()
            ),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None, "reason": "archive checkout; Git metadata unavailable"}


def research_universe(
    root: Path, settings: dict, cache: Path, as_of: date, refresh: bool, limit: int | None
) -> tuple[pd.DataFrame, dict]:
    """Official execution list takes precedence; current exchange coverage stays research-only."""
    mapping = sec_universe(
        fetch_json(cache, "tickers", SEC_TICKERS) if refresh else cached_json(cache, "tickers")
    )
    official_path = root / settings["eligible_universe"]
    official = official_eligibility(official_path, as_of) if official_path.exists() else pd.DataFrame()
    local = root / settings["universe"]
    if not official.empty:
        table = mapping[mapping.ticker.isin(official.ticker)].copy()
        basis = "official dated eligibility mapped to SEC operating-company CIKs"
    elif local.exists():
        supplied = pd.read_csv(local)
        if "ticker" not in supplied or supplied.ticker.duplicated().any():
            raise ValueError("research universe requires unique tickers")
        table = mapping[mapping.ticker.isin(supplied.ticker)].copy()
        basis = "explicit team research universe; NOT WInS-CERTIFIED"
    else:
        table = mapping.copy()
        basis = (
            "SEC current exchange mapping source order; initial acquisition batch, NOT a whole-market screen"
        )
    total = len(table)
    table = table.head(limit or settings["research_limit"])
    return table, {
        "basis": basis,
        "source_universe_size": total,
        "covered_batch": len(table),
        "official_eligibility_available": not official.empty,
        "current_mapping_not_historical_membership": True,
        "unmapped_official_tickers": sorted(set(official.get("ticker", [])) - set(mapping.ticker)),
        "funnel_counts_are_for_covered_batch_only": True,
    }


def run(
    config_path: Path,
    *,
    refresh: bool = False,
    limit: int | None = None,
    price_override: Path | None = None,
    state: dict | None = None,
) -> dict:
    """Complete independent work even when a production data dependency is absent."""
    calculation_hash = source_hash()
    config_hash = sha256(config_path.read_bytes()).hexdigest()
    full_config = yaml.safe_load(config_path.read_text())
    settings = full_config["security"]
    as_of = date.fromisoformat(settings["as_of"])
    cache = ROOT / settings["cache"]
    input_contracts(ROOT, settings)
    input_hashes = {}
    for key in ("universe", "eligible_universe", "decisions", "etf_holdings", "etf_metadata"):
        path = ROOT / settings[key]
        if path.is_file():
            body = path.read_bytes()
            input_hashes[str(path)] = sha256(body).hexdigest()
            snapshot(
                cache,
                "input_" + key,
                body,
                str(path),
                {"format": path.suffix, "transformation": "raw input contract; no fill"},
            )
    universe, universe_detail = research_universe(ROOT, settings, cache, as_of, refresh, limit)
    if universe.empty:
        raise ValueError("no SEC-mapped company in the requested research universe")
    # Local universe metadata never confers official eligibility or PIT membership.
    companies, failures = [], []
    price_path = price_override or ROOT / settings["prices"]
    prices, price_evidence = pd.DataFrame(), None
    if settings["price_provider"] == "tiingo":
        try:
            body = tiingo_prices(
                cache,
                list(
                    dict.fromkeys(
                        [*universe.ticker, settings["benchmark"], *settings["portfolio"]["core_tickers"]]
                    )
                ),
                as_of,
            )
            provider_path = cache / "provider_prices.csv"
            body.to_csv(provider_path, index=False)
            prices, price_evidence = read_prices(provider_path, as_of)
        except ValueError as error:
            failures.append({"stage": "prices", "reason": str(error)})
    elif settings["price_provider"] != "csv":
        raise ValueError("price provider must be csv or configured tiingo")
    elif price_path.exists():
        prices, price_evidence = read_prices(price_path, as_of)
        if not prices.empty:
            snapshot(
                cache,
                "price_input",
                price_path.read_bytes(),
                str(price_path),
                {"format": price_path.suffix, "transformation": "trusted supplied prices; no fill"},
            )
    for row in universe.itertuples():
        cik = str(row.cik).zfill(10)
        try:
            key, subkey = "facts_" + cik, "submissions_" + cik
            if refresh:
                payload = fetch_json(cache, key, f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json")
                submissions = fetch_json(cache, subkey, f"https://data.sec.gov/submissions/CIK{cik}.json")
            else:
                payload, submissions = cached_json(cache, key), cached_json(cache, subkey)
            if str(payload["cik"]).zfill(10) != cik or str(submissions["cik"]).zfill(10) != cik:
                raise ValueError("SEC facts/submissions CIK mismatch")
            c = company_features(payload, submissions, as_of, settings)
            if not prices.empty and not row.multiple_share_classes:
                market = market_features(
                    prices, row.ticker, settings["benchmark"], as_of, c["accounting"]["shares"], settings
                )
                c = company_features(payload, submissions, as_of, settings, market)
                c["flags"].extend(market["flags"])
                c["market"] = market
            if row.multiple_share_classes:
                c["flags"].append(
                    "multiple share classes; issuer-wide share count cannot safely price this class"
                )
            c["ticker"] = row.ticker
            companies.append(c)
            print(
                f"SEC research {row.ticker}: qualified={c['universe_qualified']}; filed={c['latest_filing_used']}",
                flush=True,
            )
        except (ValueError, OSError, KeyError) as error:
            failures.append({"ticker": row.ticker, "stage": "fundamentals", "reason": str(error)})
    screen = score_companies(companies, settings)
    if screen.empty:
        raise ValueError("no company with usable SEC source data; inspect cached provider failures")
    ranked = screen[screen.rank_eligible]
    quant = ranked.head(settings["quantitative_candidates"])
    shortlist = quant.head(settings["research_shortlist"])
    by_ticker = {c["ticker"]: c for c in companies}
    valuations, memos = {}, []
    for ticker in shortlist.ticker:
        c = by_ticker[ticker]
        v = c["accounting"]
        if v["fcf"].value is not None and v.get("market_cap") and v["market_cap"].value is not None:
            try:
                inputs = DCFInputs(
                    v["revenue"].value,
                    v["market_cap"].value,
                    v["fcf"].value / v["revenue"].value,
                    settings["dcf"]["years"],
                )
                valuations[ticker] = {
                    "reverse_dcf": valuation_sensitivities(inputs, settings["dcf"]),
                    "relative": relative_valuation(screen, ticker, settings["minimum_sector_peers"]),
                }
            except ValueError as error:
                valuations[ticker] = {
                    "status": "valuation requires specialist research",
                    "reason": str(error),
                }
        memos.append(research_memo(c, valuations.get(ticker)))
    # Empty shortlist is intentional without price-dependent group coverage.
    decision_path = ROOT / settings["decisions"]
    decisions = pd.read_csv(decision_path)
    if not decisions.empty and (pd.to_datetime(decisions.date) > pd.Timestamp(as_of)).any():
        raise ValueError("future team decision cannot authorize current candidates")
    approved = approved_research(decisions)
    for ticker in approved.ticker:
        if ticker not in set(shortlist.ticker):
            raise ValueError("approved candidate is outside the current qualified research shortlist")
    if not approved.empty:
        approved["issuer_id"] = approved.ticker.map(lambda ticker: by_ticker[ticker]["cik"])
        if approved.issuer_id.duplicated().any():
            raise ValueError("multiple active share classes do not count as separate researched issuers")
        if not {"sector", "theme"}.issubset(approved) or approved[["sector", "theme"]].isna().any().any():
            raise ValueError("approved active research needs documented sector/theme for ETF look-through")
    interface_path = ROOT / "outputs/model1_interface.json"
    interface = (
        load_interface(interface_path, ROOT / "MODEL1_FREEZE.json") if interface_path.exists() else None
    )
    budget = None
    if state is not None:
        if interface is None:
            raise ValueError("actual dollar sizing requires the frozen Model 1 interface")
        budget = strategic_budget(
            interface,
            state["wealth"],
            state["full_floor_cost"],
            state["locked_floor"],
            state["month"],
            policy_name=state.get("policy_name"),
            required_current_floor=state.get("required_current_floor"),
        )
        check_dollar_budget(state["proposed_growth_dollars"], budget)
    portfolios = []
    holdings = pd.read_csv(ROOT / settings["etf_holdings"], dtype={"ticker": str, "issuer_id": str})
    metadata = pd.read_csv(ROOT / settings["etf_metadata"], dtype={"ticker": str})
    if interface and not prices.empty and not holdings.empty and not metadata.empty:
        portfolios = portfolio_candidates(
            approved,
            holdings,
            metadata,
            prices,
            interface,
            settings["portfolio"],
            settings["benchmark"],
            as_of.isoformat(),
        )
    else:
        portfolios = [
            {
                "status": "implementation evidence incomplete",
                "needs": [
                    label
                    for label, missing in (
                        ("Model 1 frozen interface", interface is None),
                        ("trusted price history", prices.empty),
                        ("issuer ETF holdings", holdings.empty),
                        ("issuer ETF expense metadata", metadata.empty),
                    )
                    if missing
                ],
                "execution_authorized": False,
            }
        ]
    for candidate in portfolios:
        candidate["execution_authorized"] = False
        if budget is not None and "weights" in candidate:
            candidate["model1_dollar_budget"] = budget
            candidate["position_dollars"] = {
                t: w * state["proposed_growth_dollars"] for t, w in candidate["weights"].items()
            }
    logs = decisions.to_dict("records")
    reviewed = set(decisions.ticker) if not decisions.empty else set()
    for ticker in shortlist.ticker:
        if ticker not in reviewed:
            row = screen[screen.ticker == ticker].iloc[0]
            logs.append(
                {
                    "date": as_of.isoformat(),
                    "security": by_ticker[ticker]["company"],
                    "ticker": ticker,
                    "action": "research",
                    "strategic_role": "candidate active growth sleeve",
                    "quantitative_evidence": f"QARP {row.overall_score:.2f}; rank {row['rank']:.0f}; coverage {row.data_coverage:.1%}",
                    "team_decision": "pending",
                    "evidence": "point-in-time SEC facts and score decomposition",
                    "proposed_weight": None,
                    "fundamental_thesis": None,
                    "valuation_thesis": None,
                    "thesis_break_condition": None,
                }
            )
    for c in companies:
        if not c["universe_qualified"]:
            logs.append(
                {
                    "date": as_of.isoformat(),
                    "security": c["company"],
                    "ticker": c["ticker"],
                    "action": "exclude_from_generic_screen",
                    "team_decision": "framework exclusion; not investment rejection",
                    "rejection_reason": "; ".join(c["flags"]),
                    "evidence": "SEC SIC / filed financial history",
                    "quantitative_evidence": "not ranked; generic industrial ratios inappropriate or insufficient history",
                }
            )
    blocker = (
        None
        if any(c.get("market", {}).get("market_cap") is not None for c in companies)
        else f"Populate {settings['prices']} with trusted USD raw-close and dividend/split-adjusted history (including {settings['benchmark']}); required columns are in its header."
    )
    results = {
        "status": "research screen complete; human approval and official eligibility still required"
        if len(ranked)
        else "non-price infrastructure complete; automated rank withheld",
        "run_timestamp": datetime.now(UTC).isoformat(),
        "information_cutoff": as_of.isoformat(),
        "config": settings,
        "config_sha256": config_hash,
        "model2_code_sha256": calculation_hash,
        "git": git_provenance(),
        "model1_freeze_identifier": interface.get("freeze_identifier") if interface else None,
        "current_dollar_budget": budget,
        "current_state_input": state,
        "input_sha256": input_hashes,
        "universe": universe_detail,
        "price_evidence": price_evidence,
        "source_manifest": json.loads((cache / "manifest.json").read_text()),
        "funnel": {
            "covered_universe": len(universe),
            "fundamentals_loaded": len(companies),
            "framework_qualified": int(screen.universe_qualified.sum()),
            "ranked": len(ranked),
            "quantitative_candidates": len(quant),
            "research_shortlist": len(shortlist),
            "human_approved": len(approved),
        },
        "score_method": "fixed QARP group weights; equal available features within group; 5/95 winsorized midrank percentiles; sector peers >=8 else flagged global fallback",
        "facts": {
            c["ticker"]: {
                "period_end": c["period_end"],
                "latest_filing_used": c["latest_filing_used"],
                "accounting": {k: measure_json(v) for k, v in c["accounting"].items()},
                "metrics": {k: measure_json(v) for k, v in c["metrics"].items()},
                "transformations": c["transformations"],
                "flags": c["flags"],
            }
            for c in companies
        },
        "research_memos": memos,
        "weight_robustness": weight_robustness(companies, settings),
        "historical_factor_validation": {
            "status": "not run",
            "reason": "current SEC mapping is not certified historical membership; price publication vintages and delisting outcomes not supplied",
        },
        "ml_challenger": {
            "status": "not implemented",
            "reason": "PIT feature history, valid future labels and adequate chronological validation sample not yet established; QARP remains primary",
        },
        "official_execution_mapping": "not authorized"
        if not universe_detail["official_eligibility_available"]
        else "official list loaded; human approval still required",
        "actionable_blocker": blocker,
        "provider_failures": failures,
        "core_research": {
            "VTI": {
                "role": "broad US all-cap equity core candidate",
                "issuer": "https://investor.vanguard.com/investment-products/etfs/profile/vti",
                "expense_liquidity_concentration": "requires dated issuer metadata and trusted prices",
            },
            "VOO": {
                "role": "US large-cap equity core candidate",
                "issuer": "https://investor.vanguard.com/investment-products/etfs/profile/voo",
                "expense_liquidity_concentration": "requires dated issuer metadata and trusted prices",
            },
            "ITOT": {
                "role": "broad US equity core candidate",
                "issuer": "https://www.ishares.com/us/products/239724/ishares-core-sp-total-us-stock-market-etf",
                "expense_liquidity_concentration": "requires dated issuer metadata and trusted prices",
            },
        },
        "trading_note_evidence": [
            {
                "decision": "protect mandatory Treasury Floor before optional growth",
                "evidence": "MODEL1_FREEZE.json and model1_interface.json",
                "tradeoff": "less optional equity capacity for irreversible nominal protection",
                "risk": "fair prices and custody/settlement are not dealer execution",
                "what_changed": "research freeze now includes independently verified portable evidence",
                "student_outline_only": True,
            },
            {
                "decision": "evaluate diversified ETF core before active additions",
                "evidence": "portfolio_candidates.json and core_research",
                "tradeoff": "60-80% provisional core gives diversification; 100% core is a risk fallback",
                "risk": "holdings overlap and issuer concentration must be measured before selection",
                "what_changed": "joint risk and look-through caps precede any implementation",
                "student_outline_only": True,
            },
            {
                "decision": "withhold a security decision when data or economics do not support it",
                "evidence": "security_screen.csv, decision_log.csv and source accessions",
                "tradeoff": "do less ranking until price/coverage or specialist framework is valid",
                "risk": "a high quality business or partial score is not proof of underpricing",
                "what_changed": "filing availability and missing-data gates can overrule a quantitative candidate",
                "student_outline_only": True,
            },
        ],
        "limitations": [
            "SEC companyfacts API contains standard consolidated tags; unmapped custom disclosures remain missing",
            "end-of-day filing-date availability; future returns and implementation begin after ranking date",
            "current submissions SIC classification cannot establish historical sector vintages",
            "all numerical group/portfolio/DCF choices are provisional; no client preference invented",
            "WInS official eligibility is separate from public exchange membership; no automatic trades",
        ],
    }
    if source_hash() != calculation_hash or sha256(config_path.read_bytes()).hexdigest() != config_hash:
        raise ValueError("Model 2 source/config changed during calculation; discard this unpublished run")
    if any(sha256(Path(path).read_bytes()).hexdigest() != digest for path, digest in input_hashes.items()):
        raise ValueError("research/issuer input changed during calculation; discard this unpublished run")
    if "core_research" in results["source_manifest"]["sources"]:
        results["issuer_research_evidence"] = cached_json(cache, "core_research")
    latest = ROOT / "outputs/security/latest"
    latest.mkdir(parents=True, exist_ok=True)
    # Preserve previous evidence before replacing the convenient latest view.
    if (latest / "model2_results.json").exists():
        old = (latest / "model2_results.json").read_bytes()
        snapshot(cache, "previous_model2_results", old, "local completed research evidence")
    screen.to_csv(latest / "security_screen.csv", index=False)
    shortlist.to_csv(latest / "research_shortlist.csv", index=False)
    save_json(
        latest / "reverse_dcf.json",
        {
            "valuations": valuations,
            "status": "no current-price valuation fabricated" if not valuations else "research expectations",
        },
    )
    save_json(latest / "portfolio_candidates.json", portfolios)
    pd.DataFrame(logs, columns=DECISION_COLUMNS).to_csv(latest / "decision_log.csv", index=False)
    results["output_sha256"] = {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in latest.iterdir()
        if p.is_file() and p.name != "model2_results.json"
    }
    save_json(latest / "model2_results.json", results)
    return results


def main() -> None:
    """Visible CLI flags authorize data refresh only, never portfolio execution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--refresh-sec", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--prices", type=Path)
    parser.add_argument(
        "--state", type=Path, help="Actual current wealth/Floor and proposed growth dollars JSON"
    )
    args = parser.parse_args()
    try:
        if args.limit is not None and args.limit < 1:
            raise ValueError("research limit must be positive")
        result = run(
            args.config,
            refresh=args.refresh_sec,
            limit=args.limit,
            price_override=args.prices,
            state=json.loads(args.state.read_text()) if args.state else None,
        )
        print(json.dumps({key: result[key] for key in ("status", "funnel", "actionable_blocker")}, indent=2))
    except (ValueError, OSError, KeyError) as error:
        parser.exit(
            2, f"Model 2 stopped: {error}\nNo trade or rank should be inferred from incomplete evidence.\n"
        )


if __name__ == "__main__":
    main()
