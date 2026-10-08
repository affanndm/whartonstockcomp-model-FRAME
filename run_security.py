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
    constrained_weights,
    joint_risk,
    load_interface,
    model1_risk_check,
    portfolio_candidates,
    strategic_budget,
)
from frame.security import (
    SEC_TICKERS,
    cached_json,
    company_features,
    fetch_json,
    kibot_prices,
    market_features,
    measure_json,
    official_eligibility,
    price_audit,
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


def research_shortlist(ranked: pd.DataFrame, count: int) -> pd.DataFrame:
    """Allocate scarce research time without changing the quantitative score.

    Three companies per documented industry is provisional research policy,
    not an economic exclusion. Unknown industry does not invent comparability.
    Omitted high scores remain visible in the complete screen for review.
    """
    chosen, counts = [], {}
    for index, row in ranked.iterrows():
        industry = row.get("industry")
        known = pd.notna(industry) and industry != "unavailable"
        if known and counts.get(industry, 0) >= 3:
            continue
        chosen.append(index)
        if known:
            counts[industry] = counts.get(industry, 0) + 1
        if len(chosen) == count:
            break
    return ranked.loc[chosen].copy()


def observed_concentration(
    weights: dict[str, float], core: str, evidence: dict, settings: dict, as_of: date
) -> dict:
    """Known partial exposure can veto a candidate but cannot certify completeness.

    Rounded holdings are estimates, not exact weights. A veto must survive
    their disclosed rounding uncertainty. Missing issuer positions, themes and
    derivatives prevent a complete certificate even without a known breach.
    """
    packet = evidence.get(core, {})
    observed = packet.get("holdings_date")
    if not observed or not 0 <= (as_of - date.fromisoformat(observed)).days <= 45:
        return {"status": "fresh issuer evidence unavailable", "certified": False, "vetoes": []}
    reported = {r["Ticker"]: r["weight"] for r in packet.get("largest_names", [])}
    reported.update(packet.get("reported_active_weights", {}))
    names = {t: weights[core] * w + weights.get(t, 0) for t, w in reported.items()}
    # The retrieved issuer files disclose weights to 0.01 percentage point.
    # Half that reporting unit is 0.00005 as a decimal portfolio weight.
    half_unit = packet.get("rounding_half_unit", 0.00005)
    name_lower = {t: max(w - weights[core] * half_unit, weights.get(t, 0)) for t, w in names.items()}
    sectors = {s: weights[core] * w for s, w in packet.get("sector_weights", {}).items()}
    # A sum of rounded positions has greater uncertainty than a single name.
    # Without sector counts, conservatively use the entire fund's count.
    counts = packet.get("sector_position_counts", {})
    sector_lower = {
        s: max(w - weights[core] * half_unit * (counts[s] if s in counts else packet["holdings_count"]), 0)
        for s, w in sectors.items()
    }
    sector_map = packet.get("active_sector_map", {})
    for ticker, weight in weights.items():
        if ticker != core and ticker in sector_map:
            sector = sector_map[ticker]
            sectors[sector] = sectors.get(sector, 0) + weight
            sector_lower[sector] = sector_lower.get(sector, 0) + weight
    vetoes = [
        f"issuer {t}: exposure lower bound {w:.3%} > name cap {settings['maximum_name_fraction']:.1%}"
        for t, w in name_lower.items()
        if w > settings["maximum_name_fraction"] + 1e-12
    ]
    vetoes += [
        f"sector {s}: exposure lower bound {w:.3%} > sector cap {settings['maximum_sector_fraction']:.1%}"
        for s, w in sector_lower.items()
        if w > settings["maximum_sector_fraction"] + 1e-12
    ]
    return {
        "status": "observed partial concentration only",
        "date": observed,
        "certified": False,
        "issuer_exposure": names,
        "issuer_rounding_lower_bound": name_lower,
        "sector_exposure": sectors,
        "sector_rounding_lower_bound": sector_lower,
        "vetoes": vetoes,
        "unmapped_active": sorted(t for t in weights if t != core and t not in reported),
        "unmapped_active_sectors": sorted(t for t in weights if t != core and t not in sector_map),
        "limitation": "no complete HHI/theme/derivative certificate; a lack of known breaches is not approval",
    }


def research_portfolios(
    shortlist: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    interface_path: Path,
    freeze_path: Path,
    settings: dict,
    as_of: date,
    diversified_roster: list[str] | None = None,
    issuer_evidence: dict | None = None,
) -> list[dict]:
    """Diagnose 6/8/10-name implementations WITHOUT claiming research approval.

    Only current data-qualified candidates enter. These are constant-weight
    historical risk experiments. Missing full issuer holdings prevents a
    concentration certificate even when volatility/beta/drawdown pass.
    """
    if prices.empty or not interface_path.exists():
        return []
    interface = load_interface(interface_path, freeze_path)
    config = settings["portfolio"]
    output = []
    rosters = {"rank_following": shortlist.ticker.tolist()}
    if diversified_roster:
        if len(set(diversified_roster)) != len(diversified_roster) or not set(diversified_roster).issubset(
            shortlist.ticker
        ):
            raise ValueError("diversified research roster must contain unique qualified shortlist names")
        rosters["risk_diversified"] = diversified_roster
    for family, roster in rosters.items():
        for core in config["core_tickers"]:
            for count in (6, 8, 10, 0):
                if count > len(roster) or (count == 0 and family != "rank_following"):
                    continue
                active = roster[:count]
                fractions = config["core_fractions"] if count else [1.0]
                for fraction in fractions:
                    try:
                        weights = constrained_weights(core, active, fraction, config)
                        risk = joint_risk(
                            weights,
                            prices,
                            settings["benchmark"],
                            config["minimum_risk_observations"],
                            as_of=as_of.isoformat(),
                        )
                        check = model1_risk_check(risk, interface, config["maximum_risk_increase"])
                        observed = observed_concentration(weights, core, issuer_evidence or {}, config, as_of)
                        output.append(
                            {
                                "family": family,
                                "core": core,
                                "core_fraction": fraction,
                                "active_names": count,
                                "weights": weights,
                                "risk": risk,
                                "model1_consistency": check,
                                "observed_concentration": observed,
                                "status": "UNAPPROVED research risk experiment"
                                if check["passed"] and not observed["vetoes"]
                                else "concentration veto; resize or diversify"
                                if observed["vetoes"]
                                else "risk veto; reduce active share/concentration",
                                "lookthrough_constraints_certified": False,
                                "concentration_review": "complete dated issuer holdings plus harmonized sectors/themes required",
                                "dollar_sizing": "frozen strategic_budget only; actual current wealth/Floor state not inferred",
                                "human_research_complete": False,
                                "execution_authorized": False,
                            }
                        )
                    except ValueError as error:
                        output.append(
                            {
                                "family": family,
                                "core": core,
                                "active_names": count,
                                "core_fraction": fraction,
                                "status": "risk experiment unavailable",
                                "reason": str(error),
                                "execution_authorized": False,
                            }
                        )
    return output


def decision_report(
    results: dict,
    screen: pd.DataFrame,
    shortlist: pd.DataFrame,
    valuations: dict,
    portfolios: list[dict],
    logs: list[dict],
) -> str:
    """Render actual evidence and unanswered research, never a generated buy thesis.

    The report is private because market-data licensing also covers derived
    information. Every number comes from this run rather than a stale narrative.
    """

    def number(value, percent=False) -> str:
        """Missing evidence stays visible; displayed precision is deliberately modest."""
        if value is None or pd.isna(value):
            return "missing"
        return f"{value:.1%}" if percent else f"{value:.2f}"

    def table(columns: list[str], rows: list[list]) -> str:
        """Escape source labels so accounting flags cannot corrupt a Markdown table."""
        rendered = [[str(v).replace("|", ";").replace("\n", " ") for v in row] for row in rows]
        return "\n".join(
            ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
            + ["| " + " | ".join(row) + " |" for row in rendered]
        )

    ranked = screen[screen.rank_eligible]
    evidence = results.get("price_evidence") or {}
    lines = [
        "# FRAME investment decision evidence",
        f"Information cutoff: {results['information_cutoff']}. PRIVATE INTERNAL RESEARCH; no automated investment conclusions or execution.",
        "## A. Prices and provenance",
        f"Source: {evidence.get('source', 'see per-row sources')}. {evidence.get('access_basis', 'no price source')}. {evidence.get('price_basis', '')}.",
        f"Input SHA256: `{evidence.get('sha256', 'unavailable')}`. Coverage and individual source timestamps: model2_results.json / price_validation / source_manifest.",
        "Raw close and split/dividend-adjusted close are separate. No price fills. Corporate-action spot checks are not a complete corporate-action certification. Retrieved adjustment vintages cannot support historical-publication claims.",
        "SNDK's reused pre-2016 ticker and February-2025 when-issued history are excluded; its current regular-way security starts 2025-02-24. DELL uses only the common support of matching raw/adjusted current-security bars. These lineage corrections preserve the original provider files.",
        "## B. Universe and QARP validity",
        f"Funnel counts: {results['funnel']}. This is a covered acquisition batch, not a whole-market screen. Execution mapping: {results['official_execution_mapping']}.",
        "SEC filing dates control availability; original facts, accessions and proven tag bridges are retained. Missing debt, custom tags and class-specific shares are not zero. Banks/insurers remain outside industrial QARP. Scores use unchanged 30/25/20/15/10 weights. Coarse SIC peers and global fallback are disclosed, not harmonized GICS sectors.",
        "## C. Top 30 quantitative names",
        table(
            ["Rank", "Ticker", "QARP", "Q/V/G/R/M contributions", "Coverage", "Industry"],
            [
                [
                    int(r["rank"]),
                    r.ticker,
                    number(r.overall_score),
                    "/".join(
                        number(r[g + "_contribution"])
                        for g in ("quality", "valuation", "growth", "resilience", "momentum")
                    ),
                    number(r.data_coverage, True),
                    r.industry,
                ]
                for _, r in ranked.head(30).iterrows()
            ],
        ),
        "These are research ranks, not buy recommendations. Each contribution sums to the displayed overall score before rounding.",
        "## D. Research shortlist and order",
        table(
            ["Priority", "Ticker", "Rank", "Research value per hour"],
            [
                [r.research_priority, r.ticker, int(r["rank"]), r.research_rationale]
                for _, r in shortlist.iterrows()
            ],
        ),
        "At most three names per known SIC industry narrows the shortlist; omitted high ranks are preserved. Priorities are explicit provisional research triage, not inferred moat/management judgments.",
        "## E-H. Priority A: model evidence, price expectations and human work",
    ]
    for _, row in shortlist[shortlist.research_priority == "A"].iterrows():
        valuation = valuations.get(row.ticker, {})
        reverse = valuation.get("reverse_dcf", {}).get("reverse_expectations", [])
        central = next(
            (r for r in reverse if r["discount_rate"] == 0.10 and r["terminal_growth"] == 0.02), {}
        )
        context = valuation.get("context", {})
        lines.extend(
            [
                f"### {row.ticker} - {row.company}",
                f"Why the model ranks it: QARP {number(row.overall_score)}; group scores Q/V/G/R/M "
                + "/".join(
                    number(row[g + "_score"])
                    for g in ("quality", "valuation", "growth", "resilience", "momentum")
                )
                + f". Three-year revenue CAGR {number(row.raw_revenue_cagr3, True)}; recent revenue growth {number(row.raw_revenue_growth, True)}; FCF yield {number(row.raw_fcf_yield, True)}; CFO/earnings {number(row.raw_cash_conversion)}; debt/FCF {number(row.raw_debt_to_fcf)}.",
                f"Price {number(context.get('price'))} USD ({context.get('price_date', 'missing')}); central market-implied annual revenue growth {number(central.get('implied_annual_revenue_growth'), True)}, holding the current equity FCF margin constant. Margin needed at illustrative 8% growth: {number(central.get('implied_margin_at_illustrative_growth'), True)}.",
                f"Data/accounting/risk flags: {row['flags']}",
                "Human conclusions are pending: business model, moat, industry structure, capital allocation, catalyst, variant perception and bear case. Answer with filing/page citations, a researched bear/base/favorable operating path and an explicit thesis-break condition.",
            ]
        )
        questions = (
            results.get("research_queue", {}).get("companies", {}).get(row.ticker, {}).get("questions", [])
        )
        lines.append("\n".join(f"{i}. {q}" for i, q in enumerate(questions, 1)))
    lines.extend(
        [
            "## Valuation summary: every shortlist name",
            table(
                [
                    "Ticker",
                    "Price USD",
                    "FCF margin",
                    "Implied growth 10%/2%",
                    "Growth sensitivity range",
                    "Margin at 8% growth",
                ],
                [
                    [
                        ticker,
                        number(v.get("context", {}).get("price")),
                        number(
                            v.get("context", {}).get("accounting", {}).get("fcf", {}).get("value")
                            / v["context"]["accounting"]["revenue"]["value"],
                            True,
                        )
                        if "context" in v
                        else "missing",
                        number(
                            next(
                                (
                                    r.get("implied_annual_revenue_growth")
                                    for r in v.get("reverse_dcf", {}).get("reverse_expectations", [])
                                    if r["discount_rate"] == 0.10 and r["terminal_growth"] == 0.02
                                ),
                                None,
                            ),
                            True,
                        ),
                        " - ".join(
                            number(
                                fn(
                                    [
                                        r["implied_annual_revenue_growth"]
                                        for r in v.get("reverse_dcf", {}).get("reverse_expectations", [])
                                        if r.get("implied_annual_revenue_growth") is not None
                                    ]
                                ),
                                True,
                            )
                            for fn in (min, max)
                        )
                        if any(
                            r.get("implied_annual_revenue_growth") is not None
                            for r in v.get("reverse_dcf", {}).get("reverse_expectations", [])
                        )
                        else "unbracketed",
                        number(
                            next(
                                (
                                    r.get("implied_margin_at_illustrative_growth")
                                    for r in v.get("reverse_dcf", {}).get("reverse_expectations", [])
                                    if r["discount_rate"] == 0.10 and r["terminal_growth"] == 0.02
                                ),
                                None,
                            ),
                            True,
                        ),
                    ]
                    for ticker, v in valuations.items()
                ],
            ),
            "Ten-year equity FCF model; discount rates 8/10/12%, terminal growth 2/3%. Cash flow already includes interest, so net debt is disclosed but not deducted a second time. Filed shares require reconciliation for subsequent dilution/buybacks. Conservative/favorable sensitivities are mechanical; the researched base case is intentionally empty. Sustainable reinvestment, SBC dilution and terminal economics require human evidence. No single intrinsic value is asserted.",
            "## I. ETF core comparison",
            "```json\n" + json.dumps(results.get("issuer_research_evidence", {}), indent=2) + "\n```",
            "Price-based liquidity diagnostics: " + json.dumps(results["core_research"]),
            "All three cores have price-based joint-risk diagnostics below. Holding counts and concentration dates/definitions differ; stale or rounded holdings do not certify today's name/sector/theme caps. Compare spreads and limit-order liquidity before implementation.",
            "## J-K. Candidate portfolios and frozen Model-1 compatibility",
            table(
                [
                    "Family",
                    "Core",
                    "Core %",
                    "Active names",
                    "Vol",
                    "Beta",
                    "Drawdown",
                    "Risk gate",
                    "Disposition",
                ],
                [
                    [
                        p.get("family", "approved-only"),
                        p.get("core", "missing"),
                        number(p.get("core_fraction"), True),
                        p.get("active_names", 0),
                        number(p.get("risk", {}).get("annual_volatility"), True),
                        number(p.get("risk", {}).get("beta")),
                        number(p.get("risk", {}).get("max_drawdown"), True),
                        p.get("model1_consistency", {}).get("passed", p.get("reason", "incomplete")),
                        p.get("status", "incomplete")
                        + "; "
                        + "; ".join(p.get("observed_concentration", {}).get("vetoes", [])),
                    ]
                    for p in portfolios
                    if p.get("core")
                ],
            ),
            "Every active position is equal weighted within the active sleeve, capped by existing rules; exact weights, covariance/correlation and marginal variance contributions are in portfolio_candidates.json. The rank-following roster is compared with a documented diversified roster, with no expected-return optimizer. All remain unapproved. Passing historical volatility/beta/drawdown is only a risk gate, not complete look-through, thesis or execution certification.",
            "Frozen reference static_01 invests 1% of genuine surplus after the full current Treasury Floor, not 1% of total wealth. Actual growth dollars cannot be inferred without actual wealth/Floor state. Client allocation remains unapproved; WInS P/L cannot alter it. Reduce active exposure/concentration when risk fails; never increase Model-1 capacity.",
            "## L. Vetoes and rejected ideas",
            table(
                ["Ticker", "Action", "Reason"],
                [
                    [r.get("ticker"), r.get("action"), r.get("rejection_reason")]
                    for r in logs
                    if r.get("rejection_reason")
                ],
            ),
            "Data/framework vetoes and impossible low-growth valuation scenarios are distinct from human investment rejections. No team rejection is invented; rejected portfolio risk experiments remain visible above.",
            "## Factor robustness and historical/ML status",
            "```json\n" + json.dumps(results["weight_robustness"], indent=2) + "\n```",
            "Weight sensitivity changes both scores and weighted coverage eligibility; boundary names may drop out. This is cross-sectional robustness, not out-of-sample return validation. Historical factor validation and ML are deferred because dated historical membership, price publication vintages and delisting outcomes are not established.",
            "## M. Trading Note evidence candidates",
            "1. Treasury protection: frozen Floor evidence versus optional growth; explain irreversible matching, funding alternatives and costs, using MODEL1_FREEZE.json and its evidence bundle.",
            "2. Core choice: compare ITOT/VTI/VOO breadth, fees, dated holdings and liquidity; explain why cheap broad exposure still needs issuer/sector overlap checks.",
            "3. Ranking versus implementation: preserve high-QARP memory/AI candidates, show market-implied growth and the failed concentrated portfolios, then test a smaller diversified active sleeve. A decision to defer, reject or resize can be evidence without a profitable trade.",
            "These are evidence outlines for student writing, not student-authored submission prose.",
            "## N. Exact next human actions",
            "Assign the Priority-A questions above; reconcile filed FCF, net debt and shares first, then construct independent bear/base/favorable expectations. Review the market-versus-team gap, define thesis/kill condition and record approve/reject with citations in data/research_decisions.csv. Verify fresh full ETF issuer look-through and harmonize sectors/themes before concentration approval. Supply the official WInS list only for execution mapping. Use actual wealth/Floor state for dollar sizing. Arrange licensed data/submission permissions before recurring production or redistributing provider-derived evidence.",
            f"Model-2 code SHA256: {results['model2_code_sha256']}; frozen Model-1 identifier: {results['model1_freeze_identifier']}.",
        ]
    )
    return "\n\n".join(lines) + "\n"


def run(
    config_path: Path,
    *,
    refresh: bool = False,
    limit: int | None = None,
    price_override: Path | None = None,
    state: dict | None = None,
    evaluate_kibot: bool = False,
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
    if evaluate_kibot:
        body = kibot_prices(
            cache, [*universe.ticker, settings["benchmark"], *settings["portfolio"]["core_tickers"]], as_of
        )
        price_path = cache / "provider_prices.csv"
        body.to_csv(price_path, index=False)
        prices, price_evidence = read_prices(price_path, as_of)
    elif settings["price_provider"] == "tiingo" and price_override is None:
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
            price_path = provider_path
            prices, price_evidence = read_prices(provider_path, as_of)
        except ValueError as error:
            failures.append({"stage": "prices", "reason": str(error)})
    elif settings["price_provider"] != "csv" and price_override is None:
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
    if price_evidence:
        input_hashes[str(price_path)] = price_evidence["sha256"]
        price_evidence["access_basis"] = (
            "one-off guest evaluation; licensed feed required for ongoing production"
            if prices.source.str.contains("guest evaluation", case=False).any()
            else "configured provider or trusted supplied CSV"
        )
        price_evidence["price_basis"] = (
            "last regular-session transaction, not official auction close"
            if prices.source.str.contains("Kibot", case=False).any()
            else "supplier-declared raw closing price"
        )
    audit = price_audit(
        prices, [*universe.ticker, *settings["portfolio"]["core_tickers"]], settings["benchmark"], as_of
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
            issues = audit["securities"].get(row.ticker, {}).get("blocking_issues", [])
            if not prices.empty and not row.multiple_share_classes and not issues:
                market = market_features(
                    prices, row.ticker, settings["benchmark"], as_of, c["accounting"]["shares"], settings
                )
                c = company_features(payload, submissions, as_of, settings, market)
                c["flags"].extend(market["flags"])
                c["market"] = market
            c["flags"].extend(issues)
            c["flags"].extend(audit["securities"].get(row.ticker, {}).get("research_flags", []))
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
    shortlist = research_shortlist(quant, settings["research_shortlist"])
    queue_path = cache / "manifest.json"
    manifest = json.loads(queue_path.read_text())
    queue = cached_json(cache, "research_queue") if "research_queue" in manifest["sources"] else {}
    if queue and date.fromisoformat(queue["as_of"]) != as_of:
        raise ValueError("research-priority packet must match the screening cutoff")
    priorities = queue.get("companies", {})
    issuer_evidence = cached_json(cache, "core_research") if "core_research" in manifest["sources"] else {}
    shortlist["research_priority"] = shortlist.ticker.map(
        lambda t: priorities.get(t, {}).get("priority", "C")
    )
    shortlist["research_rationale"] = shortlist.ticker.map(
        lambda t: priorities.get(t, {}).get("rationale", "quantitative candidate; human triage pending")
    )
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
                    "context": {
                        "price": c["market"]["close"],
                        "price_date": c["market"]["price_date"],
                        "accounting": {
                            key: measure_json(v[key])
                            for key in (
                                "revenue",
                                "net_income",
                                "cfo",
                                "capex",
                                "fcf",
                                "debt",
                                "cash",
                                "shares",
                                "market_cap",
                            )
                        },
                        "net_debt": v["debt"].value - v["cash"].value
                        if v["debt"].value is not None and v["cash"].value is not None
                        else None,
                        "share_count_limitation": "filed snapshot; subsequent buybacks/issuance require manual reconciliation",
                    },
                }
            except ValueError as error:
                valuations[ticker] = {
                    "status": "valuation requires specialist research",
                    "reason": str(error),
                }
        memo = research_memo(c, valuations.get(ticker))
        memo["research_priority"] = priorities.get(ticker, {}).get("priority", "C")
        memo["unresolved_questions"] = priorities.get(ticker, {}).get("questions")
        memos.append(memo)
    research_variants = research_portfolios(
        shortlist,
        prices,
        interface_path=ROOT / "outputs/model1_interface.json",
        freeze_path=ROOT / "MODEL1_FREEZE.json",
        settings=settings,
        as_of=as_of,
        diversified_roster=queue.get("diversified_roster"),
        issuer_evidence=issuer_evidence,
    )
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
    portfolios = research_variants + portfolios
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
    for row in screen[screen.universe_qualified & ~screen.rank_eligible].itertuples():
        groups = [
            f"{g} coverage {getattr(row, g + '_coverage'):.1%}"
            for g in settings["weights"]
            if getattr(row, g + "_coverage") < settings["minimum_group_coverage"] - 1e-12
        ]
        logs.append(
            {
                "date": as_of.isoformat(),
                "security": row.company,
                "ticker": row.ticker,
                "action": "withhold_automated_rank",
                "team_decision": "data/framework gate; not a team investment rejection",
                "rejection_reason": f"overall coverage {row.data_coverage:.1%}; " + "; ".join(groups),
                "evidence": "security_screen.csv statuses and company fact accessions",
                "major_risks": row.flags,
            }
        )
    for ticker, valuation in valuations.items():
        reverse = valuation.get("reverse_dcf", {}).get("reverse_expectations", [])
        if any(row.get("implied_margin_at_illustrative_growth", 0) >= 1 for row in reverse):
            logs.append(
                {
                    "date": as_of.isoformat(),
                    "security": by_ticker[ticker]["company"],
                    "ticker": ticker,
                    "action": "veto_low_growth_valuation_scenario",
                    "team_decision": "model scenario veto; company investment decision pending",
                    "rejection_reason": "at least one discount/terminal scenario needs equity FCF margin >=100% at illustrative 8% growth",
                    "valuation_thesis": "higher growth or a different evidenced cash-flow base required; no automatic company-wide rejection",
                    "evidence": "valuation_summary.json reverse expectation grid",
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
        "price_validation": audit,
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
        "research_queue": queue,
        "research_portfolio_variants": research_variants,
        "shortlist_method": "QARP order with at most three per reported SIC industry; no score-weight changes; unknown industry never invented",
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
            ticker: {
                "median_daily_dollar_volume_last_60": float(
                    (
                        prices.loc[prices.ticker == ticker, "close"].tail(60)
                        * prices.loc[prices.ticker == ticker, "volume"].tail(60)
                    ).median()
                )
                if not prices.empty and "volume" in prices
                else None,
                "role": "unapproved diversified core alternative",
                "concentration_certified": False,
                "details": "dated issuer comparison packet and joint risk experiments; spread still needs execution-time review",
            }
            for ticker in settings["portfolio"]["core_tickers"]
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
    if "independent_price_comparison" in results["source_manifest"]["sources"]:
        comparison = cached_json(cache, "independent_price_comparison")
        if price_evidence and comparison.get("price_input_sha256") == price_evidence["sha256"]:
            results["independent_price_comparison"] = comparison
    if "known_price_events" in results["source_manifest"]["sources"]:
        events = cached_json(cache, "known_price_events")
        if price_evidence and events.get("price_input_sha256") == price_evidence["sha256"]:
            if not all(event["passed"] for event in events["events"]):
                raise ValueError("independent corporate-action checks failed; do not publish this screen")
            results["independent_price_checks"] = events
    latest = ROOT / "outputs/security/latest"
    latest.mkdir(parents=True, exist_ok=True)
    # Preserve previous evidence before replacing the convenient latest view.
    if (latest / "model2_results.json").exists():
        old = (latest / "model2_results.json").read_bytes()
        snapshot(cache, "previous_model2_results", old, "local completed research evidence")
    screen.to_csv(latest / "security_screen.csv", index=False)
    shortlist.to_csv(latest / "research_shortlist.csv", index=False)
    save_json(
        latest / "valuation_summary.json",
        {
            "valuations": valuations,
            "status": "no current-price valuation fabricated" if not valuations else "research expectations",
        },
    )
    save_json(latest / "portfolio_candidates.json", portfolios)
    pd.DataFrame(logs, columns=DECISION_COLUMNS).to_csv(latest / "decision_log.csv", index=False)
    pd.DataFrame([row for row in logs if row.get("rejection_reason")], columns=DECISION_COLUMNS).to_csv(
        latest / "rejection_log.csv", index=False
    )
    (latest / "decision_report.md").write_text(
        decision_report(results, screen, shortlist, valuations, portfolios, logs), "utf-8"
    )
    obsolete = latest / "reverse_dcf.json"
    if obsolete.exists():
        snapshot(cache, "previous_reverse_dcf", obsolete.read_bytes(), "superseded local valuation evidence")
        obsolete.unlink()  # Replaced by valuation_summary.json; original bytes remain immutable.
    results["output_sha256"] = {
        name: sha256((latest / name).read_bytes()).hexdigest()
        for name in (
            "security_screen.csv",
            "research_shortlist.csv",
            "valuation_summary.json",
            "portfolio_candidates.json",
            "decision_log.csv",
            "rejection_log.csv",
            "decision_report.md",
        )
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
        "--evaluate-kibot",
        action="store_true",
        help="One-off real-data provider evaluation with published guest API; not an ongoing production feed",
    )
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
            evaluate_kibot=args.evaluate_kibot,
        )
        print(json.dumps({key: result[key] for key in ("status", "funnel", "actionable_blocker")}, indent=2))
    except (ValueError, OSError, KeyError) as error:
        parser.exit(
            2, f"Model 2 stopped: {error}\nNo trade or rank should be inferred from incomplete evidence.\n"
        )


if __name__ == "__main__":
    main()
