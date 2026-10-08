"""Constrained ETF/core plus researched active implementation within Model 1.

All weights refer to the GROWTH sleeve. Treasury Floor assets are not holdings
available to this engine. No expected-return optimizer and no execution API
exist. Look-through exposures, not ETF wrapper labels, control concentration.
"""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd


def load_interface(path: Path, freeze_path: Path) -> dict:
    """Verify the contract's freeze identifier; never read optimizer internals."""
    interface = json.loads(path.read_text())
    freeze = json.loads(freeze_path.read_text())
    if (
        interface.get("schema_version") != 1
        or interface.get("freeze_identifier") != sha256(freeze_path.read_bytes()).hexdigest()
    ):
        raise ValueError("Model 1 interface is not tied to its freeze")
    for key in ("code_sha256", "evidence_bundle_sha256"):
        target = "model1_code_sha256" if key == "code_sha256" else key
        if interface[target] != freeze[key]:
            raise ValueError("interface/freeze evidence mismatch")
    if interface.get("wins_realized_pl_can_modify_budget") is not False:
        raise ValueError("WInS P/L cannot modify strategic capacity")
    # The contract cannot introduce a policy absent from the frozen evidence.
    published = {row["policy"]["name"]: row["policy"] for row in freeze["acceptable_policy_set"]}
    budget = interface["surplus_budget"]
    policies = budget["acceptable_policies"]
    if not policies or len({p["name"] for p in policies}) != len(policies):
        raise ValueError("interface must contain unique frozen acceptable policies")
    if any(published.get(p["name"]) != p for p in policies):
        raise ValueError("interface policy differs from the frozen evidence")
    if budget["reference_policy"] not in policies or budget["maximum_fraction"] != max(
        p["base_growth"] for p in policies
    ):
        raise ValueError("interface reference/maximum differs from frozen acceptable capacity")
    if budget["client_approved"] is not False:
        raise ValueError("research freeze cannot silently become client approval")
    return interface


def strategic_budget(
    interface: dict,
    wealth: float,
    full_floor_cost: float,
    locked_floor: float,
    month: int,
    *,
    policy_name: str | None = None,
    required_current_floor: float | None = None,
) -> dict:
    """Reproduce ONLY the published explainable contract, not optimization state.

    This implementation uses full-current matching even when a frozen research
    alternative is contribution-aware. A caller-supplied smaller reserve cannot
    establish its Model-1 provenance, so it cannot grant additional risk here.
    Known future contributions are not added to wealth.
    """
    if (
        not np.isfinite([wealth, full_floor_cost, locked_floor]).all()
        or wealth < 0
        or full_floor_cost <= 0
        or not 0 <= locked_floor <= min(wealth, full_floor_cost) + 1e-7
        or type(month) is not int
        or not 0 <= month <= 72
    ):
        raise ValueError("invalid current wealth/Floor state")
    contract = interface["surplus_budget"]
    reference = contract["reference_policy"]
    if reference is None:
        return {
            "maximum_growth_dollars": 0.0,
            "maximum_total_wealth_weight": 0.0,
            "status": "no feasible growth policy",
        }
    name = policy_name or reference["name"]
    matches = [p for p in contract["acceptable_policies"] if p["name"] == name]
    if len(matches) != 1:
        raise ValueError("requested strategy is outside frozen acceptable policies")
    p = matches[0]
    required = full_floor_cost if required_current_floor is None else required_current_floor
    if not np.isfinite(required) or not locked_floor - 1e-7 <= required <= full_floor_cost + 1e-7:
        raise ValueError("planning reserve cannot release locked claims")
    if required < full_floor_cost - 1e-7:
        raise ValueError(
            "full-current implementation cannot reduce its required Floor without Model-1 provenance"
        )
    risk = max(wealth - max(required, locked_floor), 0)
    x = p["base_growth"]
    if p["kind"] == "frame":
        x = max(p["base_growth"] - p["time_derisk"] * month / 72, 0) * min(
            risk / (p["risk_capacity_target"] * full_floor_cost), 1
        )
    if x > contract["maximum_fraction"] + 1e-12:
        raise ValueError("policy exceeds frozen maximum strategic fraction")
    dollars = x * risk
    return {
        "policy": name,
        "funding_rule": p["funding_rule"],
        "risk_capital_dollars": risk,
        "growth_fraction_of_risk_capital": x,
        "maximum_growth_dollars": dollars,
        "maximum_total_wealth_weight": dollars / wealth if wealth else 0,
        "client_approved": contract["client_approved"],
        "status": "research budget; no trading authorization",
    }


def check_dollar_budget(proposed_growth: float, budget: dict) -> None:
    """Never silently truncate an oversized portfolio or raise the strategic budget."""
    if (
        not np.isfinite(proposed_growth)
        or proposed_growth < 0
        or proposed_growth > budget["maximum_growth_dollars"] + 1e-7
    ):
        raise ValueError("candidate exceeds Model 1 strategic growth capacity")


def approved_research(decisions: pd.DataFrame) -> pd.DataFrame:
    """Approval needs a thesis, valuation, role and kill condition, not a high score."""
    required = {
        "ticker",
        "date",
        "team_decision",
        "fundamental_thesis",
        "valuation_thesis",
        "strategic_role",
        "thesis_break_condition",
        "reviewer",
        "evidence",
    }
    if not required.issubset(decisions):
        raise ValueError("research decision input missing required fields")
    if decisions.empty:
        return decisions
    ordered = decisions.assign(date=pd.to_datetime(decisions.date)).sort_values("date")
    if ordered.duplicated(["ticker", "date"]).any():
        raise ValueError("ambiguous same-date team decisions need one final record")
    latest = ordered.drop_duplicates("ticker", keep="last")
    approved = latest[latest.team_decision == "approved"].copy()
    fields = [
        "fundamental_thesis",
        "valuation_thesis",
        "strategic_role",
        "thesis_break_condition",
        "reviewer",
        "evidence",
    ]
    if (
        approved[fields].isna().any().any()
        or approved[fields].astype(str).apply(lambda col: col.str.strip().eq("")).any().any()
    ):
        raise ValueError("an approved active position needs documented research and a kill condition")
    return approved


def validate_etf_inputs(holdings: pd.DataFrame, metadata: pd.DataFrame, as_of: str) -> None:
    """Issuer dates and complete look-through weights prevent fabricated diversification."""
    needed = {"etf", "ticker", "issuer_id", "weight", "sector", "theme", "as_of", "published_at", "source"}
    meta_needed = {"ticker", "expense_ratio", "as_of", "published_at", "source"}
    if not needed.issubset(holdings) or not meta_needed.issubset(metadata):
        raise ValueError("ETF issuer holdings/metadata input fields missing")
    if holdings[list(needed)].isna().any().any() or metadata[list(meta_needed)].isna().any().any():
        raise ValueError("ETF source metadata cannot be missing")
    for table in (holdings, metadata):
        if (pd.to_datetime(table.as_of) > pd.Timestamp(as_of)).any() or (
            pd.to_datetime(table.published_at) > pd.Timestamp(as_of)
        ).any():
            raise ValueError("future ETF holdings cannot inform the candidate")
        if (pd.to_datetime(table.published_at) < pd.to_datetime(table.as_of)).any():
            raise ValueError("ETF publication cannot precede its holdings observation")
    # Forty-five days is a provisional freshness guard, not a case fact. An
    # obsolete index portfolio cannot certify today's sector/issuer exposures.
    if ((pd.Timestamp(as_of) - pd.to_datetime(holdings.as_of)).dt.days > 45).any():
        raise ValueError("ETF holdings stale beyond provisional 45-day guard")
    if holdings.duplicated(["etf", "ticker"]).any() or metadata.ticker.duplicated().any():
        raise ValueError("ETF inputs must contain one explicit dated snapshot")
    if (
        not np.isfinite(holdings.weight).all()
        or (holdings.weight < 0).any()
        or not np.allclose(holdings.groupby("etf").weight.sum(), 1, rtol=0, atol=1e-6)
    ):
        raise ValueError("complete ETF look-through weights must sum to one")
    if not np.isfinite(metadata.expense_ratio).all() or not metadata.expense_ratio.between(0, 0.05).all():
        raise ValueError("expense ratios are decimal annual fractions")


def issuer_key(value: str) -> str:
    """Canonical SEC CIK padding prevents share classes evading an issuer cap."""
    text = str(value).strip()
    if not text or text == "nan":
        raise ValueError("issuer identifier unavailable")
    return text.zfill(10) if text.isdecimal() else text


def lookthrough(
    weights: dict[str, float], core: str, holdings: pd.DataFrame, active_metadata: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate active positions and ETF exposure to the same economic name."""
    rows = []
    core_rows = holdings[holdings.etf == core]
    if core_rows.empty:
        raise ValueError("core ETF look-through unavailable")
    for row in core_rows.itertuples():
        rows.append(
            {
                "ticker": row.ticker,
                "issuer_id": issuer_key(row.issuer_id),
                "weight": weights[core] * row.weight,
                "sector": row.sector,
                "theme": row.theme,
            }
        )
    meta = active_metadata.set_index("ticker")
    for ticker, weight in weights.items():
        if ticker == core:
            continue
        if ticker not in meta.index:
            raise ValueError("active sector/theme metadata unavailable")
        rows.append(
            {
                "ticker": ticker,
                "issuer_id": issuer_key(meta.loc[ticker, "issuer_id"]),
                "weight": weight,
                "sector": meta.loc[ticker, "sector"],
                "theme": meta.loc[ticker, "theme"],
            }
        )
    table = pd.DataFrame(rows)
    # A ticker cannot receive inconsistent sector labels to hide concentration.
    if (
        table.groupby("issuer_id").sector.nunique().max() > 1
        or table.groupby("issuer_id").theme.nunique().max() > 1
    ):
        raise ValueError("inconsistent ETF/active classification")
    # Different listed share classes belong to one economic issuer. Splitting
    # Alphabet into two tickers must not manufacture diversification credit.
    return table.groupby(["issuer_id", "sector", "theme"], as_index=False).agg(
        weight=("weight", "sum"), ticker=("ticker", lambda names: ",".join(sorted(set(names))))
    )


def overlap_fraction(
    core: str, active_tickers: list[str], holdings: pd.DataFrame, active_metadata: pd.DataFrame | None = None
) -> float:
    """Share of the ETF's issuer exposure already represented by active names."""
    selected = holdings[holdings.etf == core]
    if selected.empty:
        raise ValueError("ETF overlap cannot be inferred without holdings")
    if active_metadata is None:
        issuers = set(selected.loc[selected.ticker.isin(active_tickers), "issuer_id"].map(issuer_key))
    else:
        issuers = set(
            active_metadata.loc[active_metadata.ticker.isin(active_tickers), "issuer_id"].map(issuer_key)
        )
    return float(selected[selected.issuer_id.map(issuer_key).isin(issuers)].weight.sum())


def portfolio_constraints(
    weights: dict[str, float], core: str, look: pd.DataFrame, settings: dict, overlap: float
) -> dict:
    """Every cap is explicit provisional team policy and uses growth-sleeve units."""
    array = np.asarray(list(weights.values()))
    if (
        not len(array)
        or not np.isfinite(array).all()
        or (array < 0).any()
        or not np.isclose(array.sum(), 1, rtol=0, atol=1e-10)
    ):
        raise ValueError("portfolio weights must be finite nonnegative and sum to one")
    # Relative tolerance would admit unallocated/leverage drift despite the
    # absolute reconciliation limits above. Overlap is a nonnegative share of
    # the fund, never a credit that can offset a concentration breach.
    if not np.isfinite(overlap) or not 0 <= overlap <= 1:
        raise ValueError("ETF overlap must be a finite fraction between zero and one")
    active = 1 - weights[core]
    if (
        not np.isfinite(look.weight).all()
        or (look.weight < 0).any()
        or not np.isclose(look.weight.sum(), 1, rtol=0, atol=1e-6)
    ):
        raise ValueError("look-through exposures must reconcile to the whole growth sleeve")
    count = sum(t != core and w > 0 for t, w in weights.items())
    sectors, themes = look.groupby("sector").weight.sum(), look.groupby("theme").weight.sum()
    hhi = float(np.sum(look.weight**2))
    checks = {
        "active_sleeve": active <= settings["maximum_active_fraction"] + 1e-10,
        "individual_lookthrough": look.weight.max() <= settings["maximum_name_fraction"] + 1e-10,
        "sector": sectors.max() <= settings["maximum_sector_fraction"] + 1e-10,
        "theme": themes.max() <= settings["maximum_theme_fraction"] + 1e-10,
        "overlap": overlap <= settings["maximum_overlap_fraction"] + 1e-10,
        "active_count": count == 0
        or settings["minimum_active_names"] <= count <= settings["maximum_active_names"],
        "concentration": hhi <= settings["maximum_hhi"] + 1e-10,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "active_fraction": active,
        "active_names": count,
        "sector_exposure": sectors.to_dict(),
        "theme_exposure": themes.to_dict(),
        "lookthrough_hhi": hhi,
        "effective_names": 1 / hhi,
        "maximum_name": float(look.weight.max()),
        "overlap_fraction": overlap,
        "marginal_hhi_contributions": dict(zip(look.ticker, look.weight**2, strict=True)),
    }


def constrained_weights(
    core: str, active: list[str], core_fraction: float, settings: dict
) -> dict[str, float]:
    """Equal active allocations avoid fragile estimation of expected stock returns."""
    if len(set(active)) != len(active) or core in active or not 0 <= core_fraction <= 1:
        raise ValueError("duplicated names or invalid core fraction")
    if not active:
        if core_fraction != 1:
            raise ValueError("unresearched active allocation cannot be silently assigned")
        return {core: 1.0}
    if not settings["minimum_active_names"] <= len(active) <= settings["maximum_active_names"]:
        raise ValueError("active-name count outside research constraint")
    weight = (1 - core_fraction) / len(active)
    if (
        1 - core_fraction > settings["maximum_active_fraction"] + 1e-10
        or weight > settings["maximum_name_fraction"] + 1e-10
    ):
        raise ValueError("active sleeve or individual allocation exceeds its cap")
    return {core: core_fraction, **dict.fromkeys(active, weight)}


def joint_risk(
    weights: dict[str, float],
    prices: pd.DataFrame,
    benchmark: str,
    minimum_observations: int = 252,
    *,
    as_of: str | None = None,
) -> dict:
    """Common-date total returns: covariance, beta, drawdown and risk contributions.

    Missing benchmark trading dates fail; pct_change never forward-fills a
    missing price. A daily constant-weight history is an analytical risk proxy,
    not a costless trading backtest or a prediction of future loss.
    """
    tickers = list(weights)
    wanted = list(dict.fromkeys([*tickers, benchmark]))
    panel = prices[prices.ticker.isin(wanted)].pivot(index="date", columns="ticker", values="adjusted_close")
    if any(t not in panel for t in wanted):
        raise ValueError("joint portfolio price history unavailable")
    start = max(panel[t].first_valid_index() for t in wanted)
    reference_dates = panel.loc[start:].index[panel.loc[start:, benchmark].notna()]
    panel = panel.loc[reference_dates, wanted].tail(757)
    if as_of is not None and (pd.Timestamp(as_of) - panel.index[-1]).days > 7:
        raise ValueError("joint risk history stale beyond provisional seven-day guard")
    if panel.isna().any().any() or len(panel) - 1 < minimum_observations:
        raise ValueError("complete aligned portfolio history required; no forward fill")
    if np.max(np.diff(panel.index.values).astype("timedelta64[D]").astype(int)) > 7:
        raise ValueError("large gap in market risk history")
    returns = panel.pct_change(fill_method=None).iloc[1:]
    asset = returns[tickers]
    if (asset.std(ddof=1) <= 0).any():
        raise ValueError("degenerate individual price history cannot certify risk")
    covariance = asset.cov().to_numpy() * 252
    w = np.array([weights[t] for t in tickers])
    portfolio = asset.to_numpy() @ w
    variance = float(w @ covariance @ w)
    index = np.r_[1.0, np.cumprod(1 + portfolio)]
    benchmark_returns = returns[benchmark].to_numpy()
    benchmark_index = np.r_[1.0, np.cumprod(1 + benchmark_returns)]
    benchmark_variance = float(np.var(benchmark_returns, ddof=1))
    if variance <= 0 or benchmark_variance <= 0:
        raise ValueError("degenerate risk covariance")
    return {
        "observations": len(returns),
        "date_range": [str(returns.index[0].date()), str(returns.index[-1].date())],
        "annual_volatility": float(np.sqrt(variance)),
        "benchmark_annual_volatility": float(np.std(benchmark_returns, ddof=1) * np.sqrt(252)),
        "max_drawdown": float(np.max(1 - index / np.maximum.accumulate(index))),
        "benchmark_max_drawdown": float(np.max(1 - benchmark_index / np.maximum.accumulate(benchmark_index))),
        "beta": float(np.cov(portfolio, benchmark_returns, ddof=1)[0, 1] / benchmark_variance),
        "covariance": covariance.tolist(),
        "correlation": asset.corr().to_numpy().tolist(),
        "tickers": tickers,
        "variance_contributions": dict(zip(tickers, w * (covariance @ w) / variance, strict=True)),
        "downside_volatility": float(np.sqrt(np.mean(np.minimum(portfolio, 0) ** 2)) * np.sqrt(252)),
        "meaning": "daily constant-weight historical risk proxy; no expected-return optimization or performance claim",
    }


def model1_risk_check(risk: dict, interface: dict, tolerance: float = 0.10) -> dict:
    """Compare common-window risk AND frozen absolute risk; never raise capacity."""
    reference = interface["growth_risk_reference"]
    if not np.isfinite(tolerance) or not 0 <= tolerance <= reference.get("material_risk_tolerance", 0.10):
        raise ValueError("risk diagnostic tolerance cannot exceed frozen interface")
    vol_limit = min(reference["historical_annual_simple_volatility"], risk["benchmark_annual_volatility"]) * (
        1 + tolerance
    )
    dd_limit = min(reference["historical_max_drawdown"], risk["benchmark_max_drawdown"]) * (1 + tolerance)
    checks = {
        "volatility": risk["annual_volatility"] <= vol_limit,
        "drawdown": risk["max_drawdown"] <= dd_limit,
        "beta": risk["beta"] <= 1 + tolerance,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "volatility_limit": vol_limit,
        "drawdown_limit": dd_limit,
        "beta_limit": 1 + tolerance,
        "action_on_failure": "reduce active sleeve/concentration or diversify core; strategic budget never increased",
        "limitation": "historical sample/sampling-frequency differences; no proof of future safety",
    }


def portfolio_candidates(
    approved: pd.DataFrame,
    holdings: pd.DataFrame,
    metadata: pd.DataFrame,
    prices: pd.DataFrame,
    interface: dict,
    settings: dict,
    benchmark: str,
    as_of: str,
) -> list[dict]:
    """Try disciplined core ranges, then 100% core if active risk is excessive.

    Failed candidates stay visible. A larger core may solve implementation risk
    but cannot cure missing issuer holdings, research or price evidence.
    """
    validate_etf_inputs(holdings, metadata, as_of)
    active = approved.ticker.tolist()
    fractions = settings["core_fractions"] + [1.0] if active else [1.0]
    output = []
    for core in settings["core_tickers"]:
        if core not in metadata.ticker.values:
            output.append({"core": core, "status": "issuer metadata unavailable"})
            continue
        for fraction in sorted(set(fractions)):
            selected = active if fraction < 1 else []
            try:
                weights = constrained_weights(core, selected, fraction, settings)
                look = lookthrough(weights, core, holdings, approved)
                limits = portfolio_constraints(
                    weights, core, look, settings, overlap_fraction(core, selected, holdings, approved)
                )
                risk = joint_risk(
                    weights, prices, benchmark, settings["minimum_risk_observations"], as_of=as_of
                )
                consistency = model1_risk_check(risk, interface, settings["maximum_risk_increase"])
                core_prices = prices[prices.ticker == core].tail(60)
                liquidity = (
                    float((core_prices.close * core_prices.volume).median())
                    if {"close", "volume"}.issubset(core_prices)
                    else None
                )
                output.append(
                    {
                        "core": core,
                        "core_fraction": fraction,
                        "weights": weights,
                        "constraints": limits,
                        "risk": risk,
                        "model1_consistency": consistency,
                        "expense_ratio_core": float(metadata.set_index("ticker").loc[core, "expense_ratio"]),
                        "median_daily_dollar_volume_60": liquidity,
                        "dollar_sizing": "requires actual current wealth/Floor state via strategic_budget; weights are growth-sleeve fractions",
                        "status": "research implementation candidate"
                        if limits["passed"] and consistency["passed"]
                        else "rejected implementation; constraints/risk exceeded",
                        "execution_authorized": False,
                    }
                )
            except ValueError as error:
                output.append(
                    {
                        "core": core,
                        "core_fraction": fraction,
                        "status": "not constructible",
                        "reason": str(error),
                    }
                )
    return output
