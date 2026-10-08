"""Relative valuation and reverse equity DCF: expectations, not precise price targets.

Reported CFO minus capex is an EQUITY cash-flow proxy. It is not FCFF and is
never discounted as enterprise cash flow or adjusted for net debt twice. The
equity DCF assumes no incremental net borrowing and an explicit cost of equity;
working capital, stock compensation dilution and reinvestment require research.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq


@dataclass(frozen=True)
class DCFInputs:
    """Dollar equity capitalization and an explicit sustainable FCF-to-equity margin."""

    revenue: float
    equity_value: float
    fcf_margin: float
    years: int = 10

    def __post_init__(self) -> None:
        if (
            not np.isfinite([self.revenue, self.equity_value, self.fcf_margin]).all()
            or self.revenue <= 0
            or self.equity_value <= 0
            or not 0 < self.fcf_margin < 1
            or type(self.years) is not int
            or not 2 <= self.years <= 30
        ):
            raise ValueError("reverse DCF needs positive revenue/equity and a sustainable positive margin")


def equity_dcf(
    inputs: DCFInputs, growth: float, margin: float, discount_rate: float, terminal_growth: float
) -> float:
    """End-of-year explicit cash flows plus a Gordon terminal EQUITY value.

    Constant growth and margin are visible research simplifications. The
    terminal rate must be below the cost of equity; no near-zero denominator
    is allowed to manufacture a compelling thesis.
    """
    if (
        not np.isfinite([growth, margin, discount_rate, terminal_growth]).all()
        or growth <= -1
        or not 0 < margin < 1
        or discount_rate <= 0
        or terminal_growth <= -1
        or discount_rate - terminal_growth < 0.01
    ):
        raise ValueError("invalid DCF growth/margin or terminal-rate boundary")
    years = np.arange(1, inputs.years + 1)
    cash = inputs.revenue * (1 + growth) ** years * margin
    terminal = cash[-1] * (1 + terminal_growth) / (discount_rate - terminal_growth)
    result = float(
        np.sum(cash / (1 + discount_rate) ** years) + terminal / (1 + discount_rate) ** inputs.years
    )
    if not np.isfinite(result) or result <= 0:
        raise ValueError("nonfinite equity cash-flow value")
    return result


def reverse_dcf(
    inputs: DCFInputs, discount_rate: float, terminal_growth: float, team_growth: float | None = None
) -> dict:
    """Solve market-implied growth and optional implied margin; reconcile the price.

    A value outside the declared root interval is an unresolved expectation,
    never a clipped growth estimate. Team growth is an explicit provisional
    scenario until supported and approved by the research memo.
    """
    lower, upper = -0.50, 0.80

    def function(growth: float) -> float:
        """Root residual in dollars; solving does not invent a team forecast."""
        return (
            equity_dcf(inputs, growth, inputs.fcf_margin, discount_rate, terminal_growth)
            - inputs.equity_value
        )

    if function(lower) * function(upper) > 0:
        return {
            "status": "no root in declared range",
            "growth_bounds": [lower, upper],
            "discount_rate": discount_rate,
            "terminal_growth": terminal_growth,
        }
    implied = float(brentq(function, lower, upper, xtol=1e-12))
    reconciled = equity_dcf(inputs, implied, inputs.fcf_margin, discount_rate, terminal_growth)
    result = {
        "status": "expectations diagnostic; human review required",
        "basis": "equity FCF proxy, zero net new borrowing",
        "implied_annual_revenue_growth": implied,
        "assumed_sustainable_equity_fcf_margin": inputs.fcf_margin,
        "discount_rate": discount_rate,
        "terminal_growth": terminal_growth,
        "reconciled_equity_value": reconciled,
        "relative_reconciliation_error": (reconciled / inputs.equity_value - 1),
        "team_evidence_based_expectation": None,
        "variant_perception": None,
    }
    if team_growth is not None:
        unit_value = equity_dcf(inputs, team_growth, 0.10, discount_rate, terminal_growth) / 0.10
        margin = inputs.equity_value / unit_value
        result.update(
            illustrative_growth_scenario=team_growth,
            implied_margin_at_illustrative_growth=margin,
            margin_arithmetically_feasible=0 < margin < 1,
        )
    return result


def valuation_sensitivities(inputs: DCFInputs, settings: dict) -> dict:
    """Sensitivity ranges identify what price requires under explicit assumptions."""
    reverse, scenarios = [], []
    for discount in settings["discount_rates"]:
        for terminal in settings["terminal_growth"]:
            reverse.append(reverse_dcf(inputs, discount, terminal, settings["growth_cases"][1]))
            for growth in settings["growth_cases"]:
                for margin in (
                    inputs.fcf_margin * 0.80,
                    inputs.fcf_margin,
                    min(inputs.fcf_margin * 1.20, 0.95),
                ):
                    value = equity_dcf(inputs, growth, margin, discount, terminal)
                    scenarios.append(
                        {
                            "discount_rate": discount,
                            "terminal_growth": terminal,
                            "growth": growth,
                            "margin": margin,
                            "equity_value": value,
                            "price_implied_gap": value / inputs.equity_value - 1,
                        }
                    )
    return {
        "reverse_expectations": reverse,
        "scenario_table": scenarios,
        "named_cases": {
            "conservative": {
                "growth": min(settings["growth_cases"]),
                "margin": inputs.fcf_margin * 0.8,
                "discount_rate": max(settings["discount_rates"]),
                "terminal_growth": min(settings["terminal_growth"]),
                "equity_value": equity_dcf(
                    inputs,
                    min(settings["growth_cases"]),
                    inputs.fcf_margin * 0.8,
                    max(settings["discount_rates"]),
                    min(settings["terminal_growth"]),
                ),
            },
            "base_researched_case": None,
            "favorable": {
                "growth": max(settings["growth_cases"]),
                "margin": min(inputs.fcf_margin * 1.2, 0.95),
                "discount_rate": min(settings["discount_rates"]),
                "terminal_growth": max(settings["terminal_growth"]),
                "equity_value": equity_dcf(
                    inputs,
                    max(settings["growth_cases"]),
                    min(inputs.fcf_margin * 1.2, 0.95),
                    min(settings["discount_rates"]),
                    max(settings["terminal_growth"]),
                ),
            },
        },
        "scenario_equity_value_range": [
            min(r["equity_value"] for r in scenarios),
            max(r["equity_value"] for r in scenarios),
        ],
        "assumption_status": "provisional research sensitivities, not team forecasts or intrinsic-value facts",
        "limitations": [
            "CFO-capex includes accounting interest; use cost of equity, not WACC",
            "no net new borrowing; stock-compensation dilution not deducted automatically",
            "sustainable margins and incremental reinvestment require filing research",
        ],
    }


def relative_valuation(screen: pd.DataFrame, ticker: str, minimum_peers: int = 8) -> dict:
    """Compare price paid with matched economic peers, without calling low multiples cheap."""
    row = screen.loc[screen.ticker == ticker].iloc[0]
    peers = screen[(screen.sector == row.sector) & screen.rank_eligible]
    metrics = {}
    for name in ("fcf_yield", "earnings_yield", "ebit_to_ev"):
        values = peers["raw_" + name].dropna()
        metrics[name] = {
            "company": None if pd.isna(row["raw_" + name]) else float(row["raw_" + name]),
            "sector_median": float(values.median()) if len(values) >= minimum_peers else None,
            "valid_peers": len(values),
        }
    return {
        "sector": row.sector,
        "metrics": metrics,
        "meaning": "quality and accounting comparability must justify premiums; no automatic bargain conclusion",
    }


def research_memo(
    company: dict, valuation: dict | None, portfolio_role: str = "active growth candidate"
) -> dict:
    """An evidence-rich human template; quantitative scores never write the thesis."""
    fields = (
        "business_model",
        "competitive_advantage",
        "team_evidence_based_expectation",
        "variant_perception",
        "bear_case",
        "largest_risks",
        "thesis_break_conditions",
        "portfolio_interaction",
        "unresolved_questions",
    )
    return {
        "ticker": company["ticker"],
        "company": company["company"],
        "strategic_role": portfolio_role,
        "as_of": company["as_of"],
        "status": "UNREVIEWED; no investment conclusion or trade authorization",
        "quality_and_growth_evidence": {
            k: {"value": v.value, "status": v.status, "reason": v.reason}
            for k, v in company["metrics"].items()
        },
        "valuation_evidence": valuation,
        **{field: None for field in fields},
        "review_required": [
            "filing citations for every thesis claim",
            "sustainable reinvestment and dilution",
            "team expectation differs from market implication for a documented reason",
            "explicit role and kill condition; official WInS eligibility before execution",
        ],
    }
