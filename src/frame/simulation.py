"""The monthly state -> policy -> allocation -> market -> state loop for Model 1."""

from dataclasses import dataclass

import numpy as np

from frame.case import CONTRIBUTIONS, MONTHS_TO_RESERVE, OBLIGATIONS, SPONSOR_MONTH, contribution_at
from frame.floor import (
    COVERAGE_INCREMENT,
    MONEY_TOLERANCE,
    Array,
    discount_factors,
    matched_payments,
    matching_pv,
    money_ge,
    rebalance_with_costs,
    risk_capital,
)
from frame.market import MarketPaths
from frame.policy import Policy, desired_growth


@dataclass(frozen=True)
class State:
    """Equity, sellable safe assets, locked nominal coverage, and observed curve."""

    growth: Array
    safe_assets: Array
    coverage: Array
    curve: Array
    month: int


@dataclass(frozen=True)
class Outcome:
    """Before-payment 2033 accounting, plus optional decision-date evidence."""

    wealth: Array
    reserve: Array
    surplus: Array
    funded: np.ndarray
    final_coverage: Array
    shortfall: Array
    average_growth: Array
    final_transfer: Array
    sponsor_state: State | None = None
    trace: dict[str, Array] | None = None
    total_costs: Array | None = None
    gross_turnover: Array | None = None
    excluded_probability: float = 0.0  # Unpriced opening-state mass, conservatively bounded separately.


def simulate(
    policy: Policy, market: MarketPaths, *, initial: State | None = None, record: bool = False
) -> Outcome:
    """Six years of monthly returns; the last move is December 2032.

    Opening $300k is already deposited. The $150k enters at month 12 exactly
    once, before the January 2028 return. No 2033 return occurs before payment.
    At the deadline, liquidate liquid assets as needed to COMPLETE the ladder.
    Success means nominal c=1 after that transfer, under ideal matching/execution
    assumptions, rather than pretending still-risky W>=L is itself protection.
    """
    paths, months = market.returns.shape
    if initial is None:
        if market.start_month != 0:
            raise ValueError("conditional continuation requires an initial state")
        growth = np.zeros(paths)
        cash = np.full(paths, CONTRIBUTIONS[0].amount)
        coverage = np.zeros(paths)
    else:
        if initial.month != market.start_month or not np.allclose(
            initial.curve, market.curves[:, 0], rtol=0, atol=1e-12
        ):
            raise ValueError("conditional state and starting market curve disagree")
        growth, cash, coverage = [
            np.broadcast_to(np.asarray(value, dtype=float), (paths,)).copy()
            for value in (initial.growth, initial.safe_assets, initial.coverage)
        ]
        if (
            not all(np.isfinite(x).all() for x in (growth, cash, coverage))
            or np.any(growth < 0)
            or np.any(cash < 0)
            or np.any((coverage < 0) | (coverage > 1))
        ):
            raise ValueError("invalid conditional state")
        matched_payments(coverage)
    exposure_sum = np.zeros(paths)
    total_costs, gross_turnover = np.zeros(paths), np.zeros(paths)
    sponsor = None
    trace = (
        {
            name: []
            for name in (
                "wealth",
                "growth",
                "safe_assets",
                "coverage",
                "floor_value",
                "liability_pv",
                "cost",
                "rebalanced",
                "risk_capital",
                "projected_funding_ratio",
                "nominal_matched_dollars",
                "floor_cost",
                "market_value_funded_ratio",
                "planning_risk_capital",
                "economically_required_floor",
            )
        }
        if record
        else None
    )
    for offset in range(months):
        month = market.start_month + offset
        # Opening wealth is bank cash, not a pre-existing Treasury holding.
        old_safe = np.zeros(paths) if initial is None and month == 0 else cash.copy()
        deposit = contribution_at(month)
        cash += deposit
        pv = market.floor_pv[:, offset] if market.floor_pv is not None else market.pv[:, offset]
        wealth = growth + cash + coverage * pv
        future = (
            contribution_at(12)
            * discount_factors(market.curves[:, offset], np.array([(12 - month) / 12]))[..., 0]
            if month < 12
            else 0
        )
        # A known inflow can reduce the TEAM planning reserve, but NEVER the
        # actual holdings or the cost of all liabilities. The chance constraint
        # must test the resulting equity/rate risk until that inflow is received.
        required_floor = (
            np.maximum(coverage * pv, pv - future) if policy.funding_rule == "contribution_aware" else pv
        )
        # Snapshot BEFORE the scheduled 2031 decision. A continuation then
        # executes that decision exactly once, including its transaction costs.
        if month == SPONSOR_MONTH:
            sponsor = State(
                growth.copy(), cash.copy(), coverage.copy(), market.curves[:, offset].copy(), month
            )
        decision = month % policy.rebalance_months == 0 or deposit != 0
        fee = np.zeros(paths)
        if decision:
            target = desired_growth(policy, wealth, pv, coverage, month, required_floor=required_floor)
            allocation, fee, traded = rebalance_with_costs(
                wealth,
                coverage,
                pv,
                target,
                growth,
                old_safe,
                policy.transaction_cost_bps,
                required_floor=required_floor,
                floor_price_buffer_bps=policy.floor_price_buffer_bps,
            )
            growth, cash, coverage = allocation.growth, allocation.safe_assets, allocation.coverage
            total_costs += fee
            gross_turnover += traded
            wealth = growth + cash + coverage * pv
        exposure_sum += np.divide(growth, wealth, out=np.zeros(paths), where=wealth > 0)
        if trace is not None:
            # Planning information is reported separately: the future $150k
            # has a curve-valued PV, but is NEVER booked as wealth or coverage.
            for name, value in zip(
                trace,
                (
                    wealth,
                    growth,
                    cash,
                    coverage,
                    coverage * pv,
                    market.pv[:, offset],
                    fee,
                    np.full(paths, decision),
                    risk_capital(wealth, pv),
                    (wealth + future) / pv,
                    coverage * -sum(flow.amount for flow in OBLIGATIONS),
                    pv,
                    coverage * pv / market.pv[:, offset],
                    risk_capital(wealth, np.maximum(required_floor, coverage * pv)),
                    np.maximum(required_floor, coverage * pv),
                ),
                strict=True,
            ):
                trace[name].append(value.copy())
        # Market -> new state. Treasury claims reprice at next month's curve;
        # coverage is unchanged. There are no operating payments before 2033.
        growth = growth * (1 + market.returns[:, offset])
        cash = cash * market.safe_gross[:, offset]
        if not np.isfinite(growth).all() or not np.isfinite(cash).all():
            raise ValueError("nonfinite sleeve value after market transition")
    reserve = market.floor_pv[:, -1] if market.floor_pv is not None else market.pv[:, -1]
    wealth = growth + cash + coverage * reserve
    # An actual modeled transfer buys the missing matched claims. Treasury
    # cash flows must be deliverable at fitted prices; real execution is unvalidated.
    missing = (1 - coverage) * reserve
    rate = policy.transaction_cost_bps / 10000
    extra = policy.floor_price_buffer_bps / 10000
    # Safe assets mature into cash at the deadline. Spend that cash first;
    # equity sales and matching-claim purchases both incur the stated cost.
    affordable = (cash + (1 - rate) * growth) / (1 + rate + extra)
    units = np.floor((affordable + MONEY_TOLERANCE) / (reserve * COVERAGE_INCREMENT))
    purchase = np.minimum(units * reserve * COVERAGE_INCREMENT, missing)
    equity_sale = np.maximum((1 + rate + extra) * purchase - cash, 0) / (1 - rate)
    final_fee = rate * (purchase + equity_sale) + extra * purchase
    wealth -= final_fee
    total_costs += final_fee
    gross_turnover += purchase + equity_sale
    final_coverage = np.minimum(1.0, coverage + purchase / reserve)
    funded = money_ge(purchase, missing)
    final_coverage = np.where(funded, 1.0, final_coverage)
    # Capital needed to finish, rather than the full price of an unbought
    # $100-face rung when available cash is only one cent short.
    shortfall = np.maximum((1 + rate + extra) * missing - cash - (1 - rate) * growth, 0)
    surplus = np.maximum(wealth - reserve, 0)
    payment = -OBLIGATIONS[0].amount
    # Independently value the nine future claims; do not merely subtract $50k
    # from a possibly incorrect ten-payment PV and call that validation.
    after_reserve = matching_pv(
        market.curves[:, -1], MONTHS_TO_RESERVE, market.maturity_leads, after_payment=True
    )
    after_surplus = np.maximum((wealth - payment) - after_reserve, 0)
    if not np.allclose(surplus, after_surplus, rtol=0, atol=MONEY_TOLERANCE):
        raise ValueError("pre/post-payment surplus reconciliation failed")
    if not np.isfinite(wealth).all() or np.any(wealth < 0) or np.any(surplus[~funded] > MONEY_TOLERANCE):
        raise ValueError("invalid terminal accounting")
    if trace is not None:
        trace = {key: np.column_stack(values) for key, values in trace.items()}
    return Outcome(
        wealth,
        reserve,
        surplus,
        funded,
        final_coverage,
        shortfall,
        exposure_sum / months,
        purchase,
        sponsor,
        trace,
        total_costs,
        gross_turnover,
        market.excluded_opening_probability,
    )
