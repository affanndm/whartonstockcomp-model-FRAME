"""Fitted Treasury discounting and proportional, irreversible liability matching."""

from dataclasses import dataclass
from datetime import date
from functools import lru_cache

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pandas.tseries.holiday import USFederalHolidayCalendar
from scipy.optimize import linprog

from frame.case import OBLIGATIONS, OPENING_DATE, liability_maturities

Array = NDArray[np.float64]
MONEY_TOLERANCE = 1e-7  # Floating-point accounting roundoff, in dollars.
MONEY_RELATIVE_TOLERANCE = 1e-12  # At $1 million this is one millionth of a dollar.
FACE_INCREMENT = 100.0  # Principal STRIPS order/face increment, TreasuryDirect.
COVERAGE_INCREMENT = FACE_INCREMENT / -OBLIGATIONS[0].amount


def money_ge(assets: Array, requirement: Array) -> Array:
    """One comparison convention: rounding noise passes; a one-cent deficit fails.

    Full precision is retained in calculations. This tolerance is exclusively
    for economically identical dollar balances, never a funding-risk buffer.
    """
    assets, requirement = np.broadcast_arrays(assets, requirement)
    if not np.isfinite(assets).all() or not np.isfinite(requirement).all():
        raise ValueError("nonfinite money comparison")
    tolerance = MONEY_TOLERANCE + MONEY_RELATIVE_TOLERANCE * np.maximum(abs(assets), abs(requirement))
    return assets >= requirement - tolerance


def risk_capital(wealth: Array, floor_cost: Array) -> Array:
    """Actual wealth above the cost of fully matching ALL unpaid operating bills.

    This deliberately uses full current matching cost, even if coverage is
    incomplete. Future contributions are planning information, not assets.
    An underfunded portfolio therefore has zero current equity risk capacity.
    """
    return np.maximum(np.asarray(wealth) - floor_cost, 0)


@lru_cache(maxsize=4096)
def treasury_payment_date(day: pd.Timestamp) -> pd.Timestamp:
    """Following Federal Reserve BANK business day, without additional interest.

    Reserve Banks remain open on the Friday preceding a Saturday fixed-date
    holiday; remove those federal-government Friday observations. The Board's
    office calendar is not the Treasury payment calendar.
    """
    holidays = set(
        USFederalHolidayCalendar().holidays(day - pd.Timedelta(days=7), day + pd.Timedelta(days=14))
    )
    for year in (day.year - 1, day.year, day.year + 1):
        for month, number in ((1, 1), (6, 19), (7, 4), (11, 11), (12, 25)):
            actual = pd.Timestamp(year, month, number)
            if actual.weekday() == 5:
                holidays.discard(actual - pd.Timedelta(days=1))
    while day.weekday() >= 5 or day in holidays:
        day += pd.Timedelta(days=1)
    return day


def strip_ladder(securities: pd.DataFrame) -> list[dict]:
    """Match each bill using dated principal OR interest STRIPS of issued Treasuries.

    Parent eligibility and cash-flow dates are observed auction facts. Principal
    CUSIPs are used when published; interest-component identifiers/dealer quotes
    are not invented. A $100 order increment is a conservative team execution
    convention (interest components can legally trade in finer amounts). Select
    a maturity at least seven calendar days before the bill, then hold locked
    bridge cash at zero interest. This eliminates required reinvestment and
    avoids December 31 weekend/holiday delivery risk.
    """
    candidates = []
    for row in securities[securities.strippable == "Yes"].itertuples():
        minimum = getattr(row, "min_strip_amt", np.nan)
        # This auction field is the minimum PARENT par needed to strip, not an
        # observed retail interest-STRIP order size. Principal face is parent par.
        # Missing metadata cannot certify a principal position's denomination.
        if np.isfinite(minimum) and minimum > 0 and money_ge(FACE_INCREMENT, minimum):
            candidates.append(
                (
                    treasury_payment_date(row.maturity_date),
                    row.maturity_date,
                    "principal",
                    row.cusip,
                    row.corpus_cusip,
                    float(minimum),
                )
            )
        for k in range(1, 80):
            day = row.maturity_date - pd.DateOffset(months=6 * k)
            if row.maturity_date.is_month_end:
                day += pd.offsets.MonthEnd(0)  # September 30 bonds pay March 31.
            if day < row.issue_date:
                break
            candidates.append((treasury_payment_date(day), day, "interest", row.cusip, None, None))
    result = []
    for flow in OBLIGATIONS:
        due = pd.Timestamp(flow.date)
        eligible = [
            item
            for item in candidates
            if due - pd.Timedelta(days=366) <= item[0] <= due - pd.Timedelta(days=7)
        ]
        if not eligible:
            raise ValueError(f"no confirmed strippable cash-flow date before {due.date()}")
        payment, day, kind, parent, identifier, minimum = max(
            eligible, key=lambda item: (item[0], item[2] == "principal")
        )
        result.append(
            {
                "due_date": str(due.date()),
                "strip_maturity": str(day.date()),
                "component_type": kind,
                "parent_cusip": parent,
                "strip_cusip": identifier,
                "face_dollars": -flow.amount,
                "face_increment": FACE_INCREMENT,
                "cash_payment_date": str(payment.date()),
                "cash_bridge_days": (due - payment).days,
                "observed_minimum_parent_strip_par": minimum,
                "denomination_status": "observed parent minimum checked; $100 team position increment"
                if kind == "principal"
                else "research interest component; dealer denomination unverified",
            }
        )
    return result


def coupon_matching_check(securities: pd.DataFrame, yields: Array, valuation_date: date) -> dict:
    """Validation-only cash-flow LP using actual issued Treasury coupons/principal.

    Prices are GSW fair values of all future cash flows, not auction prices or
    executable secondary quotes. Coupons accumulate in zero-interest cash:
    future reinvestment rates are not assumed known. Continuous LP holdings
    are rounded UP to $100 faces, then feasibility is checked again. This is
    an upper-cost implementation comparison, not an alternative production engine.
    """
    start = pd.Timestamp(valuation_date)
    eligible = securities[
        (securities.issue_date <= start)
        & (securities.maturity_date > start)
        & (securities.maturity_date < pd.Timestamp(OBLIGATIONS[-1].date))
    ]
    payments, prices = [], []
    for row in eligible.itertuples():
        dates = pd.DatetimeIndex(
            sorted(
                (row.maturity_date - pd.DateOffset(months=6 * k))
                + (pd.offsets.MonthEnd(0) if row.maturity_date.is_month_end else pd.DateOffset(days=0))
                for k in range(80)
            )
        )
        dates = pd.DatetimeIndex([treasury_payment_date(day) for day in dates if day > start])
        amounts = np.full(len(dates), row.int_rate / 2)
        amounts[-1] += 1  # Dollar cash flow per dollar face, including principal once.
        maturity = (dates - start).days.to_numpy() / 365.25
        prices.append(float(np.sum(amounts * discount_factors(yields, maturity))))
        payments.append([float(amounts[dates < pd.Timestamp(flow.date)].sum()) for flow in OBLIGATIONS])
    if not payments:
        raise ValueError("no eligible nominal coupon Treasuries for matching check")
    cumulative = np.asarray(payments).T
    liabilities = np.cumsum([-flow.amount for flow in OBLIGATIONS])
    solution = linprog(prices, A_ub=-cumulative, b_ub=-liabilities, bounds=(0, None), method="highs")
    if not solution.success:
        raise ValueError(f"coupon matching LP failed: {solution.message}")
    faces = np.ceil(solution.x / FACE_INCREMENT) * FACE_INCREMENT
    secured = cumulative @ faces
    if not money_ge(secured, liabilities).all():
        raise ValueError("rounded coupon ladder failed cash-flow matching")
    return {
        "continuous_fair_value_cost": float(solution.fun),
        "rounded_fair_value_cost": float(np.dot(prices, faces)),
        "rounding_overcost": float(np.dot(prices, faces) - solution.fun),
        "cumulative_cash_after_each_payment": (secured - liabilities).tolist(),
        "holdings": [
            {
                "cusip": row.cusip,
                "face_dollars": float(face),
                "coupon_rate": row.int_rate,
                "maturity_date": str(row.maturity_date.date()),
            }
            for row, face in zip(eligible.itertuples(), faces, strict=True)
            if face > 0
        ],
        "pricing": "GSW fair-value coupon cash flows; no executable prices; cash bridge earns zero",
        "reinvestment": "no future reinvestment needed; early coupons create cash-carry cost",
    }


def matching_maturities(
    month: int, maturity_leads: Array | None = None, *, after_payment: bool = False
) -> Array:
    """Exact ACT/365.25 maturities for the current dated ladder, including cash.

    Ideal-date synthetic fixtures and per-start historical counterfactual
    ladders retain their equal-month convention. Historical cash-flow dates
    are a fixed hypothetical instrument rule, not observed STRIPS inventory.
    """
    terms = np.asarray(liability_maturities(month, after_payment=after_payment))
    if maturity_leads is not None:
        leads = np.asarray(maturity_leads, dtype=float)
        if leads.shape[-1:] != (len(OBLIGATIONS),) or not np.isfinite(leads).all() or np.any(leads < 0):
            raise ValueError("invalid Treasury maturity leads")
        clock = pd.Timestamp(OPENING_DATE) + pd.DateOffset(months=month)
        unpaid = np.array(
            [
                pd.Timestamp(flow.date) > clock or (pd.Timestamp(flow.date) == clock and not after_payment)
                for flow in OBLIGATIONS
            ]
        )
        if leads.ndim == 1:
            terms = np.array(
                [
                    (pd.Timestamp(flow.date) - clock).days / 365.25
                    for flow, remain in zip(OBLIGATIONS, unpaid, strict=True)
                    if remain
                ]
            )
        terms = np.maximum(terms - leads[..., unpaid], 0)
    return terms


def matching_pv(
    yields: Array, month: int, maturity_leads: Array | None = None, *, after_payment: bool = False
) -> Array:
    """STRIPS-equivalent fair value plus already matured, earmarked bridge cash.

    Each lead is the dated interval from actual principal maturity to its bill.
    After maturity D(0)=1: cash remains locked, and is never exposed to equities.
    None is reserved for ideal-date synthetic fixtures, not production matching.
    """
    terms = matching_maturities(month, maturity_leads, after_payment=after_payment)
    return -OBLIGATIONS[0].amount * discount_factors(yields, terms).sum(axis=-1)


def discount_factors(yields: Array, terms: Array) -> Array:
    """Interpolate log discount factors between annual GSW zero-coupon nodes.

    SVENY yields are continuously compounded; the loader converts percentages
    to decimals. D(T)=exp(-y(T)*T). Add the exact D(0)=1 cash anchor. Between
    zero and one year this implies a flat one-year zero rate, an explicit
    short-end approximation (GSW excludes bills). No extrapolation beyond
    the last supplied node. Negative yields are allowed. Last axes represent
    maturity: history supplies 1..15, while current-date valuation uses 1..30.
    """
    yields, terms = np.asarray(yields, dtype=float), np.asarray(terms, dtype=float)
    if yields.ndim < 1 or not 1 <= yields.shape[-1] <= 30 or not np.isfinite(yields).all():
        raise ValueError("curve requires finite consecutive annual zero yields")
    last = yields.shape[-1]
    if not np.isfinite(terms).all() or np.any((terms < 0) | (terms > last)):
        raise ValueError("maturity outside supported curve")
    terms = np.atleast_1d(terms)
    shape = np.broadcast_shapes(yields.shape[:-1], terms.shape[:-1])
    yields = np.broadcast_to(yields, (*shape, last))
    terms = np.broadcast_to(terms, (*shape, terms.shape[-1]))
    log_d = np.concatenate((np.zeros((*shape, 1)), -yields * np.arange(1, last + 1)), axis=-1)
    lower = np.minimum(np.floor(terms).astype(int), last - 1)
    fraction = terms - lower
    interpolated = (
        np.take_along_axis(log_d, lower, axis=-1) * (1 - fraction)
        + np.take_along_axis(log_d, lower + 1, axis=-1) * fraction
    )
    with np.errstate(over="raise", invalid="raise"):
        result = np.exp(interpolated)
    if not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError("invalid discount factors; investigate simulated curve")
    return result


def liability_pv(yields: Array, month: int, *, after_payment: bool = False) -> Array:
    """Positive PV of unpaid mandatory bills, including a due-now payment."""
    terms = np.asarray(liability_maturities(month, after_payment=after_payment))
    return -OBLIGATIONS[0].amount * discount_factors(yields, terms).sum(axis=-1)


def current_liability_table(yields: Array, valuation_date: date) -> list[dict]:
    """Value actual calendar dates on ACT/365.25, before any due-day payment.

    Simulated January 2027 starting curves are handled separately. This dated
    valuation never claims that future spot curves are known.
    """
    unpaid = [flow for flow in OBLIGATIONS if flow.date >= valuation_date]
    terms = np.array([(flow.date - valuation_date).days / 365.25 for flow in unpaid])
    factors = discount_factors(yields, terms)
    if factors.ndim != 1:
        raise ValueError("current valuation requires one curve")
    return [
        {
            "due_date": flow.date.isoformat(),
            "nominal_dollars": -flow.amount,
            "years": float(term),
            "discount_factor": float(factor),
            "present_value": float(-flow.amount * factor),
        }
        for flow, term, factor in zip(unpaid, terms, factors, strict=True)
    ]


def matched_payments(coverage: Array) -> Array:
    """Nominal matched payments, independent of changes in market prices."""
    coverage = np.asarray(coverage, dtype=float)
    if not np.isfinite(coverage).all() or np.any((coverage < 0) | (coverage > 1)):
        raise ValueError("locked coverage must be in [0,1]")
    units = coverage / COVERAGE_INCREMENT
    if np.any(abs(units - np.rint(units)) > 1e-9):
        raise ValueError("locked nominal faces must respect the $100 order increment")
    return coverage[..., None] * -np.array([flow.amount for flow in OBLIGATIONS])


@dataclass(frozen=True)
class Allocation:
    """Self-financing equity, unmatched safe assets, and matched Treasury claims."""

    growth: Array
    safe_assets: Array
    coverage: Array
    floor_value: Array


def rebalance(
    wealth: Array, coverage: Array, pv: Array, growth_fraction: Array, *, required_floor: Array | None = None
) -> Allocation:
    """Match the operating Floor FIRST; invest fraction x of genuine surplus.

    Once c=1, conservative surplus is a separate safe sleeve, not fictitious
    >100% operating coverage. Its return convention belongs to market.py.
    """
    wealth, coverage, pv, growth_fraction = np.broadcast_arrays(wealth, coverage, pv, growth_fraction)
    if not all(np.isfinite(x).all() for x in (wealth, coverage, pv, growth_fraction)):
        raise ValueError("allocation inputs must be finite")
    if np.any(wealth < 0) or np.any(pv <= 0) or np.any((coverage < 0) | (coverage > 1)):
        raise ValueError("invalid wealth, liability PV or locked coverage")
    matched_payments(coverage)  # Validate existing positions, not only new purchases.
    if np.any((growth_fraction < 0) | (growth_fraction > 1)):
        raise ValueError("growth fraction must be in [0,1]")
    old_floor = coverage * pv
    required = pv if required_floor is None else np.maximum(old_floor, np.asarray(required_floor))
    if not np.isfinite(required).all() or np.any(
        (required < old_floor - MONEY_TOLERANCE) | (required > pv + MONEY_TOLERANCE)
    ):
        raise ValueError("invalid economically required Floor capital")
    if np.any(old_floor > wealth + MONEY_TOLERANCE):
        raise ValueError("locked Treasury assets exceed accounted wealth")
    free = np.maximum(wealth - old_floor, 0)  # Only tolerated roundoff can be negative.
    # Proportional matching means every bill's face increases by $100 at a
    # time. Round affordable purchases DOWN; the visible remainder is safe
    # unlocked capital, not invented nominal coverage. Full $50k faces are exact.
    affordable_units = np.floor((free + MONEY_TOLERANCE) / (pv * COVERAGE_INCREMENT))
    desired_units = np.ceil(np.maximum(required - old_floor, 0) / (pv * COVERAGE_INCREMENT) - 1e-12)
    new_coverage = np.minimum(
        coverage + np.minimum(affordable_units, desired_units) * COVERAGE_INCREMENT, 1.0
    )
    floor_value = new_coverage * pv
    growth = risk_capital(wealth, np.maximum(required, floor_value)) * growth_fraction
    cash = wealth - growth - floor_value
    if np.any(cash < -MONEY_TOLERANCE):
        raise ValueError("rebalance spent unavailable money")
    cash = np.maximum(cash, 0)
    if not np.allclose(growth + cash + floor_value, wealth, rtol=0, atol=MONEY_TOLERANCE):
        raise ValueError("rebalance failed self-financing reconciliation")
    return Allocation(growth, cash, new_coverage, floor_value)


def rebalance_with_costs(
    wealth: Array,
    coverage: Array,
    pv: Array,
    growth_fraction: Array,
    previous_growth: Array,
    previous_safe: Array,
    cost_bps: float,
    *,
    required_floor: Array | None = None,
    floor_price_buffer_bps: float = 0.0,
) -> tuple[Allocation, Array, Array]:
    """Floor first, whole face units, then self-financing surplus and trade costs.

    Discrete face purchases cannot be solved by a continuous fee fixed point:
    that can oscillate between adjacent lots. Determine affordable Floor units
    analytically assuming liquidation of unlocked assets. With those units
    fixed, the remaining continuous fee equation contracts for costs <=1%.
    No matched claim is sold, including to pay fees.
    """
    if not np.isfinite(cost_bps) or not 0 <= cost_bps <= 100:
        raise ValueError("invalid transaction cost")
    rate = cost_bps / 10000
    extra = floor_price_buffer_bps / 10000
    if not np.isfinite(extra) or not 0 <= extra <= 0.1:
        raise ValueError("invalid Floor price buffer")
    wealth, coverage, pv, growth_fraction, previous_growth, previous_safe = np.broadcast_arrays(
        wealth, coverage, pv, growth_fraction, previous_growth, previous_safe
    )
    # Run the ordinary allocator's input checks before applying fee algebra.
    rebalance(wealth, coverage, pv, growth_fraction, required_floor=required_floor)
    old_floor = coverage * pv
    required = pv if required_floor is None else np.maximum(old_floor, np.asarray(required_floor))
    unlocked = np.maximum(wealth - old_floor, 0)
    affordable = np.maximum((unlocked - rate * (previous_growth + previous_safe)) / (1 + rate + extra), 0)
    units = np.floor((affordable + MONEY_TOLERANCE) / (pv * COVERAGE_INCREMENT))
    units = np.minimum(
        units, np.ceil(np.maximum(required - old_floor, 0) / (pv * COVERAGE_INCREMENT) - 1e-12)
    )
    locked = np.minimum(1.0, coverage + units * COVERAGE_INCREMENT)
    floor_value = locked * pv
    purchase = floor_value - old_floor
    fee = np.zeros_like(wealth)
    fee_capacity = np.maximum(wealth - floor_value, 0)
    for _ in range(32):
        growth = risk_capital(wealth - fee, np.maximum(required, floor_value)) * growth_fraction
        safe = wealth - fee - floor_value - growth
        if not money_ge(safe, 0).all():
            raise ValueError(
                f"costs consumed protected assets: minimum unlocked safe balance {safe.min():.12g}"
            )
        safe = np.maximum(safe, 0)  # Only sub-microdollar self-financing roundoff.
        traded = abs(growth - previous_growth) + abs(safe - previous_safe) + purchase
        next_fee = rate * traded + extra * purchase
        if np.max(abs(next_fee - fee)) <= MONEY_TOLERANCE / 10:
            if not np.allclose(
                growth + safe + floor_value + next_fee,
                wealth,
                rtol=MONEY_RELATIVE_TOLERANCE,
                atol=MONEY_TOLERANCE,
            ):
                raise ValueError("transaction cost accounting failed")
            return Allocation(growth, safe, locked, floor_value), next_fee, traded
        # Restrict ROOT-SOLVER trial points to the available fee budget. A
        # continuous fixed-point iterate can temporarily overshoot that budget
        # even when the final self-financing root is valid (especially after a
        # large equity sale). The actual fee is never capped: convergence and
        # reconciliation above use the UNMODIFIED calculated next_fee.
        fee = np.minimum(next_fee, fee_capacity)
    raise ValueError("continuous transaction cost equation did not converge")


def floor_priority_diagnostic(
    curves: Array, month: int, maturity_leads: Array | None, budgets: Array
) -> dict:
    """Validation-only rung/key-rate exposure, without changing scalar-c production.

    Compare the SAME acquisition budget. Greedy alternatives lock nearest or
    longest rungs; their residual date risk is valued under parallel/slope/
    curvature shocks. No alternative coverage vector enters the core simulator.
    """
    curves = np.atleast_2d(curves)
    terms = matching_maturities(month, maturity_leads)
    costs = -OBLIGATIONS[0].amount * discount_factors(curves, terms)
    budgets = np.broadcast_to(np.asarray(budgets), (len(curves),))
    if np.any(budgets < 0):
        raise ValueError("negative Floor challenger budget")
    coverage = {
        "proportional": np.broadcast_to(
            np.minimum(budgets / costs.sum(axis=1), 1)[:, None], costs.shape
        ).copy()
    }
    for name, order in (
        ("nearest_first", range(costs.shape[-1])),
        ("longest_first", range(costs.shape[-1] - 1, -1, -1)),
    ):
        available = budgets.copy()
        locked = np.zeros_like(costs)
        for rung in order:
            locked[:, rung] = np.minimum(available / costs[:, rung], 1)
            available -= locked[:, rung] * costs[:, rung]
        coverage[name] = locked
    node = np.linspace(-1, 1, curves.shape[-1])
    shocks = {
        "parallel_up_100bp": np.ones_like(node) * 0.01,
        "parallel_down_100bp": np.ones_like(node) * -0.01,
        "slope_twist_100bp": node * 0.01,
        "curvature_100bp": (1 - node**2) * 0.01,
    }
    result = {}
    for name, fractions in coverage.items():
        remaining = (1 - fractions) * -OBLIGATIONS[0].amount
        base = np.sum(remaining * discount_factors(curves, terms), axis=-1)
        result[name] = {
            "locked_nominal_cashflows": (-OBLIGATIONS[0].amount * fractions).tolist(),
            "unfunded_PV": base.tolist(),
            "unfunded_PV_shock_change": {
                label: (np.sum(remaining * discount_factors(curves + shock, terms), axis=-1) - base).tolist()
                for label, shock in shocks.items()
            },
        }
    return {
        "month": month,
        "equal_current_budget": budgets.tolist(),
        "rules": result,
        "meaning": "duration/key-rate challenger only, continuous diagnostic faces; tests unmatched risk, not a claim of alternative policy funding or executable orders",
    }
