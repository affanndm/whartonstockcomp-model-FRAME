"""Simulate annual asset-class holdings through the pre-payment 2033 instant.

This is a conditional Gaussian mechanics baseline. The canonical case supplies
cash flows, configured moments supply research returns, and the deterministic
2033 function supplies reserve accounting. Nothing here selects a policy.
"""

import hashlib
import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import cast

import numpy as np
from numpy.typing import NDArray

from frame.case.cashflows import build_timeline
from frame.case.liabilities import FlatDiscountCurve
from frame.case.models import ClientCase
from frame.case.reconciliation import reconcile_operating_2033
from frame.goal_engine.assumptions import GoalModelConfig, validate_correlation_matrix
from frame.goal_engine.contracts import DistributionSummary, GoalEngineResult

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class AnnualPathRecord:
    """One year's audit trail: flow, rebalanced holdings, return, end holdings.

    Every array's first axis is path. Asset arrays' second axis follows the
    configuration's asset-class order. The flow is common across all paths.
    """

    year: int
    scheduled_cash_flow: Decimal
    wealth_before_flow: FloatArray
    assets_after_rebalance: FloatArray
    drawn_returns: FloatArray
    assets_after_return: FloatArray


@dataclass(frozen=True)
class SimulationPaths:
    """Internal path detail for audit; no large file is written automatically."""

    years: tuple[AnnualPathRecord, ...]
    wealth_before_2033_payment: FloatArray
    post_reserve_surplus: FloatArray
    reserve_fundable: BoolArray


@dataclass(frozen=True)
class GoalEngineRun:
    """Pair the concise publishable result with detailed in-memory evidence."""

    result: GoalEngineResult
    paths: SimulationPaths


def _correlation_factor(config: GoalModelConfig) -> FloatArray:
    """Build F such that F @ F.T approximates the validated correlation matrix.

    Eigen factorization accepts a valid singular matrix; only tiny negative
    eigenvalues allowed by input validation are reduced to zero.
    """
    matrix = validate_correlation_matrix(config.correlation_matrix, len(config.asset_classes))
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    # If correlation is singular, Cholesky would fail despite a valid input.
    # Eigen factorization preserves that case; only tolerated roundoff is cut.
    return cast(FloatArray, eigenvectors @ np.diag(np.sqrt(np.maximum(eigenvalues, 0))))


def _summary(values: FloatArray) -> DistributionSummary:
    """Summarize path outcomes; NumPy's default uses linear quantile interpolation."""
    # Keep q50 and median identical because both names exist in the result contract.
    quantiles = np.quantile(values, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    return DistributionSummary(
        mean=float(np.mean(values)),
        median=float(quantiles[3]),
        q05=float(quantiles[0]),
        q10=float(quantiles[1]),
        q25=float(quantiles[2]),
        q50=float(quantiles[3]),
        q75=float(quantiles[4]),
        q90=float(quantiles[5]),
        q95=float(quantiles[6]),
    )


def _sha256(document: object) -> str:
    """Hash canonical JSON so input identity is independent of dictionary order."""
    encoded = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def run_goal_engine(client: ClientCase, config: GoalModelConfig) -> GoalEngineRun:
    """Run six annual returns after canonical beginning-of-year case cash flows.

    The 2033 payment is handled only by the deterministic reconciliation.
    Gaussian simple returns below -100% on held capital abort rather than
    create negative long-only holdings or silently truncate the distribution.
    """
    # Revalidate mutable nested configuration mappings before using them.
    config = GoalModelConfig.model_validate(config.model_dump())
    clock = config.simulation
    if (clock.start_year, clock.evaluation_year) != (client.year_zero, client.residency_year):
        raise ValueError("V1 must run the complete canonical 2027-to-2033 client timeline")

    # Array axes are [path, asset class]. The class order is the validated
    # configuration order; it is reused for means, weights, and correlations.
    names = [asset.name for asset in config.asset_classes]
    weights = np.array([float(config.candidate_weights[name]) for name in names], dtype=float)
    means = np.array([asset.expected_annual_return for asset in config.asset_classes])
    volatilities = np.array([asset.annual_volatility for asset in config.asset_classes])
    # Factor is shared across years, but standard normals are freshly drawn
    # for each year/path. This is an annual iid Gaussian baseline assumption.
    factor = _correlation_factor(config)
    rng = np.random.default_rng(clock.seed)
    asset_values = np.zeros((clock.paths, len(names)), dtype=float)

    timeline = build_timeline(client)
    annual_records: list[AnnualPathRecord] = []
    for year in range(clock.start_year, clock.evaluation_year):
        # The range stops before 2033. That day's payment belongs exclusively
        # to the deterministic reconciliation, after terminal wealth is known.
        flows = tuple(flow for flow in timeline if flow.date == date(year, 1, 1))
        if any(flow.category != "contribution" for flow in flows):
            raise ValueError("V1 expects contributions only before 2033")
        # The 2027 deposit enters before its first return; the 2028 deposit
        # enters once before that year's return. No WInS account is passed in.
        scheduled_cash_flow = sum((flow.amount for flow in flows), Decimal(0))
        wealth_before_flow = asset_values.sum(axis=1)
        wealth_after_flow = wealth_before_flow + float(scheduled_cash_flow)
        if not np.isfinite(wealth_after_flow).all() or np.any(wealth_after_flow < 0):
            raise ValueError("nonfinite or negative wealth before annual investment")
        # Contribution -> rebalance -> annual return is the V1 clock. A
        # separate cash ledger is unnecessary after the full rebalance.
        # [:, None] broadcasts one total-wealth value across each path's
        # asset-class target weights without mixing different paths together.
        assets_after_rebalance = wealth_after_flow[:, None] * weights[None, :]
        standard_normals = rng.standard_normal((clock.paths, len(names)))
        # Z @ F.T gives correlated unit-scale shocks; multiplying by each
        # class's volatility and adding its mean produces annual simple returns.
        drawn_returns = means + (standard_normals @ factor.T) * volatilities
        # A return below -100% is invalid only where capital is actually held.
        # A zero-weight class cannot create a negative asset value.
        invalid_held_return = (drawn_returns < -1) & (assets_after_rebalance > 0)
        if not np.isfinite(drawn_returns).all() or np.any(invalid_held_return):
            raise ValueError(
                f"Gaussian simple return below -100% or nonfinite in {year}; "
                "V1 does not clip or resample invalid long-only returns"
            )
        assets_after_return = assets_after_rebalance * (1 + drawn_returns)
        if not np.isfinite(assets_after_return).all():
            raise ValueError("nonfinite asset value after annual return")
        annual_records.append(
            AnnualPathRecord(
                year=year,
                scheduled_cash_flow=scheduled_cash_flow,
                wealth_before_flow=wealth_before_flow,
                assets_after_rebalance=assets_after_rebalance,
                drawn_returns=drawn_returns,
                assets_after_return=assets_after_return,
            )
        )
        # Next January starts with these holdings. They are rebalanced only
        # after that next year's scheduled client cash flow is applied.
        asset_values = assets_after_return

    terminal_wealth = asset_values.sum(axis=1)
    curve = FlatDiscountCurve(annual_rate=config.liability_discount_rate)
    # Cross from float64 path accounting to Decimal only at the 2033 boundary.
    # Reusing the case function prevents two competing reserve definitions.
    reconciliations = tuple(
        reconcile_operating_2033(client, Decimal(str(float(wealth))), curve)
        for wealth in terminal_wealth
    )
    reserve_requirements = {item.pre_payment_reserve for item in reconciliations}
    # A fixed case schedule and one flat rate imply the same liability PV on
    # every stochastic path; variation here would signal an accounting bug.
    if len(reserve_requirements) != 1:
        raise ValueError("path-independent operating reserve requirement changed across paths")
    reserve = reserve_requirements.pop()
    surplus = np.array([float(item.post_payment_surplus) for item in reconciliations])
    fundable = np.array([item.reserve_fundable for item in reconciliations], dtype=bool)
    # This is frequency of covering the illustrative 2033 PV proxy, not the
    # probability of successfully paying every obligation through 2042.
    success_rate = float(np.mean(fundable))
    result = GoalEngineResult(
        as_of=date(client.residency_year, 1, 1),
        model_version=clock.model_version,
        paths=clock.paths,
        seed=clock.seed,
        configuration_id=config.configuration_id,
        configuration_sha256=_sha256(config.model_dump(mode="json")),
        case_sha256=_sha256(client.model_dump(mode="json")),
        numpy_version=np.__version__,
        assumptions_status=config.assumptions_status,
        asset_weights=tuple((name, config.candidate_weights[name]) for name in names),
        funding_success_target=config.funding_success_target,
        operating_funding_success_rate=success_rate,
        operating_reserve_requirement=reserve,
        wealth_2033=_summary(terminal_wealth),
        surplus=_summary(surplus),
        probability_surplus_positive=float(np.mean(surplus > 0)),
        probability_operating_reserve_fundable=success_rate,
        limitations=(
            "2033 flat-rate present-value coverage only; not realized 2042 payment success",
            "Gaussian simple returns and user-supplied assumptions are not forecasts",
            "Potential surplus is not an approved facility contribution",
        ),
    )
    return GoalEngineRun(
        result=result,
        paths=SimulationPaths(
            years=tuple(annual_records),
            wealth_before_2033_payment=terminal_wealth,
            post_reserve_surplus=surplus,
            reserve_fundable=fundable,
        ),
    )
