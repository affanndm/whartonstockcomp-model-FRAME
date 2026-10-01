"""Gaussian baseline inputs, annual asset-class simulation, and summaries."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Literal, cast

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, model_validator

from frame.case import ClientCase, build_timeline
from frame.liabilities import FlatDiscountCurve, reconcile_operating_2033


class SimulationConfig(BaseModel):
    """V1 annual clock; evaluation is before the first 2033 payment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int
    paths: int = Field(gt=0)
    horizon_years: int = Field(gt=0)
    start_year: int
    evaluation_year: int
    model_version: Literal["gaussian_v1"]
    rebalance_convention: Literal["annual_beginning_of_year"]

    @model_validator(mode="after")
    def validate_horizon(self) -> "SimulationConfig":
        # Count annual return periods, not the number of January 1 dates.
        if self.evaluation_year - self.start_year != self.horizon_years:
            raise ValueError("horizon_years must equal evaluation_year minus start_year")
        return self


class DistributionSummary(BaseModel):
    """Dollar outcomes summarized from paths; values remain unrounded internally."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    mean: float
    median: float
    # Quantiles are lower-tail through upper-tail outcomes, not confidence
    # intervals for the estimated mean or promises about future wealth.
    q05: float
    q10: float
    q25: float
    q75: float
    q90: float
    q95: float


class GoalEngineResult(BaseModel):
    """Conditional 2033 PV coverage summary, never a policy authorization."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    as_of: date
    model_version: Literal["gaussian_v1"]
    paths: int = Field(gt=0)
    seed: int
    assumptions_status: Literal["synthetic_example", "user_supplied_unapproved"]
    asset_weights: tuple[tuple[str, Decimal], ...]
    funding_success_target: Decimal
    # This is 2033 reserve-proxy coverage, not realized success through 2042.
    operating_funding_success_rate: float = Field(ge=0, le=1)
    operating_reserve_requirement: Decimal
    # Wealth is before the first payment; surplus is after modeled protection.
    wealth_2033: DistributionSummary
    surplus: DistributionSummary
    probability_surplus_positive: float = Field(ge=0, le=1)
    limitations: tuple[str, ...]


# Tolerances are numerical roundoff guards, not permission to repair an
# economically different correlation matrix.
PSD_TOLERANCE = 1e-10
SYMMETRY_TOLERANCE = 1e-12


class AssetClassAssumption(BaseModel):
    """Annual simple-return moments supplied for research, never case facts."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    name: str = Field(min_length=1)
    expected_annual_return: float = Field(gt=-1)  # A mean simple return, not a guarantee.
    annual_volatility: float = Field(ge=0)


class GoalModelConfig(BaseModel):
    """Gaussian simple-return assumptions and an illustrative PV curve."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    assumptions_status: Literal["synthetic_example", "user_supplied_unapproved"]
    simulation: SimulationConfig
    asset_classes: tuple[AssetClassAssumption, ...] = Field(min_length=1)
    correlation_matrix: tuple[tuple[float, ...], ...]
    candidate_weights: dict[str, Decimal]
    liability_discount_rate: Decimal = Field(gt=Decimal("-1"))  # Illustrative PV input.
    funding_success_target: Decimal = Field(gt=0, le=1)  # Provisional research hurdle.

    @model_validator(mode="after")
    def validate_inputs(self) -> "GoalModelConfig":
        # The same class order indexes return means, volatilities, correlation
        # rows/columns, and the target-weight vector below.
        names = [asset.name for asset in self.asset_classes]
        if len(set(names)) != len(names):
            raise ValueError("asset-class names must be unique")
        if set(self.candidate_weights) != set(names):
            raise ValueError("candidate weights must cover exactly the configured asset classes")
        if any(not value.is_finite() or value < 0 for value in self.candidate_weights.values()):
            raise ValueError("candidate weights must be finite and nonnegative")
        # Exact Decimal unity prevents rebalancing from leaking capital.
        if sum(self.candidate_weights.values(), Decimal(0)) != Decimal(1):
            raise ValueError("V1 candidate weights must sum exactly to one")
        if not self.liability_discount_rate.is_finite():
            raise ValueError("liability discount rate must be finite")
        validate_correlation_matrix(self.correlation_matrix, len(names))
        return self


def validate_correlation_matrix(values: tuple[tuple[float, ...], ...], size: int) -> np.ndarray:
    """Validate a correlation matrix without silently repairing its economics.

    A singular positive-semidefinite matrix is allowed (perfect correlation).
    The simulation's eigen factor handles it; material negative eigenvalues
    mean the requested joint-return model is impossible and must be rejected.
    """
    try:
        matrix = np.asarray(values, dtype=float)
    except ValueError as error:
        raise ValueError("correlation matrix must be rectangular and numeric") from error
    if matrix.shape != (size, size) or not np.isfinite(matrix).all():
        raise ValueError("correlation matrix must be finite and square for the asset classes")
    # Tolerances cover floating-point representation, not a user-specified
    # correlation that is meaningfully asymmetric or off the unit diagonal.
    if not np.allclose(matrix, matrix.T, rtol=0, atol=SYMMETRY_TOLERANCE):
        raise ValueError("correlation matrix must be symmetric")
    if not np.allclose(np.diag(matrix), 1, rtol=0, atol=SYMMETRY_TOLERANCE):
        raise ValueError("correlation matrix diagonal must be one")
    if np.any(np.abs(matrix) > 1 + SYMMETRY_TOLERANCE):
        raise ValueError("correlations must lie between -1 and 1")
    # A positive-semidefinite matrix permits perfectly correlated classes.
    # Materially negative eigenvalues would fabricate a covariance structure.
    if float(np.linalg.eigvalsh(matrix).min()) < -PSD_TOLERANCE:
        raise ValueError("correlation matrix must be positive semidefinite")
    return matrix


def load_goal_model(path: Path) -> GoalModelConfig:
    """Parse a reviewed research config; validation rejects extra fields."""
    with path.open("r", encoding="utf-8") as stream:
        return GoalModelConfig.model_validate(yaml.safe_load(stream))


FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class AnnualPathRecord:
    """One year's model detail: flow, rebalanced holdings, return, end holdings.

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
    """Annual and terminal numerical outcomes."""

    years: tuple[AnnualPathRecord, ...]
    wealth_before_2033_payment: FloatArray
    post_reserve_surplus: FloatArray
    reserve_fundable: BoolArray


@dataclass(frozen=True)
class GoalEngineRun:
    """Pair the experimental summary with numerical paths."""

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
    quantiles = np.quantile(values, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    return DistributionSummary(
        mean=float(np.mean(values)),
        median=float(quantiles[3]),
        q05=float(quantiles[0]),
        q10=float(quantiles[1]),
        q25=float(quantiles[2]),
        q75=float(quantiles[4]),
        q90=float(quantiles[5]),
        q95=float(quantiles[6]),
    )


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
        assumptions_status=config.assumptions_status,
        asset_weights=tuple((name, config.candidate_weights[name]) for name in names),
        funding_success_target=config.funding_success_target,
        operating_funding_success_rate=success_rate,
        operating_reserve_requirement=reserve,
        wealth_2033=_summary(terminal_wealth),
        surplus=_summary(surplus),
        probability_surplus_positive=float(np.mean(surplus > 0)),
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
