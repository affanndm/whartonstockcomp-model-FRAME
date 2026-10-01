"""Validate V1 research assumptions independently of official case facts.

The asset-class moments, correlations, weights, and liability discount input
are configurable hypotheses. Even a validated configuration is not approval
of those hypotheses or of a strategic allocation.
"""

from decimal import Decimal
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from frame.goal_engine.contracts import SimulationConfig
from frame.portfolio import PortfolioWeights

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

    configuration_id: str = Field(min_length=1)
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
        # rows/columns, and the target-weight vector in simulation.py.
        names = [asset.name for asset in self.asset_classes]
        if len(set(names)) != len(names):
            raise ValueError("asset-class names must be unique")
        if set(self.candidate_weights) != set(names):
            raise ValueError("candidate weights must cover exactly the configured asset classes")
        PortfolioWeights(weights=self.candidate_weights)
        # The general portfolio type allows a tiny reporting tolerance. V1
        # requires exact Decimal unity so rebalancing cannot leak capital.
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
