"""Future Goal Engine result shapes; no simulation implementation is implied."""

from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field


class SimulationConfig(BaseModel):
    """Reproducibility metadata for a future stochastic run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int
    paths: int = Field(gt=0)
    horizon_years: int = Field(gt=0)
    model_version: str = Field(min_length=1)


class GoalEngineResult(BaseModel):
    """Future policy output contract, populated only by a validated model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    as_of: date
    model_version: str
    funding_success_target: Decimal
    estimated_funding_probability: Decimal
    growth_risk_budget: Decimal
    limitations: tuple[str, ...]
