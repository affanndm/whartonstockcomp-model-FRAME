"""V1 run settings and result shapes shared by simulation and CLI consumers.

These types describe conditional research output, not a client policy. They
carry the seed and input hashes needed to reproduce an interpretation later.
"""

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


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
    median: float  # Kept beside q50 for readers of either result vocabulary.
    # Quantiles are lower-tail through upper-tail outcomes, not confidence
    # intervals for the estimated mean or promises about future wealth.
    q05: float
    q10: float
    q25: float
    q50: float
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
    configuration_id: str
    # Hashes identify the actual parsed inputs, beyond a human-friendly name.
    configuration_sha256: str
    case_sha256: str
    numpy_version: str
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
    # Explicit alias for consumers asking about the fundable-reserve event.
    probability_operating_reserve_fundable: float = Field(ge=0, le=1)
    limitations: tuple[str, ...]
