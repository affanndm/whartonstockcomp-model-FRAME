"""Explicit risk feedback only; no return forecast or WInS P&L fields."""

from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict


class PortfolioRiskFeedback(BaseModel):
    """Future measured implementation risk returned for policy sanity checks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    as_of: date
    volatility: Decimal | None = None
    largest_position_weight: Decimal | None = None
    largest_sector_weight: Decimal | None = None
    active_sleeve_weight: Decimal | None = None
    limitations: tuple[str, ...] = ()
