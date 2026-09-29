"""Deterministic accounting comparison; not a funding-probability estimate."""

from decimal import Decimal

from pydantic import BaseModel, ConfigDict


class FundedRatioResult(BaseModel):
    """Ratio is undefined (None) when no mandatory liabilities remain."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    protected_assets: Decimal
    liability_pv: Decimal
    funded_ratio: Decimal | None


def calculate_funded_ratio(protected_assets: Decimal, liability_pv: Decimal) -> FundedRatioResult:
    """Divide protected assets by positive PV; avoid implying infinity at zero PV."""
    if not protected_assets.is_finite() or protected_assets < 0:
        raise ValueError("protected assets must be finite and nonnegative")
    if not liability_pv.is_finite() or liability_pv < 0:
        raise ValueError("liability PV must be finite and nonnegative")
    ratio = None if liability_pv == 0 else protected_assets / liability_pv
    return FundedRatioResult(
        protected_assets=protected_assets, liability_pv=liability_pv, funded_ratio=ratio
    )
