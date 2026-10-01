"""Typed competition facts and the boundary between two separate accounts.

ClientCase contains only Laura's 2027-2042 planning flows. WinsCase contains
competition virtual cash, so WInS performance cannot enter the Goal Engine by
being mistaken for a contribution. Changes to official facts require review.
"""

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator


class DatedCashFlow(BaseModel):
    """Signed January 1 cash flow: positive enters, negative leaves."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    date: date
    amount: Decimal
    category: Literal["contribution", "operating_payment"]
    timing: Literal["beginning_of_year"]  # Reject a silent year-end reinterpretation.
    description: str = ""

    @model_validator(mode="after")
    def validate_cash_flow(self) -> "DatedCashFlow":
        # Category and sign must agree, so liability PV can take the positive
        # magnitude of a mandatory outflow without guessing what amount means.
        if self.date.month != 1 or self.date.day != 1:
            raise ValueError("beginning-of-year cash flows must be dated January 1")
        if not self.amount.is_finite():
            raise ValueError("cash-flow amount must be finite")
        if self.category == "contribution" and self.amount <= 0:
            raise ValueError("contributions must be positive")
        if self.category == "operating_payment" and self.amount >= 0:
            raise ValueError("operating payments must be negative")
        return self


class ClientCase(BaseModel):
    """Long-term client cash flows only; WInS is deliberately absent."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    year_zero: int
    sponsor_year: int
    residency_year: int
    operating_payments_inflation_adjusted: Literal[False]
    outside_funding_for_operations_allowed: Literal[False]
    protect_operations_before_facility: Literal[True]
    facility_contribution_required: Literal[False]  # No invented facility target.
    contributions: tuple[DatedCashFlow, ...]
    operating_obligations: tuple[DatedCashFlow, ...]

    @model_validator(mode="after")
    def validate_official_facts(self) -> "ClientCase":
        # These checks deliberately repeat the official facts in code. The
        # YAML is editable, but an edit must not silently rewrite Laura's case.
        if (self.year_zero, self.sponsor_year, self.residency_year) != (2027, 2031, 2033):
            raise ValueError("case years conflict with the verified competition facts")
        expected_contributions = (
            (date(2027, 1, 1), Decimal("300000")),
            (date(2028, 1, 1), Decimal("150000")),
        )
        actual_contributions = tuple((flow.date, flow.amount) for flow in self.contributions)
        if actual_contributions != expected_contributions or any(
            flow.category != "contribution" for flow in self.contributions
        ):
            raise ValueError("contributions conflict with the verified competition facts")
        expected_obligations = tuple(
            (date(year, 1, 1), Decimal("-50000")) for year in range(2033, 2043)
        )
        # Tuple comparison checks both membership and order: no missed,
        # duplicated, or shifted annual payment can pass validation.
        actual_obligations = tuple((flow.date, flow.amount) for flow in self.operating_obligations)
        if actual_obligations != expected_obligations or any(
            flow.category != "operating_payment" for flow in self.operating_obligations
        ):
            raise ValueError("operating obligations conflict with the verified competition facts")
        return self


class WinsCase(BaseModel):
    """Separate competition account facts; no long-term cash-flow fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    starting_cash: Decimal
    receives_2028_contribution: Literal[False]
    separate_from_long_term: Literal[True]

    @model_validator(mode="after")
    def validate_official_facts(self) -> "WinsCase":
        if self.starting_cash != Decimal("300000"):
            raise ValueError("WInS starting cash must equal 300000")
        return self


class CaseConfiguration(BaseModel):
    """Configuration envelope; the two account types cannot be confused."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    long_term: ClientCase
    wins: WinsCase
