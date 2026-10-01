"""Official case facts, YAML loading, and beginning-of-year cash flows."""

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Literal

import yaml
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


def load_case(path: Path) -> CaseConfiguration:
    """Parse YAML and reject any departure from exact official facts."""
    # Safe loading disallows arbitrary YAML object construction. Parsing alone
    # is insufficient: model_validate also checks exact competition values.
    with path.open("r", encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    return CaseConfiguration.model_validate(document)


def build_timeline(client: ClientCase) -> tuple[DatedCashFlow, ...]:
    """Order long-term signed flows without changing their dates or amounts.

    Stable sorting also preserves source order if a future approved case has
    multiple flows on one January 1. This function does not apply payments.
    """
    # Sorting preserves the model's validated beginning-of-year dates. The
    # simulation uses this timeline so it cannot invent its own contribution.
    return tuple(
        sorted((*client.contributions, *client.operating_obligations), key=lambda x: x.date)
    )


def total_nominal_contributions(client: ClientCase) -> Decimal:
    """Sum positive long-term contributions, with no return or WInS balance."""
    # The explicit Decimal zero keeps the result a Decimal even for an empty tuple.
    return sum((flow.amount for flow in client.contributions), Decimal(0))


def nominal_operating_commitment(client: ClientCase) -> Decimal:
    """Return positive magnitude of all mandatory fixed operating payments."""
    # Obligations are negative cash flows in the portfolio timeline. Reporting
    # their commitment as a positive magnitude avoids an ambiguous negative PV.
    return -sum((flow.amount for flow in client.operating_obligations), Decimal(0))
