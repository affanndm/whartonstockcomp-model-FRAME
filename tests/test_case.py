"""Regress official dates, signs, priorities, and WInS account separation.

These checks intentionally repeat case facts: a future YAML edit must not
silently change the financial problem that the software is solving.
"""

from copy import deepcopy
from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from frame.case.cashflows import (
    build_timeline,
    nominal_operating_commitment,
    total_nominal_contributions,
)
from frame.case.models import CaseConfiguration, ClientCase, DatedCashFlow


def test_exact_contributions_and_obligations(case_configuration: CaseConfiguration) -> None:
    client = case_configuration.long_term

    # Check individual amounts and both endpoints; a total alone could hide
    # a shifted or offsetting payment.
    assert [(flow.date.year, flow.amount) for flow in client.contributions] == [
        (2027, Decimal("300000")),
        (2028, Decimal("150000")),
    ]
    assert len(client.operating_obligations) == 10
    assert all(flow.amount == Decimal("-50000") for flow in client.operating_obligations)
    assert client.operating_obligations[0].date == date(2033, 1, 1)
    assert client.operating_obligations[-1].date == date(2042, 1, 1)
    assert all(flow.timing == "beginning_of_year" for flow in client.contributions)
    assert all(flow.timing == "beginning_of_year" for flow in client.operating_obligations)
    assert total_nominal_contributions(client) == Decimal("450000")
    assert nominal_operating_commitment(client) == Decimal("500000")


def test_wins_is_structurally_separate(case_configuration: CaseConfiguration) -> None:
    assert case_configuration.wins.starting_cash == Decimal("300000")
    assert case_configuration.wins.receives_2028_contribution is False
    assert case_configuration.wins.separate_from_long_term is True
    assert "wins" not in ClientCase.model_fields
    assert "pnl" not in ClientCase.model_fields
    # Long-term contributions are $450k, although WInS itself starts at $300k.
    assert sum(flow.amount for flow in case_configuration.long_term.contributions) == 450000


@pytest.mark.parametrize(
    ("section", "key", "index", "field", "value"),
    [
        ("long_term", "contributions", 0, "amount", "299999"),
        ("long_term", "contributions", 1, "date", "2029-01-01"),
        ("long_term", "operating_obligations", 0, "amount", "-51000"),
        ("long_term", "operating_obligations", 0, "timing", "end_of_year"),
        ("long_term", "operating_obligations", 9, "date", "2043-01-01"),
    ],
)
def test_changed_case_facts_are_rejected(
    case_configuration: CaseConfiguration,
    section: str,
    key: str,
    index: int,
    field: str,
    value: str,
) -> None:
    # Mutate one reviewed fact at a time; model validation must fail before
    # downstream liability or simulation code can consume the document.
    document = deepcopy(case_configuration.model_dump())
    document[section][key][index][field] = value
    with pytest.raises(ValidationError):
        CaseConfiguration.model_validate(document)


def test_wins_contribution_or_extra_pnl_is_rejected(
    case_configuration: CaseConfiguration,
) -> None:
    document = case_configuration.model_dump()
    document["wins"]["receives_2028_contribution"] = True
    with pytest.raises(ValidationError):
        CaseConfiguration.model_validate(document)
    document = case_configuration.model_dump()
    document["long_term"]["wins_pnl"] = 1000
    with pytest.raises(ValidationError):
        CaseConfiguration.model_validate(document)


def test_reserve_priority_and_no_outside_funding_are_guarded(
    case_configuration: CaseConfiguration,
) -> None:
    document = case_configuration.model_dump()
    document["long_term"]["protect_operations_before_facility"] = False
    with pytest.raises(ValidationError):
        CaseConfiguration.model_validate(document)
    document = case_configuration.model_dump()
    document["long_term"]["outside_funding_for_operations_allowed"] = True
    with pytest.raises(ValidationError):
        CaseConfiguration.model_validate(document)


def test_non_january_or_wrong_sign_cash_flow_fails() -> None:
    with pytest.raises(ValidationError):
        DatedCashFlow(
            date=date(2033, 12, 31),
            amount=Decimal("-50000"),
            category="operating_payment",
            timing="beginning_of_year",
        )
    with pytest.raises(ValidationError):
        DatedCashFlow(
            date=date(2033, 1, 1),
            amount=Decimal("50000"),
            category="operating_payment",
            timing="beginning_of_year",
        )


def test_timeline_has_no_pre_2033_withdrawals(case_configuration: CaseConfiguration) -> None:
    timeline = build_timeline(case_configuration.long_term)
    assert len(timeline) == 12
    assert [flow.date for flow in timeline] == sorted(flow.date for flow in timeline)
    assert [flow.amount for flow in timeline if flow.date < date(2033, 1, 1)] == [
        Decimal("300000"),
        Decimal("150000"),
    ]
    assert all(flow.amount < 0 for flow in timeline if flow.date >= date(2033, 1, 1))
