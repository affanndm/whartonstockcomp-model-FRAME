"""Official timing must never drift with market assumptions or account performance."""

from datetime import date

from frame.case import CONTRIBUTIONS, MONTHS_TO_RESERVE, OBLIGATIONS, contribution_at, liability_maturities


def test_canonical_facts():
    assert [(flow.date, flow.amount) for flow in CONTRIBUTIONS] == [
        (date(2027, 1, 1), 300000),
        (date(2028, 1, 1), 150000),
    ]
    assert len(OBLIGATIONS) == 10
    assert sum(flow.amount for flow in OBLIGATIONS) == -500000
    assert all(
        flow.date == date(2033 + index, 1, 1) and flow.amount == -50000
        for index, flow in enumerate(OBLIGATIONS)
    )


def test_opening_deposit_is_not_added_again():
    assert contribution_at(0) == 0
    assert contribution_at(12) == 150000
    assert sum(contribution_at(month) for month in range(MONTHS_TO_RESERVE)) == 150000
    assert all(contribution_at(month) == 0 for month in range(73) if month != 12)


def test_due_now_bill_is_included_until_paid():
    assert liability_maturities(0) == tuple(range(6, 16))
    assert liability_maturities(72) == tuple(range(10))
    assert liability_maturities(72, after_payment=True) == tuple(range(1, 10))
    assert liability_maturities(192, after_payment=True) == ()
