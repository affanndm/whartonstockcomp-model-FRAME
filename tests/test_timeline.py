from datetime import date
from decimal import Decimal

from frame.case.models import CaseConfiguration
from frame.case.timeline import build_timeline


def test_timeline_has_no_pre_2033_withdrawals(case_configuration: CaseConfiguration) -> None:
    timeline = build_timeline(case_configuration.long_term)
    assert len(timeline) == 12
    assert [flow.date for flow in timeline] == sorted(flow.date for flow in timeline)
    assert [flow.amount for flow in timeline if flow.date < date(2033, 1, 1)] == [
        Decimal("300000"),
        Decimal("150000"),
    ]
    assert all(flow.amount < 0 for flow in timeline if flow.date >= date(2033, 1, 1))
