"""Pure, signed client timeline construction."""

from frame.case.models import ClientCase, DatedCashFlow


def build_timeline(client: ClientCase) -> tuple[DatedCashFlow, ...]:
    """Return all long-term flows in chronological order, preserving same-day order."""
    return tuple(
        sorted(
            (*client.contributions, *client.operating_obligations),
            key=lambda flow: flow.date,
        )
    )
