"""Chronological client cash flows and their nominal totals.

Only ``ClientCase`` enters these functions. WInS is a separate account and
cannot accidentally become a contribution to Laura's long-term plan.
"""

from decimal import Decimal

from frame.case.models import ClientCase, DatedCashFlow


def build_timeline(client: ClientCase) -> tuple[DatedCashFlow, ...]:
    """Order the canonical signed flows without changing their dates or amounts."""
    # Sorting preserves the model's validated beginning-of-year dates. The
    # simulation uses this timeline so it cannot invent its own contribution.
    return tuple(
        sorted((*client.contributions, *client.operating_obligations), key=lambda x: x.date)
    )


def total_nominal_contributions(client: ClientCase) -> Decimal:
    """Sum positive long-term contributions; exclude the separate WInS account."""
    return sum((flow.amount for flow in client.contributions), Decimal(0))


def nominal_operating_commitment(client: ClientCase) -> Decimal:
    """Return positive magnitude of all mandatory fixed operating payments."""
    # Obligations are negative cash flows in the portfolio timeline. Reporting
    # their commitment as a positive magnitude avoids an ambiguous negative PV.
    return -sum((flow.amount for flow in client.operating_obligations), Decimal(0))
