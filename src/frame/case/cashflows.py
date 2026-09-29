"""Nominal totals for exact, signed case cash flows."""

from decimal import Decimal

from frame.case.models import ClientCase


def total_nominal_contributions(client: ClientCase) -> Decimal:
    """Sum positive long-term contributions; exclude the separate WInS account."""
    return sum((flow.amount for flow in client.contributions), Decimal(0))


def nominal_operating_commitment(client: ClientCase) -> Decimal:
    """Return positive magnitude of all mandatory fixed operating payments."""
    return -sum((flow.amount for flow in client.operating_obligations), Decimal(0))
