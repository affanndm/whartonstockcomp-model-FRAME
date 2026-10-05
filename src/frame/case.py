"""Canonical official case facts; no market assumptions or WInS input path."""

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class CashFlow:
    """A signed nominal dollar flow at the beginning of its calendar year."""

    date: date
    amount: float


OPENING_DATE = date(2027, 1, 1)
SPONSOR_DATE = date(2031, 1, 1)
RESERVE_DATE = date(2033, 1, 1)
CONTRIBUTIONS = (CashFlow(OPENING_DATE, 300_000.0), CashFlow(date(2028, 1, 1), 150_000.0))
OBLIGATIONS = tuple(CashFlow(date(year, 1, 1), -50_000.0) for year in range(2033, 2043))
WINS_STARTING_CASH = 300_000.0  # Separate virtual account, never a simulation input.
MONTHS_TO_RESERVE = 12 * (RESERVE_DATE.year - OPENING_DATE.year)
SPONSOR_MONTH = 12 * (SPONSOR_DATE.year - OPENING_DATE.year)


def contribution_at(month: int) -> float:
    """Opening wealth is already deposited; add only the second contribution."""
    if type(month) is not int or month < 0:
        raise ValueError("month must be a nonnegative integer")
    return CONTRIBUTIONS[1].amount if month == 12 else 0.0


def liability_maturities(month: int, *, after_payment: bool = False) -> tuple[float, ...]:
    """January-to-January is twelve monthly periods; due-now bills remain unpaid.

    The simulation clock is separate from ACT/365.25 current-date valuation.
    """
    if type(month) is not int or month < 0:
        raise ValueError("month must be a nonnegative integer")
    terms = tuple((12 * (flow.date.year - OPENING_DATE.year) - month) / 12 for flow in OBLIGATIONS)
    return tuple(term for term in terms if term > 0 or (term == 0 and not after_payment))
