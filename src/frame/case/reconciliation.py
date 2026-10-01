"""Reconcile the January 1, 2033 operating reserve across the first payment.

Both sides use the same instant and curve. Potential surplus is an accounting
residual after the modeled reserve, not Laura's eventual facility contribution.
"""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from frame.case.liabilities import DiscountCurve, LiabilitySchedule, value_liabilities
from frame.case.models import ClientCase


@dataclass(frozen=True)
class OperatingReconciliation2033:
    """Two views of one reserve requirement, before and after the $50k bill."""

    # Pre-payment wealth must cover the immediate bill plus nine future bills.
    portfolio_before_payment: Decimal
    immediate_operating_payment: Decimal
    pre_payment_liability_pv: Decimal
    pre_payment_reserve: Decimal
    pre_payment_surplus: Decimal
    # Post-payment wealth may be negative if even the immediate bill is unpaid.
    portfolio_after_payment: Decimal
    remaining_liability_pv: Decimal
    post_payment_reserve: Decimal
    post_payment_surplus: Decimal
    liability_count_before_payment: int
    liability_count_after_payment: int
    discount_convention_metadata: str

    @property
    def reserve_fundable(self) -> bool:
        """Whether wealth covers the modeled PV proxy at 2033, not 2042 success."""
        return self.portfolio_before_payment >= self.pre_payment_reserve


def reconcile_operating_2033(
    client: ClientCase, portfolio_before_payment: Decimal, curve: DiscountCurve
) -> OperatingReconciliation2033:
    """Value due-now and future payments at the same pre/post-payment instant.

    A negative after-payment wealth is an accounting shortfall if the first
    payment cannot be funded, not an assumption that borrowing is available.
    """
    if not portfolio_before_payment.is_finite() or portfolio_before_payment < 0:
        raise ValueError("portfolio value must be finite and nonnegative")
    valuation_date = date(client.residency_year, 1, 1)
    # Value both views at January 1, 2033. Moving the after-payment valuation
    # to 2034 would discount the nine remaining bills from the wrong instant.
    before = value_liabilities(
        LiabilitySchedule(cash_flows=client.operating_obligations), valuation_date, curve
    )
    due_now = tuple(item for item in before.per_cash_flow if item.due_date == valuation_date)
    if len(due_now) != 1 or due_now[0].years_to_payment != 0:
        raise ValueError("expected exactly one undiscounted 2033 operating payment")
    immediate_payment = due_now[0].nominal_amount
    # The after-payment schedule deliberately drops only flows due now; the
    # remaining nine bills retain their January 1, 2033 valuation basis.
    after = value_liabilities(
        LiabilitySchedule(
            cash_flows=tuple(
                flow for flow in client.operating_obligations if flow.date > valuation_date
            )
        ),
        valuation_date,
        curve,
    )
    # Negative post-payment wealth is an explicit unpaid shortfall. It is not
    # permission to borrow, and max(0, ...) prevents a negative "surplus".
    post_wealth = portfolio_before_payment - immediate_payment
    # P + PV(future) equals the pre-payment reserve; subtracting P from both
    # wealth and reserve leaves the same potential surplus on either view.
    return OperatingReconciliation2033(
        portfolio_before_payment=portfolio_before_payment,
        immediate_operating_payment=immediate_payment,
        pre_payment_liability_pv=before.total_pv,
        pre_payment_reserve=before.total_pv,
        pre_payment_surplus=max(Decimal(0), portfolio_before_payment - before.total_pv),
        portfolio_after_payment=post_wealth,
        remaining_liability_pv=after.total_pv,
        post_payment_reserve=after.total_pv,
        post_payment_surplus=max(Decimal(0), post_wealth - after.total_pv),
        liability_count_before_payment=len(before.per_cash_flow),
        liability_count_after_payment=len(after.per_cash_flow),
        discount_convention_metadata=(
            f"{curve.reference}; January 1, {client.residency_year}; "
            "annual periods; due-now payment included before payment"
        ),
    )
