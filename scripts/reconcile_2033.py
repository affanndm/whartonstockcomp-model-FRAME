"""Display both January 1, 2033 views of one operating reserve proxy.

Inputs are an illustrative portfolio value and flat discount rate. The CLI
does not calculate or recommend a facility contribution; it displays the
deterministic reconciliation produced by the case package.
"""

import argparse
from decimal import Decimal, InvalidOperation
from pathlib import Path

from frame.case.config import load_case
from frame.case.liabilities import FlatDiscountCurve
from frame.case.reconciliation import reconcile_operating_2033

DEFAULT_CASE = Path(__file__).resolve().parents[1] / "configs" / "case.yaml"


def main() -> None:
    """Show wealth, immediate bill, remaining PV, and potential surplus."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=DEFAULT_CASE)
    parser.add_argument("--portfolio-value", required=True)
    parser.add_argument("--discount-rate", required=True)
    args = parser.parse_args()
    try:
        # Decimal retains the caller's money/rate text without a float roundtrip.
        wealth = Decimal(args.portfolio_value)
        curve = FlatDiscountCurve(annual_rate=Decimal(args.discount_rate))
        result = reconcile_operating_2033(load_case(args.case).long_term, wealth, curve)
    except (InvalidOperation, ValueError) as error:
        parser.error(str(error))
    print("FRAME 2033 OPERATING RECONCILIATION")
    print("Flat-rate analytical reserve proxy; NOT a final reserve recommendation")
    print(result.discount_convention_metadata)
    print(
        "Operating obligations before/after payment: "
        f"{result.liability_count_before_payment}/{result.liability_count_after_payment}"
    )
    print(f"Portfolio before payment:             ${result.portfolio_before_payment:,.2f}")
    print(f"Immediate 2033 payment:               ${result.immediate_operating_payment:,.2f}")
    print(f"Remaining 2034-2042 liability PV:     ${result.remaining_liability_pv:,.2f}")
    print(f"Pre-payment operating reserve proxy:  ${result.pre_payment_reserve:,.2f}")
    print(f"Pre-payment potential surplus:        ${result.pre_payment_surplus:,.2f}")
    print(f"Portfolio after payment:              ${result.portfolio_after_payment:,.2f}")
    print(f"Post-payment reserve proxy:           ${result.post_payment_reserve:,.2f}")
    print(f"Post-payment potential surplus:       ${result.post_payment_surplus:,.2f}")
    # A negative accounting balance is reported as an unpaid shortfall, not
    # silently treated as an available loan or a negative facility amount.
    if result.portfolio_after_payment < 0:
        print(
            "UNFUNDED first-payment shortfall: "
            f"${-result.portfolio_after_payment:,.2f}; negative accounting wealth is not borrowing."
        )
    print("Potential surplus is not an approved facility contribution.")


if __name__ == "__main__":
    main()
