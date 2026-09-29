"""Illustrative flat-rate liability PV baseline, not a reserve recommendation."""

import argparse
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

from frame.case.config import load_case
from frame.case.liabilities import FlatDiscountCurve, LiabilitySchedule, value_liabilities

DEFAULT_CASE = Path(__file__).resolve().parents[1] / "configs" / "case.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=DEFAULT_CASE)
    parser.add_argument(
        "--rate", required=True, help="Illustrative annual effective rate, e.g. 0.04"
    )
    parser.add_argument(
        "--valuation-year", type=int, default=2027, help="January 1 before any due-day payment"
    )
    args = parser.parse_args()
    try:
        curve = FlatDiscountCurve(annual_rate=Decimal(args.rate))
        valuation_date = date(args.valuation_year, 1, 1)
    except (InvalidOperation, ValueError) as error:
        parser.error(str(error))
    configuration = load_case(args.case)
    schedule = LiabilitySchedule(cash_flows=configuration.long_term.operating_obligations)
    result = value_liabilities(schedule, valuation_date, curve)
    print("Illustrative liability PV baseline; not a reserve size or funding guarantee")
    print(f"Valuation date: {result.valuation_date} (before any payment due today)")
    print(f"Curve: {result.curve_reference}; integer January-to-January periods")
    for item in result.per_cash_flow:
        print(
            f"{item.due_date}  nominal ${item.nominal_amount:,.2f}  "
            f"t={item.years_to_payment}  PV ${item.present_value:,.2f}"
        )
    print(f"Total remaining liability PV: ${result.total_pv:,.2f}")


if __name__ == "__main__":
    main()
