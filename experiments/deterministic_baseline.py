"""Write experimental liability PV and 2033 payment/reserve accounting."""

import argparse
import csv
import json
from dataclasses import asdict
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path

from frame.case import load_case
from frame.liabilities import (
    FlatDiscountCurve,
    LiabilitySchedule,
    reconcile_operating_2033,
    value_liabilities,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Run the selected illustrative inputs and save a table and summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=ROOT / "configs" / "case.yaml")
    parser.add_argument("--rate", required=True, help="Illustrative annual effective rate")
    parser.add_argument("--valuation-year", type=int, default=2027)
    parser.add_argument("--portfolio-value", required=True, help="Wealth before the 2033 payment")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "deterministic_baseline")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output directory already exists; choose a new --output-dir")
    try:
        client = load_case(args.case).long_term
        curve = FlatDiscountCurve(annual_rate=Decimal(args.rate))
        valuation = value_liabilities(
            LiabilitySchedule(cash_flows=client.operating_obligations),
            date(args.valuation_year, 1, 1),
            curve,
        )
        reconciliation = reconcile_operating_2033(client, Decimal(args.portfolio_value), curve)
    except (InvalidOperation, ValueError) as error:
        parser.error(str(error))
    args.output_dir.mkdir(parents=True)
    with (args.output_dir / "liabilities.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["due_date", "nominal_amount", "years_to_payment", "present_value"])
        for item in valuation.per_cash_flow:
            writer.writerow([
                item.due_date, item.nominal_amount, item.years_to_payment, item.present_value,
            ])
    summary = {
        "status": "experimental_unvalidated",
        "annual_discount_rate": str(curve.annual_rate),
        "valuation": valuation.model_dump(mode="json"),
        "reconciliation_2033": asdict(reconciliation),
        "limitations": "Illustrative PV proxy; no reserve or facility policy is established.",
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, default=str, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Experimental liability PV: {valuation.total_pv:,.2f} dollars")
    print(f"2033 potential surplus: {reconciliation.post_payment_surplus:,.2f} dollars")
    print(f"Outputs: {args.output_dir}")
    print("UNVALIDATED: illustrative accounting only; no funding guarantee.")


if __name__ == "__main__":
    main()
