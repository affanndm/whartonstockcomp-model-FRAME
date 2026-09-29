"""Inspect exact competition cash flows without market assumptions."""

import argparse
from pathlib import Path

from frame.case.cashflows import nominal_operating_commitment, total_nominal_contributions
from frame.case.config import load_case
from frame.case.timeline import build_timeline

DEFAULT_CASE = Path(__file__).resolve().parents[1] / "configs" / "case.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=DEFAULT_CASE)
    args = parser.parse_args()
    configuration = load_case(args.case)
    print("Laura Gao long-term client timeline (January 1 cash flows)")
    for flow in build_timeline(configuration.long_term):
        print(f"{flow.date.isoformat()}  {flow.amount:>8,.0f}  {flow.category}")
    print(
        f"Total nominal contributions: ${total_nominal_contributions(configuration.long_term):,.0f}"
    )
    print(
        "Nominal operating commitment: "
        f"${nominal_operating_commitment(configuration.long_term):,.0f}"
    )
    print(f"Separate WInS starting cash: ${configuration.wins.starting_cash:,.0f}")
    print("WInS cash and P&L are excluded from the long-term timeline.")


if __name__ == "__main__":
    main()
