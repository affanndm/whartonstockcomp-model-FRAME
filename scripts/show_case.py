"""Print the validated long-term case timeline and separate WInS starting cash.

This CLI only formats values returned by the case package. It has no financial
calculation of its own and does not mix the two accounts.
"""

import argparse
from pathlib import Path

from frame.case.cashflows import (
    build_timeline,
    nominal_operating_commitment,
    total_nominal_contributions,
)
from frame.case.config import load_case

DEFAULT_CASE = Path(__file__).resolve().parents[1] / "configs" / "case.yaml"


def main() -> None:
    """Load reviewed case YAML, then show dated signed flows and nominal totals."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=DEFAULT_CASE)
    args = parser.parse_args()
    configuration = load_case(args.case)
    # Signed output makes the direction of money visible: deposits are positive
    # and operating bills are negative. Totals below report positive magnitudes.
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
