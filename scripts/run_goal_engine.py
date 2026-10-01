"""Print a concise summary of a conditional Goal Engine V1 research run.

The script loads exact case facts and separate model assumptions, then calls
the simulation module. Its displayed PV coverage is not realized payment
success through 2042 or a recommended allocation.
"""

import argparse
from pathlib import Path

from frame.case.config import load_case
from frame.goal_engine.assumptions import load_goal_model
from frame.goal_engine.simulation import run_goal_engine

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Run the selected input files and present decision-relevant summaries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=ROOT / "configs" / "case.yaml")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "goal_model.yaml")
    args = parser.parse_args()
    config = load_goal_model(args.config)
    # Pass only the long-term client case. The WInS object is outside this API.
    result = run_goal_engine(load_case(args.case).long_term, config).result
    print("FRAME GOAL ENGINE V1")
    print(f"Paths: {result.paths:,}  Seed: {result.seed}")
    print(f"Configuration: {result.configuration_id} ({result.configuration_sha256[:12]})")
    allocation = ", ".join(f"{key} {value:.0%}" for key, value in result.asset_weights)
    print(f"Allocation: {allocation}")
    if result.assumptions_status == "synthetic_example":
        # Keep the example-status warning adjacent to the displayed allocation.
        print("SYNTHETIC EXAMPLE ASSUMPTIONS - no returns or allocation are approved")
    print("2033 wealth before first payment")
    print(f"  Median: ${result.wealth_2033.median:,.0f}")
    print(
        f"  10th / 90th percentile: ${result.wealth_2033.q10:,.0f} / ${result.wealth_2033.q90:,.0f}"
    )
    print("Operating reserve proxy at 2033")
    print(f"  PV requirement: ${result.operating_reserve_requirement:,.0f}")
    print(f"  PV coverage frequency: {result.operating_funding_success_rate:.1%}")
    print("Post-reserve potential surplus (not a facility contribution)")
    print(
        "  10th / median / 90th: "
        f"${result.surplus.q10:,.0f} / ${result.surplus.median:,.0f} / "
        f"${result.surplus.q90:,.0f}"
    )
    print("MODEL STATUS: Gaussian Monte Carlo baseline; NOT a final strategy recommendation.")
    print("PV coverage at 2033 does not establish successful payments through 2042.")


if __name__ == "__main__":
    main()
