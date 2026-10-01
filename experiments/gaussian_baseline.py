"""Write experimental Gaussian summaries and annual/terminal numerical paths."""

import argparse
import json
from pathlib import Path

import numpy as np

from frame.case import load_case
from frame.gaussian import load_goal_model, run_goal_engine

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Run the chosen assumptions and save the summary and NumPy arrays."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=ROOT / "configs" / "case.yaml")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "gaussian_baseline.yaml")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "gaussian_baseline")
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output directory already exists; choose a new --output-dir")
    try:
        config = load_goal_model(args.config)
        run = run_goal_engine(load_case(args.case).long_term, config)
    except ValueError as error:
        parser.error(str(error))
    args.output_dir.mkdir(parents=True)
    summary = {"status": "experimental_unvalidated", **run.result.model_dump(mode="json")}
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    # Annual arrays use [year, path, asset]; terminal arrays use [path].
    np.savez_compressed(
        args.output_dir / "paths.npz",
        years=np.array([record.year for record in run.paths.years]),
        asset_classes=np.array([asset.name for asset in config.asset_classes]),
        scheduled_cash_flows=np.array([
            float(record.scheduled_cash_flow) for record in run.paths.years
        ]),
        wealth_before_flow=np.stack([record.wealth_before_flow for record in run.paths.years]),
        assets_after_rebalance=np.stack([
            record.assets_after_rebalance for record in run.paths.years
        ]),
        drawn_returns=np.stack([record.drawn_returns for record in run.paths.years]),
        assets_after_return=np.stack([record.assets_after_return for record in run.paths.years]),
        wealth_before_2033_payment=run.paths.wealth_before_2033_payment,
        post_reserve_surplus=run.paths.post_reserve_surplus,
        reserve_fundable=run.paths.reserve_fundable,
    )
    print(f"Paths: {run.result.paths:,}; seed: {run.result.seed}")
    print(f"Assumptions: {run.result.assumptions_status}")
    print(f"2033 median wealth: {run.result.wealth_2033.median:,.0f} dollars")
    print(f"2033 PV coverage frequency: {run.result.operating_funding_success_rate:.1%}")
    print(f"Outputs: {args.output_dir}")
    print("UNVALIDATED: conditional PV coverage; not payment success through 2042.")


if __name__ == "__main__":
    main()
