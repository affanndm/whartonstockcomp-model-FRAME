"""Compact financial diagnostics, reproducible outputs, and three useful figures."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from frame.policy import Policy, desired_growth
from frame.simulation import Outcome, simulate


def forward_anchor(panel: pd.DataFrame, current_curve: np.ndarray, evidence: dict) -> dict:
    """Separate nominal arithmetic evidence from geometric growth and team choices."""
    logs = np.log1p(panel.equity_return.to_numpy())
    variance = float(logs.var(ddof=1) * 12)
    rf = float(np.expm1(current_curve[9]))
    anchor = rf + evidence["implied_erp"]
    return {
        "current_10y_continuous_zero": float(current_curve[9]),
        "current_10y_effective_zero": rf,
        "implied_erp": evidence["implied_erp"],
        "erp_date": evidence["observation_date"],
        "erp_source_treasury_rate": evidence["treasury_benchmark"],
        "approximate_arithmetic_equity_anchor": anchor,
        "diffusion_geometric_cross_check": float(np.expm1(np.log1p(anchor) - variance / 2)),
        "historical_geometric_equity_return": float(np.expm1(logs.mean() * 12)),
        "historical_annual_log_volatility": float(np.sqrt(variance)),
        "world_construction": "Nominal arithmetic total-return anchor = current monthly effective 10y zero yield + 2%/4.14%/6% team ERP. Actual shock price moment converts to log drift; full paths and continuations share this rule. Historical mean is not the forecast.",
    }


def policy_diagnostics(rows: list[dict], selected: dict | None, required: float) -> dict:
    """Expose model disagreement; do not disguise it in an averaged score."""
    feasible = [r for r in rows if r["worst_funding_lower_bound"] >= required and r["stress_pass"]]
    winners = {}
    if feasible:
        for name in feasible[0]["worlds"]:
            best = max(feasible, key=lambda r: r["worlds"][name]["cvar10"])
            winners[name] = {"policy": best["policy"]["name"], "cvar10": best["worlds"][name]["cvar10"]}
    return {
        "per_world_winners": winners,
        "reference_policy": selected["policy"] if selected else None,
        "meaning": "World-specific rankings identify drift, dependence and tail sensitivity; no averaged safety/return score.",
    }


def path_profiles(policies: list[Policy], worlds: dict) -> dict:
    """Attribution in the core worlds: cash-flow-adjusted drawdown and actual protection.

    Drawdown removes external deposits from period performance. Treasury price
    losses are reported alongside unchanged nominal coverage, never as destroyed
    locked cash flows. Annual states follow that date's policy decision.
    """
    result = {}
    for policy in policies:
        profiles = {}
        for name, market in worlds.items():
            out = simulate(policy, market, record=True)
            t = out.trace
            wealth = np.column_stack((t["wealth"], out.wealth))
            contributions = np.zeros(wealth.shape[1] - 1)
            contributions[11] = 150000
            gross = (wealth[:, 1:] - contributions) / wealth[:, :-1]
            index = np.column_stack((np.ones(len(wealth)), np.cumprod(gross, axis=1)))
            drawdown = 1 - index / np.maximum.accumulate(index, axis=1)
            annual = []
            for m in range(0, 72, 12):
                annual.append(
                    {
                        "year": 2027 + m // 12,
                        **{
                            key: float(t[key][:, m].mean())
                            for key in (
                                "wealth",
                                "coverage",
                                "nominal_matched_dollars",
                                "floor_value",
                                "liability_pv",
                                "floor_cost",
                                "risk_capital",
                                "planning_risk_capital",
                                "economically_required_floor",
                                "projected_funding_ratio",
                                "market_value_funded_ratio",
                                "growth",
                                "safe_assets",
                            )
                        },
                    }
                )
            profiles[name] = {
                "mean_maximum_drawdown": float(drawdown.max(axis=1).mean()),
                "q90_maximum_drawdown": float(np.quantile(drawdown.max(axis=1), 0.9)),
                "mean_total_costs": float(out.total_costs.mean()),
                "mean_gross_traded_dollars": float(out.gross_turnover.mean()),
                "annual_states": annual,
                "mean_growth_pnl": float(np.sum(t["growth"] * market.returns, axis=1).mean()),
                "mean_safe_sleeve_pnl": float(
                    np.sum(t["safe_assets"] * (market.safe_gross - 1), axis=1).mean()
                ),
                "mean_floor_mark_to_market_pnl": float(
                    np.sum(t["coverage"] * np.diff(market.floor_pv, axis=1), axis=1).mean()
                ),
            }
        result[policy.name] = profiles
    return result


def save_report(
    folder: Path,
    results: dict,
    training: list[dict],
    validation: list[dict],
    distribution: Outcome | None,
    policy: Policy | None,
) -> None:
    """Three data files, three figures. A frontier is evidence, not approved advice."""
    if folder.exists():
        prior = json.loads((folder / "results.json").read_text("utf-8"))
        if prior.get("status") != "incomplete_validation":
            raise ValueError("refuse to overwrite completed outputs")
    else:
        folder.mkdir(parents=True, exist_ok=False)
    (folder / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", "utf-8")
    table = []
    for stage, rows in (("training", training), ("independent_validation", validation)):
        for row in rows:
            for world, summary in row["worlds"].items():
                table.append(
                    {
                        "stage": stage,
                        "policy": row["policy"]["name"],
                        "kind": row["policy"]["kind"],
                        "funding_rule": row["policy"]["funding_rule"],
                        "risk_capital_fraction": row["policy"]["base_growth"],
                        "world": world,
                        "dominated_estimate": row.get("dominated"),
                        "robust_core_cvar10": row["robust_cvar10"],
                        "robust_core_q10": row["robust_q10"],
                        "all_stochastic_cvar10": row["all_stochastic_cvar10"],
                        "all_stochastic_q10": row["all_stochastic_q10"],
                        "central_median": row["central_median"],
                        **summary,
                    }
                )
    pd.DataFrame(table).to_csv(folder / "summary.csv", index=False)
    (folder / "policy.json").write_text(
        json.dumps(
            {
                "status": "experimental_unapproved",
                "objective_reference_policy": policy.parameters() if policy else None,
                "non_dominated_policies": results["frontier"],
                "representative_policies": results["representative_policies"],
                "model2_interface": {
                    "growth_budget": "g = x * planning_risk_capital / wealth; x is the risk-capital fraction, never a total-wealth target",
                    "constraints": [
                        "no leverage",
                        "never sell locked cash flows",
                        "future contributions are not assets",
                        "Model 2 cannot expand the strategic growth budget",
                        "WInS P/L is excluded",
                    ],
                    "approved": False,
                },
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        "utf-8",
    )
    figures = folder / "figures"
    figures.mkdir()
    plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})
    required = results["config"]["assumptions"]["funding_required"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, key, label in zip(
        axes, ("central_median", "robust_q10"), ("Central median", "Worst-core Q10"), strict=True
    ):
        for status, color, marker in (
            ("infeasible", "#bababa", "x"),
            ("dominated", "#8aadb6", "o"),
            ("frontier", "#136779", "s"),
        ):
            rows = [
                r
                for r in validation
                if (
                    "infeasible"
                    if r["worst_funding_lower_bound"] < required or not r["stress_pass"]
                    else "dominated"
                    if r.get("dominated", False)
                    else "frontier"
                )
                == status
            ]
            ax.scatter(
                [r["average_growth_exposure"] * 100 for r in rows],
                [r[key] / 1000 for r in rows],
                c=color,
                marker=marker,
                s=30,
                label=status,
            )
        zero = [r for r in validation if r["policy"]["kind"] == "static" and r["policy"]["base_growth"] == 0]
        ax.scatter(
            [r["average_growth_exposure"] * 100 for r in zero],
            [r[key] / 1000 for r in zero],
            facecolors="none",
            edgecolors="#c13f3f",
            s=130,
            label="0% risk capital",
        )
        ax.set(xlabel="Average growth / total wealth (%)", ylabel=label + " surplus ($ thousands)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Independent funding-growth frontier: facility tradeoff after operating protection")
    fig.tight_layout()
    fig.savefig(figures / "frontier.png")
    plt.close(fig)
    if policy is None or distribution is None:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(distribution.surplus / 1000, bins=50, color="#136779", alpha=0.85)
    for q in (0.1, 0.5, 0.9):
        ax.axvline(np.quantile(distribution.surplus, q) / 1000, label=f"Q{int(q * 100)}")
    ax.set(
        xlabel="2033 post-reserve surplus ($ thousands)",
        ylabel="Paths",
        title=f"{policy.name}: independent conservative bootstrap",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "surplus.png")
    plt.close(fig)
    dynamic = [r for r in results["frontier"] if r["policy"]["kind"] == "frame"]
    # Illustrate the strongest downside dynamic alternative. Selecting solely
    # for median upside can pick a zero-glide rule and obscure the time response.
    map_policy = Policy(**max(dynamic, key=lambda r: r["robust_cvar10"])["policy"]) if dynamic else policy
    funding, months = np.meshgrid(np.linspace(0.7, 1.8, 101), np.arange(73))
    fractions = np.vstack(
        [
            desired_growth(map_policy, row, np.ones(101), np.minimum(row, 1), int(m))
            for row, m in zip(funding, months[:, 0], strict=True)
        ]
    )
    growth = fractions * np.maximum(funding - 1, 0) / funding
    fig, ax = plt.subplots(figsize=(8, 5))
    plot = ax.pcolormesh(funding, 2027 + months / 12, growth * 100, shading="auto", cmap="viridis")
    ax.set(
        xlabel="Current wealth / full matching cost",
        ylabel="Decision year",
        title=f"{map_policy.name}: full-current-Floor slice; locked capital excluded",
    )
    fig.colorbar(plot, ax=ax, label="Growth / total wealth (%)")
    fig.tight_layout()
    fig.savefig(figures / "policy_map.png")
    plt.close(fig)


def print_report(results: dict, folder: Path) -> None:
    """Report client preference uncertainty separately from conditional funding evidence."""
    data = results["data"]
    print(f"\nEXPERIMENTAL / UNAPPROVED FRAME Model 1 | {results['mode']}")
    print(f"Joint data: {' through '.join(data['joint_range'])}; {data['joint_observations']} months")
    print(f"French: {' through '.join(data['french_range'])}; GSW: {' through '.join(data['gsw_range'])}")
    print(f"Observed curve {data['current_curve_date']}; ERP {data['erp']['observation_date']}")
    print(
        f"Current dated liability PV ${results['current_liability_pv']:,.0f}; dated STRIPS fair cost ${results['treasury_floor']['fair_value_cost']:,.0f}"
    )
    print(
        "Jan 2027 curve is simulated before investment; bridge cash and locked nominal coverage remain protected."
    )
    selected = results["selected"]
    if selected:
        print(f"CVaR reference, not client-approved policy: {selected['policy']}")
        print(
            f"Provisional hurdle {results['config']['assumptions']['funding_required']:.1%}; worst simulated funding {selected['worst_funding_rate']:.3%}; simultaneous LCB {selected['worst_funding_lower_bound']:.3%}"
        )
        summary = selected["worlds"][selected["controlling_cvar_environment"]]
        print(f"Controlling CORE objective environment: {selected['controlling_cvar_environment']}")
        print(
            "Surplus: "
            + "; ".join(
                f"{k.upper()} ${summary[k]:,.0f}" for k in ("q05", "q10", "q25", "q50", "q75", "q90", "q95")
            )
        )
        print(
            f"CVaR10 ${summary['cvar10']:,.0f}; mean ${summary['mean_surplus']:,.0f}; P(surplus>0) {summary['probability_surplus_positive']:.2%}"
        )
        print(
            f"Average total-wealth equity weight {selected['average_growth_exposure']:.2%}; worst ALL-stochastic CVaR ${selected['all_stochastic_cvar10']:,.0f}, controlled by {selected['all_stochastic_controlling_environment']}"
        )
        print("Deterministic central-start stresses (no probabilities assigned):")
        for name, outcome in selected["stresses"].items():
            if name.startswith("central/"):
                print(
                    f"  {name}: funded={outcome['funded']}; post-reserve surplus ${outcome['surplus']:,.0f}"
                )
    print("Independent estimated frontier:")
    for row in results["frontier"]:
        print(
            f"  {row['policy']['name']}: x={row['policy']['base_growth']:.0%}; Q10 ${row['robust_q10']:,.0f}; CVaR ${row['robust_cvar10']:,.0f}; central median ${row['central_median']:,.0f}; LCB {row['worst_funding_lower_bound']:.3%}"
        )
    print("Objective and funding-threshold sensitivity:")
    for row in results["threshold_sensitivity"]:
        print(
            f"  {row['required']:.1%}: CVaR {row['validated_policy']}; {len(row['objective_views'].get('pareto_policies', []))} frontier policies"
        )
    # These starts have different curves; historical failures must remain
    # visible alongside, rather than inside, the conditional chance constraint.
    if selected:
        name = selected["policy"]["name"]
        replay = results["historical_replays"][name]
        failures = [w for w in replay["windows"] if not w["funded"]]
        print(
            f"Historical replays: {len(failures)} failures / {replay['count']} dependent monthly starts; {replay['non_overlapping']['count']} non-overlapping windows. Largest shortfall ${max((w['shortfall'] for w in failures), default=0):,.0f}"
        )
        for state in results["sponsor_2031"].get(name, []):
            low, high = state["communication_intervals"]["q10_q90"]["range"]
            print(
                f"2031 capacity-state Q{round(100 * state['state_surplus_capacity_quantile'])}: illustrative 2033 surplus range ${low:,.0f}-${high:,.0f}; committing its lower amount has worst simulated shortfall frequency {state['worst_commitment_failure_frequency']['q10']:.1%}"
            )
    for warning in results["limitations"]:
        print(f"LIMITATION: {warning}")
    print(f"Outputs: {folder.resolve()}")
