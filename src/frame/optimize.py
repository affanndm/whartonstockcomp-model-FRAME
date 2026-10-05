"""Reproducible finite policy search, funding constraints, and downside comparisons."""

import json
from dataclasses import replace
from itertools import product
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binom

from frame.case import OBLIGATIONS, OPENING_DATE, SPONSOR_MONTH
from frame.data import YIELD_COLUMNS
from frame.floor import (
    Array,
    discount_factors,
    matching_maturities,
    matching_pv,
    money_ge,
    risk_capital,
    treasury_payment_date,
)
from frame.market import MarketPaths, bounded_yield_state, generate_worlds, prepare_paths
from frame.policy import Policy
from frame.simulation import Outcome, State, simulate


def lower_funding_bound(successes: int, paths: int, alpha: float = 0.05) -> float:
    """One-sided exact binomial lower confidence bound, not real-world certainty.

    This addresses finite simulation noise only. Caller divides alpha by the
    number of required stochastic worlds (Bonferroni simultaneous bounds).
    It does not correct model error or turn bootstrap paths into historical trials.
    """
    if paths < 1 or not 0 <= successes <= paths or not 0 < alpha < 1:
        raise ValueError("invalid binomial count or confidence level")
    return 0.0 if successes == 0 else float(beta.ppf(alpha, successes, paths - successes + 1))


def summarize(outcome: Outcome, alpha: float = 0.05) -> dict:
    """Quantiles and exact fractional empirical lower-tail mean, including failures."""
    values = outcome.surplus
    count = len(values)
    if not np.isfinite(values).all() or count == 0:
        raise ValueError("invalid outcome sample")
    levels = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
    quantiles = np.quantile(values, levels)
    ordered = np.sort(values)
    mass = 0.1 * count
    whole = int(mass)
    remainder = mass - whole
    tail_sum = ordered[:whole].sum() + (remainder * ordered[whole] if remainder > 0 else 0)
    successes = int(outcome.funded.sum())
    # Influence-function precision is conditional on the simulated world. It
    # cannot quantify whether our return or curve model is right.
    q10 = float(np.quantile(values, 0.1))
    influence = q10 + np.minimum(values - q10, 0) / 0.1
    return {
        "paths": count,
        "funding_success": successes / count,
        "funding_lower_bound": lower_funding_bound(successes, count, alpha),
        **{
            f"q{round(level * 100):02d}": float(value) for level, value in zip(levels, quantiles, strict=True)
        },
        "cvar10": float(tail_sum / mass),
        "mean_surplus": float(values.mean()),
        "cvar10_mc_standard_error": float(influence.std(ddof=1) / np.sqrt(count)) if count > 1 else None,
        "quantile_mc_intervals_95": {
            f"q{round(q * 100):02d}": [
                float(ordered[max(0, int(binom.ppf(0.025, count, q)) - 1)]),
                float(ordered[min(count - 1, int(binom.ppf(0.975, count, q)))]),
            ]
            for q in (0.1, 0.5)
        },
        "probability_surplus_positive": float(np.mean(values > 0)),
        "average_growth_exposure": float(outcome.average_growth.mean()),
        "max_operating_shortfall": float(outcome.shortfall.max()),
        "mean_final_coverage": float(outcome.final_coverage.mean()),
        "mean_transaction_costs": float(outcome.total_costs.mean()) if outcome.total_costs is not None else 0,
        "mean_gross_traded_dollars": float(outcome.gross_turnover.mean())
        if outcome.gross_turnover is not None
        else 0,
    }


def candidates(settings: dict) -> list[Policy]:
    """Coarse rounded grid; zero-growth protection is a necessary null baseline."""
    result = [
        Policy(
            f"static_{round(weight * 100):02d}",
            weight,
            kind="static",
            rebalance_months=settings.get("rebalance_months", 1),
            transaction_cost_bps=settings.get("transaction_cost_bps", 0),
        )
        for weight in settings["static_growth"]
    ]
    grid = product(*(settings[key] for key in ("base_growth", "time_derisk", "risk_capacity_target")))
    for index, values in enumerate(grid):
        result.append(
            Policy(
                f"frame_{index:03d}",
                *values,
                rebalance_months=settings.get("rebalance_months", 1),
                transaction_cost_bps=settings.get("transaction_cost_bps", 0),
            )
        )
    if len({item.name for item in result}) != len(result):
        raise ValueError("candidate names must be unique")
    if "contribution_aware" in settings.get("funding_rules", []):
        result += [
            replace(p, name="bridge_" + p.name, funding_rule="contribution_aware") for p in list(result)
        ]
    return result


def evaluate(
    policy: Policy,
    worlds: dict[str, MarketPaths],
    stresses: dict[str, MarketPaths],
    family_alpha: float = 0.05,
) -> dict:
    """Every candidate receives the identical path objects; stress is a separate gate."""
    if not worlds:
        raise ValueError("at least one stochastic world required")
    per_world = {}
    for name, paths in worlds.items():
        try:
            per_world[name] = summarize(simulate(policy, paths), family_alpha / len(worlds))
        except ValueError as error:
            raise ValueError(f"{policy.name} in {name}: {error}") from error
    stress_results = {}
    for name, paths in stresses.items():
        outcome = simulate(policy, paths)
        stress_results[name] = {
            "funded": bool(outcome.funded.all()),
            "surplus": float(outcome.surplus.min()),
            "shortfall": float(outcome.shortfall.max()),
        }
    row = {
        "policy": policy.parameters(),
        "worlds": per_world,
        "stresses": stress_results,
        "worst_funding_lower_bound": min(value["funding_lower_bound"] for value in per_world.values()),
        "worst_funding_rate": min(value["funding_success"] for value in per_world.values()),
        "robust_cvar10": min(value["cvar10"] for value in per_world.values()),
        "robust_q10": min(value["q10"] for value in per_world.values()),
        "stress_pass": all(value["funded"] for value in stress_results.values()),
        "average_growth_exposure": float(
            np.mean([value["average_growth_exposure"] for value in per_world.values()])
        ),
    }
    return aggregate(row)


def aggregate(row: dict, core_names: list[str] | None = None) -> dict:
    """Safety spans designated worlds; the facility objective uses core worlds only."""
    all_worlds = row["worlds"]
    core = core_names or list(all_worlds)
    row.update(
        worst_funding_lower_bound=min(x["funding_lower_bound"] for x in all_worlds.values()),
        worst_funding_rate=min(x["funding_success"] for x in all_worlds.values()),
        robust_cvar10=min(all_worlds[k]["cvar10"] for k in core),
        robust_q10=min(all_worlds[k]["q10"] for k in core),
        robust_median=min(all_worlds[k]["q50"] for k in core),
        all_stochastic_cvar10=min(w["cvar10"] for w in all_worlds.values()),
        all_stochastic_q10=min(w["q10"] for w in all_worlds.values()),
        all_stochastic_controlling_environment=min(all_worlds, key=lambda k: all_worlds[k]["cvar10"]),
        controlling_cvar_environment=min(core, key=lambda k: all_worlds[k]["cvar10"]),
        stress_pass=all(x["funded"] for x in row["stresses"].values()),
        average_growth_exposure=float(np.mean([all_worlds[k]["average_growth_exposure"] for k in core])),
    )
    central = next(
        (k for k in core if "bootstrap/base/" in k), next((k for k in core if "/base" in k), core[0])
    )
    row["central_environment"] = central
    row["central_cvar10"] = all_worlds[central]["cvar10"]
    row["central_median"] = all_worlds[central]["q50"]
    return row


def pareto_frontier(rows: list[dict], required: float, *, require_stresses: bool = True) -> list[dict]:
    """Strict empirical dominance: safety, BOTH downside measures and central median.

    These are sample estimates, not proof of true dominance. Exact equalities
    remain ties; simulation-error diagnostics accompany the reported frontier.
    """
    feasible = [
        r
        for r in rows
        if r["worst_funding_lower_bound"] >= required and (r["stress_pass"] or not require_stresses)
    ]
    keys = (
        "worst_funding_lower_bound",
        "robust_q10",
        "robust_cvar10",
        "all_stochastic_q10",
        "all_stochastic_cvar10",
        "central_median",
    )
    vectors = np.array([[r[k] for k in keys] for r in feasible])
    result = []
    for i, row in enumerate(feasible):
        dominated = np.all(vectors >= vectors[i], axis=1) & np.any(vectors > vectors[i], axis=1)
        row["dominated"] = bool(dominated.any())
        if not row["dominated"]:
            result.append(row)
    return result


def objective_views(
    rows: list[dict], required: float, guardrail_retention: float = 0.9, *, require_stresses: bool = True
) -> dict:
    """Expose optional-facility preferences instead of declaring a universal optimum."""
    feasible = pareto_frontier(rows, required, require_stresses=require_stresses)
    if not feasible:
        return {"status": "no feasible policy"}
    zero = next(r for r in rows if r["policy"]["kind"] == "static" and r["policy"]["base_growth"] == 0)
    guardrail = zero["robust_cvar10"] * guardrail_retention
    views = {}
    for name, key in (
        ("worst_world_cvar10", "robust_cvar10"),
        ("worst_world_q10", "robust_q10"),
        ("all_stochastic_world_cvar10", "all_stochastic_cvar10"),
        ("all_stochastic_world_q10", "all_stochastic_q10"),
        ("central_cvar10", "central_cvar10"),
        ("robust_median_with_guardrail", "robust_median"),
    ):
        eligible = [r for r in feasible if key != "robust_median" or r["robust_cvar10"] >= guardrail]
        best = max(eligible, key=lambda r: (r[key], -r["average_growth_exposure"])) if eligible else None
        views[name] = (
            None if best is None else {"policy": best["policy"]["name"], "objective_dollars": best[key]}
        )
    views["downside_guardrail"] = {
        "baseline_cvar10_retention": guardrail_retention,
        "minimum_dollars": guardrail,
        "status": "illustrative unapproved client preference",
    }
    views["pareto_policies"] = [r["policy"]["name"] for r in feasible]
    return views


def select(
    rows: list[dict], required: float, *, require_stresses: bool = True, equivalence_dollars: float = 500
) -> dict | None:
    """Constraint first; maximize worst-world CVaR10, preferring simple nearby scores.

    Equivalence tolerance is a team policy for avoiding false dollar precision,
    not a statistical proof of equivalence. Fresh validation must support ranking.
    """
    if not 0 < required < 1 or equivalence_dollars < 0:
        raise ValueError("invalid funding threshold or score tolerance")
    feasible = pareto_frontier(rows, required, require_stresses=require_stresses)
    if not feasible:
        return None
    best = max(row["robust_cvar10"] for row in feasible)
    near = [row for row in feasible if row["robust_cvar10"] >= best - equivalence_dollars]
    return min(
        near,
        key=lambda row: (
            row["policy"]["kind"] != "static",
            row["average_growth_exposure"],
            -row["robust_cvar10"],
            row["policy"]["name"],
        ),
    )


def search(
    policies: list[Policy],
    worlds: dict[str, MarketPaths],
    stresses: dict[str, MarketPaths],
    *,
    progress: bool = False,
) -> list[dict]:
    """One finite search, with no opaque optimizer or hidden parameter refinement."""
    rows = []
    for index, policy in enumerate(policies):
        rows.append(evaluate(policy, worlds, stresses))
        if progress and (index % 10 == 0 or index == len(policies) - 1):
            print(f"Compared {index + 1}/{len(policies)} policies", flush=True)
    return rows


def finalists(rows: list[dict], required: float, settings: dict) -> list[Policy]:
    """Freeze finalists BEFORE independent validation; include dynamic and null rivals."""
    selected = select(
        rows,
        required,
        require_stresses=settings["require_stress_funding"],
        equivalence_dollars=settings["equivalence_dollars"],
    )
    names = {selected["policy"]["name"]} if selected else set()
    # Every static surplus budget and every non-dominated dynamic rule is frozen
    # before fresh paths. We must not validate only policies favored by CVaR.
    names.update(
        r["policy"]["name"]
        for r in pareto_frontier(rows, required, require_stresses=settings["require_stress_funding"])
    )
    names.update(r["policy"]["name"] for r in rows if r["policy"]["kind"] == "static")
    feasible = [
        row
        for row in rows
        if row["worst_funding_lower_bound"] >= required
        and (row["stress_pass"] or not settings["require_stress_funding"])
    ]
    for kind in ("static", "frame"):
        ranked = sorted(
            (row for row in feasible if row["policy"]["kind"] == kind), key=lambda row: -row["robust_cvar10"]
        )
        names.update(row["policy"]["name"] for row in ranked[:3])
    names.update(
        row["policy"]["name"]
        for row in rows
        if row["policy"]["kind"] == "static" and row["policy"]["base_growth"] == 0
    )
    # An infeasible top-mean policy must not displace a feasible downside policy.
    return [Policy(**row["policy"]) for row in rows if row["policy"]["name"] in names]


def minimum_paths(required: float, world_count: int, family_alpha: float = 0.05) -> int:
    """All-success runs below this size cannot clear the stated confidence hurdle."""
    return ceil(np.log(family_alpha / world_count) / np.log(required))


def paired_cvar_comparison(first: Outcome, second: Outcome) -> dict:
    """Paired conditional Monte Carlo precision; both policies must share paths."""
    if first.surplus.shape != second.surplus.shape or len(first.surplus) < 2:
        raise ValueError("paired comparison requires aligned paths")
    a, b = summarize(first), summarize(second)
    influences = []
    for values in (first.surplus, second.surplus):
        q = np.quantile(values, 0.1)
        influences.append(q + np.minimum(values - q, 0) / 0.1)
    difference = a["cvar10"] - b["cvar10"]
    se = float((influences[0] - influences[1]).std(ddof=1) / np.sqrt(len(first.surplus)))
    return {
        "cvar10_difference": difference,
        "paired_mc_standard_error": se,
        "approximate_95_percent_interval": [difference - 1.96 * se, difference + 1.96 * se],
        "meaning": "first minus second; conditional simulation noise, not model uncertainty",
    }


def market_options(config: dict, *, conditional: bool = False) -> dict:
    """Shared valuation/execution clock; conditional states skip the 2027 bridge."""
    sim = config["simulation"]
    return {
        "safe_sleeve": sim["safe_sleeve"],
        "yield_bounds": tuple(sim["yield_bounds"]),
        "maturity_leads": np.asarray(sim["maturity_leads"]) if "maturity_leads" in sim else None,
        "lead_months": 0 if conditional else sim.get("lead_months", 0),
        "lead_last_fraction": sim.get("lead_last_fraction", 1.0),
    }


def validation_specs(config: dict) -> list[dict]:
    """Coherent core worlds, then one-factor/empirical uncertainty safety challenges.

    Neither stress paths nor cost/frequency variants enter the max-min facility
    objective. All designated stochastic parameter challenges still constrain
    mandatory funding. No parameter-extremes Cartesian product is constructed.
    """
    sim = config["simulation"]
    base = {
        "label": "primary",
        "block": sim["central_block_length"],
        "bound": sim["tail_bound"],
        "methods": ("bootstrap", "student_t"),
        "history_start": None,
        "category": "core",
    }
    specs = [base]
    for block in sim["block_lengths"]:
        if block != sim["central_block_length"]:
            specs.append(
                {
                    **base,
                    "label": f"block_{block}",
                    "block": block,
                    "methods": ("bootstrap",),
                    "category": "parameter_uncertainty",
                }
            )
    for df in sim.get("student_t_df_sensitivity", []):
        specs.append(
            {
                **base,
                "label": f"df_{df}",
                "df": df,
                "methods": ("student_t",),
                "category": "parameter_uncertainty",
            }
        )
    for i in range(sim.get("parameter_resamples", 0)):
        specs.append(
            {
                **base,
                "label": f"parameter_resample_{i}",
                "parameter_seed": 77311 + i,
                "methods": ("student_t",),
                "category": "parameter_uncertainty",
            }
        )
    for bounds in sim.get("yield_bound_sensitivity", []):
        specs.append(
            {
                **base,
                "label": f"yield_support_{bounds[0]}_{bounds[1]}",
                "yield_bounds": bounds,
                "methods": ("student_t",),
                "category": "parameter_uncertainty",
            }
        )
    for start in sim.get("history_start_sensitivity", []):
        specs.append(
            {
                **base,
                "label": f"sample_{start}",
                "history_start": start,
                "methods": ("student_t",),
                "category": "parameter_uncertainty",
            }
        )
    for bound in sim.get("tail_bound_sensitivity", []):
        specs.append(
            {
                **base,
                "label": f"tail_{bound}",
                "bound": bound,
                "methods": ("student_t",),
                "category": "parameter_uncertainty",
            }
        )
    return specs


def validate_finalists(
    policies: list[Policy],
    panel: pd.DataFrame,
    curve: Array,
    config: dict,
    paths: int,
    seed: int,
    stresses: dict[str, MarketPaths],
    checkpoint: Path | None = None,
) -> tuple[list[dict], dict]:
    """Freeze policies first, fresh shocks second, simultaneous safety bounds last."""
    specs = validation_specs(config)
    world_count = sum(len(spec["methods"]) for spec in specs) * len(config["assumptions"]["worlds"])
    if not policies:
        return [], {"seed": seed, "world_count": world_count, "finalists": 0}
    rows = {p.name: {"policy": p.parameters(), "worlds": {}, "stresses": {}} for p in policies}
    diagnostics = {
        "seed": seed,
        "world_count": world_count,
        "finalists": len(policies),
        "confidence_family": "all frozen policies and designated stochastic safety worlds",
        "minimum_all_success_paths": minimum_paths(0.995, world_count * len(policies)),
        "batches": {},
    }
    core_names = []
    for i, spec in enumerate(specs):
        sample = panel.loc[spec["history_start"] :] if spec["history_start"] else panel
        options = market_options(config)
        if "yield_bounds" in spec:
            options["yield_bounds"] = tuple(spec["yield_bounds"])
        worlds, detail = generate_worlds(
            sample,
            curve,
            paths,
            seed + 1000 * i,
            config["assumptions"]["worlds"],
            spec["block"],
            spec.get("df", config["simulation"]["student_t_df"]),
            spec["bound"],
            methods=spec["methods"],
            parameter_seed=spec.get("parameter_seed"),
            **options,
        )
        print(f"Fresh validation: {spec['label']}, {len(worlds)} worlds, {paths:,} paths", flush=True)
        diagnostics["batches"][spec["label"]] = {"category": spec["category"], **detail}
        alpha = 0.05 * len(worlds) / (len(policies) * world_count)
        names = [f"{spec['label']}/{name}" for name in worlds]
        if spec["category"] == "core":
            core_names.extend(names)
        for policy in policies:
            result = evaluate(policy, worlds, stresses if i == 0 else {}, alpha)
            rows[policy.name]["worlds"].update(
                {f"{spec['label']}/{k}": v for k, v in result["worlds"].items()}
            )
            if i == 0:
                rows[policy.name]["stresses"] = result["stresses"]
        del worlds
        if checkpoint is not None:
            # Preserve expensive completed evidence if a later model guard
            # stops the run. Partial batches are NEVER an approved result.
            checkpoint.write_text(
                json.dumps(
                    {
                        "status": "incomplete_validation",
                        "rows": list(rows.values()),
                        "diagnostics": diagnostics,
                    },
                    indent=2,
                    allow_nan=False,
                )
                + "\n",
                "utf-8",
            )
    diagnostics["objective_worlds"] = core_names
    return [aggregate(row, core_names) for row in rows.values()], diagnostics


def historical_maturity_leads(start_dates: list[pd.Timestamp]) -> Array:
    """A fixed Treasury quarterly coupon-date convention for counterfactual replays.

    No today's security catalogue determines past decisions. November/February/
    May/August 15 dates are a prespecified instrument convention; this is not a
    claim to possess historic STRIPS inventory or executable publication vintages.
    """
    rows = []
    for start in start_dates:
        row = []
        for year in [flow.date.year - OPENING_DATE.year for flow in OBLIGATIONS]:
            due = start + pd.DateOffset(years=year)
            dates = [pd.Timestamp(y, m, 15) for y in (due.year - 1, due.year) for m in (2, 5, 8, 11)]
            mature = max(
                treasury_payment_date(day)
                for day in dates
                if treasury_payment_date(day) <= due - pd.Timedelta(days=7)
            )
            row.append((due - mature).days / 365.25)
        rows.append(row)
    return np.array(rows)


def historical_windows(
    policies: list[Policy], panel: pd.DataFrame, *, safe_sleeve: str = "rolling_cash"
) -> dict:
    """ALL feasible monthly starts, with separate non-overlapping summaries.

    Fixed policy chosen today is an adversarial replay, not historical discovery.
    The wealth/contribution/liability timetable is shifted to each start's
    anniversary; this does not alter Laura's official January case dates.
    Overlapping starts are dependent and never receive a binomial trial interval.
    """
    starts = list(range(len(panel) - 72))
    if not starts:
        raise ValueError("no complete historical six-year windows")
    start_dates = [panel.index[i] + pd.offsets.MonthBegin(1) for i in starts]
    curves = np.stack([panel[YIELD_COLUMNS].iloc[i : i + 73].to_numpy() for i in starts])
    returns = np.stack([panel.equity_return.iloc[i + 1 : i + 73].to_numpy() for i in starts])
    market = prepare_paths(
        "historical_fixed_policy",
        returns,
        curves,
        safe_sleeve=safe_sleeve,
        maturity_leads=historical_maturity_leads(start_dates),
    )
    output = {}
    for policy in policies:
        outcome = simulate(policy, market)
        windows = [
            {
                "start": str(start_dates[j].date()),
                "funded": bool(outcome.funded[j]),
                "surplus": float(outcome.surplus[j]),
                "shortfall": float(outcome.shortfall[j]),
            }
            for j in starts
        ]
        independent = windows[::72]
        # Direct Treasury book-entry STRIPS began February 15, 1985. Earlier
        # windows remain theoretical market adversaries, never implementation
        # evidence. Even later inventory/vintages are not certified here.
        post_program = [w for w in windows if w["start"] >= "1985-02-15"]
        output[policy.name] = {
            "windows": windows,
            "count": len(windows),
            "funding_fraction": float(outcome.funded.mean()),
            "overlapping_surplus_quantiles": np.quantile(outcome.surplus, [0.1, 0.5, 0.9]).tolist(),
            "non_overlapping": {
                "count": len(independent),
                "funding_fraction": float(np.mean([w["funded"] for w in independent])),
                "windows": independent,
            },
            "worst_five": sorted(windows, key=lambda w: (w["funded"], w["surplus"]))[:5],
            "best_three": sorted(windows, key=lambda w: -w["surplus"])[:3],
            "post_STRIPS_program": {
                "count": len(post_program),
                "funding_fraction": float(np.mean([w["funded"] for w in post_program])),
                "surplus_quantiles": np.quantile(
                    [w["surplus"] for w in post_program], [0.1, 0.5, 0.9]
                ).tolist(),
                "non_overlapping_windows": post_program[::72],
                "source": "https://home.treasury.gov/system/files/276/May-2000.pdf",
                "meaning": "after direct STRIPS program began; actual historical inventory remains unverified",
            },
            "interpretation": "counterfactual nominal matching using today's revised market database; overlapping windows are not independent",
        }
    return output


def walk_forward(policies: list[Policy], panel: pd.DataFrame, config: dict, seed: int) -> list[dict]:
    """Prefix-only estimates at EVERY eligible annual/quarterly start in the config.

    The one-month calibration gap is conservative for publication delays. Today's
    implied ERP is never claimed known historically: fixed premium scenarios are
    ex ante TEAM sensitivity choices. Realized data cannot choose that start's
    policy or any fitted covariance, PCA loading, tail or return-history estimate.
    """
    sim = config["simulation"]
    minimum = sim["minimum_calibration_months"]
    step = sim["walk_forward_step_months"]
    starts = [i for i in range(minimum, len(panel) - 72) if (i + 1) % step == 0]
    output = []
    for j, i in enumerate(starts):
        curve = panel[YIELD_COLUMNS].iloc[i].to_numpy()
        start_date = panel.index[i] + pd.offsets.MonthBegin(1)
        leads = historical_maturity_leads([start_date])[0]
        options = market_options(config, conditional=True)
        options["maturity_leads"] = leads
        worlds, _ = generate_worlds(
            panel.iloc[:i],
            curve,
            sim["walk_forward_paths"],
            seed + j,
            config["assumptions"]["worlds"],
            sim["central_block_length"],
            sim["student_t_df"],
            sim["tail_bound"],
            methods=("bootstrap",),
            **options,
        )
        rows = search(policies, worlds, {})
        views = objective_views(rows, config["assumptions"]["funding_required"], require_stresses=False)
        realized = prepare_paths(
            "walk_forward",
            panel.equity_return.iloc[i + 1 : i + 73].to_numpy()[None, :],
            panel[YIELD_COLUMNS].iloc[i : i + 73].to_numpy()[None, :, :],
            safe_sleeve=sim["safe_sleeve"],
            maturity_leads=leads,
        )
        outcomes = {}
        for label in ("worst_world_cvar10", "central_cvar10", "robust_median_with_guardrail"):
            choice = views.get(label)
            if choice is None:
                continue
            policy = next(p for p in policies if p.name == choice["policy"])
            result = simulate(policy, realized)
            outcomes[label] = {
                "policy": policy.parameters(),
                "funded": bool(result.funded[0]),
                "surplus": float(result.surplus[0]),
                "shortfall": float(result.shortfall[0]),
            }
        record = {
            "start": str(start_date.date()),
            "calibration_end": str(panel.index[i - 1].date()),
            "calibration_months": i,
            "objective_views": views,
            "realized": outcomes,
            "status": "evaluated" if outcomes else "no feasible policy from prior calibration",
        }
        output.append(record)
        print(f"Walk-forward {record['start']}: {record['status']}", flush=True)
    return output


def sponsor_ranges(
    policy: Policy, primary: dict[str, MarketPaths], panel: pd.DataFrame, config: dict, seed: int
) -> list[dict]:
    """Conditional 2031->2033 ranges from representative simulated states.

    Quantiles are outcome ranges, not confidence intervals. A proposed dollar
    commitment is assessed across every continuation world; its unconditional
    success also requires funding operations. No commitment is approved here.
    """
    central_name = next(name for name in primary if name.startswith("bootstrap/base/"))
    state = simulate(policy, primary[central_name]).sponsor_state
    if state is None:
        raise ValueError("simulation did not reach the 2031 communication state")
    pv = matching_pv(state.curve, SPONSOR_MONTH, primary[central_name].maturity_leads)
    wealth = state.growth + state.safe_assets + state.coverage * pv
    # Total wealth can rise merely because locked claims become expensive.
    # Rank states by capacity AFTER subtracting the whole remaining liability,
    # so a higher floor mark-to-market does not masquerade as a richer sponsor.
    # Rank optional capacity in deadline CASH equivalents, so a rate-driven
    # mark-to-market increase does not swap a weak and strong sponsor state.
    terms = float(matching_maturities(SPONSOR_MONTH, primary[central_name].maturity_leads)[0])
    ordered = np.argsort((wealth - pv) / discount_factors(state.curve, np.array([terms]))[..., 0])
    results = []
    for index, quantile in enumerate(config["assumptions"]["sponsor_quantiles"]):
        pick = ordered[round(quantile * (len(ordered) - 1))]
        initial = State(
            state.growth[pick],
            state.safe_assets[pick],
            state.coverage[pick],
            state.curve[pick],
            SPONSOR_MONTH,
        )
        worlds, _ = generate_worlds(
            panel,
            initial.curve,
            config["simulation"]["sponsor_paths"],
            seed + index,
            config["assumptions"]["worlds"],
            config["simulation"]["central_block_length"],
            config["simulation"]["student_t_df"],
            config["simulation"]["tail_bound"],
            start_month=SPONSOR_MONTH,
            **market_options(config, conditional=True),
        )
        outcomes = {name: simulate(policy, market, initial=initial) for name, market in worlds.items()}
        summaries = {name: summarize(outcome, 0.05 / len(worlds)) for name, outcome in outcomes.items()}
        # Compare conservative lower ranges at 5%, 10%, and 25%, instead of
        # making q10-q90 a sacred communication rule.
        commitments = {
            f"q{level:02d}": min(row[f"q{level:02d}"] for row in summaries.values())
            for level in (5, 10, 25, 50)
        }
        risks = {
            label: max(commitment_failure_frequency(outcome, amount) for outcome in outcomes.values())
            for label, amount in commitments.items()
        }
        results.append(
            {
                "state_surplus_capacity_quantile": quantile,
                "state_wealth": float(wealth[pick]),
                "state_floor_cost": float(pv[pick]),
                "state_liability_pv": float(primary[central_name].pv[pick, SPONSOR_MONTH]),
                "state_curve": initial.curve.tolist(),
                "state_growth_assets": float(initial.growth),
                "state_risk_capital": float(risk_capital(wealth[pick], pv[pick])),
                "state_unmatched_safe_assets": float(initial.safe_assets),
                "state_signed_surplus_capacity": float(wealth[pick] - pv[pick]),
                "locked_coverage": float(initial.coverage),
                "worlds": summaries,
                "conservative_range_q10_to_q90": [
                    min(row["q10"] for row in summaries.values()),
                    min(row["q90"] for row in summaries.values()),
                ],
                "proposed_surplus_commitments": commitments,
                "worst_commitment_failure_frequency": risks,
                "facility_alpha_examples": {
                    str(alpha): {label: alpha * amount for label, amount in commitments.items()}
                    for alpha in config["assumptions"]["facility_alpha_examples"]
                },
                "communication_intervals": {
                    f"q{low:02d}_q{high:02d}": {
                        "range": [
                            min(r[f"q{low:02d}"] for r in summaries.values()),
                            max(r[f"q{high:02d}"] for r in summaries.values()),
                        ],
                        "per_world_empirical_containment": {
                            name: float(
                                np.mean(
                                    money_ge(
                                        outcome.surplus, min(r[f"q{low:02d}"] for r in summaries.values())
                                    )
                                    & money_ge(
                                        max(r[f"q{high:02d}"] for r in summaries.values()), outcome.surplus
                                    )
                                )
                            )
                            for name, outcome in outcomes.items()
                        },
                    }
                    for low, high in ((5, 95), (10, 90), (25, 75))
                },
            }
        )
    return results


def commitment_failure_frequency(outcome: Outcome, amount: float) -> float:
    """A committed amount must be deliverable AFTER operations are secured.

    A locked Treasury payout can differ by floating-point pennies far below
    our $1e-7 accounting tolerance. Equality is deliverable, not a failure;
    without this tolerance a deterministic distribution gets spurious risk.
    """
    if not np.isfinite(amount) or amount < 0:
        raise ValueError("commitment must be finite and nonnegative")
    return float(np.mean(~money_ge(outcome.surplus, amount) | ~outcome.funded))


def execution_and_stability(policies: list[Policy], worlds: dict[str, MarketPaths], config: dict) -> dict:
    """Same paths isolate execution effects and moderate local policy perturbations."""
    count = config["simulation"]["diagnostic_paths"]
    sample = {
        name: replace(
            m,
            returns=m.returns[:count],
            curves=m.curves[:count],
            pv=m.pv[:count],
            safe_gross=m.safe_gross[:count],
            floor_pv=m.floor_pv[:count] if m.floor_pv is not None else None,
            sampled_indices=None if m.sampled_indices is None else m.sampled_indices[:count],
        )
        for name, m in worlds.items()
    }
    output = {
        "paths_per_world": min(count, len(next(iter(sample.values())).returns)),
        "meaning": "common path diagnostic; not a separate final funding certificate",
        "policies": {},
    }
    alternate_safe = {
        name: prepare_paths(
            name,
            m.returns,
            m.curves,
            m.start_month,
            safe_sleeve="rolling_cash",
            maturity_leads=m.maturity_leads,
        )
        for name, m in sample.items()
    }
    for policy in policies:
        base = evaluate(policy, sample, {})
        variants = {(f, policy.transaction_cost_bps) for f in config["policy"]["rebalance_sensitivity"]}
        variants.update(
            (policy.rebalance_months, c) for c in config["policy"]["transaction_cost_sensitivity"]
        )
        execution = []
        for frequency, cost in sorted(variants):
            row = evaluate(replace(policy, rebalance_months=frequency, transaction_cost_bps=cost), sample, {})
            execution.append(
                {
                    "rebalance_months": frequency,
                    "transaction_cost_bps": cost,
                    "robust_cvar10": row["robust_cvar10"],
                    "central_median": row["central_median"],
                    "funding_success": row["worst_funding_rate"],
                    "mean_costs": float(
                        np.mean([w["mean_transaction_costs"] for w in row["worlds"].values()])
                    ),
                    "mean_traded_dollars": float(
                        np.mean([w["mean_gross_traded_dollars"] for w in row["worlds"].values()])
                    ),
                }
            )
        stability = []
        keys = (
            ("base_growth",)
            if policy.kind == "static"
            else ("base_growth", "time_derisk", "risk_capacity_target")
        )
        for key in keys:
            for delta in (-0.05, 0.05):
                value = getattr(policy, key) + delta
                if not 0 <= value <= 1 or (key == "risk_capacity_target" and value == 0):
                    continue
                row = evaluate(replace(policy, **{key: value}), sample, {})
                stability.append(
                    {
                        "parameter": key,
                        "value": value,
                        "delta_cvar10": row["robust_cvar10"] - base["robust_cvar10"],
                        "delta_central_median": row["central_median"] - base["central_median"],
                        "funding_success": row["worst_funding_rate"],
                    }
                )
        buffered = (
            evaluate(
                replace(
                    policy, floor_price_buffer_bps=config["assumptions"]["floor_price_buffer_sensitivity_bps"]
                ),
                sample,
                {},
            )
            if "floor_price_buffer_sensitivity_bps" in config["assumptions"]
            else None
        )
        cash = evaluate(policy, alternate_safe, {})
        output["policies"][policy.name] = {
            "execution": execution,
            "local_stability": stability,
            "floor_acquisition_price_sensitivity": None
            if buffered is None
            else {
                "extra_bps": config["assumptions"]["floor_price_buffer_sensitivity_bps"],
                "funding_success": buffered["worst_funding_rate"],
                "delta_cvar10": buffered["robust_cvar10"] - base["robust_cvar10"],
                "delta_central_median": buffered["central_median"] - base["central_median"],
            },
            "rolling_cash_sensitivity": {
                "funding_success": cash["worst_funding_rate"],
                "delta_cvar10": cash["robust_cvar10"] - base["robust_cvar10"],
                "delta_central_median": cash["central_median"] - base["central_median"],
            },
        }
    return output


def structural_experiments(seed: int = 70131) -> dict:
    """SYNTHETIC controls diagnose rational behavior; never replace public market data."""
    count, months = 4096, 24
    curve = np.full((count, months + 1, 15), 0.05)
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(count, months))
    shock = 0.05 * signs
    laws = {
        "certain_positive_excess": np.full_like(shock, np.log1p(0.10) / 12),
        "zero_arithmetic_equity_premium": 0.05 / 12 - np.log(np.cosh(0.05)) + shock,
        "high_positive_premium": np.log1p(0.40) / 12 - np.log(np.cosh(0.05)) + shock,
        "locked_floor_severe_losses": np.full_like(shock, np.log(0.7) / 12),
    }
    output = {"label": "SYNTHETIC behavior controls, not production forecasts", "experiments": {}}
    policies = [Policy(f"surplus_{round(x * 100)}", x, kind="static") for x in (0, 0.25, 0.5, 1)]
    for label, logs in laws.items():
        market = prepare_paths(label, np.expm1(logs), curve, 48, safe_sleeve="deadline_treasury")
        state = State(np.zeros(count), np.full(count, 100000.0), np.ones(count), curve[:, 0], 48)
        rows = []
        for policy in policies:
            result = summarize(simulate(policy, market, initial=state))
            rows.append(
                {
                    "risk_fraction": policy.base_growth,
                    "funding_success": result["funding_success"],
                    "cvar10": result["cvar10"],
                    "median": result["q50"],
                    "mean": result["mean_surplus"],
                }
            )
        winner = max(rows, key=lambda r: r["cvar10"])
        if not all(r["funding_success"] == 1 for r in rows):
            raise ValueError("structural bug: surplus equity damaged fully locked operations")
        if label in ("certain_positive_excess", "high_positive_premium") and winner["risk_fraction"] == 0:
            raise ValueError("structural bug: surplus policy ignored positive excess return")
        if label == "zero_arithmetic_equity_premium" and winner["risk_fraction"] != 0:
            raise ValueError("structural bug: unnecessary volatility improved controlled downside objective")
        output["experiments"][label] = {"policies": rows, "best_cvar_risk_fraction": winner["risk_fraction"]}
    return output


def economic_ablations(
    policies: list[Policy],
    worlds: dict[str, MarketPaths],
    diagnostics: dict,
    panel: pd.DataFrame,
    observed_curve: Array,
    config: dict,
) -> dict:
    """Paired attribution controls, NOT extra probability worlds or selection targets."""
    from scipy.special import expit

    count = config["simulation"]["diagnostic_paths"]
    output = {
        "paths_per_world": min(count, len(next(iter(worlds.values())).returns)),
        "meaning": "One change at a time on identical shocks; controls diagnose causal drivers, not approved forecasts",
        "controls": {},
    }
    for name, market in worlds.items():
        m = replace(
            market,
            returns=market.returns[:count],
            curves=market.curves[:count],
            pv=market.pv[:count],
            safe_gross=market.safe_gross[:count],
            floor_pv=market.floor_pv[:count],
            sampled_indices=None if market.sampled_indices is None else market.sampled_indices[:count],
        )
        convention = diagnostics["world_return_conventions"][name]
        premium = convention["annual_equity_risk_premium"]
        moment = convention["monthly_log_price_moment"]
        mu = np.log1p(np.expm1(m.curves[:, :-1, 9]) + premium) / 12 - moment
        old_geo = (
            0.04
            if "/conservative/" in name or name.endswith("/conservative")
            else 0.065
            if "/base/" in name or name.endswith("/base")
            else 0.09
        )
        variants = {
            "current": m,
            "old_total_geometric_assumption": replace(
                m, returns=np.expm1(np.log1p(m.returns) - mu + np.log1p(old_geo) / 12)
            ),
            "equity_sequence_reversed_only": replace(m, returns=m.returns[:, ::-1]),
            "no_post_start_rate_changes": prepare_paths(
                name,
                m.returns,
                np.repeat(m.curves[:, 0, None, :], m.curves.shape[1], axis=1),
                safe_sleeve=m.safe_sleeve,
                maturity_leads=m.maturity_leads,
            ),
        }
        if name.startswith("bootstrap/"):
            bounds = tuple(config["simulation"]["yield_bounds"])
            latent = bounded_yield_state(m.curves, bounds)
            shifted = latent - latent[:, 0, None, :] + bounded_yield_state(observed_curve[:15], bounds)
            curves = bounds[0] + (bounds[1] - bounds[0]) * expit(shifted)
            fixed_mu = np.log1p(np.expm1(curves[:, :-1, 9]) + premium) / 12 - moment
            variants["fixed_observed_opening_curve_control"] = prepare_paths(
                name,
                np.expm1(np.log1p(m.returns) - mu + fixed_mu),
                curves,
                safe_sleeve=m.safe_sleeve,
                maturity_leads=m.maturity_leads,
            )
        output["controls"][name] = {
            label: {p.name: summarize(simulate(p, variant)) for p in policies}
            for label, variant in variants.items()
        }
    return output
