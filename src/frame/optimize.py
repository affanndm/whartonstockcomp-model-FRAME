"""Reproducible finite policy search, funding constraints, and downside comparisons."""

import json
from dataclasses import replace
from itertools import product
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, binom, norm

from frame.case import CONTRIBUTIONS, OBLIGATIONS, OPENING_DATE, SPONSOR_MONTH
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
    excluded = outcome.excluded_probability
    retained = 1 - excluded
    quantiles = np.array(
        [0.0 if q <= excluded else np.quantile(values, (q - excluded) / retained) for q in levels]
    )
    ordered = np.sort(values)
    mass = max(0.1 - excluded, 0) * count / retained
    whole = int(mass)
    remainder = mass - whole
    tail_sum = ordered[:whole].sum() + (remainder * ordered[whole] if remainder > 0 else 0)
    successes = int(outcome.funded.sum())
    # Influence-function precision is conditional on the simulated world. It
    # cannot quantify whether our return or curve model is right.
    q10 = float(quantiles[1])
    influence = q10 + retained * np.minimum(values - q10, 0) / 0.1
    return {
        "paths": count,
        "funding_success": retained * successes / count,
        "retained_state_simulated_funding_success": successes / count,
        "excluded_opening_probability": excluded,
        "funding_lower_bound": retained * lower_funding_bound(successes, count, alpha),
        **{
            f"q{round(level * 100):02d}": float(value) for level, value in zip(levels, quantiles, strict=True)
        },
        "cvar10": float(tail_sum * retained / count / 0.1),
        "mean_surplus": float(retained * values.mean()),
        "cvar10_mc_standard_error": float(influence.std(ddof=1) / np.sqrt(count)) if count > 1 else None,
        "quantile_mc_intervals_95": {
            f"q{round(q * 100):02d}": [0.0, 0.0]
            if q <= excluded
            else [
                float(ordered[max(0, int(binom.ppf(0.025, count, max(q - excluded, 0) / retained)) - 1)]),
                float(ordered[min(count - 1, int(binom.ppf(0.975, count, max(q - excluded, 0) / retained)))]),
            ]
            for q in (0.1, 0.5)
        },
        "probability_surplus_positive": float(retained * np.mean(values > 0)),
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
    rows: list[dict],
    required: float,
    *,
    require_stresses: bool = True,
    equivalence_dollars: float = 500,
    point_frontier: bool = True,
) -> dict | None:
    """Constraint first; maximize worst-world CVaR10, preferring simple nearby scores.

    Equivalence tolerance is a team policy for avoiding false dollar precision,
    not a statistical proof of equivalence. Fresh validation must support ranking.
    """
    if not 0 < required < 1 or equivalence_dollars < 0:
        raise ValueError("invalid funding threshold or score tolerance")
    feasible = (
        pareto_frontier(rows, required, require_stresses=require_stresses)
        if point_frontier
        else [
            r
            for r in rows
            if r["worst_funding_lower_bound"] >= required
            and (r["stress_pass"] or not require_stresses)
            and r.get("uncertainty_status") != "clearly_dominated"
        ]
    )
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


def paired_comparison(first: Outcome, second: Outcome, replications: int, seed: int) -> dict:
    """First-minus-second paired path bootstrap, never independent resampling.

    Partitioning avoids sorting huge path arrays repeatedly. Fractional tail
    mass and NumPy's linear quantile convention match summarize(). Bootstrap
    intervals measure finite simulation error only, conditional on this world.
    """
    a, b = first.surplus, second.surplus
    if a.shape != b.shape or len(a) < 20 or replications < 100:
        raise ValueError("paired bootstrap needs aligned paths and sufficient replications")
    n = len(a)
    if first.excluded_probability != second.excluded_probability:
        raise ValueError("paired outcomes must share excluded-state mass")
    excluded = first.excluded_probability
    retained = 1 - excluded
    probabilities = tuple(max(q - excluded, 0) / retained for q in (0.1, 0.5))
    positions = [
        (int(np.floor(q * (n - 1))), int(np.ceil(q * (n - 1))), q * (n - 1) % 1) for q in probabilities
    ]
    mass = n * max(0.1 - excluded, 0) / retained
    whole = int(mass)
    kth = sorted({whole, *[i for low, high, _ in positions for i in (low, high)]})

    def metrics(values: Array) -> Array:
        ordered = np.partition(values, kth, axis=-1)
        quantiles = [
            np.zeros(ordered.shape[:-1])
            if q <= excluded
            else ordered[..., low] * (1 - fraction) + ordered[..., high] * fraction
            for q, (low, high, fraction) in zip((0.1, 0.5), positions, strict=True)
        ]
        tail = (ordered[..., :whole].sum(axis=-1) + (mass - whole) * ordered[..., whole]) * retained / n / 0.1
        return np.stack((quantiles[0], tail, quantiles[1]), axis=-1)

    differences = np.empty((replications, 3))
    rng = np.random.default_rng(seed)
    for offset in range(0, replications, 16):
        count = min(16, replications - offset)
        indices = rng.integers(0, n, (count, n))
        differences[offset : offset + count] = metrics(a[indices]) - metrics(b[indices])
    points = metrics(a) - metrics(b)
    baseline_median = float(metrics(b)[2])
    result = {}
    for index, name in enumerate(("q10", "cvar10", "median")):
        interval = np.quantile(differences[:, index], [0.025, 0.975])
        difference = float(points[index])
        result[name] = {
            "difference_dollars": difference,
            "paired_standard_error": float(differences[:, index].std(ddof=1)),
            "paired_interval_95": interval.tolist(),
            "statistically_unresolved": bool(interval[0] <= 0 <= interval[1]),
            "percent_opening_wealth": difference / CONTRIBUTIONS[0].amount * 100,
            "percent_total_contributions": difference / sum(c.amount for c in CONTRIBUTIONS) * 100,
            "percent_baseline_median_surplus": None
            if baseline_median == 0
            else difference / baseline_median * 100,
        }
    positive = int(np.sum(first.funded & ~second.funded))
    negative = int(np.sum(second.funded & ~first.funded))

    # A zero-discordance bootstrap would falsely imply EXACT equal true funding
    # probabilities. Exact marginal discordance bounds instead stay nonzero.
    def upper(count: int) -> float:
        return 1 - lower_funding_bound(n - count, n, 0.0125)

    result["funding"] = {
        "difference": retained * (positive - negative) / n,
        "discordant_paths": positive + negative,
        "paired_difference_interval_95_conservative": [
            retained * (lower_funding_bound(positive, n, 0.0125) - upper(negative)),
            retained * (upper(positive) - lower_funding_bound(negative, n, 0.0125)),
        ],
    }
    for name, first_values, second_values in (
        ("mean_surplus", a, b),
        ("transaction_costs", first.total_costs, second.total_costs),
        ("turnover", first.gross_turnover, second.gross_turnover),
    ):
        values = np.asarray(first_values if first_values is not None else np.zeros(n)) - np.asarray(
            second_values if second_values is not None else np.zeros(n)
        )
        if name == "mean_surplus":
            values = retained * values
        delta, se = float(values.mean()), float(values.std(ddof=1) / np.sqrt(n))
        result[name] = {
            "difference_dollars": delta,
            "paired_standard_error": se,
            "paired_interval_95": [delta - 1.96 * se, delta + 1.96 * se],
            "conditioning": "excluded states assigned zero surplus"
            if name == "mean_surplus"
            else "retained modeled states; implementation costs in excluded states are unknown",
        }
    return {
        "paths": n,
        "bootstrap_replications": replications,
        "bootstrap_seed": seed,
        "metrics": result,
        "meaning": "conditional finite-simulation uncertainty; first minus second, SAME resampled path indices; no real-world uncertainty claim",
    }


def paired_policy_evidence(
    policies: list[Policy], worlds: dict[str, MarketPaths], config: dict, seed: int
) -> dict:
    """Prespecified 0/5/10 pairs plus dynamic-frontier comparisons to those references."""
    by_name = {p.name: p for p in policies}
    pairs = []
    for rule in ("full_current_floor", "contribution_aware"):
        reference = [
            p
            for p in policies
            if p.kind == "static" and p.funding_rule == rule and p.base_growth in (0, 0.05, 0.1)
        ]
        pairs.extend((a.name, b.name) for a in reference for b in reference if a.base_growth > b.base_growth)
        pairs.extend(
            (a.name, b.name)
            for a in policies
            if a.kind == "frame" and a.funding_rule == rule
            for b in reference
        )
    # Funding timing has no structural operating-equivalence claim, because
    # the alternatives lock different 2027 nominal coverage.
    pairs.extend(
        (a.name, b.name)
        for a in policies
        for b in policies
        if a.kind == b.kind == "static"
        and a.base_growth == b.base_growth
        and a.base_growth in (0, 0.05, 0.1)
        and a.funding_rule == "contribution_aware"
        and b.funding_rule == "full_current_floor"
    )
    output = {}
    for world_index, (name, market) in enumerate(worlds.items()):
        outcomes = {p.name: simulate(p, market) for p in policies}
        for first, second in pairs:
            key = f"{first} minus {second}"
            row = paired_comparison(
                outcomes[first],
                outcomes[second],
                config["simulation"]["paired_bootstrap_replications"],
                seed + world_index,
            )
            row["practical_materiality_diagnostic"] = {
                "dollars": config["assumptions"]["equivalence_dollars"],
                "meaning": "diagnostic only; not a client utility or statistical equivalence proof",
            }
            p, q = by_name[first], by_name[second]
            row["operating_cashflow_structural_equivalence"] = (
                p.funding_rule == q.funding_rule == "full_current_floor"
                and p.rebalance_months == q.rebalance_months
                and p.transaction_cost_bps == q.transaction_cost_bps
                and p.floor_price_buffer_bps == q.floor_price_buffer_bps
            )
            output.setdefault(key, {"policies": [first, second], "worlds": {}})["worlds"][name] = row
        print(f"Paired uncertainty: {name}, {len(pairs)} comparisons", flush=True)
    return output


def uncertainty_frontier(rows: list[dict], evidence: dict, required: float, materiality: float) -> list[dict]:
    """Retain estimated dominance unless paired evidence establishes a clear witness.

    This conservative witness test requires nonnegative downside intervals in
    EVERY core world and central-median evidence, plus a material improvement.
    Funding equivalence is structural only for identical full-Floor execution
    rules: before coverage=1 neither policy can expose mandatory capital.
    Unmatched contribution-aware funding is never granted this equivalence.
    Conservative Bonferroni normal intervals use the paired-bootstrap SE;
    reported marginal intervals alone are not a simultaneous dominance proof.
    """
    estimated = pareto_frontier(rows, required)
    estimated_names = {r["policy"]["name"] for r in estimated}
    feasible = [r for r in rows if r["worst_funding_lower_bound"] >= required and r["stress_pass"]]
    by_name = {r["policy"]["name"]: r for r in feasible}
    family_tests = max(1, sum(len(p["worlds"]) * 3 for p in evidence.values()))
    critical = float(norm.ppf(1 - 0.05 / family_tests))
    for row in feasible:
        name = row["policy"]["name"]
        status = (
            "non_dominated" if name in estimated_names else "estimated_dominated_statistically_unresolved"
        )
        witnesses = []
        for comparison in evidence.values():
            first, second = comparison["policies"]
            if first not in by_name or second not in by_name or name not in (first, second):
                continue
            direction = 1 if name == second else -1
            rival = first if direction == 1 else second
            comparisons = comparison["worlds"]
            if not all(v["operating_cashflow_structural_equivalence"] for v in comparisons.values()):
                continue
            intervals = []
            for world, item in comparisons.items():
                for metric in ("q10", "cvar10"):
                    metric_row = item["metrics"][metric]
                    low = metric_row["difference_dollars"] - critical * metric_row["paired_standard_error"]
                    high = metric_row["difference_dollars"] + critical * metric_row["paired_standard_error"]
                    intervals.append((low, high) if direction == 1 else (-high, -low))
                if world == row["central_environment"].removeprefix("primary/"):
                    metric_row = item["metrics"]["median"]
                    low = metric_row["difference_dollars"] - critical * metric_row["paired_standard_error"]
                    high = metric_row["difference_dollars"] + critical * metric_row["paired_standard_error"]
                    intervals.append((low, high) if direction == 1 else (-high, -low))
            if (
                intervals
                and all(low >= 0 for low, _ in intervals)
                and any(low > materiality for low, _ in intervals)
            ):
                witnesses.append(rival)
        row["uncertainty_status"] = "clearly_dominated" if witnesses else status
        row["clear_dominance_witnesses"] = witnesses
        row["dominance_interval_method"] = (
            "Bonferroni normal intervals using paired-bootstrap SE across all reported paired metrics; conservative conditional witness, not universal dominance"
        )
    return [r for r in feasible if r["uncertainty_status"] != "clearly_dominated"]


def market_options(config: dict, *, conditional: bool = False) -> dict:
    """Shared valuation/execution clock; conditional states skip the 2027 bridge."""
    sim = config["simulation"]
    return {
        "safe_sleeve": sim["safe_sleeve"],
        "yield_bounds": tuple(sim["yield_bounds"]),
        "maturity_leads": np.asarray(sim["maturity_leads"]) if "maturity_leads" in sim else None,
        "opening_changes": None
        if conditional or "opening_curve_file" not in sim
        else pd.read_csv(sim["opening_curve_file"]).to_numpy(),
        "return_base_rf": sim.get("return_base_rf"),
        "rate_pass_through": sim.get("rate_pass_through", 1.0),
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
            core_names.extend(
                name
                for name in names
                if config["simulation"].get("parametric_role", "core") == "core" or "/bootstrap/" in name
            )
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
        options["return_base_rf"] = float(np.expm1(curve[9]))
        # A constant, prespecified 2/4/6% historical ERP scenario menu is a
        # TEAM assumption, not today's observed 4.14% Damodaran estimate.
        # Today's valuation evidence must not enter historical calibrations.
        historical_worlds = {
            name: {**value, "annual_equity_risk_premium": premium}
            for (name, value), premium in zip(
                config["assumptions"]["worlds"].items(), (0.02, 0.04, 0.06), strict=True
            )
        }
        worlds, _ = generate_worlds(
            panel.iloc[:i],
            curve,
            sim["walk_forward_paths"],
            seed + j,
            historical_worlds,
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
            "forward_worlds": historical_worlds,
            "historical_world_convention": "prespecified constant ERP scenarios; no current implied-ERP observation enters historical decisions",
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
        core_names = list(worlds)
        # Conditional refits use the ACTUAL 2031 curve and holdings; neither the
        # 2027 opening distribution nor a fresh $300k enters this continuation.
        extra = [
            {"label": f"refit_{i}", "parameter_seed": 77311 + i, "methods": ("student_t",)}
            for i in range(min(3, config["simulation"].get("parameter_resamples", 0)))
        ]
        extra.append(
            {"label": "partial_rate_pass_through", "rate_pass_through": 0.5, "methods": ("bootstrap",)}
        )
        extra.append({"label": "no_rate_pass_through", "rate_pass_through": 0.0, "methods": ("bootstrap",)})
        for scenario in extra:
            label = scenario["label"]
            options = {
                **market_options(config, conditional=True),
                **{key: value for key, value in scenario.items() if key != "label"},
            }
            additional, _ = generate_worlds(
                panel,
                initial.curve,
                config["simulation"]["sponsor_paths"],
                seed + index,
                config["assumptions"]["worlds"],
                config["simulation"]["central_block_length"],
                config["simulation"]["student_t_df"],
                config["simulation"]["tail_bound"],
                start_month=SPONSOR_MONTH,
                **options,
            )
            worlds.update({f"{label}/{name}": market for name, market in additional.items()})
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
                "core_range_q10_q90": [
                    min(summaries[name]["q10"] for name in core_names),
                    max(summaries[name]["q90"] for name in core_names),
                ],
                "uncertainty_range_q10_q90": [
                    min(row["q10"] for row in summaries.values()),
                    max(row["q90"] for row in summaries.values()),
                ],
                "continuation_world_count": len(worlds),
                "commitment_delivery_and_flexibility": {
                    label: {
                        "worst_operating_funding": min(s["funding_success"] for s in summaries.values()),
                        "worst_commitment_delivery_probability": 1 - risks[label],
                        "worst_median_retained_flexibility": min(
                            float(np.median(np.maximum(outcome.surplus - amount, 0)))
                            for outcome in outcomes.values()
                        ),
                    }
                    for label, amount in commitments.items()
                },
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
            excluded_opening_probability=m.excluded_opening_probability,
        )
        for name, m in sample.items()
    }

    def evaluation(policy: Policy, market: dict) -> dict:
        row = evaluate(policy, market, {})
        if config["simulation"].get("parametric_role") == "challenger":
            aggregate(row, [name for name in market if name.startswith("bootstrap/")])
        return row

    for policy in policies:
        base = evaluation(policy, sample)
        baseline_outcomes = {name: simulate(policy, m) for name, m in sample.items()}
        variants = {(f, policy.transaction_cost_bps) for f in config["policy"]["rebalance_sensitivity"]}
        variants.update(
            (policy.rebalance_months, c) for c in config["policy"]["transaction_cost_sensitivity"]
        )
        execution = []
        for frequency, cost in sorted(variants):
            alternative = replace(policy, rebalance_months=frequency, transaction_cost_bps=cost)
            row = evaluation(alternative, sample)
            execution.append(
                {
                    "rebalance_months": frequency,
                    "transaction_cost_bps": cost,
                    "robust_cvar10": row["robust_cvar10"],
                    "robust_q10": row["robust_q10"],
                    "central_median": row["central_median"],
                    "funding_success": row["worst_funding_rate"],
                    "mean_costs": float(
                        np.mean([w["mean_transaction_costs"] for w in row["worlds"].values()])
                    ),
                    "mean_traded_dollars": float(
                        np.mean([w["mean_gross_traded_dollars"] for w in row["worlds"].values()])
                    ),
                    "worlds": row["worlds"],
                    "paired_vs_reference": {
                        name: paired_comparison(simulate(alternative, m), baseline_outcomes[name], 199, 881)
                        for name, m in sample.items()
                    }
                    if policy.kind == "static" and policy.base_growth in (0, 0.05, 0.1)
                    else {},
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
                row = evaluation(replace(policy, **{key: value}), sample)
                stability.append(
                    {
                        "parameter": key,
                        "value": value,
                        "delta_cvar10": row["robust_cvar10"] - base["robust_cvar10"],
                        "delta_q10": row["robust_q10"] - base["robust_q10"],
                        "delta_central_median": row["central_median"] - base["central_median"],
                        "funding_success": row["worst_funding_rate"],
                    }
                )
        buffered = (
            evaluation(
                replace(
                    policy, floor_price_buffer_bps=config["assumptions"]["floor_price_buffer_sensitivity_bps"]
                ),
                sample,
            )
            if "floor_price_buffer_sensitivity_bps" in config["assumptions"]
            else None
        )
        cash = evaluation(policy, alternate_safe)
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
                "delta_q10": cash["robust_q10"] - base["robust_q10"],
                "delta_central_median": cash["central_median"] - base["central_median"],
                "worlds": cash["worlds"],
                "paired_vs_deadline_treasury": {
                    name: paired_comparison(simulate(policy, m), baseline_outcomes[name], 199, 881)
                    for name, m in alternate_safe.items()
                }
                if policy.kind == "static" and policy.base_growth in (0, 0.05, 0.1)
                else {},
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
                excluded_opening_probability=m.excluded_opening_probability,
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


def opening_feasibility(policies: list[Policy], worlds: dict[str, MarketPaths], required: float) -> dict:
    """Chance-constraint feasibility of the TESTED menu, distinct from a PV gap.

    The future contribution has planning PV but is neither current wealth nor
    secured coverage. NO FEASIBLE POLICY is scoped to the tested menu/model,
    never a claim that mathematics proves every conceivable strategy impossible.
    """
    rows = search(policies, worlds, {})
    best_lower = max(r["worst_funding_lower_bound"] for r in rows)
    best_point = max(r["worst_funding_rate"] for r in rows)
    safe = min(policies, key=lambda p: (p.funding_rule != "full_current_floor", p.base_growth))
    states = {}
    for name, market in worlds.items():
        cost = market.floor_pv[:, 0]
        future = CONTRIBUTIONS[1].amount * discount_factors(market.curves[:, 0], np.array([1.0]))[..., 0]
        outcome = simulate(safe, market, record=True)
        states[name] = {
            "current_wealth": CONTRIBUTIONS[0].amount,
            "secured_coverage_before_purchase": 0,
            "known_future_contribution": CONTRIBUTIONS[1].amount,
            "full_current_matching_cost_q05_q50_q95": np.quantile(cost, [0.05, 0.5, 0.95]).tolist(),
            "secured_coverage_after_initial_safe_purchase_q05_q50_q95": np.quantile(
                outcome.trace["coverage"][:, 0], [0.05, 0.5, 0.95]
            ).tolist(),
            "projected_funding_capacity_q05_q50_q95": np.quantile(
                CONTRIBUTIONS[0].amount + future, [0.05, 0.5, 0.95]
            ).tolist(),
            "deterministic_PV_gap_q05_q50_q95": np.quantile(
                CONTRIBUTIONS[0].amount + future - cost, [0.05, 0.5, 0.95]
            ).tolist(),
            "safest_candidate": safe.name,
            "maximum_modeled_shortfall": float(outcome.shortfall.max()),
            "minimum_modeled_shortfall": float(outcome.shortfall.min()),
            "shortfall_q95": float(np.quantile(outcome.shortfall, 0.95)),
            "excluded_unpriced_state_mass": market.excluded_opening_probability,
        }
    return {
        "classification": "FEASIBLE"
        if best_lower >= required
        else "MARGINAL"
        if best_point >= required
        else "NO FEASIBLE POLICY",
        "scope": "tested policy menu and designated simulated worlds; deterministic PV capacity is not security",
        "best_worst_world_lower_bound": best_lower,
        "best_worst_world_success_estimate": best_point,
        "funding_required": required,
        "worlds": states,
    }


def historical_failure_attribution(panel: pd.DataFrame, safe_policy: Policy, safe_sleeve: str) -> list[dict]:
    """Reconcile each failed replay with an EXACT signed wealth-minus-reserve ledger.

    Opening gap + contribution + sleeve P/L - unprotected liability repricing
    - costs = terminal signed capacity. Counterfactual effects are reported
    separately because they interact; they must not be added as causal shares.
    """
    records = historical_windows([safe_policy], panel, safe_sleeve=safe_sleeve)[safe_policy.name]
    result = []
    for window in records["windows"]:
        if window["funded"]:
            continue
        start = pd.Timestamp(window["start"]) - pd.offsets.MonthEnd(1)
        index = panel.index.get_loc(start)
        curve = panel[YIELD_COLUMNS].iloc[index : index + 73].to_numpy()[None, :]
        returns = panel.equity_return.iloc[index + 1 : index + 73].to_numpy()[None, :]
        leads = historical_maturity_leads([pd.Timestamp(window["start"])])
        market = prepare_paths(
            "failure_attribution", returns, curve, safe_sleeve=safe_sleeve, maturity_leads=leads
        )
        outcome = simulate(safe_policy, market, record=True)
        trace = outcome.trace
        safe_pnl = float(np.sum(trace["safe_assets"] * (market.safe_gross - 1)))
        growth_pnl = float(np.sum(trace["growth"] * market.returns))
        unprotected = (1 - trace["coverage"]) * np.diff(market.floor_pv, axis=1)
        initial_gap = CONTRIBUTIONS[0].amount - float(market.floor_pv[0, 0])
        signed = (
            initial_gap
            + CONTRIBUTIONS[1].amount
            + safe_pnl
            + growth_pnl
            - float(unprotected.sum())
            - float(outcome.total_costs[0])
        )
        if not np.isclose(signed, outcome.wealth[0] - outcome.reserve[0], rtol=0, atol=1e-6):
            raise ValueError("historical failure attribution did not reconcile")
        variants = {
            "zero_transaction_costs": (replace(safe_policy, transaction_cost_bps=0), market),
            "opening_curve_held_fixed": (
                safe_policy,
                prepare_paths(
                    "fixed_curve",
                    returns,
                    np.repeat(curve[:, :1], 73, axis=1),
                    safe_sleeve=safe_sleeve,
                    maturity_leads=leads,
                ),
            ),
            "rolling_cash_proxy": (
                safe_policy,
                prepare_paths("cash_proxy", returns, curve, safe_sleeve="rolling_cash", maturity_leads=leads),
            ),
            "ideal_liability_dates": (
                safe_policy,
                prepare_paths("ideal_dates", returns, curve, safe_sleeve=safe_sleeve),
            ),
        }
        result.append(
            {
                "start": window["start"],
                "classification": "mandatory capital inadequate under realized rate path; no resurrection equity budget",
                "signed_terminal_capacity": float(signed),
                "operating_shortfall_including_completion_costs": float(outcome.shortfall[0]),
                "exact_ledger": {
                    "opening_wealth_minus_matching_cost": initial_gap,
                    "2028_contribution": CONTRIBUTIONS[1].amount,
                    "safe_sleeve_pnl": safe_pnl,
                    "growth_pnl": growth_pnl,
                    "unfunded_remainder_repricing_before_contribution": -float(unprotected[:, :12].sum()),
                    "unfunded_remainder_repricing_after_contribution": -float(unprotected[:, 12:].sum()),
                    "transaction_costs": -float(outcome.total_costs[0]),
                },
                "delayed_contribution_mechanism": "known inflow cannot be held as 2027 matching assets; pre-2028 unfunded repricing quantifies that exposure, not an invented early deposit",
                "rounding_exposure_upper_bound_dollars": float(
                    (market.floor_pv * 100 / -OBLIGATIONS[0].amount).max()
                ),
                "separate_nonadditive_counterfactuals": {
                    name: {
                        "shortfall": float(alternative.shortfall[0]),
                        "signed_capacity_change": float(
                            alternative.wealth[0] - alternative.reserve[0] - signed
                        ),
                    }
                    for name, (p, m) in variants.items()
                    for alternative in [simulate(p, m)]
                },
            }
        )
    return result


def mapping_attribution(
    policies: list[Policy], panel: pd.DataFrame, curve: Array, config: dict, seed: int
) -> dict:
    """Small one-factor return diagnostics with identical shocks, never objective worlds."""
    sim = config["simulation"]
    options = market_options(config)
    output = {
        "rate_pass_through": {},
        "ERP_volatility": {},
        "role": "one-factor diagnostics, not extra max-min worlds",
    }
    for pass_through in sim["rate_pass_through_sensitivity"]:
        worlds, diagnostic = generate_worlds(
            panel,
            curve,
            sim["diagnostic_paths"],
            seed,
            config["assumptions"]["worlds"],
            sim["central_block_length"],
            sim["student_t_df"],
            sim["tail_bound"],
            **{**options, "rate_pass_through": pass_through},
        )
        output["rate_pass_through"][str(pass_through)] = {
            "policies": {p.name: evaluate(p, worlds, {}) for p in policies},
            "return_moments": diagnostic["world_return_conventions"],
        }
    assumptions = config["assumptions"]["worlds"]
    base_premium = assumptions["base"]["annual_equity_risk_premium"]
    worlds_settings = {
        "base_normal": {"annual_equity_risk_premium": base_premium, "equity_volatility_scale": 1},
        "base_high_vol": {
            "annual_equity_risk_premium": base_premium,
            "equity_volatility_scale": assumptions["conservative"]["equity_volatility_scale"],
        },
        "base_low_vol": {
            "annual_equity_risk_premium": base_premium,
            "equity_volatility_scale": assumptions["favorable"]["equity_volatility_scale"],
        },
        "low_ERP_normal_vol": {
            "annual_equity_risk_premium": assumptions["conservative"]["annual_equity_risk_premium"],
            "equity_volatility_scale": 1,
        },
        "high_ERP_normal_vol": {
            "annual_equity_risk_premium": assumptions["favorable"]["annual_equity_risk_premium"],
            "equity_volatility_scale": 1,
        },
    }
    worlds, diagnostic = generate_worlds(
        panel,
        curve,
        sim["diagnostic_paths"],
        seed,
        worlds_settings,
        sim["central_block_length"],
        sim["student_t_df"],
        sim["tail_bound"],
        **options,
    )
    output["ERP_volatility"] = {
        "policies": {p.name: evaluate(p, worlds, {}) for p in policies},
        "return_moments": diagnostic["world_return_conventions"],
    }
    return output
