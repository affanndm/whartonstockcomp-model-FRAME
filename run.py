"""One entry point: load real data, search policy, validate, and report evidence."""

import argparse
import json
import subprocess
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path

import numpy as np
import yaml

from frame.case import CONTRIBUTIONS, OBLIGATIONS, OPENING_DATE
from frame.data import (
    load_data,
    methodology_comparison,
    opening_curve_changes,
    settlement_curve_changes,
    treasury_securities,
)
from frame.floor import (
    coupon_matching_check,
    current_liability_table,
    discount_factors,
    floor_priority_diagnostic,
    liability_pv,
    strip_ladder,
)
from frame.market import generate_worlds, rate_holdout, stress_paths
from frame.optimize import (
    aggregate,
    candidates,
    economic_ablations,
    execution_and_stability,
    finalists,
    historical_failure_attribution,
    historical_windows,
    mapping_attribution,
    market_options,
    objective_views,
    opening_feasibility,
    paired_policy_evidence,
    pareto_frontier,
    search,
    select,
    sponsor_ranges,
    structural_experiments,
    summarize,
    uncertainty_frontier,
    validate_finalists,
    walk_forward,
)
from frame.policy import Policy
from frame.report import (
    MODEL1_MODULES,
    MODEL1_TESTS,
    environment_report,
    evidence_bundle,
    forward_anchor,
    freeze_record,
    path_profiles,
    policy_diagnostics,
    print_report,
    quality_checks,
    research_readiness,
    save_report,
    update_readme_result,
)
from frame.simulation import simulate

ROOT = Path(__file__).resolve().parent


def load_config(path: Path) -> tuple[dict, str]:
    """Read one research config; reject incompatible counts and hidden defaults."""
    body = path.read_bytes()
    config = yaml.safe_load(body)
    if not isinstance(config, dict) or set(config) - {"security"} != {
        "data",
        "simulation",
        "policy",
        "assumptions",
        "stresses",
        "output",
    }:
        raise ValueError("config requires exactly data, simulation, policy, assumptions, stresses, output")
    sim = config["simulation"]
    for key in (
        "seed",
        "quick_paths",
        "quick_validation_paths",
        "full_paths",
        "full_validation_paths",
        "walk_forward_paths",
        "walk_forward_step_months",
        "minimum_calibration_months",
        "diagnostic_paths",
        "sponsor_paths",
        "central_block_length",
    ):
        if type(sim[key]) is not int or sim[key] < (0 if key == "seed" else 1):
            raise ValueError(f"invalid simulation setting {key}")
    if sim["central_block_length"] not in sim["block_lengths"]:
        raise ValueError("central bootstrap block must be included in sensitivity")
    if not {0.975, 0.99, 0.995}.issubset(config["assumptions"]["funding_sensitivity"]):
        raise ValueError("funding sensitivity must include 97.5%, 99%, 99.5%")
    for value in [config["assumptions"]["funding_required"], *config["assumptions"]["funding_sensitivity"]]:
        if not np.isfinite(value) or not 0 < value < 1:
            raise ValueError("invalid funding probability")
    for value in [
        *config["assumptions"]["sponsor_quantiles"],
        *config["assumptions"]["facility_alpha_examples"],
    ]:
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("quantiles and facility alpha must be in [0,1]")
    return config, sha256(body).hexdigest()


def git_state() -> dict:
    """Commit alone cannot reproduce a dirty checkout; report both honestly."""
    try:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
        return {"commit": head, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def code_hash() -> str:
    """Fingerprint calculation code even when owner changes are not committed."""
    digest = sha256()
    for path in [
        ROOT / "run.py",
        ROOT / "pyproject.toml",
        ROOT / "requirements.lock",
        ROOT / "AGENTS.md",
        # Model 2 is outside the frozen Model-1 calculation fingerprint.
        *[ROOT / "src/frame" / name for name in sorted(MODEL1_MODULES)],
        *[ROOT / "tests" / name for name in sorted(MODEL1_TESTS)],
    ]:
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def previous_baseline_audit(output_root: Path) -> dict | None:
    """Carry the pre-change economic audit forward, without retaining stale runs.

    This is historical evidence, never an input to policy or market calculations.
    Completed reports contain the migrated audit; the separate audit file is
    read only during its first migration into the current report.
    """
    for path in sorted(output_root.glob("*/results.json"), reverse=True):
        audit = json.loads(path.read_text("utf-8")).get("baseline_audit")
        if audit:
            return audit
    for path in sorted(output_root.glob("*/baseline_audit.json"), reverse=True):
        return json.loads(path.read_text("utf-8"))
    return None


def main() -> None:
    """Keep the research flow visible; there is no trading or security-selection step."""
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--quick", action="store_true", help="development path counts (default)")
    modes.add_argument("--full", action="store_true", help="larger search and independent validation")
    parser.add_argument(
        "--refresh-data", action="store_true", help="explicitly retrieve immutable raw snapshots"
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument(
        "--freeze-record",
        type=Path,
        help="after human review, generate MODEL1_FREEZE.json from this completed run directory",
    )
    args = parser.parse_args()
    try:
        if args.freeze_record:
            print(freeze_record(args.freeze_record, ROOT))
            return
        config, config_hash = load_config(args.config)
        starting_code_hash = code_hash()
        if args.seed is not None:
            if args.seed < 0:
                raise ValueError("seed must be nonnegative")
            config["simulation"]["seed"] = args.seed
        sim, assumptions = config["simulation"], config["assumptions"]
        mode = "full" if args.full else "quick"
        paths, validation_paths = sim[f"{mode}_paths"], sim[f"{mode}_validation_paths"]
        seed = sim["seed"]
        quality = quality_checks(ROOT) if args.full else None
        panel, curve, data = load_data(
            ROOT / config["data"]["cache"],
            date.fromisoformat(config["data"]["as_of"]),
            config["data"]["history_start"],
            refresh=args.refresh_data,
        )
        securities = treasury_securities(
            ROOT / config["data"]["cache"], date.fromisoformat(config["data"]["as_of"])
        )
        ladder = strip_ladder(securities)
        sim["maturity_leads"] = [row["cash_bridge_days"] / 365.25 for row in ladder]
        _, opening_detail = opening_curve_changes(
            ROOT / config["data"]["cache"], date.fromisoformat(config["data"]["as_of"]), OPENING_DATE
        )
        sim["opening_curve_file"] = opening_detail["processed_file"]
        sim["return_base_rf"] = float(np.expm1(curve[9]))
        data["opening_curve"] = opening_detail
        methodology, archive = methodology_comparison(ROOT / config["data"]["cache"], panel)
        coupon_check = coupon_matching_check(
            securities, curve, date.fromisoformat(data["current_curve_date"])
        )
        strip_terms = np.array(
            [
                (
                    date.fromisoformat(row["cash_payment_date"])
                    - date.fromisoformat(data["current_curve_date"])
                ).days
                / 365.25
                for row in ladder
            ]
        )
        strip_cost = float(
            np.sum(discount_factors(curve, strip_terms) * np.array([row["face_dollars"] for row in ladder]))
        )
        daily_changes, buffer_detail = settlement_curve_changes(
            ROOT / config["data"]["cache"], date.fromisoformat(config["data"]["as_of"])
        )
        daily_prices = np.sum(
            discount_factors(curve[:16] + daily_changes, strip_terms)
            * np.array([r["face_dollars"] for r in ladder]),
            axis=1,
        )
        buffer_bps = float(max(np.quantile(daily_prices / strip_cost - 1, 0.95), 0) * 10000)
        buffer_detail.update(
            one_business_day_adverse_price_change_95_bps=buffer_bps,
            dollars=strip_cost * buffer_bps / 10000,
            meaning="Empirical one-business-day fair-price change, not dealer spread or a guarantee; validation-only acquisition-price sensitivity. Seven-day cash bridge already prices date mismatch; full $50k faces have no rounding overfund.",
        )
        assumptions["floor_price_buffer_sensitivity_bps"] = buffer_bps
        coupon_check["excess_cost_over_strips"] = coupon_check["rounded_fair_value_cost"] - strip_cost
        data["treasury_catalogue"] = {
            "unique_issued_securities": len(securities),
            "issue_date_range": [
                str(securities.issue_date.min().date()),
                str(securities.issue_date.max().date()),
            ],
            "as_of": config["data"]["as_of"],
        }
        holdout = rate_holdout(panel, sim)
        sim["parametric_role"] = holdout["role"]
        print(
            f"Prespecified rate holdout: parametric role={holdout['role']}; {len(holdout['records']) // 2} starts",
            flush=True,
        )
        worlds, diagnostics = generate_worlds(
            panel,
            curve,
            paths,
            seed,
            assumptions["worlds"],
            sim["central_block_length"],
            sim["student_t_df"],
            sim["tail_bound"],
            **market_options(config),
        )
        primary = worlds[next(name for name in worlds if name.startswith("bootstrap/base/"))]
        # Select actual JOINT starting curves, not coordinate-wise quantiles or
        # arbitrary parallel shocks. These stress starting states have no probabilities.
        ordering = np.argsort(primary.floor_pv[:, 0])
        starting_states = {
            label: primary.curves[ordering[round(q * (paths - 1))], 0]
            for label, q in (("higher_rates", 0.05), ("central", 0.5), ("lower_rates", 0.95))
        }
        stresses = {
            f"{label}/{name}": m
            for label, state_curve in starting_states.items()
            for name, m in stress_paths(
                state_curve,
                config["stresses"],
                safe_sleeve=sim["safe_sleeve"],
                maturity_leads=np.asarray(sim["maturity_leads"]),
            ).items()
        }
        policies = candidates(config["policy"])
        training = search(policies, worlds, stresses, progress=True)
        if sim["parametric_role"] == "challenger":
            for row in training:
                aggregate(row, [name for name in worlds if name.startswith("bootstrap/")])
        thresholds = sorted(set([assumptions["funding_required"], *assumptions["funding_sensitivity"]]))
        selection_args = {
            "require_stresses": assumptions["require_stress_funding"],
            "equivalence_dollars": assumptions["equivalence_dollars"],
        }
        # Freeze the union BEFORE touching independent paths, including rivals
        # for each provisional funding hurdle, so sensitivity is not cherry-picked.
        frozen = {
            item.name: item for required in thresholds for item in finalists(training, required, assumptions)
        }
        folder = ROOT / config["output"] / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "results.json").write_text(
            json.dumps(
                {
                    "status": "incomplete_validation",
                    "training": training,
                    "frozen_policies": [p.parameters() for p in frozen.values()],
                    "config": config,
                    "data": data,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n",
            "utf-8",
        )
        print(f"Frozen {len(frozen)} policies; progress retained in {folder}", flush=True)
        validation_seed = seed + 100000
        validation, validation_detail = validate_finalists(
            list(frozen.values()),
            panel,
            curve,
            config,
            validation_paths,
            validation_seed,
            stresses,
            checkpoint=folder / "policy.json",
        )
        sensitivity = []
        for required in thresholds:
            trained = select(training, required, **selection_args)
            validated = select(validation, required, **selection_args)
            sensitivity.append(
                {
                    "required": required,
                    "training_policy": trained["policy"]["name"] if trained else None,
                    "validated_policy": validated["policy"]["name"] if validated else None,
                    "validated_cvar10": validated["robust_cvar10"] if validated else None,
                    "objective_views": objective_views(
                        validation, required, require_stresses=assumptions["require_stress_funding"]
                    ),
                    "guardrail_sensitivity": {
                        str(g): objective_views(
                            validation, required, g, require_stresses=assumptions["require_stress_funding"]
                        ).get("robust_median_with_guardrail")
                        for g in assumptions["downside_guardrail_retentions"]
                    },
                }
            )
        selected = select(validation, assumptions["funding_required"], **selection_args)
        policy = Policy(**selected["policy"]) if selected else None
        frontier = pareto_frontier(
            validation,
            assumptions["funding_required"],
            require_stresses=assumptions["require_stress_funding"],
        )
        views = objective_views(
            validation,
            assumptions["funding_required"],
            require_stresses=assumptions["require_stress_funding"],
        )
        # Roles summarize non-dominated alternatives; they are not approved
        # risk preferences. Avoid declaring a single mathematically required choice.
        representatives = {}
        if frontier:
            representatives["conservative"] = max(frontier, key=lambda r: r["robust_cvar10"])["policy"]
            balanced_name = (views.get("robust_median_with_guardrail") or views["worst_world_cvar10"])[
                "policy"
            ]
            representatives["balanced_guardrail_example"] = next(
                r["policy"] for r in frontier if r["policy"]["name"] == balanced_name
            )
            representatives["growth_oriented"] = max(frontier, key=lambda r: r["central_median"])["policy"]
            # Keep the genuinely adverse parameter-world preference visible.
            # It must not disappear simply because core worlds are less pessimistic.
            representatives["all_stochastic_downside_reference"] = max(
                frontier, key=lambda r: r["all_stochastic_cvar10"]
            )["policy"]
        historical = historical_windows(list(frozen.values()), panel, safe_sleeve=sim["safe_sleeve"])
        # Prefix selection uses a prespecified small menu, independent of today's
        # finalist choices. Historical success/failure remains a separate layer.
        walk_menu = [
            item
            for item in policies
            if item.kind == "static" and item.base_growth in (0, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9)
        ]
        walk_menu += [
            Policy(
                "walk_frame_cautious",
                0.35,
                0.25,
                0.4,
                rebalance_months=config["policy"]["rebalance_months"],
                transaction_cost_bps=config["policy"]["transaction_cost_bps"],
            ),
            Policy(
                "walk_frame_moderate",
                0.5,
                0.25,
                0.4,
                rebalance_months=config["policy"]["rebalance_months"],
                transaction_cost_bps=config["policy"]["transaction_cost_bps"],
            ),
        ]
        walk = walk_forward(walk_menu, panel, config, seed + 200000)
        representative_policies = list({p["name"]: Policy(**p) for p in representatives.values()}.values())
        for rule in config["policy"]["funding_rules"]:
            dynamic = [
                r
                for r in validation
                if r["policy"]["kind"] == "frame" and r["policy"]["funding_rule"] == rule
            ]
            if dynamic:
                representative_policies.append(
                    Policy(**max(dynamic, key=lambda r: r["robust_cvar10"])["policy"])
                )
        representative_policies = list({p.name: p for p in representative_policies}.values())
        sponsor_policies = list(
            {
                p.name: p
                for p in representative_policies
                + [p for p in frozen.values() if p.name in ("static_00", "static_05", "static_10")]
            }.values()
        )
        sponsor = {p.name: sponsor_ranges(p, worlds, panel, config, seed + 300000) for p in sponsor_policies}
        del worlds
        # Reconstruct the exact primary holdout paths for paired ranking checks
        # and the plot; this is not an extra selection or an independent retest.
        fresh, fresh_diagnostics = generate_worlds(
            panel,
            curve,
            validation_paths,
            validation_seed,
            assumptions["worlds"],
            sim["central_block_length"],
            sim["student_t_df"],
            sim["tail_bound"],
            **market_options(config),
        )
        diagnostic_policies = list(
            {
                p.name: p
                for p in representative_policies
                + [p for p in frozen.values() if p.kind == "static" and p.base_growth in (0, 0.05, 0.1)]
            }.values()
        )
        execution = execution_and_stability(diagnostic_policies, fresh, config)
        # All estimated dynamic frontier rules remain eligible for paired
        # evidence. References are frozen before these comparisons are seen.
        paired_policies = list(
            {
                p.name: p
                for p in diagnostic_policies
                + [Policy(**r["policy"]) for r in frontier if r["policy"]["kind"] == "frame"]
            }.values()
        )
        paired = paired_policy_evidence(paired_policies, fresh, config, seed + 610000)
        uncertainty = uncertainty_frontier(
            validation, paired, assumptions["funding_required"], assumptions["equivalence_dollars"]
        )
        for item in sensitivity:
            item["feasible_policies"] = [
                r["policy"]["name"]
                for r in validation
                if r["worst_funding_lower_bound"] >= item["required"]
                and (r["stress_pass"] or not assumptions["require_stress_funding"])
            ]
            item["uncertainty_aware_frontier"] = [
                {
                    key: row[key]
                    for key in (
                        "policy",
                        "uncertainty_status",
                        "robust_q10",
                        "robust_cvar10",
                        "central_median",
                        "worst_funding_lower_bound",
                    )
                }
                for row in uncertainty_frontier(
                    validation, paired, item["required"], assumptions["equivalence_dollars"]
                )
            ]
            chosen = next((r for r in validation if r["policy"]["name"] == item["validated_policy"]), None)
            item["reference_q10"] = chosen["robust_q10"] if chosen else None
            item["reference_median"] = chosen["central_median"] if chosen else None
        certainty_cost = [
            {
                "from": low["required"],
                "to": high["required"],
                "downside_cvar10_capacity_lost": None
                if low["validated_cvar10"] is None or high["validated_cvar10"] is None
                else low["validated_cvar10"] - high["validated_cvar10"],
                "central_median_capacity_lost": None
                if low["reference_median"] is None or high["reference_median"] is None
                else low["reference_median"] - high["reference_median"],
                "meaning": "same frozen menu/objective and independent paths; no client risk tolerance inferred",
            }
            for low, high in zip(sensitivity[:-1], sensitivity[1:], strict=True)
        ]
        # Restore the reference hurdle's diagnostic labels after threshold
        # reporting. Uncertainty status must not accidentally describe 99.5%
        # feasibility while the figure is labelled 99%.
        uncertainty = uncertainty_frontier(
            validation, paired, assumptions["funding_required"], assumptions["equivalence_dollars"]
        )
        feasibility = opening_feasibility(diagnostic_policies, fresh, assumptions["funding_required"])
        selected = select(
            uncertainty, assumptions["funding_required"], point_frontier=False, **selection_args
        )
        policy = Policy(**selected["policy"]) if selected else None
        if selected:
            representatives["conservative_reference_with_uncertainty"] = selected["policy"]
        feasibility["core_world_diagnostic_lower_bound"] = feasibility["best_worst_world_lower_bound"]
        feasibility["best_worst_world_lower_bound"] = max(r["worst_funding_lower_bound"] for r in validation)
        feasibility["best_worst_world_success_estimate"] = max(r["worst_funding_rate"] for r in validation)
        feasibility["classification"] = (
            "FEASIBLE"
            if feasibility["best_worst_world_lower_bound"] >= assumptions["funding_required"]
            else "MARGINAL"
            if feasibility["best_worst_world_success_estimate"] >= assumptions["funding_required"]
            else "NO FEASIBLE POLICY"
        )
        feasibility["scope"] = (
            "all frozen candidates and designated independent safety worlds, simultaneous lower bounds; detailed initial-state tables use the six shared core draws"
        )
        conditional_openings = {}
        for label, state_curve in starting_states.items():
            conditioned, _ = generate_worlds(
                panel,
                state_curve,
                sim["diagnostic_paths"],
                validation_seed,
                assumptions["worlds"],
                sim["central_block_length"],
                sim["student_t_df"],
                sim["tail_bound"],
                **market_options(config, conditional=True),
            )
            conditional_openings[label] = {
                "curve": state_curve.tolist(),
                "feasibility": opening_feasibility(
                    diagnostic_policies, conditioned, assumptions["funding_required"]
                ),
                "policies": search(diagnostic_policies, conditioned, {}),
            }
        mapping = mapping_attribution(diagnostic_policies, panel, curve, config, validation_seed)
        ablations = economic_ablations(diagnostic_policies, fresh, fresh_diagnostics, panel, curve, config)
        profiles = path_profiles(diagnostic_policies, fresh)
        convergence = {
            "paths_per_batch": validation_paths,
            "batches": {
                "primary": {
                    p.name: {name: summarize(simulate(p, m)) for name, m in fresh.items()}
                    for p in diagnostic_policies
                }
            },
        }
        for repeat_seed in sim["convergence_seeds"]:
            repeated, _ = generate_worlds(
                panel,
                curve,
                validation_paths,
                repeat_seed,
                assumptions["worlds"],
                sim["central_block_length"],
                sim["student_t_df"],
                sim["tail_bound"],
                **market_options(config),
            )
            convergence["batches"][str(repeat_seed)] = {
                p.name: {name: summarize(simulate(p, m)) for name, m in repeated.items()}
                for p in diagnostic_policies
            }
            print(f"Convergence batch {repeat_seed}: {validation_paths:,} paths", flush=True)
            del repeated
        # Summaries expose explicit first-minus-second rankings for every batch.
        convergence["paired_rankings"] = {}
        reference_pairs = [
            (a.name, b.name)
            for a in diagnostic_policies
            for b in diagnostic_policies
            if a.kind == b.kind == "static"
            and a.funding_rule == b.funding_rule
            and a.base_growth in (0, 0.05, 0.1)
            and b.base_growth in (0, 0.05, 0.1)
            and a.base_growth > b.base_growth
        ]
        for batch, entries in convergence["batches"].items():
            convergence["paired_rankings"][batch] = {}
            for first, second in reference_pairs:
                if first in entries and second in entries:
                    convergence["paired_rankings"][batch][f"{first} minus {second}"] = {
                        name: {
                            metric: entries[first][name][metric] - entries[second][name][metric]
                            for metric in ("cvar10", "q10", "q50")
                        }
                        for name in entries[first]
                    }
        convergence["ranking_stability"] = {}
        for first, second in reference_pairs:
            pair = f"{first} minus {second}"
            convergence["ranking_stability"][pair] = {
                world: {
                    metric: {
                        "batch_differences": [
                            batch[pair][world][metric] for batch in convergence["paired_rankings"].values()
                        ],
                        "positive_batches": sum(
                            batch[pair][world][metric] > 0
                            for batch in convergence["paired_rankings"].values()
                        ),
                        "rank_reverses": bool(
                            min(
                                batch[pair][world][metric]
                                for batch in convergence["paired_rankings"].values()
                            )
                            < 0
                            < max(
                                batch[pair][world][metric]
                                for batch in convergence["paired_rankings"].values()
                            )
                        ),
                    }
                    for metric in ("cvar10", "q10", "q50")
                }
                for world in fresh
            }
        priority_indices = [ordering[round(q * (paths - 1))] for q in (0.05, 0.5, 0.95)]
        priority = []
        # These are actual JOINT training states. Dollar budgets are current
        # assets after contribution, never a claim that future cash is secured.
        training_primary, _ = generate_worlds(
            panel,
            curve,
            paths,
            seed,
            assumptions["worlds"],
            sim["central_block_length"],
            sim["student_t_df"],
            sim["tail_bound"],
            methods=("bootstrap",),
            **market_options(config),
        )
        priority_market = next(
            m for name, m in training_primary.items() if name.startswith("bootstrap/base/")
        )
        priority_safe = simulate(
            next(p for p in diagnostic_policies if p.name == "static_00"), priority_market, record=True
        )
        for month in (0, 12):
            budgets = (
                np.full(3, CONTRIBUTIONS[0].amount / (1 + config["policy"]["transaction_cost_bps"] / 10000))
                if month == 0
                else priority_safe.trace["wealth"][priority_indices, month]
            )
            priority.append(
                floor_priority_diagnostic(
                    priority_market.curves[priority_indices, month],
                    month,
                    np.asarray(sim["maturity_leads"]),
                    budgets,
                )
            )
        del training_primary, priority_market, priority_safe
        # Isolate FIZ/CIZ plus revisions on the SAME historical coverage.
        # No splice is made and current ERP evidence is not used in past decisions.
        vintage = {}
        for label, sample in (("current_ciz", panel.loc[: archive.index[-1]]), ("frozen_fiz", archive)):
            compared, _ = generate_worlds(
                sample,
                curve,
                sim["diagnostic_paths"],
                seed + 400000,
                assumptions["worlds"],
                sim["central_block_length"],
                sim["student_t_df"],
                sim["tail_bound"],
                methods=("bootstrap",),
                **market_options(config),
            )
            vintage[label] = {
                p.name: e for p in representative_policies for e in [search([p], compared, {})[0]]
            }
        distribution = None
        if policy:
            name = next(name for name in fresh if name.startswith("bootstrap/conservative/"))
            distribution = simulate(policy, fresh[name])
        table = current_liability_table(curve, date.fromisoformat(data["current_curve_date"]))
        limitations = [
            "Dated STRIPS-equivalent fair values use eligible issued Treasury cash flows, $100 team order increments and protected bridge cash. Interest STRIPS identifiers, dealer inventory/executable quotes, investor taxes and actual settlement still require review.",
            "Jan 2027 curves use empirical daily same-horizon joint changes. Invalid whole vectors are not clipped; their probability mass receives conservative failure/zero-surplus allowance. This is model uncertainty, not knowledge of the future curve.",
            "Unmatched conservative assets are sellable Jan 2033 Treasury claims; rolling-cash sensitivity uses a one-year short-rate proxy. Neither counts as locked operating coverage.",
            "Current-vintage historical revisions and unavailable release timestamps prevent a certified point-in-time investable backtest.",
            "Exact funding bounds quantify finite Monte Carlo noise conditional on each model; they do not establish real-world 99% certainty.",
            "Bounded latent yield changes, conditional Student-t tails and future return worlds are provisional; transformations and finite-tail conditioning change covariance. Bounds are challenged, never hard-clipped.",
            "Monthly/quarterly/semiannual and 0/10/25bp execution comparisons share identical paths. The acquisition-price buffer is a separate observed one-day price-risk sensitivity, not executable spread evidence.",
            "Overlapping historical windows are dependent and reflect other starting curves; failures are reported, not averaged into simulation certainty.",
            "Facility alpha and sponsor commitments are illustrative, unapproved; post-reserve surplus is not a promised contribution.",
            "HMM/regime complexity rejected: blocks, PCA tails, sample sensitivity and stresses already challenge the policy without unstable transition estimates.",
        ]
        if not selected:
            limitations.append(
                "No policy passes independent constraints; review the reported failure rather than relax the hurdle automatically."
            )
        if selected and selected["policy"]["kind"] == "static":
            limitations.append(
                "A static baseline beat or was within the explicit simplicity tolerance of dynamic policies; dynamic complexity did not earn selection."
            )
        if code_hash() != starting_code_hash:
            raise ValueError("calculation code/tests/lock changed during this run; results invalidated")
        results = {
            "status": "experimental_unapproved",
            "run_timestamp": datetime.now(UTC).isoformat(),
            "environment": environment_report(),
            "quality_checks": quality,
            "mode": mode,
            "git": git_state(),
            "code_sha256": code_hash(),
            "config_hash": config_hash,
            "original_config_hash": config_hash,
            "final_results_hash_location": "evidence_manifest.json/final_results_sha256 (external to avoid a self-hash cycle)",
            "effective_config_hash": sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
            "config": config,
            "training_seed": seed,
            "validation_seed": validation_seed,
            "seeds": {
                "training": seed,
                "validation": validation_seed,
                "paired_bootstrap": seed + 610000,
                "sponsor": seed + 300000,
                "walk_forward": seed + 200000,
                "rate_holdout": "981731 + prefix row index",
                "moment_integration": 918731,
                "convergence": sim["convergence_seeds"],
            },
            "training_paths_per_world": paths,
            "validation_paths_per_world": validation_paths,
            "data": data,
            "input_categories": {
                "official_case_facts": {
                    "contributions": [
                        {"date": f.date.isoformat(), "dollars": f.amount} for f in CONTRIBUTIONS
                    ],
                    "operating_payments": [
                        {"date": f.date.isoformat(), "dollars": -f.amount} for f in OBLIGATIONS
                    ],
                    "timing": "beginning of year; nominal payments; reserve before first 2033 payment",
                },
                "researched_estimates": "source observations, empirical dependence/tails/PCA, implied ERP cross-check",
                "team_model_choices": "policy parameters, funding hurdle, return worlds, rate support, costs, stresses and communication examples in effective config",
            },
            "rejected_methods": {
                "independently_bounded_zero_yield_VAR": "Rejected in the wider-tail integration check: bounded zero nodes still produced implausible annual forward rates. The challenger now models smoothly bounded forwards and reconstructs zero yields; no validity-screen widening or clipping.",
                "unbounded_yield_change_random_walk": "Rejected after full validation generated -17.08% nominal Treasury zero yields; earlier rankings invalidated, not reused",
                "regime_switching": "No demonstrated out-of-sample decision benefit to justify extra transition parameters",
                "black_box_policy": "Unnecessary for a three-parameter risk-capital rule plus explicit funding timing choice",
            },
            "current_liability_table": table,
            "current_liability_pv": sum(row["present_value"] for row in table),
            "treasury_floor": {
                "ladder": ladder,
                "fair_value_cost": strip_cost,
                "coupon_ladder_comparison": coupon_check,
                "implementation_buffer": buffer_detail,
            },
            "methodology_break_check": methodology,
            "methodology_policy_sensitivity": vintage,
            "observed_curve_opening_control": {
                "liability_pv": float(liability_pv(curve[:15], 0)),
                "curve_date": data["current_curve_date"],
                "meaning": "January 2027 case-year valuation with the observed curve held fixed, for comparison only; production paths sample the unknown opening curve",
            },
            "forward_return_evidence": forward_anchor(panel, curve, data["erp"]),
            "training_diagnostics": diagnostics,
            "validation_diagnostics": validation_detail,
            "selected": selected,
            "frontier": frontier,
            "uncertainty_aware_frontier": uncertainty,
            "opening_feasibility": feasibility,
            "conditional_opening_states": conditional_openings,
            "rate_holdout": holdout,
            "equity_rate_attribution": mapping,
            "historical_failure_attribution": historical_failure_attribution(
                panel, next(p for p in diagnostic_policies if p.name == "static_00"), sim["safe_sleeve"]
            ),
            "floor_priority_diagnostic": priority,
            "representative_policies": representatives,
            "objective_views": views,
            "execution_and_stability": execution,
            "economic_ablations": ablations,
            "path_profiles": profiles,
            "convergence": convergence,
            "structural_experiments": structural_experiments(),
            "baseline_audit": previous_baseline_audit(ROOT / config["output"]),
            "threshold_sensitivity": sensitivity,
            "incremental_certainty_cost": certainty_cost,
            "static_comparison": [
                {
                    "growth": row["policy"]["base_growth"],
                    "cvar10": row["robust_cvar10"],
                    "funding_lower_bound": row["worst_funding_lower_bound"],
                }
                for row in training
                if row["policy"]["kind"] == "static"
            ],
            "policy_diagnostics": policy_diagnostics(training, selected, assumptions["funding_required"]),
            "paired_validation": paired,
            "historical_replays": historical,
            "walk_forward": walk,
            "sponsor_2031": sponsor,
            "limitations": limitations,
            "human_choices": [
                "funding hurdle",
                "full-current versus contribution-aware funding",
                "optional-facility downside preference",
                "facility flexibility alpha",
                "sponsor commitment confidence",
            ],
            "case_scope": {
                "canonical_facts_basis": "provided team case facts in case.py",
                "public_official_materials": "https://globalyouth.wharton.upenn.edu/competitions/investment-competition/faq/",
                "tax_status": "Official 2026-27 case materials are in the registered-team portal. No supplied complete public/local case establishes a tax exclusion/account type. No tax rate or account facts invented; nominal case model with tax treatment left as an execution-scope limitation.",
            },
            "model1_policy_set": [
                # All retained alternatives, not a client-approved growth cap.
                {
                    key: row[key]
                    for key in (
                        "policy",
                        "uncertainty_status",
                        "robust_q10",
                        "robust_cvar10",
                        "central_median",
                        "worst_funding_lower_bound",
                    )
                }
                for row in uncertainty
            ],
        }
        results.update(research_readiness(results))
        save_report(folder, results, training, validation, distribution, policy)
        if args.full:
            bundle, bundle_hash = evidence_bundle(folder, ROOT, results)
            print(f"Private evidence bundle: {bundle}; SHA256 {bundle_hash}", flush=True)
            # A failed archive must never publish a readiness statement.
            update_readme_result(ROOT, folder, results)
        print_report(results, folder)
    except (ValueError, FileNotFoundError, KeyError, FloatingPointError, OSError) as error:
        parser.exit(
            2, f"FRAME stopped: {error}\nNo recommendation should be inferred from an incomplete run.\n"
        )


if __name__ == "__main__":
    main()
