"""One entry point: load real data, search policy, validate, and report evidence."""

import argparse
import json
import subprocess
from datetime import UTC, date, datetime
from hashlib import sha256
from math import ceil
from pathlib import Path

import numpy as np
import yaml

from frame.case import CONTRIBUTIONS, OBLIGATIONS, OPENING_DATE
from frame.data import (
    load_data,
    methodology_comparison,
    settlement_curve_changes,
    treasury_securities,
)
from frame.floor import (
    coupon_matching_check,
    current_liability_table,
    discount_factors,
    liability_pv,
    strip_ladder,
)
from frame.market import generate_worlds, stress_paths
from frame.optimize import (
    candidates,
    economic_ablations,
    execution_and_stability,
    finalists,
    historical_windows,
    market_options,
    objective_views,
    paired_cvar_comparison,
    pareto_frontier,
    search,
    select,
    sponsor_ranges,
    structural_experiments,
    summarize,
    validate_finalists,
    walk_forward,
)
from frame.policy import Policy
from frame.report import forward_anchor, path_profiles, policy_diagnostics, print_report, save_report
from frame.simulation import simulate

ROOT = Path(__file__).resolve().parent


def load_config(path: Path) -> tuple[dict, str]:
    """Read one research config; reject incompatible counts and hidden defaults."""
    body = path.read_bytes()
    config = yaml.safe_load(body)
    if not isinstance(config, dict) or set(config) != {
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
    for path in [ROOT / "run.py", ROOT / "pyproject.toml", *sorted((ROOT / "src/frame").glob("*.py"))]:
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
    args = parser.parse_args()
    try:
        config, config_hash = load_config(args.config)
        if args.seed is not None:
            if args.seed < 0:
                raise ValueError("seed must be nonnegative")
            config["simulation"]["seed"] = args.seed
        sim, assumptions = config["simulation"], config["assumptions"]
        mode = "full" if args.full else "quick"
        paths, validation_paths = sim[f"{mode}_paths"], sim[f"{mode}_validation_paths"]
        seed = sim["seed"]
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
        lead = (OPENING_DATE - date.fromisoformat(data["current_curve_date"])).days * 12 / 365.25
        if lead <= 0:
            raise ValueError("information cutoff must precede the unknown 2027 opening curve")
        sim["lead_months"] = ceil(lead)
        sim["lead_last_fraction"] = lead - (ceil(lead) - 1)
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
        daily_prices = np.sum(discount_factors(curve[:16] + daily_changes, strip_terms) * 50000, axis=1)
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
            if item.kind == "static" and item.base_growth in (0, 0.1, 0.3, 0.5, 0.7, 0.9)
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
        sponsor = {
            p.name: sponsor_ranges(p, worlds, panel, config, seed + 300000) for p in representative_policies
        }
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
        execution = execution_and_stability(list(frozen.values()), fresh, config)
        diagnostic_policies = list(
            {
                p.name: p
                for p in representative_policies + [p for p in frozen.values() if p.name == "static_00"]
            }.values()
        )
        ablations = economic_ablations(diagnostic_policies, fresh, fresh_diagnostics, panel, curve, config)
        profiles = path_profiles(
            representative_policies + [p for p in frozen.values() if p.name == "static_00"], fresh
        )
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
        paired = {}
        if policy:
            for label, pool in (
                ("zero_growth", [r for r in validation if r["policy"]["name"] == "static_00"]),
                (
                    "best_nonzero_static",
                    [
                        r
                        for r in validation
                        if r["policy"]["kind"] == "static" and r["policy"]["base_growth"] > 0
                    ],
                ),
                ("best_dynamic", [r for r in validation if r["policy"]["kind"] == "frame"]),
            ):
                if pool:
                    rival = max(pool, key=lambda r: r["robust_cvar10"])
                    paired[label] = {
                        "policies": [policy.name, rival["policy"]["name"]],
                        "worlds": {
                            name: paired_cvar_comparison(
                                simulate(policy, m), simulate(Policy(**rival["policy"]), m)
                            )
                            for name, m in fresh.items()
                        },
                    }
            name = next(name for name in fresh if name.startswith("bootstrap/conservative/"))
            distribution = simulate(policy, fresh[name])
        table = current_liability_table(curve, date.fromisoformat(data["current_curve_date"]))
        limitations = [
            "Dated STRIPS-equivalent fair values use eligible issued Treasury cash flows, $100 team order increments and protected bridge cash. Interest STRIPS identifiers, dealer inventory/executable quotes, investor taxes and actual settlement still require review.",
            "Jan 2027 starting curves are uncertain simulated states anchored to the latest observed curve; no investment return is earned before Jan 1. Fractional lead-month innovation scaling is provisional.",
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
        results = {
            "status": "experimental_unapproved",
            "run_timestamp": datetime.now(UTC).isoformat(),
            "mode": mode,
            "git": git_state(),
            "code_sha256": code_hash(),
            "config_hash": config_hash,
            "effective_config_hash": sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
            "config": config,
            "training_seed": seed,
            "validation_seed": validation_seed,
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
            "representative_policies": representatives,
            "objective_views": views,
            "execution_and_stability": execution,
            "economic_ablations": ablations,
            "path_profiles": profiles,
            "convergence": convergence,
            "structural_experiments": structural_experiments(),
            "baseline_audit": previous_baseline_audit(ROOT / config["output"]),
            "threshold_sensitivity": sensitivity,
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
        }
        save_report(folder, results, training, validation, distribution, policy)
        print_report(results, folder)
    except (ValueError, FileNotFoundError, KeyError, FloatingPointError, OSError) as error:
        parser.exit(
            2, f"FRAME stopped: {error}\nNo recommendation should be inferred from an incomplete run.\n"
        )


if __name__ == "__main__":
    main()
