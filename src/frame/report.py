"""Compact financial diagnostics, reproducible outputs, and three useful figures."""

import json
import platform
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from frame.case import OPENING_DATE, contribution_at
from frame.optimize import summarize
from frame.policy import Policy, desired_growth
from frame.simulation import Outcome, simulate

# Explicit provenance scope keeps Model 2 independent of frozen calculations.
MODEL1_MODULES = (
    "__init__.py",
    "case.py",
    "data.py",
    "floor.py",
    "market.py",
    "policy.py",
    "simulation.py",
    "optimize.py",
    "report.py",
)
MODEL1_TESTS = (
    "test_case.py",
    "test_data.py",
    "test_floor.py",
    "test_policy.py",
    "test_simulation.py",
    "test_optimize.py",
    "test_report.py",
)


def validate_evidence(folder: Path, root: Path, *, current_source: bool = True) -> dict:
    """Verify immutable evidence and current calculation source before release.

    README is updated AFTER bundling. Its pre-publication contents are still
    hashed in the archive, but are not a calculation input.
    """
    results = json.loads((folder / "results.json").read_text("utf-8"))
    manifest = json.loads((folder / "evidence_manifest.json").read_text("utf-8"))
    if sha256((folder / "results.json").read_bytes()).hexdigest() != manifest["final_results_sha256"]:
        raise ValueError("results changed after evidence bundling")
    if manifest["code_sha256"] != results["code_sha256"]:
        raise ValueError("evidence calculation hash disagrees with results")
    with ZipFile(folder / "model1-evidence.zip") as archive:
        for name, item in manifest["files"].items():
            if sha256(archive.read(name)).hexdigest() != item["sha256"]:
                raise ValueError(f"reviewed evidence checksum failure: {name}")
            if (
                current_source
                and name.startswith("source/")
                and (name.endswith(".py") or name.endswith("pyproject.toml") or name.endswith("AGENTS.md"))
            ):
                if sha256((root / name.removeprefix("source/")).read_bytes()).hexdigest() != item["sha256"]:
                    raise ValueError("current source differs from the reviewed run")
            if current_source and name == "requirements.lock":
                if sha256((root / name).read_bytes()).hexdigest() != item["sha256"]:
                    raise ValueError("current numerical lock differs from the reviewed run")
            if name.startswith("data/raw/"):
                cached = root / results["config"]["data"]["cache"] / name.removeprefix("data/")
                if sha256(cached.read_bytes()).hexdigest() != item["sha256"]:
                    raise ValueError("current raw data differs from evidence")
    if (
        sha256(json.dumps(results["config"], sort_keys=True).encode()).hexdigest()
        != results["effective_config_hash"]
    ):
        raise ValueError("effective configuration hash disagrees")
    if json.loads((folder / "effective_config.json").read_text("utf-8")) != results["config"]:
        raise ValueError("effective configuration file disagrees")
    if json.loads((folder / "environment.json").read_text("utf-8")) != results["environment"]:
        raise ValueError("environment evidence disagrees")
    return results


def environment_report() -> dict:
    """Exact validated numerical environment, without a provenance framework."""
    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "packages": {
            name: version(name)
            for name in ("numpy", "pandas", "scipy", "matplotlib", "PyYAML", "pytest", "ruff")
        },
    }


def quality_checks(root: Path) -> dict:
    """Record full tests, formatting, lint and wheel build before a FULL run.

    Temporary artifacts stay inside the workspace. These are ordinary tool
    commands, not an experiment-tracking system or a second entry point.
    """
    commands = [
        ["-m", "pytest", "-q", "-p", "no:cacheprovider"],
        ["-m", "ruff", "check", "--no-cache", "."],
        ["-m", "ruff", "format", "--check", "--no-cache", "."],
        ["-m", "pip", "check"],
        [
            "-m",
            "pip",
            "wheel",
            ".",
            "--no-deps",
            "--no-build-isolation",
            "--no-index",
            "--disable-pip-version-check",
            "--no-cache-dir",
        ],
    ]
    evidence = {"timestamp": datetime.now(UTC).isoformat(), "checks": []}
    (root / "outputs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="quality-", dir=root / "outputs") as temporary:
        for command in commands:
            if command[1] == "pytest":
                command += ["--basetemp=" + str(Path(temporary) / "pytest")]
            elif "wheel" in command:
                command += ["--wheel-dir", str(Path(temporary) / "wheels")]
            process = subprocess.run(
                [sys.executable, *command],
                cwd=root,
                capture_output=True,
                text=True,
                check=False,
            )
            evidence["checks"].append(
                {
                    "command": command,
                    "exit_code": process.returncode,
                    "output": process.stdout + process.stderr,
                }
            )
            print(f"Quality gate {' '.join(command[:3])}: exit {process.returncode}", flush=True)
            if process.returncode:
                raise ValueError(
                    f"quality gate failed: {' '.join(command)}\n{process.stdout}{process.stderr}"
                )
    return evidence


def evidence_bundle(folder: Path, root: Path, results: dict) -> tuple[Path, str]:
    """Portable PRIVATE immutable evidence, including exact source and raw inputs.

    Raw-provider redistribution rights are not inferred. This local team bundle
    is excluded from Git. The results FILE hash lives in the external manifest;
    a file cannot contain its own literal SHA256 without a circular definition.
    No huge simulated path arrays are stored.
    """
    config_path = folder / "effective_config.json"
    config_path.write_text(json.dumps(results["config"], indent=2, allow_nan=False) + "\n", "utf-8")
    (folder / "environment.json").write_text(json.dumps(results["environment"], indent=2) + "\n", "utf-8")
    data_root = root / results["config"]["data"]["cache"]
    files = {
        path.relative_to(folder).as_posix(): path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix != ".zip"
    }
    files["requirements.lock"] = root / "requirements.lock"
    files["data/manifest.json"] = data_root / "manifest.json"
    for path in (data_root / "processed").glob("*.csv"):
        files["data/processed/" + path.name] = path
    for source in results["data"]["sources"].values():
        path = data_root / source["file"]
        if sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError("raw source changed before evidence bundling")
        files["data/" + source["file"]] = path
    # Dirty-source fingerprints remain replayable even when Git publication is
    # unavailable: preserve the exact code, tests and readable primary inputs.
    for path in [
        *[root / "src/frame" / name for name in MODEL1_MODULES],
        *[root / "tests" / name for name in MODEL1_TESTS],
        *[root / name for name in ("run.py", "pyproject.toml", "config.yaml", "README.md", "AGENTS.md")],
    ]:
        files["source/" + path.relative_to(root).as_posix()] = path
    portable_config = json.loads(json.dumps(results["config"]))
    portable_config["simulation"]["opening_curve_file"] = "data/processed/opening_changes.csv"
    # The original effective config hash remains authoritative; the replay
    # changes only an absolute local filename into an archive-relative path.
    replay_path = folder / "replay_config.json"
    replay_path.write_text(json.dumps(portable_config, indent=2) + "\n", "utf-8")
    files["replay_config.json"] = replay_path
    manifest = {
        "distribution": "private team archive; provider raw files are not authorized for public Git redistribution",
        "files": {
            name: {"sha256": sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
            for name, path in sorted(files.items())
        },
        "final_results_sha256": sha256((folder / "results.json").read_bytes()).hexdigest(),
        "code_commit": results["git"],
        "code_sha256": results["code_sha256"],
        "replay": "Install requirements.lock with recorded Python, then pip install --no-deps --no-build-isolation -e source. Restore archive data under source/data; run source/run.py --full WITHOUT --refresh-data. It regenerates the derived opening file at the restored location. Original hashes and exact code remain authoritative.",
    }
    manifest_path = folder / "evidence_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")
    files[manifest_path.name] = manifest_path
    target = folder / "model1-evidence.zip"
    with ZipFile(target, "x", ZIP_DEFLATED, compresslevel=6) as archive:
        for name, path in sorted(files.items()):
            archive.write(path, name)
    with ZipFile(target) as archive:
        for name, record in manifest["files"].items():
            if sha256(archive.read(name)).hexdigest() != record["sha256"]:
                raise ValueError(f"evidence ZIP checksum failure: {name}")
    return target, sha256(target.read_bytes()).hexdigest()


def freeze_record(folder: Path, root: Path) -> Path:
    """Generate ONE compact record only when the human invokes the review flag.

    This function does not choose client utility, approve a funding threshold,
    or execute securities. The explicit CLI flag is the review action.
    """
    results = validate_evidence(folder, root)
    if results.get("freeze_verdict") != "READY TO FREEZE":
        raise ValueError("cannot record an incomplete or blocked Model-1 freeze")
    bundle = folder / "model1-evidence.zip"
    manifest = json.loads((folder / "evidence_manifest.json").read_text("utf-8"))
    if sha256((folder / "results.json").read_bytes()).hexdigest() != manifest["final_results_sha256"]:
        raise ValueError("results changed after evidence bundling")
    with ZipFile(bundle) as archive:
        for name, item in manifest["files"].items():
            if sha256(archive.read(name)).hexdigest() != item["sha256"]:
                raise ValueError("reviewed evidence bundle failed checksum validation")
    for name, item in manifest["files"].items():
        if name.startswith("source/") and (name.endswith(".py") or name.endswith("pyproject.toml")):
            if sha256((root / name.removeprefix("source/")).read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError("current source differs from the reviewed run")
        if name == "requirements.lock" and sha256((root / name).read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("current numerical lock differs from the reviewed run")
    record = {
        "schema_version": 1,
        "freeze_date": datetime.now(UTC).isoformat(),
        "analysis_date": results["run_timestamp"],
        "code_commit": results["git"],
        "code_sha256": results["code_sha256"],
        "clean_source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "environment": results["environment"],
        "results_sha256": manifest["final_results_sha256"],
        "evidence_directory": folder.relative_to(root).as_posix(),
        "effective_config_hash": results["effective_config_hash"],
        "evidence_bundle_sha256": sha256(bundle.read_bytes()).hexdigest(),
        "data_hashes": {key: value["sha256"] for key, value in results["data"]["sources"].items()},
        "information_cutoff": results["data"]["information_cutoff"],
        "status": "research freeze reviewed; client policy choices remain unapproved",
        "funding_sensitivity": results["threshold_sensitivity"],
        "acceptable_policy_set": results["model1_policy_set"],
        "unresolved_human_choices": results["human_choices"],
        "limitations": results["limitations"],
    }
    target = root / "MODEL1_FREEZE.json"
    if target.exists():
        raise ValueError("refuse to overwrite an existing Model-1 freeze record")
    target.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", "utf-8")
    export_model1_interface(root, record, results)
    return target


def export_model1_interface(root: Path, freeze: dict, results: dict) -> Path:
    """Small public contract; security selection never loads optimizer state.

    Parameters are research alternatives, not client approvals. Dollar exposure
    must also pass the current-wealth/current-Floor boundary.
    """
    policies = [row["policy"] for row in freeze["acceptable_policy_set"]]
    reference = results["selected"]["policy"] if results["selected"] else None
    return_law = results["training_diagnostics"]["world_return_conventions"]
    risk = {
        name: {
            key: row[key]
            for key in (
                "annual_equity_risk_premium",
                "simulated_annual_log_volatility",
                "simulated_mean_annual_log_growth",
                "rate_pass_through",
            )
        }
        for name, row in return_law.items()
    }
    monthly = pd.read_csv(root / results["config"]["data"]["cache"] / "processed/monthly.csv")
    returns = monthly["equity_return"].to_numpy()
    index = np.r_[1.0, np.cumprod(1 + returns)]
    interface = {
        "schema_version": 1,
        "freeze_identifier": sha256((root / "MODEL1_FREEZE.json").read_bytes()).hexdigest(),
        "model1_code_commit": freeze["clean_source_commit"],
        "model1_code_sha256": freeze["code_sha256"],
        "evidence_bundle_sha256": freeze["evidence_bundle_sha256"],
        "information_cutoff": freeze["information_cutoff"],
        "status": "formally frozen research; client policy choices provisional",
        "surplus_budget": {
            "unit": "fraction of CURRENT planning risk capital, not total wealth",
            "reference_policy": reference,
            "acceptable_policies": policies,
            "maximum_fraction": max((p["base_growth"] for p in policies), default=0),
            "client_approved": False,
            "dollar_boundary": "growth <= x * max(wealth - max(current_required_floor, locked_floor), 0)",
        },
        "constraints": [
            "never sell locked operating claims",
            "no leverage",
            "future contributions are not assets",
            "Model 2 cannot expand Model 1 capacity",
        ],
        "growth_risk_reference": {
            "benchmark": "US broad equity total-return proxy; French Mkt-RF plus RF",
            "historical_annual_log_volatility": results["forward_return_evidence"][
                "historical_annual_log_volatility"
            ],
            "historical_annual_simple_volatility": float(np.std(returns, ddof=1) * np.sqrt(12)),
            "historical_max_drawdown": float(np.max(1 - index / np.maximum.accumulate(index))),
            "equity_rate_joint_correlation": results["training_diagnostics"]["student_t"][
                "joint_correlation"
            ],
            "worlds": risk,
            "material_risk_tolerance": 0.10,
            "tolerance_status": "provisional diagnostic; not new risk capacity",
        },
        "funding_threshold_alternatives": freeze["funding_sensitivity"],
        "wins_realized_pl_can_modify_budget": False,
    }
    target = root / "outputs/model1_interface.json"
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(interface, indent=2, allow_nan=False) + "\n", "utf-8")
    return target


def research_readiness(results: dict) -> dict:
    """Freeze evidence only after all material validation layers have completed.

    An unresolved optional-upside preference or a demoted challenger is not a
    software defect. This gate checks evidence completeness, not a preferred
    allocation. Human review still precedes the compact committed freeze record.
    """
    diagnostics = results["validation_diagnostics"]
    refits = [d for d in diagnostics["batches"].values() if "parameter_refit" in d]
    comparisons = results["paired_validation"]
    required_pairs = ("static_05 minus static_00", "static_10 minus static_00", "static_10 minus static_05")
    walk = results["walk_forward"]
    sponsors = results["sponsor_2031"]
    structural = results["structural_experiments"]["experiments"]
    checks = {
        "full_validation_not_quick": results["mode"] == "full",
        "tests_lint_format_build_passed": bool(results["quality_checks"])
        and all(c["exit_code"] == 0 for c in results["quality_checks"]["checks"]),
        "independent_validation_seed": results["training_seed"] != results["validation_seed"],
        "daily_joint_opening_distribution": results["data"]["opening_curve"]["historical_windows"] >= 200,
        "opening_feasibility_classified": results["opening_feasibility"]["classification"]
        in ("FEASIBLE", "MARGINAL", "NO FEASIBLE POLICY"),
        "paired_reference_uncertainty_complete": all(
            pair in comparisons
            and len(comparisons[pair]["worlds"]) == 6
            and all(
                {
                    "q10",
                    "cvar10",
                    "median",
                    "funding",
                    "mean_surplus",
                    "transaction_costs",
                    "turnover",
                }.issubset(w["metrics"])
                for w in comparisons[pair]["worlds"].values()
            )
            for pair in required_pairs
        ),
        "parameter_structure_refitted": len(refits) == results["config"]["simulation"]["parameter_resamples"],
        "rate_holdout_accepted_or_demoted": results["rate_holdout"]["role"] in ("core", "challenger")
        and bool(results["rate_holdout"]["records"]),
        "quarterly_prefix_only_walk_forward": bool(walk)
        and results["config"]["simulation"]["walk_forward_step_months"] == 3
        and all(r["calibration_end"] < r["start"] for r in walk),
        "conditional_sponsor_model_uncertainty": bool(sponsors)
        and all(
            len(states) == 3 and all(s["continuation_world_count"] > 6 for s in states)
            for states in sponsors.values()
        ),
        "equity_rate_mapping_challenged": set(results["equity_rate_attribution"]["rate_pass_through"])
        == {"0.0", "0.5", "1.0"},
        "independent_convergence_batches": len(results["convergence"]["batches"]) >= 3,
        "locked_floor_and_rational_surplus_controls": all(
            r["funding_success"] == 1 for e in structural.values() for r in e["policies"]
        )
        and structural["certain_positive_excess"]["best_cvar_risk_fraction"] == 1
        and structural["zero_arithmetic_equity_premium"]["best_cvar_risk_fraction"] == 0,
        "floor_priority_challenger_complete": len(results["floor_priority_diagnostic"]) == 2,
    }
    blockers = [name.replace("_", " ") for name, passed in checks.items() if not passed]
    return {
        "freeze_checks": checks,
        "freeze_verdict": "NOT READY TO FREEZE" if blockers else "READY TO FREEZE",
        "freeze_blockers": blockers,
        "freeze_meaning": "research evidence ready for human review; funding/utility/commitment choices remain unapproved; no automatic Model 2 or trading",
    }


def update_readme_result(root: Path, folder: Path, results: dict) -> None:
    """Replace only the marked result paragraph with this exact FULL run's evidence.

    Source documentation never silently carries earlier numerical conclusions
    forward. The immutable results-file hash avoids a ZIP/README hash cycle.
    """
    validate_evidence(folder, root)
    path = root / "README.md"
    body = path.read_text("utf-8")
    start, end = "<!-- MODEL1_RESULT_START -->", "<!-- MODEL1_RESULT_END -->"
    if body.count(start) != 1 or body.count(end) != 1:
        raise ValueError("README needs one clearly marked generated result section")
    selected = results["selected"]
    hashes = sha256((folder / "results.json").read_bytes()).hexdigest()
    paragraph = (
        f"This conclusion is generated from the **{results['run_timestamp'][:10]} FULL validation**, "
        f"information cutoff **{results['data']['information_cutoff']}**, base commit "
        f"`{results['git']['commit']}` (dirty={results['git']['dirty']}). "
        f"Calculation-code SHA256: `{results['code_sha256']}`. "
        f"[Results]({folder.relative_to(root).as_posix()}/results.json) SHA256: `{hashes}`.\n\n"
        f"Research verdict: **{results['freeze_verdict']}**. Opening feasibility: "
        f"**{results['opening_feasibility']['classification']}**. Parametric rate role: "
        f"**{results['rate_holdout']['role']}** after the prespecified holdout. "
        "The paired intervals and uncertainty-aware frontier are authoritative; an estimated "
        "winner is not a unique client optimum. Optional facility preferences remain unapproved.\n\n"
    )
    if selected:
        paragraph += (
            f"The conservative objective reference is `{selected['policy']['name']}`; "
            f"worst-core CVaR10 **${selected['robust_cvar10']:,.0f}**, Q10 "
            f"**${selected['robust_q10']:,.0f}**, central median **${selected['central_median']:,.0f}**. "
            "Its label is a fraction of surplus/risk capital, never total wealth. "
            "See the results for the 0/5/10 paired intervals, all provisional funding hurdles, "
            "unresolved dominance, rate mapping/refits, historical failures and sponsor ranges.\n"
        )
    body = body.split(start)[0] + start + "\n" + paragraph + end + body.split(end)[1]
    path.write_text(body, "utf-8")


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
            contributions = np.array(
                [contribution_at(market.start_month + offset + 1) for offset in range(wealth.shape[1] - 1)]
            )
            gross = (wealth[:, 1:] - contributions) / wealth[:, :-1]
            index = np.column_stack((np.ones(len(wealth)), np.cumprod(gross, axis=1)))
            drawdown = 1 - index / np.maximum.accumulate(index, axis=1)
            annual = []
            for m in range(0, 72, 12):
                annual.append(
                    {
                        "year": OPENING_DATE.year + m // 12,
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
                        "dominance_evidence": row.get("uncertainty_status", "not_compared"),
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
                "point_estimate_frontier": results["frontier"],
                "uncertainty_aware_frontier": results["uncertainty_aware_frontier"],
                "model1_policy_set": results["model1_policy_set"],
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
            ("clearly dominated", "#8aadb6", "o"),
            ("unresolved estimate", "#c58842", "^"),
            ("non-dominated", "#136779", "s"),
        ):
            rows = [
                r
                for r in validation
                if (
                    "infeasible"
                    if r["worst_funding_lower_bound"] < required or not r["stress_pass"]
                    else "clearly dominated"
                    if r.get("uncertainty_status") == "clearly_dominated"
                    else "unresolved estimate"
                    if r.get("uncertainty_status") == "estimated_dominated_statistically_unresolved"
                    else "non-dominated"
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
    ax.hist(
        np.r_[0.0, distribution.surplus / 1000],
        bins=50,
        color="#136779",
        alpha=0.85,
        weights=np.r_[
            distribution.excluded_probability,
            np.full(
                len(distribution.surplus), (1 - distribution.excluded_probability) / len(distribution.surplus)
            ),
        ],
    )
    distribution_summary = summarize(distribution)
    for q in (0.1, 0.5, 0.9):
        ax.axvline(distribution_summary[f"q{round(100 * q):02d}"] / 1000, label=f"Q{int(q * 100)}")
    ax.set(
        xlabel="2033 post-reserve surplus ($ thousands)",
        ylabel="Probability mass (unsupported openings assigned zero capacity)",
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
    print("Independent uncertainty-aware frontier (client preference unapproved):")
    for row in results["uncertainty_aware_frontier"]:
        print(
            f"  {row['policy']['name']}: x={row['policy']['base_growth']:.0%}; Q10 ${row['robust_q10']:,.0f}; CVaR ${row['robust_cvar10']:,.0f}; central median ${row['central_median']:,.0f}; LCB {row['worst_funding_lower_bound']:.3%}; {row['uncertainty_status']}"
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
    print(f"Opening feasibility: {results['opening_feasibility']['classification']}")
    print(
        f"Rate model role: {results['rate_holdout']['role']}; {results['rate_holdout']['demotion_reasons']}"
    )
    print(f"Research verdict: {results['freeze_verdict']}; {results['freeze_blockers']}")
    print(f"Outputs: {folder.resolve()}")
