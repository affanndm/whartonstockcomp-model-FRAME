"""Joint block bootstrap, bounded fat-tail PCA challenger, and transparent stresses."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles
from scipy.special import expit
from scipy.stats import t

from frame.case import MONTHS_TO_RESERVE
from frame.data import YIELD_COLUMNS
from frame.floor import Array, discount_factors, liability_pv, matching_maturities, matching_pv


@dataclass(frozen=True)
class MarketPaths:
    """One common market path set, prepared once for many candidate policies."""

    name: str
    returns: Array  # [path, month], simple equity returns, strictly greater than -1.
    curves: Array  # [path, decision month, maturity], continuous decimal zero yields.
    pv: Array  # [path, decision month], avoids repeated discounting per policy.
    safe_gross: Array  # [path, month], unmatched conservative sleeve's repricing.
    start_month: int = 0
    sampled_indices: np.ndarray | None = None
    safe_sleeve: str = "rolling_cash"
    floor_pv: Array | None = None  # Implementable matching cost, distinct from exact-date liability PV.
    maturity_leads: Array | None = None


def prepare_paths(
    name: str,
    returns: Array,
    curves: Array,
    start_month: int = 0,
    sampled_indices: np.ndarray | None = None,
    *,
    safe_sleeve: str = "rolling_cash",
    maturity_leads: Array | None = None,
) -> MarketPaths:
    """Validate complete paths; fail on impossible returns, never clip them."""
    returns, curves = np.asarray(returns, dtype=float), np.asarray(curves, dtype=float)
    if returns.ndim != 2 or curves.ndim != 3 or curves.shape[:2] != (returns.shape[0], returns.shape[1] + 1):
        raise ValueError("market path dimensions do not reconcile")
    if (
        returns.shape[0] < 1
        or returns.shape[1] < 1
        or type(start_month) is not int
        or start_month < 0
        or start_month + returns.shape[1] != MONTHS_TO_RESERVE
    ):
        raise ValueError("path must end immediately before the 2033 payment")
    if not np.isfinite(returns).all() or np.any(returns <= -1) or not np.isfinite(curves).all():
        raise ValueError("nonfinite market input or impossible simple return <= -100%")
    pv = np.column_stack(
        [liability_pv(curves[:, month], start_month + month) for month in range(returns.shape[1] + 1)]
    )
    if safe_sleeve == "rolling_cash":
        safe_gross = 1 / discount_factors(curves[:, :-1], np.array([1 / 12]))[..., 0]
    elif safe_sleeve == "deadline_treasury":
        # Optional capital owns a distinct claim paying on Jan 1, 2033.
        # It may be sold/rebalanced: only operating claims have the ratchet.
        # Repricing includes both curve changes and shortening maturity; at
        # the deadline D(0)=1 delivers cash without a reinvestment assumption.
        safe_gross = np.column_stack(
            [
                discount_factors(
                    curves[:, m + 1], matching_maturities(start_month + m + 1, maturity_leads)[..., 0, None]
                )[..., 0]
                / discount_factors(
                    curves[:, m], matching_maturities(start_month + m, maturity_leads)[..., 0, None]
                )[..., 0]
                for m in range(returns.shape[1])
            ]
        )
    else:
        raise ValueError("unknown unmatched safe-sleeve choice")
    if not np.isfinite(safe_gross).all() or np.any(safe_gross <= 0):
        raise ValueError("invalid unmatched safe-sleeve repricing")
    floor_cost = np.column_stack(
        [matching_pv(curves[:, m], start_month + m, maturity_leads) for m in range(returns.shape[1] + 1)]
    )
    return MarketPaths(
        name,
        returns,
        curves,
        pv,
        safe_gross,
        start_month,
        sampled_indices,
        safe_sleeve,
        floor_cost,
        maturity_leads,
    )


def joint_observations(panel: pd.DataFrame, cutoff: str | None = None) -> tuple[Array, pd.DatetimeIndex]:
    """Equity log return and same-month zero-yield changes; first row is a base curve.

    An optional historical cutoff is applied BEFORE differencing or estimation.
    The date is the end of each return month, not its publication timestamp.
    """
    sample = panel.loc[:cutoff] if cutoff else panel
    if sample.index.has_duplicates or not sample.index.is_monotonic_increasing:
        raise ValueError("historical dates must be unique and ordered")
    expected = pd.date_range(sample.index.min(), sample.index.max(), freq="ME")
    if not sample.index.equals(expected):
        raise ValueError("historical panel must contain consecutive month ends")
    if len(sample) < 24:
        raise ValueError("insufficient aligned history")
    values = sample[YIELD_COLUMNS].to_numpy(dtype=float)
    returns = sample.equity_return.to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.isfinite(returns).all() or np.any(returns <= -1):
        raise ValueError("invalid joint historical observations")
    return np.column_stack((np.log1p(returns[1:]), np.diff(values, axis=0))), sample.index[1:]


def block_indices(observations: int, paths: int, months: int, block_length: int, seed: int) -> np.ndarray:
    """Non-wrapping moving blocks: consecutive joint observations remain together."""
    if min(observations, paths, months, block_length) < 1 or block_length > observations:
        raise ValueError("invalid bootstrap dimensions or block length")
    rng = np.random.default_rng(seed)
    starts = rng.integers(
        0, observations - block_length + 1, size=(paths, (months + block_length - 1) // block_length)
    )
    return (starts[..., None] + np.arange(block_length)).reshape(paths, -1)[:, :months]


def bounded_yield_state(yields: Array, bounds: tuple[float, float]) -> Array:
    """Map zero yields to an unconstrained logit state, without clipping data.

    z=log((y-lower)/(upper-y)); inverse y=lower+(upper-lower)*expit(z).
    Bounds are provisional distribution assumptions, tested independently.
    Observed or starting yields outside support FAIL rather than get repaired.
    """
    if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
        raise ValueError("invalid bounded-yield support")
    if not np.isfinite(yields).all() or np.any((yields <= bounds[0]) | (yields >= bounds[1])):
        raise ValueError("observed yields outside bounded-yield support")
    return np.log((yields - bounds[0]) / (bounds[1] - yields))


def pca_diagnostics(changes: Array) -> dict:
    """Check three-factor reconstruction and split-sample subspace stability.

    Subspace angles avoid treating arbitrary PCA sign flips as instability.
    Units are those of the input, explicitly named by the caller.
    """
    centered = changes - changes.mean(axis=0)
    _, singular, vectors = np.linalg.svd(centered, full_matrices=False)
    total = np.sum(singular**2)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("degenerate yield-curve PCA sample")
    residual = centered - (centered @ vectors[:3].T) @ vectors[:3]
    halves = np.array_split(centered, 2)
    bases = [np.linalg.svd(x - x.mean(axis=0), full_matrices=False)[2][:3].T for x in halves]
    return {
        "explained_variance": (singular[:3] ** 2 / total).tolist(),
        "reconstruction_rmse": float(np.sqrt(np.mean(residual**2))),
        "maximum_absolute_residual": float(np.abs(residual).max()),
        "split_sample_subspace_angles_degrees": np.rad2deg(subspace_angles(*bases)).tolist(),
    }


def tail_diagnostics(log_returns: Array, assumed_df: float) -> dict:
    """Estimate equity marginal tails, then challenge a rounded common-tail choice.

    Marginal fits do not prove a common multivariate t copula or independent
    monthly shocks. Half-sample fits expose estimation uncertainty. Unstable
    fits are reported; the bootstrap remains the primary empirical challenger.
    """
    fits = []
    for sample in [log_returns, *np.array_split(log_returns, 2)]:
        df, location, scale = t.fit(sample)
        if not np.isfinite([df, location, scale]).all() or df <= 0 or scale <= 0:
            raise ValueError("Student-t marginal estimation failed")
        fits.append({"df": float(df), "location": float(location), "scale": float(scale)})
    return {
        "equity_marginal_mle_full_and_halves": fits,
        "assumed_common_df": assumed_df,
        "fit_warning": "weak or effectively Gaussian marginal fit"
        if any(x["df"] > 30 or x["df"] <= 2 for x in fits)
        else None,
        "interpretation": "marginal evidence only; common t dependence and tail conditioning remain model choices",
    }


def covariance_root(covariance: Array) -> tuple[Array, Array]:
    """Reject broken covariance; repair only eigenvalues within 1e-10 relative tolerance.

    Sample covariance is adequate for four well-conditioned factors. No
    arbitrary correlation override or hidden nearest-PSD projection is used.
    A genuinely unstable matrix stops this challenger rather than invent data.
    """
    covariance = np.asarray(covariance, dtype=float)
    if (
        covariance.ndim != 2
        or covariance.shape[0] != covariance.shape[1]
        or not np.isfinite(covariance).all()
    ):
        raise ValueError("invalid covariance dimensions or finite values")
    scale = float(np.abs(covariance).max())
    if scale <= 0 or not np.allclose(covariance, covariance.T, rtol=0, atol=1e-12 * scale):
        raise ValueError("covariance must be symmetric")
    if np.any(np.diag(covariance) <= 0):
        raise ValueError("covariance diagonal must be positive")
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    if eigenvalues.min() < -1e-10 * eigenvalues.max():
        raise ValueError("joint covariance is not positive semidefinite")
    root = eigenvectors @ np.diag(np.sqrt(np.maximum(eigenvalues, 0)))
    return root, eigenvalues


def fat_tail_shocks(
    observations: Array, paths: int, months: int, seed: int, degrees_freedom: float, tail_bound: float
) -> tuple[Array, dict]:
    """Three curve PCs and equity with historical joint covariance.

    Use a multivariate Student-t with df>2, CONDITIONAL on every standardized
    innovation lying inside +/-tail_bound. Rejection sampling defines the
    distribution explicitly; there is no post-draw clipping. Bounded log
    shocks have finite price moments, unlike exponentiated unbounded Student-t.
    The df and bound are provisional model choices, not falsely precise fits.
    """
    if degrees_freedom <= 2 or tail_bound < 4 or not np.isfinite([degrees_freedom, tail_bound]).all():
        raise ValueError("invalid bounded Student-t model choices")
    curve_changes = observations[:, 1:]
    if (
        observations.ndim != 2
        or observations.shape[1] < 4
        or observations.shape[0] < 24
        or not np.isfinite(observations).all()
    ):
        raise ValueError("insufficient or nonfinite Student-t calibration sample")
    centered = curve_changes - curve_changes.mean(axis=0)
    _, singular, vectors = np.linalg.svd(centered, full_matrices=False)
    components = vectors[:3]
    factors = centered @ components.T
    joint = np.column_stack((observations[:, 0] - observations[:, 0].mean(), factors))
    covariance = np.cov(joint, rowvar=False)
    root, eigenvalues = covariance_root(covariance)
    scales = np.sqrt(np.diag(covariance))
    if np.any(scales <= 1e-12):
        raise ValueError("unstable PCA/covariance estimation: degenerate factor")
    correlation = covariance / scales[:, None] / scales[None, :]
    if np.linalg.cond(correlation) > 1e8:
        raise ValueError("unstable joint factor dependence; covariance challenger rejected")
    rng = np.random.default_rng(seed)

    def draw(count: int) -> Array:
        normal = rng.standard_normal((count, 4)) @ root.T
        return normal * np.sqrt((degrees_freedom - 2) / rng.chisquare(degrees_freedom, count))[:, None]

    shocks = draw(paths * months)
    rejected = 0
    for _ in range(100):
        invalid = np.any(np.abs(shocks / scales) > tail_bound, axis=1)
        count = int(invalid.sum())
        if not count:
            break
        rejected += count
        shocks[invalid] = draw(count)
    else:
        raise ValueError("bounded Student-t rejection sampling failed")
    output = np.column_stack((shocks[:, 0], shocks[:, 1:] @ components)).reshape(
        paths, months, observations.shape[1]
    )
    variance_share = singular[:3] ** 2 / np.sum(singular**2)
    diagnostics = {
        "curve_pca_explained_variance": variance_share.tolist(),
        "joint_correlation": correlation.tolist(),
        "sampled_joint_correlation": np.corrcoef(shocks, rowvar=False).tolist(),
        "covariance_units": "equity monthly log return and three PCA scores of supplied latent-curve innovations",
        "correlation_condition_number": float(np.linalg.cond(correlation)),
        "student_t_df": degrees_freedom,
        "standardized_tail_bound": tail_bound,
        "rejected_draws": rejected,
        "historical_annual_log_growth": float(observations[:, 0].mean() * 12),
        "historical_annual_log_volatility": float(observations[:, 0].std(ddof=1) * np.sqrt(12)),
        "sampled_annual_log_volatility": float(shocks[:, 0].std(ddof=1) * np.sqrt(12)),
        "covariance_min_eigenvalue": float(eigenvalues.min()),
        "innovation_drift": "centered latent-factor innovations; the generating process supplies the stable VAR mean reversion separately",
        "curve_pca_loadings": components.tolist(),
        "pca_residual": "remaining curve factors omitted; bootstrap retains all nodes",
    }
    return output, diagnostics


def fit_rate_model(latent_history: Array) -> dict:
    """Three PCA change factors with a stable VAR(1) in curve LEVELS.

    Changes choose the loading basis; levels estimate persistence. An unstable
    fitted transition fails explicitly rather than clipping eigenvalues or
    quietly replacing it with a random walk. Initial non-PCA curve shape is
    retained as a small fixed residual, keeping the actual starting curve exact.
    """
    center = latent_history.mean(axis=0)
    changes = np.diff(latent_history, axis=0)
    components = np.linalg.svd(changes - changes.mean(axis=0), full_matrices=False)[2][:3]
    scores = (latent_history - center) @ components.T
    design = np.column_stack([np.ones(len(scores) - 1), scores[:-1]])
    coefficient = np.linalg.lstsq(design, scores[1:], rcond=None)[0]
    intercept, transition = coefficient[0], coefficient[1:]
    radius = float(np.max(abs(np.linalg.eigvals(transition))))
    if radius >= 1 or not np.isfinite(coefficient).all():
        raise ValueError(
            f"unstable Treasury VAR calibration: spectral radius {radius}; no eigenvalue clipping"
        )
    innovations = scores[1:] - design @ coefficient
    return {
        "center": center,
        "components": components,
        "intercept": intercept,
        "transition": transition,
        "innovations": innovations,
        "spectral_radius": radius,
        "factor_autocorrelation": [float(np.corrcoef(scores[:-1, i], scores[1:, i])[0, 1]) for i in range(3)],
    }


def curve_distribution_diagnostics(history: Array, curves: Array) -> dict:
    """Historical versus simulated distribution checks, not an 'accuracy score'.

    Simulations are conditioned on today's level, so their six-year mixture
    should not be forced to equal a 46-year unconditional history. Change tails,
    persistence, inversion and shapes reveal flaws that mere support checks miss.
    """

    def describe(levels: Array, changes: Array, pairs: tuple[Array, Array]) -> dict:
        summary = {}
        for i in (0, 4, 9, 14):
            summary[str(i + 1)] = {
                "yield_quantiles": np.quantile(levels[..., i], [0.01, 0.1, 0.5, 0.9, 0.99]).tolist(),
                "change_quantiles_bps": (
                    10000 * np.quantile(changes[..., i], [0.001, 0.01, 0.5, 0.99, 0.999])
                ).tolist(),
                "lag_one_correlation": float(
                    np.corrcoef(pairs[0][..., i].ravel(), pairs[1][..., i].ravel())[0, 1]
                ),
            }
        slope = levels[..., 9] - levels[..., 0]
        curvature = 2 * levels[..., 4] - levels[..., 0] - levels[..., 9]
        return {
            "by_maturity_years": summary,
            "minimum_yield": float(levels.min()),
            "maximum_yield": float(levels.max()),
            "ten_minus_one_year_slope_quantiles": np.quantile(slope, [0.01, 0.5, 0.99]).tolist(),
            "curvature_quantiles": np.quantile(curvature, [0.01, 0.5, 0.99]).tolist(),
            "inversion_frequency_ten_below_one": float(np.mean(slope < 0)),
            "maximum_absolute_monthly_change_bps": float(abs(changes).max() * 10000),
        }

    # A fixed subset bounds diagnostic memory; all paths still enter policy metrics.
    sample = curves[: min(len(curves), 4000)]
    return {
        "historical": describe(history, np.diff(history, axis=0), (history[:-1], history[1:])),
        "simulated": describe(sample[:, 1:], np.diff(sample, axis=1), (sample[:, :-1], sample[:, 1:])),
        "conditioning": "observed starting level; not expected to match unconditional historical levels",
    }


def log_drift_from_arithmetic(annual_return: Array, shock_log_moment: float) -> Array:
    """Convert an annual arithmetic anchor consistently to monthly log drift.

    If M=E[exp(epsilon)] then mu=log(1+a)/12-log(M). With independent monthly
    draws, E[one-year simple return]=a; geometric growth=exp(12*mu)-1. Blocks
    have serial dependence, so a is an IID annualization anchor, not an exact
    six-year forecast. Report realized annual moments separately. This uses
    the actual shock moment, not a Gaussian sigma-squared/2 approximation.
    """
    if (
        not np.isfinite(annual_return).all()
        or np.any(np.asarray(annual_return) <= -1)
        or not np.isfinite(shock_log_moment)
    ):
        raise ValueError("invalid arithmetic equity-return anchor")
    return np.log1p(annual_return) / 12 - shock_log_moment


def generate_worlds(
    panel: pd.DataFrame,
    initial_curve: Array,
    paths: int,
    seed: int,
    worlds: dict,
    block_length: int,
    degrees_freedom: float,
    tail_bound: float,
    *,
    start_month: int = 0,
    cutoff: str | None = None,
    methods: tuple[str, ...] = ("bootstrap", "student_t"),
    safe_sleeve: str = "rolling_cash",
    yield_bounds: tuple[float, float] = (-0.02, 0.25),
    maturity_leads: Array | None = None,
    lead_months: int = 0,
    lead_last_fraction: float = 1.0,
    parameter_seed: int | None = None,
) -> tuple[dict[str, MarketPaths], dict]:
    """Joint empirical blocks and a mean-reverting fat-tail Treasury challenger.

    Opening curves are simulated BEFORE the $300k is invested. Lead equity
    draws never enter Laura's wealth. A fractional final lead month scales rate
    innovations by sqrt(dt), an explicit short-horizon diffusion approximation.
    Conditional 2031 continuations use lead_months=0 and their OWN actual curve.

    ERP worlds are nominal arithmetic total-return anchors = effective 10-year
    Treasury zero yield + ERP. An actual shock moment converts each anchor to
    log drift; no Gaussian volatility correction or risk-free double counting.
    Explicit geometric worlds remain available for controlled diagnostics.
    """
    observations, dates = joint_observations(panel, cutoff)
    sample = panel.loc[:cutoff] if cutoff else panel
    history = sample[YIELD_COLUMNS].to_numpy(dtype=float)
    latent_history = bounded_yield_state(history, yield_bounds)
    observations[:, 1:] = np.diff(latent_history, axis=0)
    initial_curve = np.asarray(initial_curve, dtype=float)[..., : len(YIELD_COLUMNS)]
    if initial_curve.ndim not in (1, 2) or (initial_curve.ndim == 2 and len(initial_curve) != paths):
        raise ValueError("starting curves must be one observed curve or one curve per path")
    initial_state = np.broadcast_to(
        bounded_yield_state(initial_curve, yield_bounds), (paths, len(YIELD_COLUMNS))
    )
    if (
        type(lead_months) is not int
        or lead_months < 0
        or not 0 < lead_last_fraction <= 1
        or (start_month and lead_months)
    ):
        raise ValueError("invalid pre-investment curve lead horizon")
    months = MONTHS_TO_RESERVE - start_month
    total_months = months + lead_months
    diagnostics = {
        "calibration_range": [str(dates.min().date()), str(dates.max().date())],
        "calibration_observations": len(observations),
        "seed": seed,
        "paths": paths,
        "yield_support": list(yield_bounds),
        "lead_months": lead_months,
        "lead_last_fraction": lead_last_fraction,
        "raw_yield_change_pca_decimal_units": pca_diagnostics(np.diff(history, axis=0)),
        "latent_yield_change_pca": pca_diagnostics(observations[:, 1:]),
        "parameter_resample_seed": parameter_seed,
        "world_return_conventions": {},
        "curve_diagnostics": {},
    }
    result = {}
    for method in methods:
        indices = None
        if method == "bootstrap":
            # Literal consecutive joint monthly changes, not independent stock/rate sampling.
            centered = observations - observations.mean(axis=0)
            # Pre-investment uncertainty is a separate block draw. The actual
            # investment clock starts at a fresh block boundary; months 48/72
            # are boundaries for every tested 3/6/12-month length. Conditional
            # 2031 forecasts therefore use the SAME future law, without an
            # unobserved leftover historical-block index in the portfolio state.
            investment_indices = block_indices(len(observations), paths, months, block_length, seed)
            if lead_months:
                lead_indices = block_indices(
                    len(observations), paths, lead_months, block_length, seed + 63001
                )
                indices = np.concatenate((lead_indices, investment_indices), axis=1)
            else:
                indices = investment_indices
            shocks = centered[indices].copy()
            calibration_equity = centered[:, 0]
            model = None
        elif method == "student_t":
            model = fit_rate_model(latent_history)
            innovations = model["innovations"] @ model["components"]
            calibration = np.column_stack([observations[:, 0], innovations])
            if parameter_seed is not None:
                # Resample aligned residual observations in blocks: coherent changes
                # in estimated volatility/dependence, rather than extreme cross-products.
                resample = block_indices(len(calibration), 1, len(calibration), block_length, parameter_seed)[
                    0
                ]
                calibration = calibration[resample]
            shocks, challenger = fat_tail_shocks(
                calibration, paths, total_months, seed + 1, degrees_freedom, tail_bound
            )
            diagnostics["student_t"] = challenger
            diagnostics["tail_estimation"] = tail_diagnostics(observations[:, 0], degrees_freedom)
            diagnostics["var"] = {
                key: np.asarray(model[key]).tolist()
                for key in ("transition", "intercept", "spectral_radius", "factor_autocorrelation")
            }
            # Independent symmetric integration sample estimates the price moment.
            # cosh uses the law's exact symmetry, removing odd-moment sampling noise.
            integral, _ = fat_tail_shocks(calibration, 65536, 1, 918731, degrees_freedom, tail_bound)
            calibration_equity = integral[:, 0, 0]
            diagnostics["moment_integration_paths"] = len(integral)
        else:
            raise ValueError(f"unknown market lens: {method}")
        latent = np.empty((paths, total_months + 1, len(YIELD_COLUMNS)))
        latent[:, 0] = initial_state
        if model is not None:
            basis = model["components"]
            scores = (initial_state - model["center"]) @ basis.T
            shape = initial_state - model["center"] - scores @ basis
        for k in range(total_months):
            dt = lead_last_fraction if lead_months and k == lead_months - 1 else 1.0
            if model is None:
                latent[:, k + 1] = latent[:, k] + np.sqrt(dt) * shocks[:, k, 1:]
            else:
                predicted = model["intercept"] + scores @ model["transition"]
                scores = scores + dt * (predicted - scores) + np.sqrt(dt) * (shocks[:, k, 1:] @ basis.T)
                latent[:, k + 1] = model["center"] + scores @ basis + shape
        curves = yield_bounds[0] + (yield_bounds[1] - yield_bounds[0]) * expit(latent[:, lead_months:])
        # Ensure a supplied conditional curve is retained exactly, not just approximately.
        if not lead_months:
            curves[:, 0] = initial_curve
        check_curve_plausibility(curves, yield_bounds, method)
        forwards = np.diff(curves * np.arange(1, curves.shape[-1] + 1), axis=-1)
        if forwards.min() < -0.10 or forwards.max() > 0.40:
            raise ValueError(f"{method} curve-shape review failed; no clipping applied")
        diagnostics["curve_diagnostics"][method] = curve_distribution_diagnostics(history, curves)
        diagnostics.setdefault("starting_curve", {})[method] = {
            "one_five_ten_fifteen_year_quantiles": np.quantile(
                curves[:, 0][:, [0, 4, 9, 14]], [0.05, 0.5, 0.95], axis=0
            ).tolist(),
            "opening_matching_cost_quantiles": np.quantile(
                matching_pv(curves[:, 0], start_month, maturity_leads), [0.05, 0.5, 0.95]
            ).tolist(),
            "near_support_boundary_fraction": float(
                np.mean(
                    np.any(
                        (curves - yield_bounds[0]) < 0.01 * (yield_bounds[1] - yield_bounds[0]), axis=(1, 2)
                    )
                )
            ),
        }
        for world, settings in worlds.items():
            scale = settings["equity_volatility_scale"]
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("invalid equity volatility world")
            if "annual_geometric_return" in settings:
                drift = np.full((paths, months), np.log1p(settings["annual_geometric_return"]) / 12)
                moment = None
                anchor = None
            else:
                premium = settings["annual_equity_risk_premium"]
                # A current-rate ERP rule makes continuation Markov in the
                # reported state. Fixing drift at 2027, then resetting it in a
                # 2031 continuation would be an inconsistent second forecast.
                anchor = np.expm1(curves[:, :-1, 9]) + premium
                moment_sample = (
                    np.exp(scale * calibration_equity)
                    if method == "bootstrap"
                    else np.cosh(scale * calibration_equity)
                )
                moment = float(np.log(moment_sample.mean()))
                drift = log_drift_from_arithmetic(anchor, moment)
            log_returns = drift + scale * shocks[:, lead_months:, 0]
            with np.errstate(over="raise", invalid="raise"):
                returns = np.expm1(log_returns)
            name = f"{method}/{world}/block{block_length}" if method == "bootstrap" else f"{method}/{world}"
            result[name] = prepare_paths(
                name,
                returns,
                curves,
                start_month,
                None if indices is None else indices[:, lead_months:],
                safe_sleeve=safe_sleeve,
                maturity_leads=maturity_leads,
            )
            diagnostics["world_return_conventions"][name] = {
                "nominal_total_return": True,
                "risk_free_component": "current monthly effective 10-year fitted Treasury zero yield; same rule in full paths and conditional continuations",
                "annual_equity_risk_premium": settings.get("annual_equity_risk_premium"),
                "annual_arithmetic_anchor_mean": None if anchor is None else float(anchor.mean()),
                "mean_annual_geometric_anchor": float(np.expm1(12 * drift).mean()),
                "simulated_mean_annual_log_growth": float(12 * log_returns.mean()),
                "simulated_annual_log_volatility": float(log_returns.std() * np.sqrt(12)),
                "monthly_log_price_moment": moment,
                "return_caveat": "arithmetic anchor uses IID annualization; bootstrap serial dependence changes calendar-year moments",
            }
    return result, diagnostics


def check_curve_plausibility(curves: Array, review_bounds: tuple[float, float], method: str) -> None:
    """Stop for economic review rather than clip or conceal implausible rate paths.

    This guard is independent of the generating transformation: deterministic
    or future alternative processes must also respect their declared support.
    """
    if (
        len(review_bounds) != 2
        or not np.isfinite(review_bounds).all()
        or review_bounds[0] >= review_bounds[1]
    ):
        raise ValueError("invalid Treasury yield review screen")
    if curves.size == 0 or not np.isfinite(curves).all():
        raise ValueError("nonfinite or empty Treasury curve paths")
    minimum, maximum = float(curves.min()), float(curves.max())
    if minimum < review_bounds[0] or maximum > review_bounds[1]:
        raise ValueError(
            f"{method} rate process needs economic review: zero yields range "
            f"{minimum:.2%} to {maximum:.2%}, outside provisional review screen "
            f"{review_bounds[0]:.2%} to {review_bounds[1]:.2%}. "
            "Paths have NOT been clipped; policy selection is stopped."
        )


def stress_paths(
    initial_curve: Array,
    settings: dict,
    *,
    safe_sleeve: str = "rolling_cash",
    maturity_leads: Array | None = None,
) -> dict[str, MarketPaths]:
    """Adversarial scenarios with configurable magnitudes, not statistical forecasts."""
    months = MONTHS_TO_RESERVE
    result = {}
    for name in (
        "late_crash",
        "early_crash_recovery",
        "slow_recovery",
        "low_returns",
        "diversification_failure",
        "rate_increase",
        "rate_decline",
        "2022_like",
        "early_rate_decline",
        "early_rate_increase",
    ):
        returns = np.full((1, months), np.expm1(np.log1p(settings["background_annual_return"]) / 12))
        shifts = np.zeros(months + 1)
        if name in ("late_crash", "early_crash_recovery", "slow_recovery", "diversification_failure"):
            begin = 66 if name in ("late_crash", "diversification_failure") else 0
            loss = settings["crash_drawdown"]
            returns[:, begin : begin + 6] = np.expm1(np.log1p(loss) / 6)
            if name == "slow_recovery":
                returns[:, 6:] = np.expm1(np.log1p(settings["slow_recovery_annual_return"]) / 12)
            if name == "early_crash_recovery":
                returns[:, 6:] = np.expm1(np.log1p(settings["recovery_annual_return"]) / 12)
            if name == "diversification_failure":
                shifts[begin + 1 :] = (
                    np.minimum(np.arange(1, months - begin + 1) / 6, 1) * settings["rate_shock"]
                )
        if name == "low_returns":
            returns[:] = np.expm1(np.log1p(settings["low_annual_return"]) / 12)
        if name in ("rate_increase", "rate_decline", "2022_like"):
            shift = settings["rate_shock"] * (-1 if name == "rate_decline" else 1)
            shifts[49:] = np.minimum(np.arange(1, months - 48 + 1) / 12, 1) * shift
            if name == "2022_like":
                returns[:, 48:60] = np.expm1(np.log1p(settings["joint_pressure_equity_return"]) / 12)
        if name in ("early_rate_decline", "early_rate_increase"):
            shifts[1:] = (
                np.minimum(np.arange(1, months + 1) / 12, 1)
                * settings["rate_shock"]
                * (-1 if name == "early_rate_decline" else 1)
            )
        curves = np.broadcast_to(initial_curve, (1, months + 1, len(initial_curve))) + shifts[None, :, None]
        result[name] = prepare_paths(
            name, returns, curves, safe_sleeve=safe_sleeve, maturity_leads=maturity_leads
        )
    return result
