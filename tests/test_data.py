"""Synthetic source fixtures test ingestion and joint market sampling, never forecasts."""

import json
from datetime import date
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from frame.data import (
    CURRENT_YIELD_COLUMNS,
    YIELD_COLUMNS,
    load_data,
    parse_erp,
    parse_french,
    parse_gsw,
    source_bytes,
)
from frame.market import (
    block_indices,
    check_curve_plausibility,
    fat_tail_shocks,
    generate_worlds,
    joint_observations,
)


def archive(text: str) -> bytes:
    buffer = BytesIO()
    with ZipFile(buffer, "w") as zipped:
        zipped.writestr("factors.csv", text)
    return buffer.getvalue()


def french_fixture() -> bytes:
    return archive(
        "Synthetic fixture\n,Mkt-RF,SMB,HML,RF\n202001,1.00,0,0,0.20\n202002,-2.00,0,0,0.30\n\n2020,5,0,0,1\n"
    )


def gsw_fixture() -> bytes:
    header = "Date," + ",".join(CURRENT_YIELD_COLUMNS)
    rows = [
        f"{day}," + ",".join([yield_percent] * 30)
        for day, yield_percent in (
            ("2020-01-30", "3"),
            ("2020-01-31", "4"),
            ("2020-02-28", "5"),
            ("2020-03-02", "9"),
        )
    ]
    return (header + "\n" + "\n".join(rows)).encode()


def erp_fixture() -> bytes:
    return b"Implied ERP on February 1, 2020 = 4.<b>14</b>% (with the US treasury rate of 4.75% used)"


def test_french_units_total_return_and_frequency():
    panel = parse_french(french_fixture())
    np.testing.assert_allclose(panel.equity_return, [0.012, -0.017])
    assert panel.index.tolist() == [pd.Timestamp("2020-01-31"), pd.Timestamp("2020-02-29")]
    with pytest.raises(ValueError, match="header"):
        parse_french(archive("wrong schema"))
    with pytest.raises(ValueError, match="sentinel"):
        parse_french(archive(",Mkt-RF,SMB,HML,RF\n202001,-99.99,0,0,0\n"))


def test_gsw_zero_nodes_and_percentage_conversion():
    panel = parse_gsw(gsw_fixture())
    np.testing.assert_allclose(panel.loc["2020-01-31"], 0.04)
    with pytest.raises(ValueError, match="columns"):
        parse_gsw(b"Date,SVENPY01\n2020-01-31,4\n")


def test_erp_inline_formatting_and_information_cutoff():
    result = parse_erp(erp_fixture(), date(2020, 2, 29))
    assert result["implied_erp"] == pytest.approx(0.0414)
    assert result["treasury_benchmark"] == pytest.approx(0.0475)
    with pytest.raises(ValueError, match="cutoff"):
        parse_erp(erp_fixture(), date(2020, 1, 31))


def write_cache(root: Path, sources: dict[str, bytes]) -> dict:
    (root / "raw").mkdir()
    manifest = {"sources": {}}
    for key, body in sources.items():
        filename = f"raw/{key}"
        (root / filename).write_bytes(body)
        manifest["sources"][key] = {"file": filename, "sha256": sha256(body).hexdigest()}
    (root / "manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_month_end_alignment_never_uses_next_month_curve(tmp_path):
    write_cache(tmp_path, {"french": french_fixture(), "gsw": gsw_fixture(), "erp": erp_fixture()})
    panel, current, _ = load_data(tmp_path, date(2020, 2, 29), "2020-01-31")
    np.testing.assert_allclose(panel.SVENY01, [0.04, 0.05])
    assert panel.curve_observation_date.iloc[-1] == pd.Timestamp("2020-02-28")
    np.testing.assert_allclose(current, 0.05)  # March 2's 9% is unavailable.


def test_corrupted_cache_and_missing_month_fail(tmp_path):
    manifest = write_cache(tmp_path, {"french": french_fixture(), "gsw": gsw_fixture(), "erp": erp_fixture()})
    original = (tmp_path / "raw/french").read_bytes()
    (tmp_path / "raw/french").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        source_bytes(tmp_path, manifest, "french")
    (tmp_path / "raw/french").write_bytes(original)
    missing = gsw_fixture().decode().splitlines()
    missing = "\n".join(line for line in missing if "2020-01-" not in line).encode()
    (tmp_path / "raw/gsw").write_bytes(missing)
    manifest["sources"]["gsw"]["sha256"] = sha256(missing).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="incomplete"):
        load_data(tmp_path, date(2020, 2, 29), "2020-01-31")


def synthetic_panel() -> pd.DataFrame:
    rng = np.random.default_rng(10)
    dates = pd.date_range("1990-01-31", periods=180, freq="ME")
    terms = np.linspace(-1, 1, 15)
    loadings = np.stack((np.ones(15), terms, terms**2))
    # Coherent level/slope/curvature fixtures, not independent maturity noise
    # that produces absurd forward rates after six years of accumulation.
    factors = np.zeros((180, 3))
    for i in range(1, 180):
        factors[i] = factors[i - 1] * np.array([0.8, 0.7, 0.6]) + rng.normal(0, 0.0005, 3)
    levels = factors @ loadings + rng.normal(0, 0.00001, (180, 15))
    panel = pd.DataFrame(0.04 + levels, index=dates, columns=YIELD_COLUMNS)
    panel["equity_return"] = np.expm1(rng.normal(0.005, 0.04, 180))
    return panel


def test_joint_blocks_consecutive_and_exact_length():
    panel = synthetic_panel()
    observations, dates = joint_observations(panel)
    indices = block_indices(len(observations), 7, 72, 6, 2027)
    assert indices.shape == (7, 72)
    assert np.all(np.diff(indices.reshape(7, 12, 6), axis=-1) == 1)
    sampled = observations[indices]
    # Equity and every node use the SAME joint row, not separate samples.
    np.testing.assert_allclose(sampled[..., 0], np.log1p(panel.equity_return.iloc[1:]).to_numpy()[indices])
    np.testing.assert_allclose(sampled[..., 1], np.diff(panel.SVENY01.to_numpy())[indices])
    assert dates.equals(panel.index[1:])


def test_prefix_calibration_excludes_future_observations():
    panel = synthetic_panel()
    cutoff = str(panel.index[99].date())
    before, _ = joint_observations(panel, cutoff)
    panel.iloc[100:, :] = 1000
    after, dates = joint_observations(panel, cutoff)
    np.testing.assert_array_equal(after, before)
    assert dates.max() <= pd.Timestamp(cutoff)


def test_seed_reproducibility_and_fresh_paths():
    panel = synthetic_panel()
    args = (panel, panel[YIELD_COLUMNS].iloc[-1].to_numpy(), 20)
    worlds = {"base": {"annual_geometric_return": 0.065, "equity_volatility_scale": 1}}
    first, diag = generate_worlds(*args, 2027, worlds, 6, 5, 8)
    repeat, _ = generate_worlds(*args, 2027, worlds, 6, 5, 8)
    fresh, _ = generate_worlds(*args, 102027, worlds, 6, 5, 8)
    for name in first:
        np.testing.assert_array_equal(first[name].returns, repeat[name].returns)
        np.testing.assert_array_equal(first[name].curves, repeat[name].curves)
        assert not np.array_equal(first[name].returns, fresh[name].returns)
        assert first[name].returns.shape == (20, 72)
        assert first[name].curves.shape == (20, 73, 15)
    assert sum(diag["student_t"]["curve_pca_explained_variance"]) <= 1 + 1e-12
    assert diag["student_t"]["covariance_min_eigenvalue"] >= -1e-12
    observations, _ = joint_observations(panel)
    with pytest.raises(ValueError, match="choices"):
        fat_tail_shocks(observations, 20, 72, 2027, 2, 8)


def test_missing_bootstrap_month_is_not_a_consecutive_sequence():
    panel = synthetic_panel().drop(pd.Timestamp("1990-03-31"))
    with pytest.raises(ValueError, match="consecutive"):
        joint_observations(panel)


def test_implausible_rates_stop_without_clipping():
    curves = np.array([[[-0.17, 0.04, 0.05]]])
    original = curves.copy()
    with pytest.raises(ValueError, match="economic review"):
        check_curve_plausibility(curves, (-0.02, 0.25), "synthetic")
    np.testing.assert_array_equal(curves, original)
    check_curve_plausibility(np.array([[[0.01, 0.04, 0.05]]]), (-0.02, 0.25), "synthetic")


def test_bounded_yield_transform_is_invertible_and_does_not_clip_data():
    from scipy.special import expit

    from frame.market import bounded_yield_state

    yields = np.array([-0.019, 0, 0.04, 0.249])
    state = bounded_yield_state(yields, (-0.02, 0.25))
    np.testing.assert_allclose(-0.02 + 0.27 * expit(state), yields, atol=1e-15)
    assert np.all(np.diff(state) > 0)
    for bad in [-0.02, 0.25, np.nan]:
        with pytest.raises(ValueError, match="outside"):
            bounded_yield_state(np.array([bad]), (-0.02, 0.25))


def test_generated_bootstrap_preserves_joint_latent_changes():
    from scipy.special import expit

    from frame.market import bounded_yield_state

    panel = synthetic_panel()
    curve = panel[YIELD_COLUMNS].iloc[-1].to_numpy()
    worlds = {"base": {"annual_geometric_return": 0.065, "equity_volatility_scale": 1}}
    paths, _ = generate_worlds(panel, curve, 5, 2027, worlds, 6, 5, 8, methods=("bootstrap",))
    market = next(iter(paths.values()))
    latent = bounded_yield_state(panel[YIELD_COLUMNS].to_numpy(), (-0.02, 0.25))
    changes = np.diff(latent, axis=0)
    shocks = (changes - changes.mean(axis=0))[market.sampled_indices]
    expected = -0.02 + 0.27 * expit(bounded_yield_state(curve, (-0.02, 0.25)) + np.cumsum(shocks, axis=1))
    np.testing.assert_allclose(market.curves[:, 1:], expected)
    assert np.all((market.curves > -0.02) & (market.curves < 0.25))


def test_covariance_guard_rejects_material_errors_and_repairs_only_roundoff():
    from frame.market import covariance_root

    with pytest.raises(ValueError, match="symmetric"):
        covariance_root(np.array([[1.0, 0.1], [0.2, 1.0]]))
    with pytest.raises(ValueError, match="semidefinite"):
        covariance_root(np.array([[1.0, 2.0], [2.0, 1.0]]))
    covariance = np.array([[1.0, 1.0 + 1e-12], [1.0 + 1e-12, 1.0]])
    root, eigen = covariance_root(covariance)
    assert eigen.min() < 0  # Explicitly numerical, below declared tolerance.
    np.testing.assert_allclose(root @ root.T, covariance, atol=2e-12, rtol=0)


def test_broken_curve_shape_is_rejected_without_repair():
    panel = synthetic_panel()
    curve = panel[YIELD_COLUMNS].iloc[-1].to_numpy().copy()
    curve[10] = 0.2  # An isolated spike creates extreme adjacent forwards.
    original = curve.copy()
    worlds = {"base": {"annual_geometric_return": 0.065, "equity_volatility_scale": 1}}
    with pytest.raises(ValueError, match="curve-shape review"):
        generate_worlds(panel, curve, 5, 2027, worlds, 6, 5, 8, methods=("bootstrap",))
    np.testing.assert_array_equal(curve, original)


def test_return_conversion_and_uncertain_opening_curve():
    from frame.market import log_drift_from_arithmetic

    epsilon = 0.05
    mu = log_drift_from_arithmetic(0.08, float(np.log(np.cosh(epsilon))))
    assert np.expm1(12 * (mu + np.log(np.cosh(epsilon)))) == pytest.approx(0.08)
    panel = synthetic_panel()
    curve = panel[YIELD_COLUMNS].iloc[-1].to_numpy()
    worlds, diag = generate_worlds(
        panel,
        curve,
        2048,
        921,
        {"base": {"annual_geometric_return": 0.065, "equity_volatility_scale": 1}},
        6,
        5,
        8,
        opening_changes=panel[YIELD_COLUMNS].to_numpy()[3:] - panel[YIELD_COLUMNS].to_numpy()[:-3],
    )
    for market in worlds.values():
        assert market.returns.shape == (2048, 72)  # Lead months earn NO portfolio returns.
        assert np.std(market.curves[:, 0, 9]) > 0
        assert not np.any((market.curves == -0.02) | (market.curves == 0.25))
        if market.name.startswith("student_t"):
            from frame.market import forward_rates

            forwards = forward_rates(market.curves)
            assert np.all((forwards > -0.02) & (forwards < 0.25))
            # Cumulative forward discounting reconstructs the SAME zero curve.
            np.testing.assert_allclose(
                np.cumsum(forwards, axis=-1) / np.arange(1, 16),
                market.curves,
                rtol=0,
                atol=1e-14,
            )
        assert np.expm1(
            market.returns.__array__().shape[1] / 6 * np.log1p(market.returns).mean()
        ) == pytest.approx(0.065, abs=0.005)
    assert diag["var"]["spectral_radius"] < 1


def test_future_observations_cannot_change_prefix_calibration():
    panel = synthetic_panel()
    altered = panel.copy()
    altered.iloc[130:, altered.columns.get_loc("equity_return")] = 0.7
    args = (
        panel[YIELD_COLUMNS].iloc[129].to_numpy(),
        10,
        441,
        {"base": {"annual_geometric_return": 0.06, "equity_volatility_scale": 1}},
        6,
        5,
        8,
    )
    first, _ = generate_worlds(panel, *args, cutoff=str(panel.index[129].date()))
    second, _ = generate_worlds(altered, *args, cutoff=str(panel.index[129].date()))
    # The calibration slice must be EXACTLY invariant. BLAS/SVD evaluation can
    # differ at a few ulps across memory layouts; 1e-14 in decimal returns/rates
    # is far below financial precision and cannot conceal meaningful leakage.
    np.testing.assert_array_equal(
        joint_observations(panel, str(panel.index[129].date()))[0],
        joint_observations(altered, str(panel.index[129].date()))[0],
    )
    for name in first:
        np.testing.assert_allclose(first[name].returns, second[name].returns, rtol=0, atol=1e-14)
        np.testing.assert_allclose(first[name].curves, second[name].curves, rtol=0, atol=1e-14)


def test_conditional_equity_and_rates_follow_same_full_path_law(monkeypatch):
    import frame.market as market

    panel = synthetic_panel()
    rows = len(panel) - 1
    original = market.block_indices
    indices = original(rows, 3, 72, 6, 817)

    def common_indices(observations, paths, months, block, seed):
        return (
            indices.copy()
            if months == 72
            else indices[:, 48:].copy()
            if months == 24
            else original(observations, paths, months, block, seed)
        )

    monkeypatch.setattr(market, "block_indices", common_indices)
    settings = {"base": {"annual_equity_risk_premium": 0.04, "equity_volatility_scale": 1}}
    full, _ = generate_worlds(
        panel,
        panel[YIELD_COLUMNS].iloc[-1].to_numpy(),
        3,
        817,
        settings,
        6,
        5,
        8,
        methods=("bootstrap",),
        opening_changes=panel[YIELD_COLUMNS].to_numpy()[3:] - panel[YIELD_COLUMNS].to_numpy()[:-3],
    )
    path = next(iter(full.values()))
    continuation, _ = generate_worlds(
        panel, path.curves[:, 48], 3, 999, settings, 6, 5, 8, methods=("bootstrap",), start_month=48
    )
    resumed = next(iter(continuation.values()))
    # With identical future JOINT innovations, wealth/curve conditioning must
    # not create a second expected-return rule at the communication date.
    np.testing.assert_allclose(resumed.curves, path.curves[:, 48:], rtol=0, atol=1e-14)
    np.testing.assert_allclose(resumed.returns, path.returns[:, 48:], rtol=0, atol=1e-14)
    assert np.all(np.diff(path.sampled_indices.reshape(3, 12, 6), axis=-1) == 1)


def test_daily_opening_horizon_has_no_future_rows_or_independent_nodes(tmp_path):
    from frame.data import opening_curve_changes

    days = pd.bdate_range("2015-01-01", "2020-07-01")
    lines = ["Date," + ",".join(CURRENT_YIELD_COLUMNS)]
    for index, day in enumerate(days):
        lines.append(str(day.date()) + "," + ",".join([str(3 + index * 0.0001)] * 30))
    write_cache(tmp_path, {"gsw": "\n".join(lines).encode()})
    changes, detail = opening_curve_changes(tmp_path, date(2020, 2, 28), date(2020, 6, 1))
    assert detail["historical_range"][-1] == "2020-02-28"
    assert detail["bank_observations"] > 50
    np.testing.assert_allclose(changes, np.repeat(changes[:, :1], 15, axis=1), rtol=0, atol=1e-15)


def test_parameter_ensemble_refits_persistence_and_preserves_prefix():
    from frame.market import bounded_yield_state, fit_rate_model, refit_rate_model

    panel = synthetic_panel()
    latent = bounded_yield_state(panel[YIELD_COLUMNS].to_numpy(), (-0.02, 0.25))
    baseline = fit_rate_model(latent)
    refit, calibration, detail = refit_rate_model(
        latent, np.log1p(panel.equity_return.to_numpy()[1:]), 6, 118
    )
    assert refit["spectral_radius"] < 1
    assert not np.allclose(refit["transition"], baseline["transition"])
    # Refitting a rotation inside the same retained span is insufficient:
    # omitted historical curve variation must permit actual basis uncertainty.
    assert max(detail["pca_subspace_angles_degrees"]) > 1e-4
    assert calibration.shape == (len(panel) - 1, 16)
    assert "PCA" in detail["refitted"] and "VAR persistence" in detail["refitted"]


@pytest.mark.parametrize("method", ["bootstrap", "student_t"])
def test_forward_arithmetic_and_geometric_anchors_match_generated_law(method):
    panel = synthetic_panel()
    worlds, detail = generate_worlds(
        panel,
        panel[YIELD_COLUMNS].iloc[-1].to_numpy(),
        16000,
        201,
        {"base": {"annual_equity_risk_premium": 0.04, "equity_volatility_scale": 1}},
        6,
        5,
        8,
        methods=(method,),
        rate_pass_through=0,
        return_base_rf=0.04,
    )
    name, market = next(iter(worlds.items()))
    annual = np.expm1(np.log1p(market.returns[:, :12]).sum(axis=1))
    assert abs(annual.mean() - 0.08) < 4 * annual.std(ddof=1) / np.sqrt(len(annual))
    target = detail["world_return_conventions"][name]["mean_annual_geometric_anchor"]
    logs = np.log1p(market.returns[:, :12]).sum(axis=1)
    assert abs(logs.mean() - np.log1p(target)) < 4 * logs.std(ddof=1) / np.sqrt(len(logs))
