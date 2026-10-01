"""Check Goal Engine V1's clock, accounting, random draws, and guardrails.

Tiny deterministic cases have manually calculable 2033 wealth. Seed and
matrix checks address simulation mechanics only; no test approves the
synthetic market assumptions or a client allocation.
"""

from copy import deepcopy
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

import frame.goal_engine.simulation as simulation_module
from frame.case.models import CaseConfiguration
from frame.goal_engine.assumptions import (
    GoalModelConfig,
    load_goal_model,
    validate_correlation_matrix,
)
from frame.goal_engine.simulation import run_goal_engine

GOAL_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "goal_model.yaml"


@pytest.fixture
def goal_config() -> GoalModelConfig:
    """Load the explicitly synthetic example used for software checks."""
    return load_goal_model(GOAL_CONFIG_PATH)


def changed(config: GoalModelConfig, **updates: object) -> GoalModelConfig:
    """Revalidate a modified config, including rejection of unknown inputs."""
    document = deepcopy(config.model_dump())
    document.update(updates)
    return GoalModelConfig.model_validate(document)


def one_asset_config(
    config: GoalModelConfig, annual_return: float, paths: int = 3
) -> GoalModelConfig:
    """Make a zero-volatility fixture with a manually knowable return path."""
    simulation = config.simulation.model_dump()
    simulation["paths"] = paths
    return changed(
        config,
        simulation=simulation,
        asset_classes=[
            {
                "name": "single_asset",
                "expected_annual_return": annual_return,
                "annual_volatility": 0,
            }
        ],
        correlation_matrix=[[1]],
        candidate_weights={"single_asset": Decimal(1)},
        liability_discount_rate=Decimal(0),
    )


def test_seed_and_path_count(
    case_configuration: CaseConfiguration, goal_config: GoalModelConfig
) -> None:
    # Repeating the same seed/config must reproduce both summaries and raw
    # terminal paths; changing the seed should alter at least one path.
    first = run_goal_engine(case_configuration.long_term, goal_config)
    repeated = run_goal_engine(case_configuration.long_term, goal_config)
    other_seed_data = goal_config.simulation.model_dump()
    other_seed_data["seed"] = goal_config.simulation.seed + 1
    other_seed = run_goal_engine(
        case_configuration.long_term, changed(goal_config, simulation=other_seed_data)
    )
    assert first.result == repeated.result
    assert np.array_equal(
        first.paths.wealth_before_2033_payment, repeated.paths.wealth_before_2033_payment
    )
    assert not np.array_equal(
        first.paths.wealth_before_2033_payment, other_seed.paths.wealth_before_2033_payment
    )
    assert len(first.paths.wealth_before_2033_payment) == goal_config.simulation.paths
    assert first.result.paths == goal_config.simulation.paths
    assert len(first.result.configuration_sha256) == 64
    assert len(first.result.case_sha256) == 64
    assert first.result.numpy_version == np.__version__


def test_zero_return_zero_volatility_reconciles_manually(
    case_configuration: CaseConfiguration, goal_config: GoalModelConfig
) -> None:
    # No market movement: $300k + $150k = $450k before the first 2033 bill.
    # With a 0% reserve curve, ten $50k bills still require $500k.
    config = one_asset_config(goal_config, 0)
    run = run_goal_engine(case_configuration.long_term, config)
    assert [record.scheduled_cash_flow for record in run.paths.years] == [
        Decimal("300000"),
        Decimal("150000"),
        Decimal(0),
        Decimal(0),
        Decimal(0),
        Decimal(0),
    ]
    assert np.array_equal(run.paths.wealth_before_2033_payment, np.full(3, 450000.0))
    assert np.array_equal(run.paths.post_reserve_surplus, np.zeros(3))
    assert run.result.operating_reserve_requirement == Decimal("500000")
    assert run.result.operating_funding_success_rate == 0
    assert run.result.wealth_2033.median == 450000


def test_2028_contribution_occurs_once_before_2028_return(
    case_configuration: CaseConfiguration, goal_config: GoalModelConfig
) -> None:
    # The first deposit compounds six times; the second compounds five times.
    # This equation detects either late deposit timing or a duplicate deposit.
    run = run_goal_engine(case_configuration.long_term, one_asset_config(goal_config, 0.1))
    expected = 300000 * 1.1**6 + 150000 * 1.1**5
    assert run.result.wealth_2033.median == pytest.approx(expected)
    assert run.paths.years[1].wealth_before_flow[0] == pytest.approx(330000)
    assert run.paths.years[1].assets_after_rebalance[0, 0] == pytest.approx(480000)
    assert all(record.scheduled_cash_flow == 0 for record in run.paths.years[2:])


def test_portfolio_accounting_conserves_value(
    case_configuration: CaseConfiguration, goal_config: GoalModelConfig
) -> None:
    # Rebalancing only redistributes wealth. The return update then acts on
    # each class holding, with no hidden cash account or extra contribution.
    run = run_goal_engine(case_configuration.long_term, goal_config)
    for record in run.paths.years:
        np.testing.assert_allclose(
            record.assets_after_rebalance.sum(axis=1),
            record.wealth_before_flow + float(record.scheduled_cash_flow),
        )
        np.testing.assert_allclose(
            record.assets_after_return,
            record.assets_after_rebalance * (1 + record.drawn_returns),
        )
    np.testing.assert_allclose(
        run.paths.wealth_before_2033_payment, run.paths.years[-1].assets_after_return.sum(axis=1)
    )


def test_2033_evaluation_calls_deterministic_reconciliation(
    case_configuration: CaseConfiguration,
    goal_config: GoalModelConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Intercept the production boundary: each terminal path must use the
    # single deterministic 2033 accounting function, not copied PV math.
    original = simulation_module.reconcile_operating_2033
    calls: list[Decimal] = []

    def tracking_reconcile(client: object, wealth: Decimal, curve: object) -> object:
        calls.append(wealth)
        return original(client, wealth, curve)  # type: ignore[arg-type]

    monkeypatch.setattr(simulation_module, "reconcile_operating_2033", tracking_reconcile)
    run = run_goal_engine(case_configuration.long_term, one_asset_config(goal_config, 0, 4))
    assert len(calls) == 4
    assert calls == [Decimal("450000.0")] * 4
    assert run.result.probability_operating_reserve_fundable == 0


def test_identical_returns_make_rebalance_economically_neutral(
    case_configuration: CaseConfiguration, goal_config: GoalModelConfig
) -> None:
    # Perfectly correlated equal-return assets all earn the same factor, so
    # changing their target mix cannot change total path wealth.
    config = changed(
        goal_config,
        asset_classes=[
            {"name": "a", "expected_annual_return": 0.05, "annual_volatility": 0.1},
            {"name": "b", "expected_annual_return": 0.05, "annual_volatility": 0.1},
        ],
        correlation_matrix=[[1, 1], [1, 1]],
        candidate_weights={"a": Decimal("0.3"), "b": Decimal("0.7")},
    )
    run = run_goal_engine(case_configuration.long_term, config)
    for record in run.paths.years:
        np.testing.assert_allclose(record.drawn_returns[:, 0], record.drawn_returns[:, 1])
        np.testing.assert_allclose(
            record.assets_after_return.sum(axis=1),
            (record.wealth_before_flow + float(record.scheduled_cash_flow))
            * (1 + record.drawn_returns[:, 0]),
        )


@pytest.mark.parametrize(
    "matrix",
    [
        [[1, 0.2], [0.3, 1]],
        [[1, 1.2], [1.2, 1]],
        [[1, 0], [0, 0.9]],
        [[1, 0.1]],
    ],
)
def test_invalid_correlation_matrices_fail(matrix: list[list[float]]) -> None:
    with pytest.raises(ValueError, match="correlation"):
        validate_correlation_matrix(tuple(tuple(row) for row in matrix), 2)


def test_non_psd_three_asset_matrix_fails() -> None:
    matrix = ((1.0, 0.9, 0.9), (0.9, 1.0, -0.9), (0.9, -0.9, 1.0))
    with pytest.raises(ValueError, match="positive semidefinite"):
        validate_correlation_matrix(matrix, 3)


def test_tiny_psd_roundoff_is_explicitly_tolerated() -> None:
    # This slight off-diagonal excess is within the documented numeric guard,
    # unlike a materially impossible correlation matrix.
    matrix = ((1.0, 1.0 + 5e-13), (1.0 + 5e-13, 1.0))
    validated = validate_correlation_matrix(matrix, 2)
    assert validated.shape == (2, 2)


def test_additional_asset_class_needs_no_engine_change(
    case_configuration: CaseConfiguration, goal_config: GoalModelConfig
) -> None:
    config = changed(
        goal_config,
        asset_classes=[
            {"name": name, "expected_annual_return": 0, "annual_volatility": 0}
            for name in ("a", "b", "c")
        ],
        correlation_matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        candidate_weights={"a": Decimal("0.5"), "b": Decimal("0.25"), "c": Decimal("0.25")},
    )
    run = run_goal_engine(case_configuration.long_term, config)
    assert run.result.wealth_2033.median == 450000
    assert run.paths.years[0].assets_after_rebalance.shape[1] == 3


def test_gaussian_loss_below_minus_100_percent_aborts(
    case_configuration: CaseConfiguration, goal_config: GoalModelConfig
) -> None:
    # A very wide normal draw can imply less than -100% simple return. V1
    # exposes that model failure instead of truncating unfavorable tails.
    config = changed(
        goal_config,
        asset_classes=[
            {"name": "very_volatile", "expected_annual_return": 0, "annual_volatility": 10}
        ],
        correlation_matrix=[[1]],
        candidate_weights={"very_volatile": Decimal(1)},
    )
    with pytest.raises(ValueError, match="does not clip or resample"):
        run_goal_engine(case_configuration.long_term, config)


def test_zero_weight_extreme_return_does_not_abort_unheld_asset(
    case_configuration: CaseConfiguration, goal_config: GoalModelConfig
) -> None:
    config = changed(
        goal_config,
        asset_classes=[
            {"name": "held", "expected_annual_return": 0, "annual_volatility": 0},
            {"name": "unheld", "expected_annual_return": 0, "annual_volatility": 10},
        ],
        correlation_matrix=[[1, 0], [0, 1]],
        candidate_weights={"held": Decimal(1), "unheld": Decimal(0)},
    )
    run = run_goal_engine(case_configuration.long_term, config)
    assert min(record.drawn_returns[:, 1].min() for record in run.paths.years) < -1
    assert run.result.wealth_2033.median == 450000


def test_invalid_weights_volatility_and_wins_pnl_fail(goal_config: GoalModelConfig) -> None:
    # The config contract rejects missing/overfull weights, negative risk, and
    # a WInS P&L field that could contaminate long-term path results.
    with pytest.raises((ValidationError, ValueError)):
        changed(goal_config, candidate_weights={"growth_equity": Decimal(1)})
    with pytest.raises((ValidationError, ValueError)):
        changed(
            goal_config,
            candidate_weights={
                "growth_equity": Decimal("0.8"),
                "treasury_or_protective_assets": Decimal("0.4"),
            },
        )
    with pytest.raises((ValidationError, ValueError)):
        changed(
            goal_config,
            candidate_weights={
                "growth_equity": Decimal("0.6"),
                "treasury_or_protective_assets": Decimal("0.3999995"),
            },
        )
    assets = [asset.model_dump() for asset in goal_config.asset_classes]
    assets[0]["annual_volatility"] = -0.1
    with pytest.raises(ValidationError):
        changed(goal_config, asset_classes=assets)
    with pytest.raises(ValidationError):
        changed(goal_config, wins_pnl=1000)


def test_results_are_finite_ordered_and_probabilities_bounded(
    case_configuration: CaseConfiguration, goal_config: GoalModelConfig
) -> None:
    # Summary statistics must remain mathematically ordered and finite; this
    # is a numerical sanity check, not financial validation of the assumptions.
    run = run_goal_engine(case_configuration.long_term, goal_config)
    for distribution in (run.result.wealth_2033, run.result.surplus):
        values = [
            distribution.q05,
            distribution.q10,
            distribution.q25,
            distribution.q50,
            distribution.q75,
            distribution.q90,
            distribution.q95,
        ]
        assert np.isfinite(values).all()
        assert values == sorted(values)
        assert distribution.median == distribution.q50
    assert np.isfinite(run.paths.wealth_before_2033_payment).all()
    assert np.isfinite(run.paths.post_reserve_surplus).all()
    assert 0 <= run.result.operating_funding_success_rate <= 1
    assert 0 <= run.result.probability_surplus_positive <= 1
    assert run.result.probability_surplus_positive == np.mean(run.paths.post_reserve_surplus > 0)
    assert (
        run.result.operating_funding_success_rate
        == run.result.probability_operating_reserve_fundable
    )
