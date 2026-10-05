"""Policy monotonicity and the absence of gambling for resurrection."""

import numpy as np
import pytest

from frame.policy import Policy, desired_growth


def test_time_and_coverage_are_monotone():
    policy = Policy("test", 0.65, 0.25, 0.4)
    months = [desired_growth(policy, 500000, 450000, 0.5, month) for month in range(73)]
    assert np.all(np.diff(months) <= 0)
    coverage = np.linspace(0, 1, 101)
    fractions = desired_growth(policy, 500000, 450000, coverage, 24)
    assert np.all(np.diff(fractions) >= 0)
    assert np.all((fractions >= 0) & (fractions <= 0.65))


def test_inadequate_resources_reduce_risk():
    policy = Policy("test", 0.65, 0.1, 0.2)
    assert desired_growth(policy, 450001, 450000, 0.0, 0) < desired_growth(policy, 600000, 450000, 0.0, 0)
    assert desired_growth(policy, 300000, 450000, 0.0, 0) == 0
    assert desired_growth(policy, 0, 450000, 0, 0) == 0


def test_static_targets_are_diagnostic():
    policy = Policy("static", 0.9, kind="static")
    assert desired_growth(policy, 300000, 450000, 0, 0) == 0.9
    assert desired_growth(policy, 300000, 450000, 1, 71) == 0.9


@pytest.mark.parametrize("value", [-0.1, 1.1, np.nan, np.inf])
def test_bad_policy_parameters_rejected(value):
    with pytest.raises(ValueError):
        Policy("bad", value)
