import numpy as np

from refusal_mediation.src.stats import grouped_bootstrap_ci


def test_interval_brackets_the_mean():
    rng = np.random.default_rng(0)
    values = rng.normal(loc=2.0, scale=0.5, size=200)
    groups = np.repeat(np.arange(20), 10)
    low, high = grouped_bootstrap_ci(values, groups, samples=500, seed=1)
    assert low < 2.0 < high


def test_interval_is_deterministic_under_seed():
    values = np.arange(50, dtype=float)
    groups = np.repeat(np.arange(10), 5)
    assert grouped_bootstrap_ci(values, groups, 200, 3) == grouped_bootstrap_ci(
        values, groups, 200, 3
    )


def test_interval_excludes_zero_for_a_clearly_negative_effect():
    values = np.full(100, -1.0)
    groups = np.repeat(np.arange(10), 10)
    _, high = grouped_bootstrap_ci(values, groups, samples=300, seed=5)
    assert high < 0
