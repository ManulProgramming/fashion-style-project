import numpy as np
import pytest

from fashion_style import fairness as F


def test_group_weights_have_mean_one():
    w = F.group_weights(np.array(["a", "a", "a", "b"]), lam=1.0)
    assert w.mean() == pytest.approx(1.0)
    assert w[-1] > w[0]   # the rarer group gets the larger weight


def test_bootstrap_interval_is_ordered():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = rng.integers(0, 2, 300)
    g = np.where(rng.random(300) > 0.5, "light", "dark")
    res = F.bootstrap_ci(F.equal_opportunity_gap, y, p, g, n_boot=50)
    assert res["ci95"][0] <= res["ci95"][1]


def test_tradeoff_curve_has_one_row_per_lambda():
    rng = np.random.default_rng(1)
    Ftr, Fte = rng.normal(size=(200, 5)), rng.normal(size=(100, 5))
    ytr, yte = rng.integers(0, 2, 200), rng.integers(0, 2, 100)
    gtr = np.where(rng.random(200) > 0.5, "light", "dark")
    gte = np.where(rng.random(100) > 0.5, "light", "dark")
    rows = F.tradeoff_curve(Ftr, ytr, gtr, Fte, yte, gte, lambdas=(0.0, 1.0))
    assert len(rows) == 2
    assert {"accuracy", "abs_equal_opportunity_gap"} <= set(rows[0])
