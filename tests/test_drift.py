import numpy as np
import pytest

from fashion_style.data import make_synthetic
from fashion_style.drift import psi, simulate_drift


def test_psi_is_zero_for_identical_samples():
    x = np.random.default_rng(0).normal(size=1000)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-9)


def test_simulated_shift_raises_an_alert_and_no_shift_does_not():
    X, _ = make_synthetic(300)
    rows = simulate_drift(X, X, shifts=(0.0, 0.2))
    assert rows[0]["alert"] is False
    assert rows[1]["alert"] is True
