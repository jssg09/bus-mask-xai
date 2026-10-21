import numpy as np

from src.q1.calibrate import fit_temperature, nll, sigmoid


def test_temperature_recovers_known_overconfidence():
    rng = np.random.default_rng(0)
    z_true = rng.normal(0, 1.5, 20000)
    y = (rng.uniform(size=z_true.size) < sigmoid(z_true)).astype(float)
    t = fit_temperature(3.0 * z_true, y)  # un modelo 3 veces demasiado confiado
    assert 2.7 < t < 3.3


def test_temperature_near_one_when_calibrated_and_lowers_nll():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 1.5, 20000)
    y = (rng.uniform(size=z.size) < sigmoid(z)).astype(float)
    assert 0.9 < fit_temperature(z, y) < 1.1
    assert nll(2 * z, y, fit_temperature(2 * z, y)) < nll(2 * z, y, 1.0)
