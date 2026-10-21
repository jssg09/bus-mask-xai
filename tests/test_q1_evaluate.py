import numpy as np

from src.q1.evaluate import ece, metrics, percentile_ci


def test_ece_zero_when_calibrated_and_large_when_overconfident():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    y = (rng.uniform(0, 1, 20000) < p).astype(float)
    assert ece(y, p) < 0.02
    assert ece(y, np.full_like(p, 0.95)) > 0.3  # dice 95 % y acierta ~50 % de las veces


def test_ece_includes_probability_one():
    assert ece(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.0


def test_metrics_perfect_and_constant_brier():
    y = np.array([0, 0, 1, 1.0])
    m = metrics(y, np.array([0.1, 0.2, 0.8, 0.9]), np.array([1.0, 1.0, 1.0, 1.0]))
    assert m["auroc"] == 1.0 and m["auprc"] == 1.0 and m["dice"] == 1.0
    rate = 0.325
    y2 = (np.arange(1000) < 325).astype(float)
    assert abs(metrics(y2, np.full(1000, rate), np.zeros(1000))["brier"] - rate * (1 - rate)) < 1e-9


def test_percentile_ci_order():
    lo, hi = percentile_ci(np.arange(101))
    assert lo == 2.5 and hi == 97.5
