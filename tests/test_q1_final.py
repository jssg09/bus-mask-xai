import numpy as np
import pandas as pd

from src.data.bus_bra.budgets import BUDGET_CSV
from src.data.bus_bra.dataset import BusBraDataset
from src.q1.final_eval import ci, compute_metrics
from src.q1.run_all import BUDGETS, SEEDS, SERIES


def test_series_and_seeds():
    assert SERIES == {"control": "q1", "main": "q1aug"}
    assert len(SEEDS) == 5 and len(set(SEEDS)) == 5 and BUDGETS == (0, 10, 25, 100)
    assert not {20261021, 20261022} & set(SEEDS)  # semillas de presupuestos y bootstrap


def test_cross_aug_only_in_train_and_changes_image():
    d = pd.read_csv(BUDGET_CSV, dtype={"Case": str})
    d = d[d.split == "train"].head(30)
    plain = BusBraDataset(d, augment=False, cross_aug=True)
    ref = BusBraDataset(d, augment=False)
    assert all(np.allclose(plain[i]["image"].numpy(), ref[i]["image"].numpy()) for i in range(5))  # sin augment: igual
    aug = BusBraDataset(d, augment=True, seed=3, cross_aug=True)
    flipless = BusBraDataset(d, augment=True, seed=3, cross_aug=False)
    assert sum(not np.allclose(aug[i]["image"].numpy(), flipless[i]["image"].numpy()) for i in range(30)) > 0


def test_metrics_threshold_and_nll():
    y = np.array([0, 0, 1, 1, 1.0])
    p = np.array([0.1, 0.4, 0.35, 0.8, 0.9])
    m = compute_metrics(y, p, np.array([0.5]), 0.3)
    assert m["sens"] == 1.0 and m["spec"] == 1.0 / 2 * 2 - 0.5  # 1 de 2 benignos por debajo de 0,3
    assert abs(m["brier"] - np.mean((p - y) ** 2)) < 1e-12 and m["nll"] > 0
    lo, hi = ci(np.arange(101))
    assert lo < 5 and hi > 95
