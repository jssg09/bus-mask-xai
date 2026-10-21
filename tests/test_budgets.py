import pandas as pd
import pytest

from src.data.bus_bra.budgets import BUDGET_CSV, LEVELS, assert_nested, make_budgets
from src.data.bus_bra.splits import SPLIT_CSV


def _split():
    cases = [str(k) for k in range(60)]
    rows = [{"ID": f"i{c}{j}", "Case": c, "Pathology": "malignant" if int(c) % 3 == 0 else "benign",
             "Device": "a" if int(c) % 2 else "b", "split": "train" if int(c) < 50 else "val", "pilot": False}
            for c in cases for j in range(2)]
    return pd.DataFrame(rows)


def test_nested_patient_wise_train_only():
    b = make_budgets(_split())
    assert_nested(b)
    assert not b[b.split != "train"][[f"sup_{p}" for p in LEVELS]].any().any()
    per_case = b[b.split == "train"].groupby("Case")[["sup_10", "sup_25"]].nunique()
    assert (per_case == 1).all().all()
    assert b.sup_10.sum() < b.sup_25.sum() < b.sup_100.sum()
    assert make_budgets(_split()).equals(b)


@pytest.mark.skipif(not BUDGET_CSV.exists() or not SPLIT_CSV.exists(), reason="presupuestos no generados")
def test_budgets_real():
    b = pd.read_csv(BUDGET_CSV, dtype={"Case": str})
    assert_nested(b)
    t = b[b.split == "train"]
    for pct in (10, 25):
        s = t[t[f"sup_{pct}"]]
        assert abs(s.Case.nunique() / t.Case.nunique() - pct / 100) < 0.03
        assert abs((s.Pathology == "malignant").mean() - (t.Pathology == "malignant").mean()) < 0.06
