import pandas as pd
import pytest

from src.data.bus_bra.splits import MANIFEST_CSV, SPLIT_CSV, assert_patient_disjoint, make_split


def test_leak_detected():
    with pytest.raises(ValueError):
        assert_patient_disjoint(pd.DataFrame({"Case": [1, 1], "split": ["train", "test"]}))


def test_split_is_patient_wise_deterministic_and_marks_pilot():
    m = pd.DataFrame({"ID": [f"i{k}" for k in range(40)], "Case": [str(k // 2) for k in range(40)],
                      "Pathology": ["benign", "malignant"] * 20, "Device": ["a"] * 20 + ["b"] * 20})
    m["Pathology"] = m["Case"].astype(int).map(lambda c: "benign" if c % 3 else "malignant")
    a, b = make_split(m, {"3", "4"}), make_split(m, {"3", "4"})
    assert a.equals(b)
    assert set(a[a.pilot].Case) == {"3", "4"}
    assert set(a.split) == {"train", "val", "test"}


@pytest.mark.skipif(not SPLIT_CSV.exists() or not MANIFEST_CSV.exists(), reason="particion no generada")
def test_reference_split_real():
    s = pd.read_csv(SPLIT_CSV, dtype={"Case": str})
    assert_patient_disjoint(s)
    assert len(s) == 1875 and s.ID.is_unique and s[s.pilot].Case.nunique() == 60
    assert set(s.split) == {"train", "val", "test"}
    frac = s.groupby("split").Case.nunique() / s.Case.nunique()
    assert abs(frac["train"] - 0.70) < 0.03
