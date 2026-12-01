import re

import pandas as pd

from src.pilot.label_verification import build_html, select_sample, wilson


def _meta():
    rows = []
    for device, counts in {"A": {"si": 50, "no": 6, "ambiguo": 2}, "B": {"si": 40, "no": 2}, "U": {"no": 4}}.items():
        for label, n in counts.items():
            rows += [{"ID": f"bus_{device}{label}{i}", "Case": f"{device}{label}{i}", "Device": device,
                      "Pathology": "benign", "cruces": label} for i in range(n)]
    return pd.DataFrame(rows)


def test_sample_keeps_all_targets_and_device_matched_decoys():
    meta = _meta()
    sample = select_sample(meta, n_decoys=10, seed=1)
    assert set(sample.loc[~sample["senuelo"], "ID"]) == set(meta.loc[meta["cruces"] != "si", "ID"])
    decoys = sample[sample["senuelo"]]
    assert len(decoys) == 10 and (decoys["cruces_ia"] == "si").all()
    assert decoys["Device"].value_counts().to_dict() == {"A": 8, "B": 2}
    assert sample["ID"].is_unique and list(sample["verify_id"])[:2] == ["V001", "V002"]
    assert sample.equals(select_sample(meta, n_decoys=10, seed=1))


def test_html_does_not_leak_original_ids():
    html = build_html([("V001", b"\x89PNG fake"), ("V002", b"\x89PNG fake")])
    assert "V001" in html and not re.search(r"bus_\d", html) and "cruces_ia" not in html


def test_wilson_interval():
    lo, hi = wilson(214, 221)
    assert lo < 214 / 221 < hi and abs(lo - 0.936) < 0.002 and abs(hi - 0.985) < 0.002
    assert abs(wilson(0, 10)[0]) < 1e-12
