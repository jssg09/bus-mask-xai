import json

import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from src.q1.model import ClassSegNet
from src.q2.breast_signals import load_cohort, run, verify_hashes
from src.q2.seed_instability import seed_csv


def _fake_breast(tmp_path):
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for i, (cls, ver) in enumerate([("benign", "confirmed by follow-up care"), ("malignant", "confirmed by biopsy"),
                                    ("benign", "confirmed by biopsy"), ("normal", "not applicable")], start=1):
        image = np.zeros((260, 340), np.uint8)
        image[20:240, 30:310] = rng.integers(20, 200, (220, 280))
        cv2.imwrite(str(images_dir / f"case{i:03d}.png"), image)
        mask_name = None
        if cls != "normal":
            mask = np.zeros_like(image)
            mask[100:150, 120:200] = 255
            mask_name = f"case{i:03d}_tumor.png"
            cv2.imwrite(str(images_dir / mask_name), mask)
        rows.append({"CaseID": i, "Image_filename": f"case{i:03d}.png", "Mask_tumor_filename": mask_name,
                     "Verification": ver, "Classification": cls})
    clinical = tmp_path / "clinical.xlsx"
    pd.DataFrame(rows).to_excel(clinical, index=False)
    return clinical, images_dir


def test_cohort_excludes_normals_and_flags_biopsy(tmp_path):
    clinical, images_dir = _fake_breast(tmp_path)
    cohort = load_cohort(clinical, images_dir)
    assert list(cohort.ID) == ["case001", "case002", "case003"]
    assert list(cohort.y) == [0, 1, 0] and list(cohort.biopsia) == [False, True, True]


def test_hash_check_refuses_changed_files(tmp_path):
    (tmp_path / "raw" / "breast_external").mkdir(parents=True)
    (tmp_path / "raw" / "breast_external" / "a.xlsx").write_bytes(b"nuevo")
    prov = tmp_path / "provenance.json"
    prov.write_text(json.dumps({"datasets": [{"name": "breast_external",
                                              "files": [{"path": "breast_external/a.xlsx", "sha256": "00"}]}]}))
    with pytest.raises(SystemExit):
        verify_hashes(prov, tmp_path / "raw")


def test_single_pass_on_synthetic_breast(tmp_path):
    clinical, images_dir = _fake_breast(tmp_path)
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    seeds = (1, 2)
    for s in seeds:
        torch.manual_seed(s)
        torch.save(ClassSegNet(pretrained=False).state_dict(), ckpt_dir / f"q1aug_budget0_seed{s}.pt")
    temps = {(0, s): 1.0 for s in seeds}
    thresholds = {(r, 0, s): t for r, t in (("sens90", 0.5), ("youden", 0.45)) for s in seeds}
    out = tmp_path / "breast"
    run(out, load_cohort(clinical, images_dir), images_dir, ckpt_dir, (0,), seeds, temps, thresholds, [])

    assert len(pd.read_csv(out / "cohorte.csv")) == 3
    reg = json.loads((out / "registro.json").read_text(encoding="utf-8"))
    assert len(reg["modelos"]) == 2 and all(len(m["sha256"]) == 64 and "umbral_youden" in m for m in reg["modelos"])
    for rule in ("sens90", "youden"):
        df = pd.read_csv(out / rule / "q1aug_budget0_seed1_breast.csv")
        assert len(df) == 3 and df.split.eq("breast").all() and df.x_corr.between(0, 2).all()
    sem = pd.read_csv(seed_csv(0, "breast", out / "semillas"))
    assert len(sem) == 3 and sem.x_sem.between(0, 2).all() and (sem.sigma_p >= 0).all()
    assert json.loads((out / "ejecucion.json").read_text(encoding="utf-8"))["n_lesiones"] == 3
    with pytest.raises(SystemExit):
        run(out, load_cohort(clinical, images_dir), images_dir, ckpt_dir, (0,), seeds, temps, thresholds, [])
