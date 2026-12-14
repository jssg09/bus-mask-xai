import json
import os

import pandas as pd
import pytest
import torch

from src.q1.breast_eval import DONE, analyze, checkpoint_path, run
from src.q1.model import ClassSegNet
from src.q1.run_all import BUDGETS, SEEDS, SERIES
from src.q2.breast_signals import load_cohort
from test_q2_breast import _fake_breast


def _fake_models(tmp_path):
    """Un solo modelo aleatorio enlazado con los nombres de los 40 (ahorra 1,8 GB en disco)."""
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    torch.manual_seed(0)
    base = ckpt_dir / "base.pt"
    torch.save(ClassSegNet(pretrained=False).state_dict(), base)
    for series in SERIES:
        for b in BUDGETS:
            for s in SEEDS:
                link = checkpoint_path(ckpt_dir, series, b, s)
                try:
                    link.symlink_to(base)
                except OSError:  # Windows sin permisos de enlace simbólico
                    os.link(base, link)
    return ckpt_dir


def test_single_pass_on_synthetic_breast(tmp_path):
    clinical, images_dir = _fake_breast(tmp_path)
    cohort = load_cohort(clinical, images_dir)
    ckpt_dir = _fake_models(tmp_path)
    calibration = {series: {(b, s): (1.0, 0.5) for b in BUDGETS for s in SEEDS} for series in SERIES}
    out = tmp_path / "out"
    run(out, cohort, images_dir, ckpt_dir, calibration, [], n_boot=20)

    register = json.loads((out / "breast_registro.json").read_text(encoding="utf-8"))
    assert len(register["modelos"]) == 40 and all(len(m["sha256"]) == 64 for m in register["modelos"])
    for series in SERIES:
        preds = pd.read_csv(out / f"breast_{series}_predictions.csv")
        assert len(preds) == 3 * len(BUDGETS) * len(SEEDS) and preds.p_cal.between(0, 1).all()
        assert len(pd.read_csv(out / f"breast_{series}_gradcam_per_image.csv")) == len(preds)
        metrics = json.loads((out / f"breast_{series}_metrics.json").read_text(encoding="utf-8"))
        assert metrics["todas"]["n_images"] == 3 and metrics["biopsia"]["n_images"] == 2
        assert metrics["todas"]["calibrated"]["comparisons"]["100_vs_0"]["brier"]["diff"] == 0
        loc = json.loads((out / f"breast_{series}_gradcam_metrics.json").read_text(encoding="utf-8"))
        assert set(loc["todas"]["levels"]) == {str(b) for b in BUDGETS}
    assert (out / DONE).exists()
    with pytest.raises(SystemExit):
        run(out, cohort, images_dir, ckpt_dir, calibration, [], n_boot=20)

    before = (out / "breast_main_metrics.json").read_text(encoding="utf-8")
    analyze(out, n_boot=20)  # el análisis desde lo guardado es determinista
    assert (out / "breast_main_metrics.json").read_text(encoding="utf-8") == before


def test_missing_model_stops_before_writing(tmp_path):
    clinical, images_dir = _fake_breast(tmp_path)
    ckpt_dir = tmp_path / "vacio"
    ckpt_dir.mkdir()
    calibration = {"main": {(0, SEEDS[0]): (1.0, 0.5)}}
    with pytest.raises(SystemExit):
        run(tmp_path / "out", load_cohort(clinical, images_dir), images_dir, ckpt_dir, calibration, [])
    assert not (tmp_path / "out").exists()
