"""Clasificaciones que difieren entre Q1 y Q2 con los mismos modelos (condición de la directora, 15/12/2026).

    python -m src.q2.compare_q1 --split test      # Q1: final_main_predictions.csv; Q2: reports/q2/signals/sens90
    python -m src.q2.compare_q1 --split breast    # Q1: breast_main_predictions.csv; Q2: reports/q2/breast/sens90

Q1 usa los umbrales de final_main_temperatures.json y Q2 los recalcula con la misma regla sobre sus
probabilidades de validación (difieren en menos de 1e-6). Para cada modelo de la serie principal (niveles 0 y
100, cinco semillas) cuenta las imágenes cuya clase predicha difiere y la diferencia máxima de probabilidad.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.data import busbra_io

from .run_series import BREAST_ROOT, OUT_ROOT, RUNS_DIR, SEEDS, output_csv

LEVELS = (0, 100)
OUT_DIR = busbra_io.REPO_ROOT / "reports" / "q2" / "results"


def compare(q1: pd.DataFrame, q2: pd.DataFrame, threshold_q1: float) -> dict:
    m = q1.merge(q2[["ID", "p_cal", "pred"]], on="ID", suffixes=("_q1", "_q2"), validate="one_to_one")
    if len(m) != len(q2):
        raise ValueError("Q1 y Q2 no cubren las mismas imágenes.")
    pred_q1 = (m.p_cal_q1 >= threshold_q1).astype(int)
    diff = pred_q1 != m.pred
    return {"n": len(m), "clases_distintas": int(diff.sum()), "ids_distintos": m.ID[diff].tolist(),
            "max_diff_p_cal": float(np.abs(m.p_cal_q1 - m.p_cal_q2).max())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "breast"], required=True)
    split = ap.parse_args().split
    calib = json.loads((RUNS_DIR / "final_main_temperatures.json").read_text(encoding="utf-8"))
    if split == "test":
        preds = pd.read_csv(RUNS_DIR / "final_main_predictions.csv")
        preds = preds[preds.split == "test"]
        root = OUT_ROOT
    else:
        preds = pd.read_csv(RUNS_DIR / "breast_main_predictions.csv", dtype={"ID": str})
        root = BREAST_ROOT
    out = {}
    for b in LEVELS:
        for s in SEEDS:
            q1 = preds[(preds.nivel == b) & (preds.semilla == s)][["ID", "p_cal"]]
            q2 = pd.read_csv(output_csv("sens90", b, s, split, root), dtype={"ID": str})
            out[f"{b}_{s}"] = compare(q1, q2, calib["threshold_sens90"][f"{b}_{s}"])
            print(f"nivel {b}, semilla {s}: {out[f'{b}_{s}']['clases_distintas']} clases distintas de "
                  f"{out[f'{b}_{s}']['n']}, dif. máx. p {out[f'{b}_{s}']['max_diff_p_cal']:.1e}")
    total = sum(v["clases_distintas"] for v in out.values())
    path = OUT_DIR / f"comparacion_q1_q2_{split}.json"
    path.write_text(json.dumps({"split": split, "total_clases_distintas": total, "por_modelo": out},
                               indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"total: {total} -> {path}")


if __name__ == "__main__":
    main()
