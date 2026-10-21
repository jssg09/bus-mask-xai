"""Presupuestos de supervision espacial anidados de Q1: 0 ⊂ 10 ⊂ 25 ⊂ 100 % de los pacientes de train.

La unidad es el paciente (`Case`): si un paciente esta supervisado, lo estan todas sus imagenes.
Dentro de cada estrato Device x Pathology se fija UN orden aleatorio de pacientes y cada nivel toma
su prefijo; asi los niveles quedan anidados por construccion y el diagnostico y el dispositivo se
mantienen equilibrados. Solo se toca `train`; val y test no se supervisan.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data.bus_bra.splits import SPLIT_CSV, SPLITS_DIR

SEED = 20261021
LEVELS = (10, 25, 100)  # el 0 % es "ninguno" y no necesita columna
BUDGET_CSV = SPLITS_DIR / "supervision_budgets.csv"


def make_budgets(split: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    train = split[split["split"] == "train"]
    patients = train.groupby("Case").agg(Device=("Device", "first"), Pathology=("Pathology", "first")).reset_index()
    rng = np.random.default_rng(seed)
    rank = {}  # Case -> posicion relativa (0..1) dentro de su estrato
    for _, g in patients.groupby(["Device", "Pathology"]):
        cases = sorted(g["Case"])
        rng.shuffle(cases)
        for i, c in enumerate(cases):
            rank[c] = (i, len(cases))
    out = split.copy()
    for pct in LEVELS:
        chosen = {c for c, (i, n) in rank.items() if i < max(1, int(np.ceil(n * pct / 100)))}
        out[f"sup_{pct}"] = out["Case"].isin(chosen) & (out["split"] == "train")
    assert_nested(out)
    return out


def assert_nested(df: pd.DataFrame) -> None:
    if (df["sup_10"] & ~df["sup_25"]).any() or (df["sup_25"] & ~df["sup_100"]).any():
        raise ValueError("presupuestos no anidados")
    if (df["sup_100"] != (df["split"] == "train")).any():
        raise ValueError("el 100 % debe ser todo train")


def summarize(df: pd.DataFrame) -> dict:
    train = df[df["split"] == "train"]
    res = {"0": {"pacientes": 0, "imagenes": 0, "malignas": 0}}
    for pct in LEVELS:
        s = train[train[f"sup_{pct}"]]
        res[str(pct)] = {"pacientes": int(s["Case"].nunique()), "imagenes": len(s),
                         "malignas": int((s["Pathology"] == "malignant").sum()),
                         "pct_malignas": round(float((s["Pathology"] == "malignant").mean()) * 100, 1),
                         "pacientes_por_dispositivo": {k: int(v) for k, v in s.groupby("Device")["Case"].nunique().items()}}
    return res


def main() -> None:
    split = pd.read_csv(SPLIT_CSV, dtype={"Case": str})
    df = make_budgets(split)
    df.to_csv(BUDGET_CSV, index=False)
    summary = summarize(df)
    (SPLITS_DIR / "supervision_budgets_provenance.json").write_text(
        json.dumps({"seed": SEED, "levels_pct": [0, *LEVELS], "unit": "Case",
                    "stratified_by": ["Device", "Pathology"], "counts": summary}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
