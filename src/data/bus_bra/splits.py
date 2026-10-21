"""Particion por paciente de Q1, definida SIN tener en cuenta la seleccion del piloto de cruces.

Unidad = `Case` (paciente). Estratificada por Device x Pathology, semilla fija:
70 % entrenamiento / 15 % validacion / 15 % prueba. Los 60 pacientes del piloto (`pilot_sample.csv`)
no se tratan de forma especial: solo se marcan en la columna `pilot` para poder reportar
resultados con y sin ellos. No se usan los folds publicados de BUS-BRA: sus columnas `cv5_valid_*`
mezclan imagenes de un mismo paciente entre train y val.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.data import busbra_io
from src.data.bus_bra.dataset import MANIFEST_CSV

SEED = 20261020
FRACTIONS = {"test": 0.15, "val": 0.15}  # el resto es train
SPLITS_DIR = busbra_io.REPO_ROOT / "reports" / "splits"
SPLIT_CSV = SPLITS_DIR / "reference_split.csv"
PILOT_CSV = busbra_io.REPO_ROOT / "reports" / "pilot_crosses" / "pilot_sample.csv"
COLUMNS = ["ID", "Case", "Pathology", "Device", "split", "pilot"]


def make_split(manifest: pd.DataFrame, pilot_cases: set[str] = frozenset(), seed: int = SEED) -> pd.DataFrame:
    manifest = manifest.assign(Case=manifest["Case"].astype(str))
    patients = manifest.groupby("Case").agg(Device=("Device", "first"), Pathology=("Pathology", "first")).reset_index()
    rng = np.random.default_rng(seed)
    split = {}
    for _, g in patients.groupby(["Device", "Pathology"]):
        cases = sorted(g["Case"])
        rng.shuffle(cases)
        n_test, n_val = round(len(cases) * FRACTIONS["test"]), round(len(cases) * FRACTIONS["val"])
        for i, c in enumerate(cases):
            split[c] = "test" if i < n_test else ("val" if i < n_test + n_val else "train")
    out = manifest[["ID", "Case", "Pathology", "Device"]].copy()
    out["split"] = out["Case"].map(split)
    out["pilot"] = out["Case"].isin({str(c) for c in pilot_cases})
    out = out[COLUMNS].reset_index(drop=True)
    assert_patient_disjoint(out)
    return out


def assert_patient_disjoint(df: pd.DataFrame) -> None:
    per_case = df.groupby("Case")["split"].nunique()
    leaking = per_case[per_case > 1]
    if len(leaking):
        raise ValueError(f"{len(leaking)} pacientes en mas de una particion: {list(leaking.index[:5])}")


def main() -> None:
    manifest = pd.read_csv(MANIFEST_CSV, dtype={"Case": str})
    pilot = set(pd.read_csv(PILOT_CSV, dtype={"Case": str})["Case"]) if PILOT_CSV.exists() else set()
    df = make_split(manifest, pilot)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(SPLIT_CSV, index=False)
    summary = df.groupby("split").agg(imagenes=("ID", "size"), pacientes=("Case", "nunique"),
                                      malignos=("Pathology", lambda s: int((s == "malignant").sum())),
                                      piloto_imagenes=("pilot", "sum"))
    (SPLITS_DIR / "reference_split_provenance.json").write_text(json.dumps({
        "seed": SEED, "fractions": {"train": 0.70, **FRACTIONS}, "stratified_by": ["Device", "Pathology"],
        "unit": "Case", "pilot_patients_marked": len(pilot), "counts": summary.to_dict("index")}, indent=2), encoding="utf-8")
    print(summary)
    print(f"-> {SPLIT_CSV}")


if __name__ == "__main__":
    main()
