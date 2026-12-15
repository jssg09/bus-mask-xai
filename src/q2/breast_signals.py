"""Señales de Q2 en BrEaST, en una sola pasada (sección Q2 de reports/breast_protocol/README.md).

    python -m src.q2.breast_signals --confirm-breast

Antes de nada comprueba los SHA-256 de BrEaST registrados en reports/data_audit/provenance.json y escribe
registro.json con los hashes de los 10 modelos, sus temperaturas y sus umbrales. Excluye
los casos normales (sin lesión ni máscara) y aplica a las 252 lesiones, sin reajustar nada, los 10
modelos de la serie principal con sus T y sus umbrales de validación de BUS-BRA: señales con el umbral
de sensibilidad del 90 % y con Youden, e inestabilidad entre semillas. Se niega a ejecutarse si ya
existe reports/q2/breast/. Después: python -m src.q2.analyze --split breast --confirm-breast.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import busbra_io
from src.data.hashing import sha256_of_file
from src.q1.train import CKPT_DIR

from .extract import calibrated_p, load_cam, load_image
from .run_series import (BREAST_ROOT, PREFIX, RUNS_DIR, SEEDS, extract_signals, model_threshold, output_csv,
                         provenance, provenance_json)
from .seed_instability import seed_csv, seed_signals

RAW_DIR = busbra_io.REPO_ROOT / "data" / "raw"
BREAST_DIR = RAW_DIR / "breast_external"
CLINICAL_XLSX = BREAST_DIR / "BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx"
IMAGES_DIR = BREAST_DIR / "BrEaST-Lesions_USG-images_and_masks-Dec-15-2023" / "BrEaST-Lesions_USG-images_and_masks"
PROVENANCE_JSON = busbra_io.REPO_ROOT / "reports" / "data_audit" / "provenance.json"
RULES = ("sens90", "youden")


def verify_hashes(provenance_json: Path = PROVENANCE_JSON, raw_dir: Path = RAW_DIR) -> list[str]:
    datasets = json.loads(provenance_json.read_text(encoding="utf-8"))["datasets"]
    files = next(d for d in datasets if d["name"] == "breast_external")["files"]
    for f in files:
        actual = sha256_of_file(raw_dir / f["path"])
        if actual.lower() != f["sha256"].lower():
            raise SystemExit(f"{f['path']}: SHA-256 distinto del registrado; no se abre BrEaST.")
    return [f["path"] for f in files]


def load_cohort(clinical_xlsx: Path = CLINICAL_XLSX, images_dir: Path = IMAGES_DIR) -> pd.DataFrame:
    """Lesiones de BrEaST (sin los casos normales) con su etiqueta y si se confirmaron por biopsia."""
    x = pd.read_excel(clinical_xlsx)
    lesions = x[(x.Classification != "normal") & x.Mask_tumor_filename.notna()]
    if not lesions.Classification.isin(["benign", "malignant"]).all():
        raise SystemExit("Clasificación inesperada en el Excel clínico.")
    cohort = pd.DataFrame({
        "ID": lesions.Image_filename.str.removesuffix(".png"), "Case": lesions.CaseID.astype(str),
        "y": lesions.Classification.eq("malignant").astype(int),
        "biopsia": lesions.Verification.eq("confirmed by biopsy"),
        "image_rel": lesions.Image_filename, "mask_rel": lesions.Mask_tumor_filename,
    }).reset_index(drop=True)
    missing = [f for f in [*cohort.image_rel, *cohort.mask_rel] if not (images_dir / f).exists()]
    if missing:
        raise SystemExit(f"Faltan {len(missing)} archivos de imagen o máscara, p. ej. {missing[:3]}")
    return cohort


def run(out_root: Path, cohort: pd.DataFrame, images_dir: Path, ckpt_dir: Path, levels, seeds,
        temperatures: dict, thresholds: dict, checked_files: list[str]) -> None:
    if out_root.exists() and any(out_root.iterdir()):
        raise SystemExit(f"{out_root} ya existe: BrEaST se evalúa una sola vez. Si falló por un error de código, "
                         "registrar el fallo en el protocolo antes de borrar la carpeta.")
    out_root.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=busbra_io.REPO_ROOT, capture_output=True,
                            text=True).stdout.strip()
    (out_root / "registro.json").write_text(json.dumps({
        "fecha_utc": started, "commit": commit, "dispositivo": "cpu", "torch": torch.__version__,
        "archivos_verificados_sha256": checked_files,
        "modelos": [{"checkpoint": (ck := ckpt_dir / f"{PREFIX}_budget{b}_seed{s}.pt").name,
                     "sha256": sha256_of_file(ck), "nivel": b, "semilla": s, "temperatura": temperatures[(b, s)],
                     **{f"umbral_{r}": thresholds[(r, b, s)] for r in RULES}} for b in levels for s in seeds],
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    cohort[["ID", "Case", "y", "biopsia"]].to_csv(out_root / "cohorte.csv", index=False)
    images = [load_image(images_dir, r.image_rel, r.mask_rel) for r in cohort.itertuples()]
    y = cohort.y.to_numpy()

    for budget in levels:
        cams = []
        for seed in seeds:
            ckpt = ckpt_dir / f"{PREFIX}_budget{budget}_seed{seed}.pt"
            cam = load_cam(ckpt)
            cams.append(cam)
            t = temperatures[(budget, seed)]
            p = np.array([calibrated_p(cam, image, t) for image, _, _ in images])
            reuse = None
            for rule in RULES:
                thr = thresholds[(rule, budget, seed)]
                rows, recomputed = extract_signals(cam, cohort, images, y, "breast", t, thr, p, reuse)
                out_csv = output_csv(rule, budget, seed, "breast", out_root)
                out_csv.parent.mkdir(parents=True, exist_ok=True)
                rows.to_csv(out_csv, index=False)
                provenance_json(rule, budget, seed, "breast", out_root).write_text(json.dumps(
                    provenance(ckpt, budget, seed, "breast", len(rows), t, thr, rule, recomputed),
                    indent=2, ensure_ascii=False), encoding="utf-8")
                reuse = rows.set_index("ID")
                print(f"{ckpt.name} [{rule}]: {recomputed} recalculadas")
        out = seed_csv(budget, "breast", out_root / "semillas")
        out.parent.mkdir(parents=True, exist_ok=True)
        seed_signals(cams, [temperatures[(budget, s)] for s in seeds],
                     [thresholds[("sens90", budget, s)] for s in seeds], cohort, images, y, "breast").to_csv(out, index=False)

    (out_root / "ejecucion.json").write_text(json.dumps({
        "inicio_utc": started, "fin_utc": datetime.now(timezone.utc).isoformat(),
        "n_lesiones": len(cohort), "n_biopsia": int(cohort.biopsia.sum()), "n_malignas": int(y.sum()),
        "niveles": list(levels), "semillas": list(seeds), "reglas_umbral": list(RULES),
        "archivos_verificados_sha256": checked_files,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"BrEaST: {len(cohort)} lesiones -> {out_root}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-breast", action="store_true", help="BrEaST se evalúa una sola vez, tras el visto bueno")
    args = ap.parse_args()
    if not args.confirm_breast:
        raise SystemExit("BrEaST se evalúa una sola vez con el protocolo aprobado: añade --confirm-breast.")
    if BREAST_ROOT.exists() and any(BREAST_ROOT.iterdir()):
        raise SystemExit(f"{BREAST_ROOT} ya existe: BrEaST se evalúa una sola vez.")
    checked = verify_hashes()
    calib = json.loads((RUNS_DIR / "final_main_temperatures.json").read_text(encoding="utf-8"))
    levels = (0, 100)
    temperatures = {(b, s): calib["temperatures"][f"{b}_{s}"] for b in levels for s in SEEDS}
    thresholds = {(r, b, s): model_threshold(r, b, s) for r in RULES for b in levels for s in SEEDS}
    run(BREAST_ROOT, load_cohort(), IMAGES_DIR, CKPT_DIR, levels, SEEDS, temperatures, thresholds, checked)


if __name__ == "__main__":
    main()
