"""Evaluacion externa de Q1 en BrEaST, en una sola pasada (seccion Q1 de reports/breast_protocol/README.md).

    python -m src.q1.breast_eval --confirm-breast
    python -m src.q1.breast_eval --confirm-breast --solo-analisis   # si el analisis fallo tras guardar resultados

Antes de nada comprueba los SHA-256 de BrEaST registrados en reports/data_audit/provenance.json. Excluye los
casos normales y aplica a las 252 lesiones, sin reajustar nada, los 20 modelos de cada serie (principal y
control) con las T y los umbrales fijados en la validacion de BUS-BRA.

Orden de la pasada, segun las condiciones de la direccion:
  1. breast_registro.json: hashes de los modelos y de los datos, temperaturas y umbrales.
  2. Resultados por imagen: breast_<serie>_predictions.csv y breast_<serie>_gradcam_per_image.csv.
  3. Analisis de lo guardado: breast_<serie>_metrics.json y breast_<serie>_gradcam_metrics.json (todas las
     lesiones y solo las confirmadas por biopsia), y breast_ejecucion.json al terminar.
Se niega a ejecutarse si ya existe algun breast_* en la carpeta de salida.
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
from torch.utils.data import DataLoader

from src.data import busbra_io
from src.data.bus_bra.transforms import normalize
from src.data.hashing import sha256_of_file
from src.q1.calibrate import predict_logits, sigmoid
from src.q1.evaluate import BOOT_SEED, N_BINS, N_BOOT
from src.q1.final_eval import METRICS, run_bootstrap, summarize
from src.q1.gradcam_loc import summarize_localization
from src.q1.model import ClassSegNet
from src.q1.run_all import BUDGETS, SEEDS, SERIES
from src.q1.train import CKPT_DIR, OUT_DIR
from src.q2.breast_signals import IMAGES_DIR, load_cohort, verify_hashes
from src.q2.extract import load_image
from src.q2.gradcam import ClassGradCAM
from src.q2.maps import localization

BATCH = 32
DONE = "breast_ejecucion.json"


def checkpoint_path(ckpt_dir: Path, series: str, budget: int, seed: int) -> Path:
    return ckpt_dir / f"{SERIES[series]}_budget{budget}_seed{seed}.pt"


def load_calibration(calib_dir: Path) -> dict:
    """T y umbral del 90 % de sensibilidad por serie, tal como los dejo `final_eval` en BUS-BRA."""
    out = {}
    for series in SERIES:
        cfg = json.loads((calib_dir / f"final_{series}_temperatures.json").read_text(encoding="utf-8"))
        out[series] = {(b, s): (cfg["temperatures"][f"{b}_{s}"], cfg["threshold_sens90"][f"{b}_{s}"])
                       for b in BUDGETS for s in SEEDS}
    return out


def git_state() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=busbra_io.REPO_ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "cambios_sin_commit": bool(git("status", "--porcelain", "-uno"))}


def build_register(ckpt_dir: Path, calibration: dict, checked_files: list[str], cohort: pd.DataFrame) -> dict:
    models = []
    for series, values in calibration.items():
        for (b, s), (t, thr) in values.items():
            ckpt = checkpoint_path(ckpt_dir, series, b, s)
            if not ckpt.exists():
                raise SystemExit(f"Falta el modelo {ckpt.name}; no se abre BrEaST.")
            models.append({"serie": series, "nivel": b, "semilla": s, "checkpoint": ckpt.name,
                           "sha256": sha256_of_file(ckpt), "temperatura": t, "umbral_sens90": thr})
    return {"fecha_utc": datetime.now(timezone.utc).isoformat(), "git": git_state(),
            "dispositivo": "cpu", "torch": torch.__version__,
            "archivos_verificados_sha256": checked_files, "n_lesiones": len(cohort),
            "n_biopsia": int(cohort.biopsia.sum()), "n_malignas": int(cohort.y.sum()), "modelos": models}


def infer(out_dir: Path, cohort: pd.DataFrame, images_dir: Path, ckpt_dir: Path, calibration: dict) -> None:
    loaded = [load_image(images_dir, r.image_rel, r.mask_rel) for r in cohort.itertuples()]
    x = torch.from_numpy(np.stack([normalize(im) for im, _, _ in loaded]))
    items = [{"id": i, "image": x[k], "mask": torch.from_numpy(loaded[k][1]).float().unsqueeze(0)}
             for k, i in enumerate(cohort.ID)]
    loader = DataLoader(items, batch_size=BATCH, num_workers=0)
    device = torch.device("cpu")  # condición de la directora (15/12): Q1 y Q2 en el mismo dispositivo, CPU
    info = cohort[["ID", "Case", "y", "biopsia"]]

    for series, values in calibration.items():
        preds, cams_rows = [], []
        for (b, s), (t, thr) in values.items():
            model = ClassSegNet(pretrained=False)
            model.load_state_dict(torch.load(checkpoint_path(ckpt_dir, series, b, s), map_location="cpu"))
            ids, z, dice = predict_logits(model.to(device), loader, device)
            assert ids == list(cohort.ID)
            preds.append(info.assign(serie=series, nivel=b, semilla=s, logit=z, T=t, p_cal=sigmoid(z / t),
                                     umbral=thr, dice=dice))
            cam = ClassGradCAM(model.to("cpu"), "layer4")  # Grad-CAM en CPU, como en la prueba interna
            for i in range(0, len(cohort), BATCH):
                xb = x[i:i + BATCH]
                with torch.no_grad():
                    zc = model(xb)[0].numpy().astype(np.float64)
                pred = sigmoid(zc / t) >= thr
                maps, _, degenerate = cam(xb, signs=np.where(pred, 1.0, -1.0))
                for j in range(len(xb)):
                    r = info.iloc[i + j]
                    _, mask, region = loaded[i + j]
                    cams_rows.append({**r.to_dict(), "nivel": b, "semilla": s, "pred": int(pred[j]),
                                      "degenerado": bool(degenerate[j]), **localization(maps[j], mask, region)})
            print(f"{series}: nivel {b} %, semilla {s} listo")
        pd.concat(preds, ignore_index=True).to_csv(out_dir / f"breast_{series}_predictions.csv", index=False)
        pd.DataFrame(cams_rows).to_csv(out_dir / f"breast_{series}_gradcam_per_image.csv", index=False)


def classification_summary(df: pd.DataFrame, n_boot: int) -> dict:
    by_model = {(b, s): df[(df.nivel == b) & (df.semilla == s)] for b in BUDGETS for s in SEEDS}
    first = by_model[(BUDGETS[0], SEEDS[0])]
    y, cases = first.y.to_numpy().astype(float), first.Case.to_numpy()
    assert all(list(g.ID) == list(first.ID) for g in by_model.values())
    out = {"n_images": len(first), "n_patients": int(first.Case.nunique()), "n_malignant": int(y.sum())}
    for label, calibrated in (("uncalibrated", False), ("calibrated", True)):
        per_model = {k: (g.p_cal.to_numpy() if calibrated else sigmoid(g.logit.to_numpy()), g.dice.to_numpy(),
                         float(g.umbral.iloc[0]) if calibrated else None) for k, g in by_model.items()}
        names = METRICS if calibrated else tuple(m for m in METRICS if m not in ("sens", "spec"))
        out[label] = summarize(per_model, run_bootstrap(per_model, y, cases, names, n_boot, BOOT_SEED), y, names)
    return out


def analyze(out_dir: Path, n_boot: int = N_BOOT) -> None:
    for series in SERIES:
        preds = pd.read_csv(out_dir / f"breast_{series}_predictions.csv", dtype={"ID": str, "Case": str})
        cams = pd.read_csv(out_dir / f"breast_{series}_gradcam_per_image.csv", dtype={"ID": str, "Case": str})
        head = {"series": series, "split": "breast", "n_boot": n_boot, "boot_seed": BOOT_SEED, "ece_bins": N_BINS,
                "primary_comparison": "100_vs_0 / brier calibrado, IC patients_seeds, serie principal"}
        metrics = {**head, "todas": classification_summary(preds, n_boot),
                   "biopsia": classification_summary(preds[preds.biopsia], n_boot)}
        loc = {**head, "todas": summarize_localization(cams, n_boot),
               "biopsia": summarize_localization(cams[cams.biopsia], n_boot)}
        (out_dir / f"breast_{series}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        (out_dir / f"breast_{series}_gradcam_metrics.json").write_text(json.dumps(loc, indent=2), encoding="utf-8")
        d = metrics["todas"]["calibrated"]["comparisons"]["100_vs_0"]["brier"]
        print(series, "Brier calibrado 100-0:", round(d["diff"], 4),
              "IC pacientes+semillas", [round(v, 4) for v in d["ci95_patients_seeds"]])
    (out_dir / DONE).write_text(json.dumps({"fin_utc": datetime.now(timezone.utc).isoformat()}), encoding="utf-8")


def run(out_dir: Path, cohort: pd.DataFrame, images_dir: Path, ckpt_dir: Path, calibration: dict,
        checked_files: list[str], n_boot: int = N_BOOT) -> None:
    previous = sorted(p.name for p in out_dir.glob("breast_*"))
    if previous:
        raise SystemExit(f"Ya existe {previous[0]} en {out_dir}: BrEaST se evalúa una sola vez. Si falló el análisis, "
                         "usar --solo-analisis. Si falló antes, registrarlo en el protocolo antes de borrar.")
    register = build_register(ckpt_dir, calibration, checked_files, cohort)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "breast_registro.json").write_text(json.dumps(register, indent=2, ensure_ascii=False), encoding="utf-8")
    infer(out_dir, cohort, images_dir, ckpt_dir, calibration)
    analyze(out_dir, n_boot)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-breast", action="store_true", help="BrEaST se evalúa una sola vez, tras el visto bueno")
    ap.add_argument("--solo-analisis", action="store_true", help="rehace el análisis desde los resultados guardados")
    args = ap.parse_args()
    if not args.confirm_breast:
        raise SystemExit("BrEaST se evalúa una sola vez con el protocolo aprobado: añade --confirm-breast.")
    if args.solo_analisis:
        if (OUT_DIR / DONE).exists():
            raise SystemExit("La evaluación ya terminó: no se repite.")
        analyze(OUT_DIR)
        return
    checked = verify_hashes()
    run(OUT_DIR, load_cohort(), IMAGES_DIR, CKPT_DIR, load_calibration(OUT_DIR), checked)


if __name__ == "__main__":
    main()
