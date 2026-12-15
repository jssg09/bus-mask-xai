"""Señales de Q2 con los modelos de la serie principal de Q1 (aug_cruces), con las T y umbrales de Johan.

    python -m src.q2.run_series --split val                   # umbral de sensibilidad del 90 %, niveles 0 y 100
    python -m src.q2.run_series --split val --rule youden     # sensibilidad: solo recalcula las imágenes cuya clase cambia
    python -m src.q2.run_series --split test --confirm-test   # una sola vez, con el procedimiento congelado

Antes de extraer, comprueba que cada modelo reproduce las probabilidades calibradas de
reports/q1_runs/final_main_predictions.csv (diferencia < 0,01). El umbral se recalcula con la misma regla
sobre nuestras probabilidades de validación: la regla devuelve la p de una imagen, y con diferencias de
~1e-7 esa imagen frontera podría cambiar de clase frente al umbral de Johan. Fuera de validación se usa el
umbral guardado en la procedencia de validación. Los modelos ya extraídos en validación se saltan.
"""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from src.data import busbra_io
from src.q1.train import CKPT_DIR

from .extract import LAYER, calibrated_p, image_signals, load_cam, load_split
from .maps import THRESHOLD_FRAC
from .perturbations import PERTURBATIONS
from .threshold import threshold_for_sensitivity, youden_threshold

RUNS_DIR = busbra_io.REPO_ROOT / "reports" / "q1_runs"
OUT_ROOT = busbra_io.REPO_ROOT / "reports" / "q2" / "signals"
BREAST_ROOT = busbra_io.REPO_ROOT / "reports" / "q2" / "breast"
PREFIX = "q1aug"
SEEDS = (20261018, 20261019, 20261020, 20261023, 20261024)
THRESHOLD_KEY = {"sens90": "threshold_sens90", "youden": "threshold_youden"}
THRESHOLD_FN = {"sens90": threshold_for_sensitivity, "youden": youden_threshold}
# final_eval en CPU da exactamente nuestras p; el CSV de Johan difiere hasta ~5e-3 (mediana ~2e-7).
MAX_P_DIFF = 1e-2


def output_csv(rule: str, budget: int, seed: int, split: str, root=OUT_ROOT):
    return root / rule / f"{PREFIX}_budget{budget}_seed{seed}_{split}.csv"


def provenance_json(rule: str, budget: int, seed: int, split: str, root=OUT_ROOT):
    out_csv = output_csv(rule, budget, seed, split, root)
    return out_csv.with_name(out_csv.stem + "_provenance.json")


def model_threshold(rule: str, budget: int, seed: int) -> float:
    return json.loads(provenance_json(rule, budget, seed, "val").read_text(encoding="utf-8"))["threshold"]


def run_model(budget: int, seed: int, split: str, rule: str, data, images, y, calib: dict, preds: pd.DataFrame) -> None:
    out_csv = output_csv(rule, budget, seed, split)
    key = f"{budget}_{seed}"
    temperature, threshold_q1 = calib["temperatures"][key], calib[THRESHOLD_KEY[rule]][key]
    ckpt = CKPT_DIR / f"{PREFIX}_budget{budget}_seed{seed}.pt"
    cam = load_cam(ckpt)

    ref = preds[(preds.split == split) & (preds.nivel == budget) & (preds.semilla == seed)].set_index("ID")
    p = np.array([calibrated_p(cam, image, temperature) for image, _, _ in images])
    p_ref = ref.p_cal.reindex(data.ID).to_numpy()
    p_diff = float(np.abs(p - p_ref).max())
    if not p_diff < MAX_P_DIFF:
        raise SystemExit(f"{ckpt.name}: no reproduce Q1 (diferencia máxima {p_diff:.2e}).")
    threshold = THRESHOLD_FN[rule](y, p) if split == "val" else model_threshold(rule, budget, seed)
    flips = int(((p >= threshold) != (p_ref >= threshold_q1)).sum())

    reuse = None
    if rule != "sens90":
        reuse = pd.read_csv(output_csv("sens90", budget, seed, split), dtype={"Case": str}).set_index("ID")
    rows, recomputed = extract_signals(cam, data, images, y, split, temperature, threshold, p, reuse)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(out_csv, index=False)
    provenance_json(rule, budget, seed, split).write_text(json.dumps({
        **provenance(ckpt, budget, seed, split, len(rows), temperature, threshold, rule, recomputed),
        "threshold_q1": threshold_q1, "clases_distintas_vs_q1": flips, "max_diff_p_cal_vs_q1": p_diff,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{ckpt.name}: umbral {threshold:.6f} (Q1 {threshold_q1:.6f}), dif. p {p_diff:.1e}, "
          f"{flips} clases distintas de Q1, {recomputed} recalculadas -> {out_csv.name}")


def extract_signals(cam, data, images, y, split: str, temperature: float, threshold: float, p: np.ndarray,
                    reuse: pd.DataFrame | None = None) -> tuple[pd.DataFrame, int]:
    """Señales por imagen; con `reuse` (umbral principal), copia las imágenes que conservan la clase predicha."""
    rows, recomputed = [], 0
    for i, (r, (image, mask, region)) in enumerate(zip(data.itertuples(), images)):
        if reuse is not None and reuse.at[r.ID, "pred"] == int(p[i] >= threshold):
            rows.append({"ID": r.ID, **reuse.loc[r.ID].to_dict()})
            continue
        rows.append({"ID": r.ID, "Case": r.Case, "split": split, "y": int(y[i]),
                     **image_signals(cam, image, mask, region, r.ID, temperature, threshold)})
        recomputed += 1
        if recomputed % 50 == 0:
            print(f"  {recomputed} imágenes")
    return pd.DataFrame(rows), recomputed


def provenance(ckpt, budget: int, seed: int, split: str, n: int, temperature: float, threshold: float,
               rule: str, recomputed: int) -> dict:
    return {
        "ckpt": ckpt.name, "ckpt_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
        "serie": "main (aug_cruces)", "nivel": budget, "semilla": seed, "split": split, "n_images": n,
        "temperature": temperature, "threshold": threshold, "threshold_rule": f"{rule}, recalculado en validación",
        "fuente_T": "reports/q1_runs/final_main_temperatures.json", "imagenes_recalculadas": recomputed,
        "layer": LAYER, "gradcam_target": "clase predicha en la imagen original (+logit maligna, -logit benigna)",
        "threshold_frac": THRESHOLD_FRAC, "perturbations": PERTURBATIONS, "dispositivo": "cpu",
        "torch": torch.__version__,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--rule", choices=list(THRESHOLD_KEY), default="sens90")
    ap.add_argument("--levels", type=int, nargs="+", default=[0, 100])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--confirm-test", action="store_true", help="la prueba solo se usa con el procedimiento congelado")
    args = ap.parse_args()
    if args.split == "test" and not args.confirm_test:
        raise SystemExit("La prueba de Q2 se usa solo con el procedimiento congelado: añade --confirm-test.")

    pending = [(b, s) for b in args.levels for s in args.seeds if not output_csv(args.rule, b, s, args.split).exists()]
    if args.split == "test" and len(pending) < len(args.levels) * len(args.seeds):
        raise SystemExit("Ya existen señales de prueba para alguno de estos modelos: la prueba no se repite.")
    if not pending:
        print("Nada pendiente.")
        return
    calib = json.loads((RUNS_DIR / "final_main_temperatures.json").read_text(encoding="utf-8"))
    preds = pd.read_csv(RUNS_DIR / "final_main_predictions.csv")
    data, images, y = load_split(args.split)
    for budget, seed in pending:
        run_model(budget, seed, args.split, args.rule, data, images, y, calib, preds)


if __name__ == "__main__":
    main()
