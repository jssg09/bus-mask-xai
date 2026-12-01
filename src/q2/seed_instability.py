"""Inestabilidad de los mapas entre las cinco semillas (ampliación exploratoria aprobada).

    python -m src.q2.seed_instability --split val
    python -m src.q2.seed_instability --split test --confirm-test

Por imagen y nivel: X_semillas = media sobre los 10 pares de semillas de 1 − correlación entre los
mapas de Grad-CAM de la imagen original, cada uno de la clase predicha por su modelo con su umbral de
validación (también 1 − IoU como sensibilidad), y σp = desviación típica entre semillas de la
probabilidad calibrada. Salida en reports/q2/signals/semillas/.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations

import numpy as np
import pandas as pd
import torch

from src.data.bus_bra.transforms import normalize
from src.q1.train import CKPT_DIR

from .extract import load_cam, load_split
from .maps import instability
from .run_series import OUT_ROOT, PREFIX, RUNS_DIR, SEEDS, model_threshold

SEEDS_DIR = OUT_ROOT / "semillas"


def seed_csv(budget: int, split: str, root=SEEDS_DIR):
    return root / f"{PREFIX}_budget{budget}_{split}.csv"


def seed_signals(cams: list, temperatures: list[float], thresholds: list[float], data: pd.DataFrame, images, y,
                 split: str) -> pd.DataFrame:
    rows = []
    for i, (r, (image, _, region)) in enumerate(zip(data.itertuples(), images)):
        x = torch.from_numpy(normalize(image))[None]
        maps, probs, degenerate = [], [], 0
        for cam, t, thr in zip(cams, temperatures, thresholds):
            with torch.no_grad():
                logit = cam.wrapper(x)[0, 0].item()
            p = 1.0 / (1.0 + np.exp(-logit / t))
            m, _, deg = cam(x, signs=[1.0 if p >= thr else -1.0])
            maps.append(m[0])
            probs.append(p)
            degenerate += int(deg[0])
        pairs = [instability(maps[a], maps[b], region) for a, b in combinations(range(len(maps)), 2)]
        rows.append({"ID": r.ID, "Case": r.Case, "split": split, "y": int(y[i]),
                     "sigma_p": float(np.std(probs)), "x_sem": float(np.mean([q["x_corr"] for q in pairs])),
                     "x_sem_iou": float(np.mean([q["x_iou"] for q in pairs])), "n_degenerados": degenerate,
                     "preds_malignas": int(sum(p >= t for p, t in zip(probs, thresholds)))})
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(data)}")
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--levels", type=int, nargs="+", default=[0, 100])
    ap.add_argument("--confirm-test", action="store_true")
    args = ap.parse_args()
    if args.split == "test" and not args.confirm_test:
        raise SystemExit("La prueba de Q2 se usa solo con el procedimiento congelado: añade --confirm-test.")
    if args.split == "test" and any(seed_csv(b, "test").exists() for b in args.levels):
        raise SystemExit("Ya existen señales de prueba entre semillas: la prueba no se repite.")

    calib = json.loads((RUNS_DIR / "final_main_temperatures.json").read_text(encoding="utf-8"))
    data, images, y = load_split(args.split)
    SEEDS_DIR.mkdir(parents=True, exist_ok=True)
    for budget in args.levels:
        cams = [load_cam(CKPT_DIR / f"{PREFIX}_budget{budget}_seed{s}.pt") for s in SEEDS]
        temperatures = [calib["temperatures"][f"{budget}_{s}"] for s in SEEDS]
        thresholds = [model_threshold("sens90", budget, s) for s in SEEDS]
        out = seed_csv(budget, args.split)
        seed_signals(cams, temperatures, thresholds, data, images, y, args.split).to_csv(out, index=False)
        print(f"nivel {budget}: -> {out}")


if __name__ == "__main__":
    main()
