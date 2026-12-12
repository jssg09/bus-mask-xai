"""Localizacion de Q1 con Grad-CAM en los cuatro niveles (misma funcion que Q2: `src/q2/gradcam.py`, layer4).

    python -m src.q1.gradcam_loc --series main --split val
    python -m src.q1.gradcam_loc --series main --split test --confirm-test     # una vez por serie

Por entrenamiento (nivel x semilla) e imagen: Grad-CAM de la clase predicha (umbral de sensibilidad del 90 %
en validacion, con p calibrada, el mismo que Q2), mapa en 224x224 comparado solo dentro de la region con imagen.
Metricas frente a la mascara: Dice e IoU del mapa binarizado al 50 % del maximo y fraccion de energia dentro de la
lesion (sin umbral). Mapas degenerados (nulos): se cuentan y entran con localizacion 0.
Requiere haber ejecutado antes `final_eval` de la serie (usa sus T y umbrales).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch

from src.data import busbra_io
from src.data.bus_bra.budgets import BUDGET_CSV
from src.data.bus_bra.dataset import MANIFEST_CSV
from src.data.bus_bra.transforms import letterbox_image, letterbox_mask, normalize
from src.q1.final_eval import ci
from src.q1.model import ClassSegNet
from src.q1.evaluate import BOOT_SEED, N_BOOT
from src.q1.run_all import BUDGETS, SEEDS, SERIES
from src.q1.train import CKPT_DIR, OUT_DIR
from src.q2.gradcam import ClassGradCAM
from src.q2.maps import localization, valid_region

import cv2

KEYS = ("dice", "iou", "energy_in_mask")


def summarize_localization(df: pd.DataFrame, n_boot: int) -> dict:
    """Media de semillas por nivel y diferencias entre niveles, con IC por paciente y por paciente y semilla."""
    by_case = {c: g for c, g in df.groupby("Case")}
    cases = np.array(list(by_case))
    rng = np.random.default_rng(BOOT_SEED)
    # tabla (imagen, nivel, semilla) -> metricas; remuestreo de pacientes y de semillas
    piv = {k: df.pivot_table(index=["Case", "ID"], columns=["nivel", "semilla"], values=k) for k in KEYS}
    case_rows = {c: np.where(piv[KEYS[0]].index.get_level_values(0) == c)[0] for c in cases}
    arrays = {k: piv[k].reindex(columns=pd.MultiIndex.from_product([BUDGETS, SEEDS])).to_numpy() for k in KEYS}
    n_col = {(b, s): j for j, (b, s) in enumerate((b, s) for b in BUDGETS for s in SEEDS)}
    reps = {k: {b: [] for b in BUDGETS} for k in KEYS}
    reps_seed = {k: {b: [] for b in BUDGETS} for k in KEYS}
    for _ in range(n_boot):
        idx = np.concatenate([case_rows[c] for c in cases[rng.integers(0, len(cases), len(cases))]])
        for k in KEYS:
            per_seed = {b: np.array([arrays[k][idx, n_col[(b, s)]].mean() for s in SEEDS]) for b in BUDGETS}
            for b in BUDGETS:
                reps[k][b].append(per_seed[b].mean())
                reps_seed[k][b].append(per_seed[b][rng.integers(0, len(SEEDS), len(SEEDS))].mean())
    out = {"degenerate_maps": {str(b): int(df[df.nivel == b].degenerado.sum()) for b in BUDGETS},
           "levels": {}, "comparisons": {}}
    for b in BUDGETS:
        out["levels"][str(b)] = {k: {"mean": float(df[df.nivel == b].groupby("semilla")[k].mean().mean()),
                                     "ci95_patients": ci(reps[k][b]), "ci95_patients_seeds": ci(reps_seed[k][b]),
                                     "per_seed": {str(s): float(df[(df.nivel == b) & (df.semilla == s)][k].mean()) for s in SEEDS}}
                                 for k in KEYS}
    for a, c in ((100, 0), (25, 0), (10, 0), (100, 10), (100, 25)):
        out["comparisons"][f"{a}_vs_{c}"] = {k: {
            "diff": out["levels"][str(a)][k]["mean"] - out["levels"][str(c)][k]["mean"],
            "ci95_patients": ci(np.array(reps[k][a]) - np.array(reps[k][c])),
            "ci95_patients_seeds": ci(np.array(reps_seed[k][a]) - np.array(reps_seed[k][c]))} for k in KEYS}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", choices=list(SERIES), required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    out_json = OUT_DIR / f"gradcam_{args.series}_{args.split}_metrics.json"
    if args.split == "test":
        if not args.confirm_test:
            raise SystemExit("La prueba se usa una sola vez por serie: anade --confirm-test.")
        if out_json.exists():
            raise SystemExit(f"{out_json} ya existe. No se sobrescribe.")
    prefix = SERIES[args.series]
    cfg = json.loads((OUT_DIR / f"final_{args.series}_temperatures.json").read_text(encoding="utf-8"))
    split = pd.read_csv(BUDGET_CSV, dtype={"Case": str})
    data = split[split.split == args.split].merge(pd.read_csv(MANIFEST_CSV)[["ID", "calc_image_relpath", "calc_mask_relpath"]],
                                                  on="ID", validate="one_to_one").reset_index(drop=True)
    root = busbra_io.default_busbra_root()
    imgs, masks, regions = [], [], []
    for r in data.itertuples():
        im = cv2.imread(str(root / r.calc_image_relpath), cv2.IMREAD_GRAYSCALE)
        mk = cv2.imread(str(root / r.calc_mask_relpath), cv2.IMREAD_GRAYSCALE)
        lb, info = letterbox_image(im, crop_margins=True)
        imgs.append(normalize(lb))
        masks.append(letterbox_mask((mk > 127).astype(np.uint8), info))
        regions.append(valid_region(info))
    x_all = torch.from_numpy(np.stack(imgs))

    rows = []
    for b in BUDGETS:
        for s in SEEDS:
            model = ClassSegNet(pretrained=False)
            model.load_state_dict(torch.load(CKPT_DIR / f"{prefix}_budget{b}_seed{s}.pt", map_location="cpu"))
            cam = ClassGradCAM(model, "layer4")
            T, thr = cfg["temperatures"][f"{b}_{s}"], cfg["threshold_sens90"][f"{b}_{s}"]
            for i in range(0, len(data), 32):
                xb = x_all[i:i + 32]
                with torch.no_grad():
                    z = model(xb)[0].numpy().astype(np.float64)
                pred = (1 / (1 + np.exp(-z / T)) >= thr)
                maps, _, degenerate = cam(xb, signs=np.where(pred, 1.0, -1.0))
                for j in range(len(xb)):
                    k = i + j
                    rows.append({"ID": data.ID[k], "Case": data.Case[k], "y": int(data.Pathology[k] == "malignant"),
                                 "nivel": b, "semilla": s, "pred": int(pred[j]), "degenerado": bool(degenerate[j]),
                                 **localization(maps[j], masks[k], regions[k])})
            print(f"nivel {b} %, semilla {s} listo")
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / f"gradcam_{args.series}_{args.split}_per_image.csv", index=False)

    out = {"series": args.series, "split": args.split, "n_images": len(data), "n_patients": int(data.Case.nunique()),
           "binarization": "50 % del maximo", "layer": "layer4", "target": "clase predicha (sens 90 %)",
           **summarize_localization(df, args.n_boot)}
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for b in BUDGETS:
        print(b, {k: round(out["levels"][str(b)][k]["mean"], 3) for k in KEYS}, "degenerados", out["degenerate_maps"][str(b)])


if __name__ == "__main__":
    main()
