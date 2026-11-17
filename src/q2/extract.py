"""Senales de Q2 por imagen: probabilidad calibrada, mapas de Grad-CAM y su cambio bajo perturbaciones.

    python -m src.q2.extract --ckpt <pesos.pt> --temperature <T> --split val --tag <nombre>

No define el error ni U, que dependen de la regla del umbral (pendiente): guarda por imagen el logit,
la probabilidad calibrada original y perturbada, PΔ, X (x_iou y x_corr, media sobre perturbaciones),
los mapas degenerados y la localizacion del mapa original frente a la mascara.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from src.data import busbra_io
from src.data.bus_bra.budgets import BUDGET_CSV
from src.data.bus_bra.dataset import MANIFEST_CSV
from src.data.bus_bra.transforms import letterbox_image, letterbox_mask, normalize
from src.q1.model import ClassSegNet

from .gradcam import MalignancyGradCAM
from .maps import THRESHOLD_FRAC, instability, localization, valid_region
from .perturbations import PERTURBATIONS, perturb_all

OUT_DIR = busbra_io.REPO_ROOT / "reports" / "q2" / "dev"
LAYER = "layer4"


def load_image(root: Path, image_rel: str, mask_rel: str):
    image = cv2.imread(str(root / image_rel), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(root / mask_rel), cv2.IMREAD_GRAYSCALE)
    image_lb, info = letterbox_image(image, crop_margins=True)
    return image_lb, letterbox_mask((mask > 127).astype(np.uint8), info), valid_region(info)


def image_signals(cam: MalignancyGradCAM, image_u8: np.ndarray, mask: np.ndarray, region: np.ndarray,
                  image_id: str, temperature: float) -> dict:
    variants = {"original": image_u8, **perturb_all(image_u8, region, image_id)}
    names = list(variants)
    x = torch.from_numpy(np.stack([normalize(v) for v in variants.values()]))
    maps, logits, degenerate = cam(x)
    p = 1.0 / (1.0 + np.exp(-logits / temperature))
    row = {"logit": float(logits[0]), "p_cal": float(p[0]), "degenerado": bool(degenerate[0]),
           "n_degenerados_pert": int(degenerate[1:].sum())}
    row.update({f"loc_{k}": v for k, v in localization(maps[0], mask, region).items()})
    x_iou, x_corr = [], []
    for k, name in enumerate(names[1:], start=1):
        inst = instability(maps[0], maps[k], region)
        row[f"p_{name}"] = float(p[k])
        row[f"x_iou_{name}"], row[f"x_corr_{name}"] = inst["x_iou"], inst["x_corr"]
        x_iou.append(inst["x_iou"])
        x_corr.append(inst["x_corr"])
    row["p_delta"] = float(np.mean(np.abs(p[1:] - p[0])))
    row["x_iou"], row["x_corr"] = float(np.mean(x_iou)), float(np.mean(x_corr))
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--temperature", type=float, required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--confirm-test", action="store_true", help="la prueba solo se usa con el procedimiento congelado")
    args = ap.parse_args()
    if args.split == "test" and not args.confirm_test:
        raise SystemExit("La prueba de Q2 se usa solo con el procedimiento congelado: anade --confirm-test.")

    split = pd.read_csv(BUDGET_CSV, dtype={"Case": str})
    data = split[split.split == args.split].merge(pd.read_csv(MANIFEST_CSV)[["ID", "calc_image_relpath", "calc_mask_relpath"]],
                                                  on="ID", validate="one_to_one").reset_index(drop=True)
    model = ClassSegNet(pretrained=False)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    cam = MalignancyGradCAM(model, LAYER)
    root = busbra_io.default_busbra_root()
    rows = []
    for i, r in data.iterrows():
        image, mask, region = load_image(root, r.calc_image_relpath, r.calc_mask_relpath)
        rows.append({"ID": r.ID, "Case": r.Case, "split": args.split, "y": int(r.Pathology == "malignant"),
                     **image_signals(cam, image, mask, region, r.ID, args.temperature)})
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(data)}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / f"{args.tag}_{args.split}.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    (OUT_DIR / f"{args.tag}_{args.split}_provenance.json").write_text(json.dumps({
        "ckpt": args.ckpt.name, "ckpt_sha256": hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
        "temperature": args.temperature, "split": args.split, "n_images": len(rows), "layer": LAYER,
        "threshold_frac": THRESHOLD_FRAC, "perturbations": PERTURBATIONS,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(rows)} imagenes -> {out_csv}")


if __name__ == "__main__":
    main()
