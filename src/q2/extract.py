"""Senales de Q2 por imagen: probabilidad calibrada, mapas de Grad-CAM y su cambio bajo perturbaciones.

    python -m src.q2.extract --ckpt <pesos.pt> --temperature <T> --split val --tag <nombre>
    python -m src.q2.extract ... --split test --threshold <umbral de validacion> --confirm-test

El umbral se fija en validacion (sensibilidad del 90 %) y decide la clase predicha; Grad-CAM explica
esa clase en la imagen original y en todas sus perturbaciones. Guarda por imagen el logit, la
probabilidad calibrada original y perturbada, la prediccion, PΔ, X (x_corr principal, x_iou de
sensibilidad; media sobre perturbaciones), los mapas degenerados y la localizacion frente a la mascara.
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

from .gradcam import ClassGradCAM
from .maps import THRESHOLD_FRAC, instability, localization, valid_region
from .perturbations import PERTURBATIONS, perturb_all
from .threshold import RULE, threshold_for_sensitivity

OUT_DIR = busbra_io.REPO_ROOT / "reports" / "q2" / "dev"
LAYER = "layer4"


def load_image(root: Path, image_rel: str, mask_rel: str):
    image = cv2.imread(str(root / image_rel), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(root / mask_rel), cv2.IMREAD_GRAYSCALE)
    image_lb, info = letterbox_image(image, crop_margins=True)
    return image_lb, letterbox_mask((mask > 127).astype(np.uint8), info), valid_region(info)


def calibrated_p(cam: ClassGradCAM, image_u8: np.ndarray, temperature: float) -> float:
    with torch.no_grad():
        logit = cam.wrapper(torch.from_numpy(normalize(image_u8))[None])[0, 0].item()
    return 1.0 / (1.0 + np.exp(-logit / temperature))


def image_signals(cam: ClassGradCAM, image_u8: np.ndarray, mask: np.ndarray, region: np.ndarray,
                  image_id: str, temperature: float, threshold: float) -> dict:
    pred = int(calibrated_p(cam, image_u8, temperature) >= threshold)
    variants = {"original": image_u8, **perturb_all(image_u8, region, image_id)}
    names = list(variants)
    x = torch.from_numpy(np.stack([normalize(v) for v in variants.values()]))
    maps, logits, degenerate = cam(x, signs=[1.0 if pred else -1.0] * len(names))
    p = 1.0 / (1.0 + np.exp(-logits / temperature))
    row = {"logit": float(logits[0]), "p_cal": float(p[0]), "pred": pred, "degenerado": bool(degenerate[0]),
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


def load_split(split_name: str):
    split = pd.read_csv(BUDGET_CSV, dtype={"Case": str})
    data = split[split.split == split_name].merge(pd.read_csv(MANIFEST_CSV)[["ID", "calc_image_relpath", "calc_mask_relpath"]],
                                                  on="ID", validate="one_to_one").reset_index(drop=True)
    root = busbra_io.default_busbra_root()
    images = [load_image(root, r.calc_image_relpath, r.calc_mask_relpath) for r in data.itertuples()]
    return data, images, data.Pathology.eq("malignant").astype(int).to_numpy()


def load_cam(ckpt: Path) -> ClassGradCAM:
    model = ClassSegNet(pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    return ClassGradCAM(model, LAYER)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--temperature", type=float, required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--threshold", type=float, help="umbral fijado en validacion; obligatorio fuera de validacion")
    ap.add_argument("--confirm-test", action="store_true", help="la prueba solo se usa con el procedimiento congelado")
    args = ap.parse_args()
    if args.split == "test" and not args.confirm_test:
        raise SystemExit("La prueba de Q2 se usa solo con el procedimiento congelado: anade --confirm-test.")
    if args.split != "val" and args.threshold is None:
        raise SystemExit("Fuera de validacion hay que pasar el umbral fijado en validacion (--threshold).")

    data, images, y = load_split(args.split)
    cam = load_cam(args.ckpt)
    threshold = args.threshold
    if threshold is None:
        threshold = threshold_for_sensitivity(y, [calibrated_p(cam, im, args.temperature) for im, _, _ in images])
    rows = []
    for i, (r, (image, mask, region)) in enumerate(zip(data.itertuples(), images)):
        rows.append({"ID": r.ID, "Case": r.Case, "split": args.split, "y": int(y[i]),
                     **image_signals(cam, image, mask, region, r.ID, args.temperature, threshold)})
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(data)}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / f"{args.tag}_{args.split}.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    (OUT_DIR / f"{args.tag}_{args.split}_provenance.json").write_text(json.dumps({
        "ckpt": args.ckpt.name, "ckpt_sha256": hashlib.sha256(args.ckpt.read_bytes()).hexdigest(),
        "temperature": args.temperature, "split": args.split, "n_images": len(rows), "layer": LAYER,
        "gradcam_target": "clase predicha en la imagen original (+logit maligna, -logit benigna)",
        "threshold": threshold, "threshold_rule": f"{RULE} en validacion",
        "threshold_frac": THRESHOLD_FRAC, "perturbations": PERTURBATIONS,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"umbral {threshold:.4f}; {len(rows)} imagenes -> {out_csv}")


if __name__ == "__main__":
    main()
