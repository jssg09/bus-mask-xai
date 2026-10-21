"""Verificaciones del preprocesamiento sobre todo BUS-BRA: % de imagenes que pasan cada prueba."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data import busbra_io
from src.data.bus_bra.dataset import MANIFEST_CSV
from src.data.bus_bra.transforms import SIZE, letterbox_image, letterbox_mask, normalize, unletterbox

OUT = busbra_io.REPO_ROOT / "reports" / "preprocessing" / "checks.json"
SPLIT_CSV = busbra_io.REPO_ROOT / "reports" / "splits" / "reference_split.csv"


def run_checks() -> dict:
    m = pd.read_csv(MANIFEST_CSV)
    root = busbra_io.default_busbra_root()
    ok = {k: 0 for k in ("proporcion", "mascara_no_vacia", "area_lesion", "iou_ida_vuelta", "tensor_finito")}
    ious, sums, sqs, npx, pads = [], np.zeros(3), np.zeros(3), 0, []
    for r in m.itertuples():
        img = cv2.imread(str(root / r.calc_image_relpath), cv2.IMREAD_GRAYSCALE)
        mk = (cv2.imread(str(root / r.calc_mask_relpath), cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        h, w = img.shape
        lb, info = letterbox_image(img, crop_margins=True)
        lm = letterbox_mask(mk, info)
        cw, ch = w - info.crop_left - info.crop_right, h - info.crop_top - info.crop_bottom
        ok["proporcion"] += abs(info.new_w / info.new_h - cw / ch) / (cw / ch) < 0.03
        ok["mascara_no_vacia"] += lm.sum() > 0
        scale = SIZE / max(ch, cw)
        ok["area_lesion"] += 0.85 < lm.sum() / max(mk.sum() * scale ** 2, 1) < 1.15
        back = unletterbox(lm.astype(np.float32), info, interpolation=cv2.INTER_NEAREST) > 0.5
        iou = (back & (mk > 0)).sum() / max((back | (mk > 0)).sum(), 1)
        ious.append(iou)
        ok["iou_ida_vuelta"] += iou >= 0.85
        x = normalize(lb)
        ok["tensor_finito"] += bool(np.isfinite(x).all())
        pads.append(1 - info.new_h * info.new_w / SIZE ** 2)
        sums += x.sum(axis=(1, 2)); sqs += (x ** 2).sum(axis=(1, 2)); npx += x.shape[1] * x.shape[2]
    n = len(m)
    res = {"n_imagenes": n, "pasan_pct": {k: round(100 * v / n, 2) for k, v in ok.items()},
           "iou_medio": round(float(np.mean(ious)), 4), "iou_p5": round(float(np.percentile(ious, 5)), 4)}
    mean = sums / npx
    res["tensor_media_canal"] = [round(float(v), 3) for v in mean]
    res["tensor_std_canal"] = [round(float(v), 3) for v in np.sqrt(sqs / npx - mean ** 2)]
    # el relleno del letterbox no debe delatar la clase (AUROC ~0,5), global y dentro de cada ecografo
    pad = pd.DataFrame({"pad": pads, "maligno": m.Pathology.str.strip().eq("malignant"), "Device": m.Device})
    res["relleno_letterbox"] = {
        "fraccion_media_por_clase": {k: round(float(v), 3)
                                     for k, v in pad.groupby("maligno").pad.mean().rename({False: "benigno", True: "maligno"}).items()},
        "auroc_relleno_vs_maligno": round(float(roc_auc_score(pad.maligno, pad.pad)), 3),
        "auroc_por_ecografo": {d: round(float(roc_auc_score(g.maligno, g.pad)), 3)
                               for d, g in pad.groupby("Device") if g.maligno.nunique() == 2}}
    if SPLIT_CSV.exists():
        s = pd.read_csv(SPLIT_CSV, dtype={"Case": str})
        res["particiones"] = {
            "pacientes_compartidos": int((s.groupby("Case").split.nunique() > 1).sum()),
            "por_particion": {k: {"imagenes": int(len(g)), "pacientes": int(g.Case.nunique()),
                                  "malignos_pct": round(100 * float((g.Pathology == "malignant").mean()), 1)}
                              for k, g in s.groupby("split")}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


if __name__ == "__main__":
    print(json.dumps(run_checks(), indent=2, ensure_ascii=False))
