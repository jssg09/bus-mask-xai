"""Auditoria del recorte conservador de margenes negros (paso 1 de Q1).

Regla (solo pixeles, nunca la mascara): se quitan filas/columnas contiguas desde el borde
cuyo maximo sea <= DARK_MAX, y solo si el margen total quitado en ese eje es >= MIN_MARGIN_FRAC
del tamano. La mascara se usa DESPUES, solo para comprobar que el recorte no corta la lesion.
"""

from __future__ import annotations

import argparse

import cv2
import pandas as pd

from src.data import busbra_io
from src.data.bus_bra.dataset import MANIFEST_CSV
from src.data.bus_bra.transforms import DARK_MAX, MIN_MARGIN_FRAC, crop_box  # noqa: F401 (re-export)

OUT_DIR = busbra_io.REPO_ROOT / "reports" / "preprocessing"


def main() -> None:
    manifest = pd.read_csv(MANIFEST_CSV)
    root = busbra_io.default_busbra_root()
    rows = []
    for rec in manifest.itertuples():
        img = cv2.imread(str(root / rec.calc_image_relpath), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(root / rec.calc_mask_relpath), cv2.IMREAD_GRAYSCALE) > 127
        h, w = img.shape
        t, b, l, r = crop_box(img)
        kept = mask[t:h - b, l:w - r]
        rows.append({"ID": rec.ID, "Device": rec.Device, "h": h, "w": w, "top": t, "bottom": b, "left": l, "right": r,
                     "pct_area_removed": 100 * (1 - (h - t - b) * (w - l - r) / (h * w)),
                     "mask_px_lost": int(mask.sum() - kept.sum()),
                     "bright_px_lost": int((img > 40).sum() - (img[t:h - b, l:w - r] > 40).sum())})
    df = pd.DataFrame(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "black_border_audit.csv", index=False)
    touched = df[(df[["top", "bottom", "left", "right"]].sum(axis=1)) > 0]
    print(f"imagenes: {len(df)} | con recorte: {len(touched)} ({100 * len(touched) / len(df):.1f} %)")
    print(f"recortes que pierden mascara: {(df.mask_px_lost > 0).sum()} | que pierden pixeles claros (>40): {(df.bright_px_lost > 0).sum()}")
    if len(touched):
        print(touched.groupby("Device").size().to_string())
        print(f"area quitada: media {touched.pct_area_removed.mean():.1f} %, max {touched.pct_area_removed.max():.1f} %")


if __name__ == "__main__":
    main()
