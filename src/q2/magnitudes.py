"""Magnitud de cada perturbacion sobre las imagenes de validacion, sin modelo.

    python -m src.q2.magnitudes

PSNR y SSIM entre la imagen letterbox original y la perturbada, solo dentro del recuadro con imagen.
Sirve para documentar que las perturbaciones son pequenas; no mira predicciones ni aciertos.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.data import busbra_io
from src.data.bus_bra.budgets import BUDGET_CSV
from src.data.bus_bra.dataset import MANIFEST_CSV

from .extract import OUT_DIR, load_image
from .perturbations import perturb_all

SUMMARY_CSV = OUT_DIR.parent / "perturbation_magnitudes.csv"


def main() -> None:
    split = pd.read_csv(BUDGET_CSV, dtype={"Case": str})
    data = split[split.split == "val"].merge(pd.read_csv(MANIFEST_CSV)[["ID", "calc_image_relpath", "calc_mask_relpath"]],
                                             on="ID", validate="one_to_one")
    root = busbra_io.default_busbra_root()
    rows = []
    for r in data.itertuples():
        image, _, region = load_image(root, r.calc_image_relpath, r.calc_mask_relpath)
        rr, cc = np.flatnonzero(region.any(1)), np.flatnonzero(region.any(0))
        box = (slice(rr[0], rr[-1] + 1), slice(cc[0], cc[-1] + 1))
        for name, pert in perturb_all(image, region, r.ID).items():
            a, b = image[box], pert[box]
            rows.append({"ID": r.ID, "perturbacion": name, "psnr": peak_signal_noise_ratio(a, b, data_range=255),
                         "ssim": structural_similarity(a, b, data_range=255)})
    df = pd.DataFrame(rows)
    summary = df.groupby("perturbacion")[["psnr", "ssim"]].describe(percentiles=[0.1, 0.5, 0.9])
    summary = summary.loc[:, (slice(None), ["10%", "50%", "90%"])].round(3)
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_CSV)
    print(summary)


if __name__ == "__main__":
    main()
