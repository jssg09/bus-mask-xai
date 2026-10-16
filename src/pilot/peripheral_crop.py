"""Piloto 2: ¿tiene sentido el recorte periférico (C)? Regla basada en el marco,
nunca en la lesión. Dos mediciones sobre las 1875 imágenes:

1. Mapa de frecuencia por dispositivo de píxeles casi saturados (>=250) en
   coordenadas normalizadas: dónde se concentran texto/logos/escalas fijos.
2. Coste del recorte: para márgenes del k% por lado, fracción de imágenes que
   pierden parte de la lesión y fracción de lesión perdida (máscara solo para medir).
"""

from __future__ import annotations

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import busbra_io

from .labels import PILOT_DIR, load_labeled_metadata

GRID = 100
SATURATION = 250
MARGINS = (0.03, 0.05, 0.08, 0.10, 0.15)
OUT_DIR = PILOT_DIR / "peripheral_crop"


def main() -> None:
    root = busbra_io.default_busbra_root()
    df = load_labeled_metadata()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    heat = {d: np.zeros((GRID, GRID)) for d in df["Device"].unique()}
    counts = dict.fromkeys(heat, 0)
    loss_rows = []
    for _, row in df.iterrows():
        image = cv2.imread(str(root / "Images" / f"{row['ID']}.png"), cv2.IMREAD_GRAYSCALE)
        lesion = cv2.imread(str(root / "Masks" / ("mask_" + row["ID"][4:] + ".png")), cv2.IMREAD_GRAYSCALE) > 0
        sat = cv2.resize((image >= SATURATION).astype(np.float32), (GRID, GRID), interpolation=cv2.INTER_AREA) > 0
        heat[row["Device"]] += sat
        counts[row["Device"]] += 1

        h, w = lesion.shape
        total = lesion.sum()
        for k in MARGINS:
            dy, dx = int(round(h * k)), int(round(w * k))
            kept = lesion[dy:h - dy, dx:w - dx].sum()
            loss_rows.append({"ID": row["ID"], "Device": row["Device"], "Pathology": row["Pathology"],
                              "margen": k, "frac_lesion_perdida": 1 - kept / total})

    fig, axes = plt.subplots(1, len(heat), figsize=(4 * len(heat), 4))
    for ax, (device, acc) in zip(axes, sorted(heat.items())):
        im = ax.imshow(acc / counts[device], vmin=0, vmax=1, cmap="magma")
        ax.set_title(f"{device.split('@')[0]}(n={counts[device]})", fontsize=9)
        ax.set_xticks([]), ax.set_yticks([])
    fig.colorbar(im, ax=axes, shrink=0.8, label="fracción de imágenes con píxel >=250")
    fig.savefig(OUT_DIR / "mapa_saturacion_por_dispositivo.png", dpi=110, bbox_inches="tight")

    loss = pd.DataFrame(loss_rows)
    summary = loss.groupby(["margen", "Device"]).agg(
        pct_imagenes_con_perdida=("frac_lesion_perdida", lambda s: (s > 0).mean()),
        pct_imagenes_pierden_mas_10=("frac_lesion_perdida", lambda s: (s > 0.10).mean()),
        perdida_media=("frac_lesion_perdida", "mean"),
    )
    summary.to_csv(OUT_DIR / "coste_recorte.csv")
    overall = loss.groupby("margen")["frac_lesion_perdida"].agg(
        pct_con_perdida=lambda s: (s > 0).mean(), pct_mas_10=lambda s: (s > 0.10).mean())
    print(overall.round(3).to_string())
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
