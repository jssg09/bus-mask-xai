"""Auditoria de identidad de marca (2026-10-14): responde a la pregunta
del usuario sobre si el detector distingue cruces de calibre de texto/logo.

Respuesta corta (confirmada releyendo marker_mask_correlation.py): NO. El
heuristico (umbral de brillo 250 + area de componente conexa 5-400px) no
tiene ningun filtro de forma/geometria; agrupa cruces, letras y logo bajo
la misma etiqueta de "marca candidata". Este modulo no cambia el
detector: genera una muestra estratificada de revision VISUAL humana,
centrada especificamente en los casos que alimentan las tasas de
proximidad (blob mas cercano a <=5px de la mascara, incluyendo el
subconjunto "dentro"), para estimar cuantas de esas detecciones concretas
son realmente cruces de calibre frente a texto/logo/artefacto de tejido.

Solo lectura: no se modifica ninguna imagen ni etiqueta.
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import busbra_io

SEED = 20261014
N_PER_STRATUM = 10
CROP_MIN_SIDE = 100
CROP_SIDE_PER_AREA = 10  # lado del recorte ~ CROP_SIDE_PER_AREA * sqrt(area del blob)

OUTPUT_DIR_NAME = "marker_identity_spotcheck"


def select_sample(root: Path | None = None) -> pd.DataFrame:
    root = root or busbra_io.default_busbra_root()
    bus_data = busbra_io.read_bus_data(root)
    bus_data = bus_data.assign(Pathology=bus_data["Pathology"].str.strip())

    distances = pd.read_csv(
        busbra_io.REPO_ROOT / "reports" / "data_audit" / "bus_bra_marker_mask_distance.csv"
    )
    closest = distances.loc[distances.groupby("ID")["distance_to_mask_px"].idxmin()].set_index("ID")
    closest = closest.join(bus_data.set_index("ID")[["Pathology", "Device"]])

    rng = random.Random(SEED)
    rows = []
    strata = [
        ("A_dentro_de_mascara", closest[closest["distance_to_mask_px"] == 0]),
        ("B_cerca_no_dentro", closest[(closest["distance_to_mask_px"] > 0) & (closest["distance_to_mask_px"] <= 5)]),
    ]
    for stratum_name, candidates in strata:
        ids = list(candidates.index)
        chosen = rng.sample(ids, min(N_PER_STRATUM, len(ids)))
        for image_id in chosen:
            row = candidates.loc[image_id]
            rows.append(
                {
                    "stratum": stratum_name,
                    "ID": image_id,
                    "Pathology": row["Pathology"],
                    "Device": row["Device"],
                    "blob_x": row["blob_x"],
                    "blob_y": row["blob_y"],
                    "blob_area": row["blob_area"],
                    "distance_to_mask_px": row["distance_to_mask_px"],
                }
            )
    return pd.DataFrame(rows)


def render_crop(row: pd.Series, root: Path) -> np.ndarray:
    image_id = row["ID"]
    image = cv2.imread(str(root / "Images" / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(root / "Masks" / ("mask_" + image_id[len("bus_"):] + ".png")), cv2.IMREAD_GRAYSCALE)
    height, width = image.shape

    cx, cy = row["blob_x"], row["blob_y"]
    side = max(CROP_MIN_SIDE, int(CROP_SIDE_PER_AREA * np.sqrt(row["blob_area"])))
    half = side // 2
    x0, x1 = int(max(0, cx - half)), int(min(width, cx + half))
    y0, y1 = int(max(0, cy - half)), int(min(height, cy + half))

    canvas = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_GRAY2BGR)
    contours, _ = cv2.findContours(mask[y0:y1, x0:x1], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, contours, -1, (0, 200, 0), 1)
    cv2.circle(canvas, (int(cx - x0), int(cy - y0)), 6, (0, 0, 255), 1)

    canvas = cv2.resize(canvas, (300, 300), interpolation=cv2.INTER_NEAREST)
    label = f"{image_id} {row['Pathology'][:4]} d={row['distance_to_mask_px']:.1f}px"
    cv2.putText(canvas, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1, cv2.LINE_AA)
    return canvas


def render_contact_sheet(sample: pd.DataFrame, root: Path, output_dir: Path) -> list[Path]:
    paths = []
    cols = 5
    for stratum, group in sample.groupby("stratum"):
        crops = [render_crop(row, root) for _, row in group.iterrows()]
        rows_needed = -(-len(crops) // cols)
        tile = 300
        sheet = np.full((rows_needed * tile, cols * tile, 3), 255, dtype=np.uint8)
        for i, crop in enumerate(crops):
            r, c = divmod(i, cols)
            sheet[r * tile : r * tile + tile, c * tile : c * tile + tile] = crop
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"contact_sheet_{stratum}.png"
        cv2.imwrite(str(output_path), sheet)
        paths.append(output_path)
    return paths


def main() -> None:
    root = busbra_io.default_busbra_root()
    sample = select_sample(root)

    output_dir = busbra_io.REPO_ROOT / "reports" / "data_audit" / OUTPUT_DIR_NAME
    sample_path = output_dir / "sample.csv"
    output_dir.mkdir(parents=True, exist_ok=True)
    template = sample.copy()
    template["clasificacion_manual"] = ""  # cruz_calibre / texto_letra / logo / artefacto_tejido / ambiguo
    template["revisado_por"] = ""
    template.to_csv(sample_path, index=False)

    sheet_paths = render_contact_sheet(sample, root, output_dir)

    print(f"Muestra: {len(sample)} detecciones ({sample['stratum'].value_counts().to_dict()})")
    for p in sheet_paths:
        print(f"-> {p}")
    print(f"-> {sample_path}")


if __name__ == "__main__":
    main()
