"""Diagnostico exploratorio (no un detector validado) de hasta que punto las
marcas brillantes detectadas automaticamente en las imagenes de BUS-BRA
(candidatas a cruces de calibre, texto o logo del fabricante) coinciden
espacialmente con la mascara de la lesion.

El heuristico es deliberadamente simple: umbral de brillo + filtrado de
componentes conexas pequenas. No distingue entre texto, cruz de calibre o
logo, y tendra falsos positivos (reflectores de tejido muy brillantes) y
falsos negativos (marcas mas tenues). Sirve para decidir, con un dato real
en vez de una impresion visual sobre 48 imagenes, si la hipotesis de
colocalizacion marca-lesion se sostiene a escala del dataset completo.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import busbra_io

BRIGHTNESS_THRESHOLD = 250
MIN_BLOB_AREA = 5
MAX_BLOB_AREA = 400
CLOSE_DISTANCE_PX = 5

RESULT_COLUMNS = ["ID", "blob_x", "blob_y", "blob_area", "distance_to_mask_px"]


def detect_bright_blobs(image: np.ndarray) -> list[tuple[float, float, int]]:
    """Centroides (x, y) y area de cada componente conexa brillante y pequena."""
    _, binary = cv2.threshold(image, BRIGHTNESS_THRESHOLD, 255, cv2.THRESH_BINARY)
    n_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    blobs = []
    for label in range(1, n_labels):  # la etiqueta 0 es siempre el fondo
        area = int(stats[label, cv2.CC_STAT_AREA])
        if MIN_BLOB_AREA <= area <= MAX_BLOB_AREA:
            cx, cy = centroids[label]
            blobs.append((float(cx), float(cy), area))
    return blobs


def distance_to_mask(mask: np.ndarray, x: float, y: float) -> float:
    """Distancia euclidea en pixeles de (x, y) al pixel de mascara mas cercano.

    Devuelve 0.0 si (x, y) ya cae dentro de la mascara.
    """
    height, width = mask.shape
    xi, yi = int(round(x)), int(round(y))
    if not (0 <= yi < height and 0 <= xi < width):
        return float("nan")
    if mask[yi, xi] > 0:
        return 0.0
    inverted = (mask == 0).astype(np.uint8)
    distance_transform = cv2.distanceTransform(inverted, cv2.DIST_L2, 5)
    return float(distance_transform[yi, xi])


def analyze(root: Path | None = None) -> pd.DataFrame:
    root = root or busbra_io.default_busbra_root()
    bus_data = busbra_io.read_bus_data(root)

    rows = []
    for image_id in bus_data["ID"]:
        image = cv2.imread(str(root / "Images" / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
        mask_name = "mask_" + image_id[len("bus_"):] + ".png"
        mask = cv2.imread(str(root / "Masks" / mask_name), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            continue
        for cx, cy, area in detect_bright_blobs(image):
            rows.append(
                {
                    "ID": image_id,
                    "blob_x": cx,
                    "blob_y": cy,
                    "blob_area": area,
                    "distance_to_mask_px": distance_to_mask(mask, cx, cy),
                }
            )
    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def render_review_example(image_id: str, root: Path, output_dir: Path) -> Path:
    """Duplicado de trabajo (nunca el original) con la mascara (contorno verde)
    y los blobs candidatos (punto rojo) superpuestos, para comprobar a ojo
    que el heuristico detecta algo plausible y no solo ruido."""
    image = cv2.imread(str(root / "Images" / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
    mask_name = "mask_" + image_id[len("bus_"):] + ".png"
    mask = cv2.imread(str(root / "Masks" / mask_name), cv2.IMREAD_GRAYSCALE)

    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, contours, -1, (0, 200, 0), 1)

    for cx, cy, _area in detect_bright_blobs(image):
        cv2.circle(canvas, (int(round(cx)), int(round(cy))), 3, (0, 0, 255), 1)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{image_id}_marker_review.png"
    cv2.imwrite(str(output_path), canvas)
    return output_path


def main() -> None:
    root = busbra_io.default_busbra_root()
    results = analyze(root)
    total_images = len(busbra_io.read_bus_data(root))

    output_dir = busbra_io.REPO_ROOT / "reports" / "data_audit"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "bus_bra_marker_mask_distance.csv"
    results.to_csv(output_path, index=False)

    per_image_min = results.groupby("ID")["distance_to_mask_px"].min()
    n_with_blobs = results["ID"].nunique()
    n_close = (per_image_min <= CLOSE_DISTANCE_PX).sum()

    print(f"Imagenes totales: {total_images}")
    print(f"Imagenes con >=1 blob candidato: {n_with_blobs} ({n_with_blobs / total_images:.1%})")
    print(f"Blobs candidatos en total: {len(results)}")
    print(
        f"Imagenes cuyo blob mas cercano esta a <= {CLOSE_DISTANCE_PX} px de la mascara: "
        f"{n_close} ({n_close / n_with_blobs:.1%} de las que tienen blobs)"
    )
    print("Distribucion de la distancia minima por imagen (px):")
    print(per_image_min.describe())
    print(f"-> {output_path}")


if __name__ == "__main__":
    main()
