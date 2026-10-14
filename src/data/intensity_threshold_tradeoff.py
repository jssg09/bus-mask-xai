"""Script puntual (no forma parte del pipeline, por eso no tiene tests):
visualiza, para una imagen concreta, que pixeles quedarian "recortados" a
blanco a distintos umbrales de intensidad, distinguiendo si caen dentro o
fuera de la lesion. Sirve para ilustrar el coste de intentar suprimir las
marcas bajando el techo de recorte de intensidad.
"""

from pathlib import Path

import cv2
import numpy as np

from src.data import busbra_io

REPO_ROOT = busbra_io.REPO_ROOT
ROOT = busbra_io.default_busbra_root()
OUTPUT = REPO_ROOT / "reports" / "data_audit" / "intensity_threshold_tradeoff"

IMAGE_ID = "bus_0752-s"
THRESHOLDS = [252, 200, 150]


def render_threshold(image: np.ndarray, lesion: np.ndarray, threshold: int) -> np.ndarray:
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    bright = image >= threshold
    bright_in_lesion = bright & lesion
    bright_outside = bright & ~lesion
    canvas[bright_outside] = (0, 0, 255)  # rojo: se recortaria fuera de la lesion
    canvas[bright_in_lesion] = (255, 255, 0)  # cian: se recortaria DENTRO de la lesion
    contours, _ = cv2.findContours(lesion.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, contours, -1, (0, 200, 0), 1)
    return canvas


def main() -> None:
    image = cv2.imread(str(ROOT / "Images" / f"{IMAGE_ID}.png"), cv2.IMREAD_GRAYSCALE)
    mask_name = "mask_" + IMAGE_ID[len("bus_"):] + ".png"
    mask = cv2.imread(str(ROOT / "Masks" / mask_name), cv2.IMREAD_GRAYSCALE)
    lesion = mask > 0

    original_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    panels = [original_bgr] + [render_threshold(image, lesion, t) for t in THRESHOLDS]
    labels = ["original"] + [f"umbral >= {t}" for t in THRESHOLDS]

    h, w = image.shape
    gap = 6
    sheet = np.full((h + 24, w * len(panels) + gap * (len(panels) - 1), 3), 255, dtype=np.uint8)
    for i, (panel, label) in enumerate(zip(panels, labels)):
        x = i * (w + gap)
        sheet[0:h, x:x + w] = panel
        cv2.putText(sheet, label, (x + 4, h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT / f"{IMAGE_ID}_threshold_tradeoff.png"
    cv2.imwrite(str(output_path), sheet)
    print(f"-> {output_path}")


if __name__ == "__main__":
    main()
