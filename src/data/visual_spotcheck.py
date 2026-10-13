"""Script puntual (no forma parte del pipeline reproducible por eso no tiene
tests): genera una hoja de contacto con una muestra aleatoria estratificada
de imagenes de BUS-BRA para inspeccion visual humana de calcos, texto o
marcas de medicion ajenas al tejido. Semilla fija para que la muestra sea
reproducible. Ejecutar con `python -m src.data.visual_spotcheck`.
"""

from pathlib import Path
import random

import cv2
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
ROOT = REPO_ROOT / "data" / "raw" / "bus_bra"
OUTPUT = REPO_ROOT / "reports" / "data_audit" / "visual_spotcheck"
SEED = 20261013
N_SAMPLES = 48
THUMB = 150


def main() -> None:
    bus_data = pd.read_csv(ROOT / "bus_data.csv", dtype=str)
    rng = random.Random(SEED)

    benign_ids = bus_data.loc[bus_data["Pathology"] == "benign", "ID"].tolist()
    malignant_ids = bus_data.loc[bus_data["Pathology"] == "malignant", "ID"].tolist()
    sample = rng.sample(benign_ids, N_SAMPLES // 2) + rng.sample(malignant_ids, N_SAMPLES // 2)
    rng.shuffle(sample)

    cols = 8
    rows = (len(sample) + cols - 1) // cols
    sheet = np.full((rows * (THUMB + 20), cols * THUMB, 3), 255, dtype=np.uint8)

    for i, image_id in enumerate(sample):
        img = cv2.imread(str(ROOT / "Images" / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
        thumb = cv2.resize(img, (THUMB, THUMB), interpolation=cv2.INTER_AREA)
        thumb_bgr = cv2.cvtColor(thumb, cv2.COLOR_GRAY2BGR)
        r, c = divmod(i, cols)
        y, x = r * (THUMB + 20), c * THUMB
        sheet[y:y + THUMB, x:x + THUMB] = thumb_bgr
        cv2.putText(
            sheet, image_id, (x + 2, y + THUMB + 14),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1, cv2.LINE_AA,
        )

    OUTPUT.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT / f"bus_bra_contact_sheet_seed{SEED}.png"
    cv2.imwrite(str(out_path), sheet)
    print(f"Muestra de {len(sample)} imagenes (semilla {SEED}) -> {out_path}")
    print("IDs:", ", ".join(sample))


if __name__ == "__main__":
    main()
