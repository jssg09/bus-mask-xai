"""Análisis de la revisión ciega del residuo (blind_review.json + clave).

Por imagen: residuo de cruz, de símbolos y artefacto, según tenía cruces o solo
recibió relleno aleatorio (R). Por marca del revisor: si cae en un sitio tratado
(junto a un punto anotado), en una edición aleatoria o fuera de toda edición.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import pandas as pd

from .blind_review import OUT_DIR
from .real_treatment import POINTS_JSON

TREATED_SITE_PX = 12
EDIT_TOLERANCE_PX = 3


def main() -> None:
    review = json.loads((OUT_DIR / "blind_review.json").read_text(encoding="utf-8"))
    key = pd.read_csv(OUT_DIR / "key_NO_ABRIR_hasta_revisar.csv")
    annotations = json.loads(POINTS_JSON.read_text(encoding="utf-8"))
    answers = pd.DataFrame([{"review_id": rid, **{q: v.get(q) for q in ("cruz", "simbolo", "artefacto")}}
                            for rid, v in review.items()])
    merged = key.merge(answers, on="review_id", how="left", validate="one_to_one")
    merged.to_csv(OUT_DIR / "resultado_por_imagen.csv", index=False)

    marks = []
    for rid, v in review.items():
        row = key.set_index("review_id").loc[rid]
        edited = cv2.imread(str(OUT_DIR / "images" / f"{rid}_mascara_editada.png"), cv2.IMREAD_GRAYSCALE) > 0
        dist_edit = cv2.distanceTransform((~edited).astype(np.uint8), cv2.DIST_L2, 5)
        anns = annotations[row["pilot_id"]]["points"]
        for p in v.get("points", []):
            x = min(int(round(p["x"])), edited.shape[1] - 1)
            y = min(int(round(p["y"])), edited.shape[0] - 1)
            d_ann = min((np.hypot(a["x"] - p["x"], a["y"] - p["y"]) for a in anns), default=np.inf)
            if dist_edit[y, x] > EDIT_TOLERANCE_PX:
                where = "fuera_de_ediciones"
            else:
                where = "sitio_tratado" if d_ann <= TREATED_SITE_PX else "edicion_aleatoria"
            marks.append({"review_id": rid, "cruces": row["cruces"], "Device": row["Device"], "lugar": where})
    marks = pd.DataFrame(marks)
    marks.to_csv(OUT_DIR / "resultado_por_marca.csv", index=False)

    for q in ("cruz", "simbolo", "artefacto"):
        print(f"--- {q} (filas: tenía cruces) ---")
        print(pd.crosstab(merged["cruces"], merged[q], margins=True))
    print("--- marcas del revisor ---")
    print(pd.crosstab(marks["cruces"], marks["lugar"], margins=True))


if __name__ == "__main__":
    main()
