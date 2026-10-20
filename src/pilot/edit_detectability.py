"""Piloto 1C: ¿se puede detectar dónde se editó? Un tratamiento que deja una
"mancha lisa" en el borde de la lesión crea un atajo nuevo para Q1 (la edición
marca el borde). Sobre las imágenes del piloto 1A, se comparan parches de 15x15
centrados en cada cruz insertada: tratados (por método) frente al mismo parche de
la imagen limpia. Clasificador logístico con rasgos de textura simples y CV
agrupada por paciente (hasta el 20/10/2026, por imagen: así se obtuvieron las cifras
publicadas, commit 935cf2c): AUC 0,5 = edición indetectable con esos rasgos.

Es una métrica técnica de la imagen, no de diagnóstico.
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import busbra_io

from .cross_treatment import METHODS, inpaint, mark_mask_from_points, render_synthetic_cross
from .labels import load_labeled_metadata
from .sample import exclude_holdout_patients
from .synthetic_insertion import OUT_DIR, caliper_points

SEED = 20261017
HALF = 7


def patch_features(image: np.ndarray, x: int, y: int) -> list[float] | None:
    h, w = image.shape
    if not (HALF <= x < w - HALF and HALF <= y < h - HALF):
        return None
    p = image[y - HALF:y + HALF + 1, x - HALF:x + HALF + 1].astype(np.float32)
    residual = p - cv2.medianBlur(p.astype(np.uint8), 5).astype(np.float32)
    gx, gy = np.gradient(p)
    return [residual.std(), np.abs(gx).mean() + np.abs(gy).mean(), cv2.Laplacian(p, cv2.CV_32F).var(),
            np.abs(np.diff(p, axis=0)).mean(), np.abs(np.diff(p, axis=1)).mean()]


def main() -> None:
    root = busbra_io.default_busbra_root()
    df = exclude_holdout_patients(load_labeled_metadata())
    pool = df[df["cruces"] == "no"]
    rng = np.random.default_rng(SEED)

    rows = []
    for _, row in pool.iterrows():
        clean = cv2.imread(str(root / "Images" / f"{row['ID']}.png"), cv2.IMREAD_GRAYSCALE)
        lesion = cv2.imread(str(root / "Masks" / ("mask_" + row["ID"][4:] + ".png")), cv2.IMREAD_GRAYSCALE) > 0
        points = caliper_points(lesion, 2, rng)
        marked = clean.copy()
        for x, y in points:
            marked, _ = render_synthetic_cross(marked, x, y, 4, "+", 250.0)
        mask, _ = mark_mask_from_points(marked, points)
        for method in METHODS:
            treated = inpaint(marked, mask, method, rng)
            for x, y in points:
                f_t, f_c = patch_features(treated, x, y), patch_features(clean, x, y)
                if f_t is None:
                    continue
                rows.append({"Case": row["Case"], "method": method, "edited": 1, "f": f_t})
                rows.append({"Case": row["Case"], "method": method, "edited": 0, "f": f_c})

    data = pd.DataFrame(rows)
    out = []
    for method, g in data.groupby("method"):
        X, y, groups = np.vstack(g["f"]), g["edited"].to_numpy(), g["Case"].astype(str).to_numpy()
        aucs = []
        for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[te], model.predict_proba(X[te])[:, 1]))
        out.append({"method": method, "auc_detectar_edicion": float(np.mean(aucs)), "sd": float(np.std(aucs)),
                    "n_parches": len(g)})
    res = pd.DataFrame(out)
    res.to_csv(OUT_DIR / "detectabilidad_edicion.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
