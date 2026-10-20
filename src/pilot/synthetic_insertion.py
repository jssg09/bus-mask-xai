"""Piloto 1A: inserción de cruces sintéticas en imágenes SIN cruces, donde la
anatomía oculta es conocida. Mide cuánto recupera cada método de inpainting
frente a un placebo (misma forma y tamaño, en tejido sin cruces).

La máscara tumoral solo sirve para colocar las cruces simuladas cerca del borde
(como hace el ecografista) y para medir daño; el tratamiento solo recibe los
puntos (con error de clic simulado).

Excluye todas las imágenes de los pacientes de comprobación del piloto. Hasta el
20/10/2026 solo se excluía su imagen del piloto: los resultados publicados (212
imágenes) incluyen otras vistas de cuatro de esos pacientes (casos 76, 553, 560 y 850).
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from src.data import busbra_io

from .cross_treatment import METHODS, inpaint, mark_mask_from_points, placebo_mask, render_synthetic_cross
from .labels import PILOT_DIR, load_labeled_metadata
from .sample import exclude_holdout_patients

SEED = 20261016
CLICK_JITTER_PX = 1.5
BORDER_BAND_PX = 3
OUT_DIR = PILOT_DIR / "synthetic_insertion"


def caliper_points(lesion: np.ndarray, n: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    """Extremos del contorno (izq/der y arriba/abajo), como en una medida con calibre."""
    contours, _ = cv2.findContours(lesion.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = max(contours, key=cv2.contourArea)[:, 0, :]
    extremes = [pts[pts[:, 0].argmin()], pts[pts[:, 0].argmax()], pts[pts[:, 1].argmin()], pts[pts[:, 1].argmax()]]
    order = [0, 1, 2, 3] if n == 4 else ([0, 1] if rng.random() < 0.5 else [2, 3]) if n == 2 else [int(rng.integers(4))]
    return [(int(extremes[i][0] + rng.integers(-2, 3)), int(extremes[i][1] + rng.integers(-2, 3))) for i in order]


def texture_ratio(image: np.ndarray, region: np.ndarray) -> float:
    """Desviación del residuo (imagen - mediana local) dentro de la región / en su anillo."""
    if not region.any():
        return np.nan
    background = cv2.medianBlur(image, 9).astype(np.float32)
    residual = image.astype(np.float32) - background
    ring = cv2.dilate(region.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=4).astype(bool) & ~region
    return float(residual[region].std() / (residual[ring].std() + 1e-6))


def run_one(row: pd.Series, root, rng: np.random.Generator):
    clean = cv2.imread(str(root / "Images" / f"{row['ID']}.png"), cv2.IMREAD_GRAYSCALE)
    lesion = cv2.imread(str(root / "Masks" / ("mask_" + row["ID"][4:] + ".png")), cv2.IMREAD_GRAYSCALE) > 0
    h, w = clean.shape

    n_cross = int(rng.choice([1, 2, 4], p=[0.15, 0.45, 0.40]))
    intensity_kind = "brillante" if rng.random() < 0.4 else "tenue"
    shape = "+" if rng.random() < 0.7 else "x"
    half_arm = int(rng.integers(3, 6))
    points = [(x, y) for x, y in caliper_points(lesion, n_cross, rng) if half_arm < x < w - half_arm and half_arm < y < h - half_arm]
    if not points:
        return None

    marked = clean.copy()
    true_mask = np.zeros_like(clean, dtype=bool)
    background = cv2.medianBlur(clean, 15).astype(np.float32)
    for x, y in points:
        level = 250.0 if intensity_kind == "brillante" else float(min(255, background[y, x] + rng.uniform(35, 60)))
        marked, m = render_synthetic_cross(marked, x, y, half_arm, shape, level)
        true_mask |= m

    clicks = [(x + rng.normal(0, CLICK_JITTER_PX), y + rng.normal(0, CLICK_JITTER_PX)) for x, y in points]
    edit_mask, n_fallback = mark_mask_from_points(marked, clicks)
    plc = placebo_mask(clean, edit_mask, forbidden=true_mask | edit_mask, rng=rng, lesion=lesion)

    edge = cv2.morphologyEx(lesion.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    band = cv2.dilate(edge.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=BORDER_BAND_PX).astype(bool)

    base = {
        "ID": row["ID"], "Device": row["Device"], "Pathology": row["Pathology"], "n_cross": len(points),
        "intensidad": intensity_kind, "forma": shape, "half_arm": half_arm,
        "mask_recall": float((edit_mask & true_mask).sum() / true_mask.sum()),
        "edit_px": int(edit_mask.sum()), "true_px": int(true_mask.sum()), "plantilla_fallback": n_fallback,
        "frac_edit_en_banda_borde": float((edit_mask & band).sum() / max(1, edit_mask.sum())),
        "mae_sin_tratar": float(np.abs(marked[true_mask].astype(float) - clean[true_mask]).mean()),
    }
    rows = []
    for method in METHODS:
        treated = inpaint(marked, edit_mask, method, rng)
        r = dict(base, method=method)
        r["mae_tratado_cruz"] = float(np.abs(treated[true_mask].astype(float) - clean[true_mask]).mean())
        r["mae_tratado_editado"] = float(np.abs(treated[edit_mask].astype(float) - clean[edit_mask]).mean())
        r["fuera_mascara_intacto"] = bool((treated[~edit_mask] == marked[~edit_mask]).all())
        r["textura_tratado"] = texture_ratio(treated, edit_mask)
        r["textura_original"] = texture_ratio(clean, edit_mask)
        if plc is not None:
            placebo_img = inpaint(clean, plc, method, rng)
            r["mae_placebo"] = float(np.abs(placebo_img[plc].astype(float) - clean[plc]).mean())
            r["textura_placebo"] = texture_ratio(placebo_img, plc)
        rows.append(r)
    return rows, marked, edit_mask


def main() -> None:
    root = busbra_io.default_busbra_root()
    df = exclude_holdout_patients(load_labeled_metadata())
    pool = df[df["cruces"] == "no"].reset_index(drop=True)
    rng = np.random.default_rng(SEED)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, examples = [], []
    for _, row in pool.iterrows():
        result = run_one(row, root, rng)
        if not result:
            continue
        r, marked, edit_mask = result
        rows.extend(r)
        if len(examples) < 6 and r[0]["intensidad"] == ("tenue" if len(examples) % 2 else "brillante"):
            examples.append((row["ID"], marked, edit_mask))
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "results.csv", index=False)

    assert res["fuera_mascara_intacto"].all(), "Un método ha cambiado píxeles fuera de la máscara"
    per_image = res.drop_duplicates("ID")
    print(f"Imágenes: {len(per_image)} | cruces insertadas: {per_image['n_cross'].sum()}")
    print(f"Cobertura de la máscara semilla sobre la cruz real: mediana {per_image['mask_recall'].median():.1%}, "
          f"p10 {per_image['mask_recall'].quantile(0.1):.1%}; plantilla de respaldo en "
          f"{(per_image['plantilla_fallback'] > 0).mean():.1%} de imágenes")
    print(per_image.groupby("intensidad")["mask_recall"].describe()[["count", "mean", "min", "50%"]])
    summary = res.groupby("method").agg(
        mae_sin_tratar=("mae_sin_tratar", "median"),
        mae_tratado_cruz=("mae_tratado_cruz", "median"),
        mae_placebo=("mae_placebo", "median"),
        textura_tratado=("textura_tratado", "median"),
        textura_placebo=("textura_placebo", "median"),
        textura_original=("textura_original", "median"),
    )
    summary.to_csv(OUT_DIR / "summary_by_method.csv")
    print("\n=== Mediana por método (MAE en niveles de gris; textura = std residuo región/anillo) ===")
    print(summary.round(3).to_string())
    by_int = res.groupby(["method", "intensidad"])[["mae_tratado_cruz", "mae_placebo"]].median().unstack()
    print("\n", by_int.round(2).to_string())

    for image_id, marked, edit_mask in examples:
        clean = cv2.imread(str(root / "Images" / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
        panels = [clean, marked] + [inpaint(marked, edit_mask, m, np.random.default_rng(0)) for m in METHODS]
        ys, xs = np.nonzero(edit_mask)
        y0, y1 = max(0, ys.min() - 25), min(clean.shape[0], ys.max() + 25)
        x0, x1 = max(0, xs.min() - 25), min(clean.shape[1], xs.max() + 25)
        crops = [cv2.resize(p[y0:y1, x0:x1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST) for p in panels]
        sheet = np.hstack([cv2.copyMakeBorder(c, 18, 0, 0, 4, cv2.BORDER_CONSTANT, value=255) for c in crops])
        for i, name in enumerate(["limpia", "con cruz", *METHODS]):
            cv2.putText(sheet, name, (i * (crops[0].shape[1] + 4) + 3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 0, 1)
        cv2.imwrite(str(OUT_DIR / f"ejemplo_{image_id}.png"), sheet)


if __name__ == "__main__":
    main()
