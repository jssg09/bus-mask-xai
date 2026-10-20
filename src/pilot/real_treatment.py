"""Piloto 1B: tratamiento T de las cruces reales del piloto, a partir de los puntos
anotados por el usuario (`cross_points.json`, exportado desde anotar_cruces.html),
frente al placebo P (misma forma y área en tejido comparable sin símbolos).

Sin verdad anatómica: se mide lo que sí es medible sin ella —
- residuo: contraste remanente en la región editada (z respecto al speckle del anillo);
- firma de edición: textura (std del residuo) y salto de gradiente en el contorno
  editado, T frente a P y frente al original;
- exposición de la lesión: fracción editada dentro/en el borde de la lesión y posición
  de cada cruz (interior/borde/exterior). La máscara tumoral solo mide y estratifica.

El residuo y los artefactos visibles se revisan además a ciego (revisión visual).
Por defecto procesa solo la partición de desarrollo; `--split comprobacion` solo
después de congelar parámetros.
"""

from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
import pandas as pd

from src.data import busbra_io

from .cross_treatment import METHODS, inpaint, mark_mask_from_points, placebo_mask
from .labels import PILOT_DIR
from .sample import SAMPLE_CSV

SEED = 20261016
POINTS_JSON = PILOT_DIR / "cross_points.json"
OUT_DIR = PILOT_DIR / "real_treatment"
BORDER_BAND_PX = 3


def ring_of(mask: np.ndarray, width: int = 4) -> np.ndarray:
    return cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=width).astype(bool) & ~mask


def edit_signature(image: np.ndarray, region: np.ndarray) -> dict:
    background = cv2.medianBlur(image, 9).astype(np.float32)
    residual = image.astype(np.float32) - background
    ring = ring_of(region)
    ring_std = residual[ring].std() + 1e-6
    grad = cv2.magnitude(cv2.Sobel(image, cv2.CV_32F, 1, 0), cv2.Sobel(image, cv2.CV_32F, 0, 1))
    contour = region & ~cv2.erode(region.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return {
        "residuo_z_max": float(np.abs(residual[region]).max() / ring_std),
        "textura": float(residual[region].std() / ring_std),
        "gradiente_contorno": float(grad[contour].mean() / (grad[ring].mean() + 1e-6)),
    }


def position_of(x: float, y: float, lesion: np.ndarray, border_dist: np.ndarray) -> str:
    xi, yi = int(round(x)), int(round(y))
    if border_dist[yi, xi] <= BORDER_BAND_PX:
        return "borde"
    return "interior" if lesion[yi, xi] else "exterior"


def render_review(image: np.ndarray, edit_mask: np.ndarray, treated: dict[str, np.ndarray], path) -> None:
    """Recorte ampliado alrededor de la zona editada: original | contorno editado | cada método."""
    ys, xs = np.nonzero(edit_mask)
    y0, y1 = max(0, ys.min() - 30), min(image.shape[0], ys.max() + 31)
    x0, x1 = max(0, xs.min() - 30), min(image.shape[1], xs.max() + 31)
    outline = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    contours, _ = cv2.findContours(edit_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(outline, contours, -1, (0, 0, 255), 1)
    panels = [("original", cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)), ("zona editada", outline)]
    panels += [(m, cv2.cvtColor(t, cv2.COLOR_GRAY2BGR)) for m, t in treated.items()]
    tiles = []
    for name, p in panels:
        tile = cv2.resize(p[y0:y1, x0:x1], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST)
        tile = cv2.copyMakeBorder(tile, 18, 0, 0, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(tile, name, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        tiles.append(tile)
    cv2.imwrite(str(path), np.hstack(tiles))


def main(split: str) -> None:
    if not POINTS_JSON.exists():
        raise SystemExit(f"Falta {POINTS_JSON}: exporta las anotaciones desde anotar_cruces.html")
    annotations = json.loads(POINTS_JSON.read_text(encoding="utf-8"))
    sample = pd.read_csv(SAMPLE_CSV).query("split == @split")
    root = busbra_io.default_busbra_root()
    rng = np.random.default_rng(SEED)
    for method in METHODS:
        (OUT_DIR / split / method).mkdir(parents=True, exist_ok=True)

    image_rows, point_rows = [], []
    for _, row in sample.iterrows():
        ann = annotations.get(row["pilot_id"], {"points": [], "doubt": False, "seen": False})
        image = cv2.imread(str(root / "Images" / f"{row['ID']}.png"), cv2.IMREAD_GRAYSCALE)
        lesion = cv2.imread(str(root / "Masks" / ("mask_" + row["ID"][4:] + ".png")), cv2.IMREAD_GRAYSCALE) > 0
        edge = cv2.morphologyEx(lesion.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        border_dist = cv2.distanceTransform((edge == 0).astype(np.uint8), cv2.DIST_L2, 5)

        points = [(p["x"], p["y"]) for p in ann["points"]]
        for p in ann["points"]:
            point_rows.append({"pilot_id": row["pilot_id"], "Device": row["Device"], "Pathology": row["Pathology"],
                               "kind": p["kind"], "posicion": position_of(p["x"], p["y"], lesion, border_dist)})
        base = {"pilot_id": row["pilot_id"], "ID": row["ID"], "Device": row["Device"], "Pathology": row["Pathology"],
                "etiqueta_revision": row["cruces"], "n_puntos": len(points), "revisada": ann.get("seen", False),
                "dudosa": ann.get("doubt", False)}
        if not points:
            image_rows.append(base)
            continue

        edit_mask, n_fallback = mark_mask_from_points(image, points, kinds=[p["kind"] for p in ann["points"]])
        band = border_dist <= BORDER_BAND_PX
        plc = placebo_mask(image, edit_mask, forbidden=edit_mask, rng=rng, lesion=lesion)
        base.update({"plantilla_fallback": n_fallback, "edit_px": int(edit_mask.sum()),
                     "frac_edit_en_lesion": float((edit_mask & lesion).sum() / edit_mask.sum()),
                     "frac_edit_en_borde": float((edit_mask & band).sum() / edit_mask.sum())})
        base.update({f"orig_{k}": v for k, v in edit_signature(image, edit_mask).items()})
        treated_by_method = {}
        for method in METHODS:
            treated = inpaint(image, edit_mask, method, rng)
            assert (treated[~edit_mask] == image[~edit_mask]).all()
            treated_by_method[method] = treated
            cv2.imwrite(str(OUT_DIR / split / method / f"{row['pilot_id']}.png"), treated)
            r = dict(base, method=method)
            r.update({f"T_{k}": v for k, v in edit_signature(treated, edit_mask).items()})
            if plc is not None:
                r.update({f"P_{k}": v for k, v in edit_signature(inpaint(image, plc, method, rng), plc).items()})
            image_rows.append(r)
        cv2.imwrite(str(OUT_DIR / split / f"{row['pilot_id']}_mascara_grafica.png"), edit_mask.astype(np.uint8) * 255)
        if plc is not None:
            cv2.imwrite(str(OUT_DIR / split / f"{row['pilot_id']}_mascara_placebo.png"), plc.astype(np.uint8) * 255)
        render_review(image, edit_mask, treated_by_method, OUT_DIR / split / f"{row['pilot_id']}_revision.png")

    results = pd.DataFrame(image_rows)
    results.to_csv(OUT_DIR / f"results_{split}.csv", index=False)
    points_df = pd.DataFrame(point_rows)
    points_df.to_csv(OUT_DIR / f"points_{split}.csv", index=False)

    print("Concordancia revisión previa (Sí/No) vs puntos anotados:")
    print(pd.crosstab(results.drop_duplicates("pilot_id")["etiqueta_revision"],
                      results.drop_duplicates("pilot_id")["n_puntos"] > 0))
    if len(points_df):
        print(pd.crosstab([points_df["Device"], points_df["kind"]], points_df["posicion"]))
    treated = results.dropna(subset=["method"])
    cols = [c for c in treated.columns if c.startswith(("orig_", "T_", "P_"))]
    print(treated.groupby("method")[cols].median().round(2).T.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="desarrollo", choices=["desarrollo", "comprobacion"])
    main(parser.parse_args().split)
