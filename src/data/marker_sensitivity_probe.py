"""Tarea 3 del encargo del usuario (2026-10-14): evaluacion de sensibilidad.

Entrena un clasificador de sondeo (NO es el modelo final de Q1/Q2, que
sigue pendiente de protocolo D01-D07) sobre caracteristicas clasicas de
CONTENIDO DE IMAGEN (intensidad, textura GLCM, bordes, forma/contraste de
la lesion vs fondo) para predecir Pathology, con particion por paciente.
Despues compara sus predicciones ANTES y DESPUES de dos intervenciones
controladas sobre el conjunto de test:

  (1) "marca eliminada": inpainting restringido a la mascara EXACTA de
      cada componente conexa brillante candidata de la imagen (nunca una
      ventana generica).
  (2) "placebo": inpainting de un parche aleatorio del MISMO area total,
      en tejido de fondo lejos de la lesion y de las marcas reales.

El placebo es la precaucion que pidio el usuario: aislar el efecto
especifico de quitar la marca del efecto generico de "editar pixeles
cualquiera cambia la prediccion". Se compara con un test de Wilcoxon
pareado (marca vs original, placebo vs original, marca vs placebo).

Alcance: esto es un sondeo diagnostico con caracteristicas clasicas
(sin red neuronal), precisamente para no comprometer el protocolo de
entrenamiento todavia pendiente de aprobacion. Un resultado positivo aqui
(sensibilidad real a las marcas) es evidencia suficiente de riesgo; un
resultado negativo NO prueba que una CNN entrenada end-to-end se comporte
igual, solo que este sondeo concreto no lo detecta.
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import stats
from skimage.feature import graycomatrix, graycoprops
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from . import busbra_io
from .marker_mask_correlation import BRIGHTNESS_THRESHOLD

SEED = 20261014
TEST_SIZE = 0.3
BLOB_AREA_RANGE = (5, 400)
GLCM_SIZE = 128
GLCM_LEVELS = 32
INPAINT_RADIUS = 3
DILATE_PX = 1
MIN_PLACEBO_MARGIN_FROM_LESION = 15


# ---------------------------------------------------------------------------
# Deteccion de marcas (reutiliza el mismo umbral/area que el resto del repo)
# ---------------------------------------------------------------------------

def detect_all_blob_masks(image: np.ndarray) -> list[np.ndarray]:
    _, binary = cv2.threshold(image, BRIGHTNESS_THRESHOLD, 255, cv2.THRESH_BINARY)
    n_labels, labels, stats_, _centroids = cv2.connectedComponentsWithStats(
        binary.astype(np.uint8), connectivity=8
    )
    masks = []
    for label in range(1, n_labels):
        area = stats_[label, cv2.CC_STAT_AREA]
        if BLOB_AREA_RANGE[0] <= area <= BLOB_AREA_RANGE[1]:
            masks.append(labels == label)
    return masks


def union_mask(masks: list[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    if not masks:
        return np.zeros(shape, dtype=bool)
    combined = np.zeros(shape, dtype=bool)
    for m in masks:
        combined |= m
    return combined


# ---------------------------------------------------------------------------
# Caracteristicas clasicas de imagen (NO de marca: textura/intensidad/forma)
# ---------------------------------------------------------------------------

def extract_image_features(image: np.ndarray, mask: np.ndarray) -> dict:
    flat = image.ravel().astype(np.float32)
    percentiles = np.percentile(flat, [50, 90, 95, 99])

    small = cv2.resize(image, (GLCM_SIZE, GLCM_SIZE), interpolation=cv2.INTER_AREA)
    quantized = (small.astype(np.float32) / 256.0 * GLCM_LEVELS).astype(np.uint8)
    glcm = graycomatrix(
        quantized, distances=[1, 2], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=GLCM_LEVELS, symmetric=True, normed=True,
    )
    contrast = graycoprops(glcm, "contrast").mean()
    homogeneity = graycoprops(glcm, "homogeneity").mean()
    energy = graycoprops(glcm, "energy").mean()
    correlation = graycoprops(glcm, "correlation").mean()

    edges = cv2.Canny(image, 50, 150)
    edge_density = float((edges > 0).mean())

    mask_bool = mask > 0
    lesion_area = int(mask_bool.sum())
    area_ratio = lesion_area / mask_bool.size
    ys, xs = np.where(mask_bool)
    if len(xs) > 0:
        bbox_w = xs.max() - xs.min() + 1
        bbox_h = ys.max() - ys.min() + 1
        aspect_ratio = bbox_h / bbox_w
        contours, _ = cv2.findContours(mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perimeter = cv2.arcLength(contours[0], True) if contours else 0.0
        compactness = (perimeter ** 2) / (4 * np.pi * lesion_area) if lesion_area > 0 else 0.0
        lesion_mean = float(image[mask_bool].mean())
        background_mean = float(image[~mask_bool].mean())
    else:
        aspect_ratio = 1.0
        compactness = 0.0
        lesion_mean = background_mean = float(image.mean())

    return {
        "intensity_mean": float(flat.mean()),
        "intensity_std": float(flat.std()),
        "p50": float(percentiles[0]),
        "p90": float(percentiles[1]),
        "p95": float(percentiles[2]),
        "p99": float(percentiles[3]),
        "glcm_contrast": float(contrast),
        "glcm_homogeneity": float(homogeneity),
        "glcm_energy": float(energy),
        "glcm_correlation": float(correlation),
        "edge_density": edge_density,
        "lesion_area_ratio": float(area_ratio),
        "lesion_aspect_ratio": float(aspect_ratio),
        "lesion_compactness": float(compactness),
        "lesion_bg_contrast": lesion_mean - background_mean,
    }


FEATURE_NAMES = [
    "intensity_mean", "intensity_std", "p50", "p90", "p95", "p99",
    "glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation",
    "edge_density", "lesion_area_ratio", "lesion_aspect_ratio",
    "lesion_compactness", "lesion_bg_contrast",
]


# ---------------------------------------------------------------------------
# Intervenciones controladas
# ---------------------------------------------------------------------------

def inpaint_region(image: np.ndarray, region_mask: np.ndarray) -> np.ndarray:
    kernel = np.ones((3, 3), np.uint8)
    dilated = cv2.dilate(region_mask.astype(np.uint8) * 255, kernel, iterations=DILATE_PX)
    return cv2.inpaint(image, dilated, INPAINT_RADIUS, cv2.INPAINT_TELEA)


def placebo_mask(shape: tuple[int, int], area_px: int, lesion_mask: np.ndarray, real_mark_mask: np.ndarray,
                  rng: random.Random) -> np.ndarray:
    """Parche cuadrado del mismo area total, en tejido de fondo lejos de la
    lesion real Y de las marcas reales (para no reintroducir el mismo efecto
    por casualidad)."""
    height, width = shape
    side = max(3, int(round(np.sqrt(area_px))))
    forbidden = cv2.dilate(
        (lesion_mask > 0).astype(np.uint8) | real_mark_mask.astype(np.uint8),
        np.ones((MIN_PLACEBO_MARGIN_FROM_LESION, MIN_PLACEBO_MARGIN_FROM_LESION), np.uint8),
    ).astype(bool)
    for _ in range(200):
        x0 = rng.randint(0, max(0, width - side - 1))
        y0 = rng.randint(0, max(0, height - side - 1))
        candidate = np.zeros(shape, dtype=bool)
        candidate[y0:y0 + side, x0:x0 + side] = True
        if not (candidate & forbidden).any():
            return candidate
    return np.zeros(shape, dtype=bool)  # no se encontro hueco libre; placebo nulo (se descarta la fila despues)


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------

def build_dataset(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    bus_data = busbra_io.read_bus_data(root)
    bus_data = bus_data.assign(Pathology=bus_data["Pathology"].str.strip())

    feature_rows = []
    blob_info_rows = []
    for _, row in bus_data.iterrows():
        image_id = row["ID"]
        image = cv2.imread(str(root / "Images" / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
        mask_name = "mask_" + image_id[len("bus_"):] + ".png"
        mask = cv2.imread(str(root / "Masks" / mask_name), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            continue
        feats = extract_image_features(image, mask)
        feats["ID"] = image_id
        feature_rows.append(feats)

        blob_masks = detect_all_blob_masks(image)
        n_blob_px = int(union_mask(blob_masks, image.shape).sum())
        blob_info_rows.append({"ID": image_id, "n_blobs": len(blob_masks), "n_blob_px": n_blob_px})

    features = pd.DataFrame(feature_rows).set_index("ID")
    blob_info = pd.DataFrame(blob_info_rows).set_index("ID")
    merged = bus_data.set_index("ID").join(features).join(blob_info)
    merged["y"] = (merged["Pathology"] == "malignant").astype(int)
    return merged, bus_data


def train_probe_classifier(merged: pd.DataFrame):
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    train_idx, test_idx = next(splitter.split(merged, merged["y"], groups=merged["Case"]))

    X = merged[FEATURE_NAMES].to_numpy()
    y = merged["y"].to_numpy()
    scaler = StandardScaler().fit(X[train_idx])
    X_train, X_test = scaler.transform(X[train_idx]), scaler.transform(X[test_idx])

    model = RandomForestClassifier(n_estimators=300, max_depth=6, random_state=SEED, n_jobs=-1)
    model.fit(X_train, y[train_idx])
    proba_test = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y[test_idx], proba_test)
    print(f"AUC del clasificador de sondeo en test (paciente-separado, {TEST_SIZE:.0%} test): {auc:.4f}")
    print(f"  train: {len(train_idx)} imagenes / {merged.iloc[train_idx]['Case'].nunique()} pacientes")
    print(f"  test:  {len(test_idx)} imagenes / {merged.iloc[test_idx]['Case'].nunique()} pacientes")
    return train_idx, test_idx, scaler, model


def run_sensitivity_probe(root: Path, merged: pd.DataFrame, test_idx: np.ndarray, scaler, model, rng: random.Random):
    test_df = merged.iloc[test_idx]
    with_marks = test_df[test_df["n_blobs"] > 0]
    print(f"Imagenes de test con >=1 marca candidata (sujetas a intervencion): {len(with_marks)} de {len(test_df)}")

    rows = []
    for image_id, row in with_marks.iterrows():
        image = cv2.imread(str(root / "Images" / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(root / "Masks" / ("mask_" + image_id[len("bus_"):] + ".png")), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            continue

        blob_masks = detect_all_blob_masks(image)
        marks_union = union_mask(blob_masks, image.shape)
        n_mark_px = int(marks_union.sum())
        if n_mark_px == 0:
            continue

        image_marks_removed = inpaint_region(image, marks_union)

        placebo = placebo_mask(image.shape, n_mark_px, mask, marks_union, rng)
        if not placebo.any():
            continue
        image_placebo = inpaint_region(image, placebo)

        feats_original = extract_image_features(image, mask)
        feats_marks_removed = extract_image_features(image_marks_removed, mask)
        feats_placebo = extract_image_features(image_placebo, mask)

        def _proba(feats: dict) -> float:
            x = scaler.transform(pd.DataFrame([feats])[FEATURE_NAMES].to_numpy())
            return float(model.predict_proba(x)[0, 1])

        rows.append(
            {
                "ID": image_id,
                "Pathology": row["Pathology"],
                "proba_original": _proba(feats_original),
                "proba_marks_removed": _proba(feats_marks_removed),
                "proba_placebo": _proba(feats_placebo),
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    root = busbra_io.default_busbra_root()
    print("Extrayendo caracteristicas de imagen sobre las 1875 imagenes reales (puede tardar)...")
    merged, _bus_data = build_dataset(root)

    train_idx, test_idx, scaler, model = train_probe_classifier(merged)

    rng = random.Random(SEED)
    results = run_sensitivity_probe(root, merged, test_idx, scaler, model, rng)

    output_dir = busbra_io.REPO_ROOT / "reports" / "data_audit"
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "marker_sensitivity_probe.csv", index=False)

    results["delta_marks"] = results["proba_marks_removed"] - results["proba_original"]
    results["delta_placebo"] = results["proba_placebo"] - results["proba_original"]
    results["flip_marks"] = (results["proba_original"] >= 0.5) != (results["proba_marks_removed"] >= 0.5)
    results["flip_placebo"] = (results["proba_original"] >= 0.5) != (results["proba_placebo"] >= 0.5)

    n = len(results)
    print(f"\nImagenes con intervencion completa (marca + placebo validos): {n}")
    print(f"Delta probabilidad (quitar marca): media={results['delta_marks'].mean():+.4f}, "
          f"mediana={results['delta_marks'].median():+.4f}")
    print(f"Delta probabilidad (placebo):      media={results['delta_placebo'].mean():+.4f}, "
          f"mediana={results['delta_placebo'].median():+.4f}")
    print(f"Predicciones que cambian de clase al quitar la marca: {results['flip_marks'].sum()} ({results['flip_marks'].mean():.1%})")
    print(f"Predicciones que cambian de clase con el placebo:      {results['flip_placebo'].sum()} ({results['flip_placebo'].mean():.1%})")

    stat_m, p_m = stats.wilcoxon(results["delta_marks"])
    stat_p, p_p = stats.wilcoxon(results["delta_placebo"])
    stat_mp, p_mp = stats.wilcoxon(results["delta_marks"], results["delta_placebo"])
    print(f"\nWilcoxon delta_marks != 0:            W={stat_m:.1f}, p={p_m:.4f}")
    print(f"Wilcoxon delta_placebo != 0:           W={stat_p:.1f}, p={p_p:.4f}")
    print(f"Wilcoxon delta_marks != delta_placebo: W={stat_mp:.1f}, p={p_mp:.4f}")

    print(f"\n-> {output_dir / 'marker_sensitivity_probe.csv'}")


if __name__ == "__main__":
    main()
