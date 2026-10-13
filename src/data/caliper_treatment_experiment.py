"""Experimento aprobado (ver conversacion del 2026-10-13): compara, SIN
entrenar modelos, el contraste de las marcas candidatas (cruces de
calibre/texto/logo) frente a la lesion y al tejido de fondo, antes y
despues de aplicar el preprocesado de Diptho et al. (bus_preprocessing.py),
sobre una muestra estratificada por la distancia marca-mascara ya calculada
en marker_mask_correlation.py.

La mascara NUNCA se usa para modificar pixeles (el preprocesado se aplica a
la imagen completa, igual que en el paper). Solo se usa despues, para
definir las regiones de analisis (lesion, entorno de la marca, fondo).

Advertencia de alcance: esto mide intensidad y contraste, no si un modelo
entrenado deja de usar la marca como atajo. Ver discusion en el README.
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import busbra_io
from .bus_preprocessing import preprocess
from .marker_mask_correlation import BRIGHTNESS_THRESHOLD

SEED = 20261013
N_PER_STRATUM = 12
RING_MARGIN = 15
MIN_RING_WINDOW = 21
N_BACKGROUND_PATCHES = 8
BACKGROUND_PATCH_SIZE = 15
BLOB_AREA_RANGE = (5, 400)

STRATUM_BOUNDS = [
    ("A_sobre_contorno", 0, 2),
    ("B_proximas", 2, 10),
    ("C_alejadas", 10, 30),
]

OUTPUT_DIR_NAME = "caliper_treatment_experiment"


# ---------------------------------------------------------------------------
# Seleccion de la muestra estratificada
# ---------------------------------------------------------------------------

def select_stratified_sample(root: Path | None = None) -> pd.DataFrame:
    root = root or busbra_io.default_busbra_root()
    bus_data = busbra_io.read_bus_data(root)
    distances = pd.read_csv(
        busbra_io.REPO_ROOT / "reports" / "data_audit" / "bus_bra_marker_mask_distance.csv"
    )

    closest = distances.loc[distances.groupby("ID")["distance_to_mask_px"].idxmin()].set_index("ID")
    pathology_by_id = bus_data.set_index("ID")["Pathology"]

    rng = random.Random(SEED)
    rows = []

    for stratum_name, lo, hi in STRATUM_BOUNDS:
        candidates = closest[(closest["distance_to_mask_px"] > lo) & (closest["distance_to_mask_px"] <= hi)]
        for pathology in ("benign", "malignant"):
            ids = [i for i in candidates.index if pathology_by_id.get(i) == pathology]
            chosen = rng.sample(ids, N_PER_STRATUM // 2)
            for image_id in chosen:
                rows.append(
                    {
                        "stratum": stratum_name,
                        "ID": image_id,
                        "Pathology": pathology,
                        "blob_x": candidates.loc[image_id, "blob_x"],
                        "blob_y": candidates.loc[image_id, "blob_y"],
                        "distance_to_mask_px": candidates.loc[image_id, "distance_to_mask_px"],
                    }
                )

    ids_without_blobs = sorted(set(bus_data["ID"]) - set(closest.index))
    for pathology in ("benign", "malignant"):
        ids = [i for i in ids_without_blobs if pathology_by_id.get(i) == pathology]
        chosen = rng.sample(ids, N_PER_STRATUM // 2)
        for image_id in chosen:
            rows.append(
                {
                    "stratum": "D_sin_marca",
                    "ID": image_id,
                    "Pathology": pathology,
                    "blob_x": np.nan,
                    "blob_y": np.nan,
                    "distance_to_mask_px": np.nan,
                }
            )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Regiones de analisis
# ---------------------------------------------------------------------------

def _square_mask(shape: tuple[int, int], cx: float, cy: float, side: int) -> np.ndarray:
    height, width = shape
    mask = np.zeros(shape, dtype=bool)
    half = side // 2
    x0, x1 = max(0, int(round(cx - half))), min(width, int(round(cx + half + 1)))
    y0, y1 = max(0, int(round(cy - half))), min(height, int(round(cy + half + 1)))
    mask[y0:y1, x0:x1] = True
    return mask


def detect_blob_component_mask(
    image: np.ndarray, cx: float, cy: float, area_range: tuple[int, int] = BLOB_AREA_RANGE
) -> np.ndarray | None:
    """Mascara booleana EXACTA (no una ventana generica) de la componente
    conexa brillante mas cercana a (cx, cy), calculada sobre `image` tal
    cual (sin reprocesar). Evita diluir el brillo real de la marca al
    promediar sobre una ventana que contiene sobre todo tejido vecino."""
    _, binary = cv2.threshold(image, BRIGHTNESS_THRESHOLD, 255, cv2.THRESH_BINARY)
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary.astype(np.uint8), connectivity=8
    )
    best_label, best_dist = None, None
    for label in range(1, n_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if not (area_range[0] <= area <= area_range[1]):
            continue
        lx, ly = centroids[label]
        dist = (lx - cx) ** 2 + (ly - cy) ** 2
        if best_dist is None or dist < best_dist:
            best_dist, best_label = dist, label
    if best_label is None:
        return None
    return labels == best_label


def build_regions(
    image_shape: tuple[int, int],
    lesion_mask: np.ndarray,
    mark_mask: np.ndarray | None,
    rng: random.Random,
) -> dict[str, np.ndarray]:
    """Devuelve mascaras booleanas para 'mark' (pixeles exactos de la marca,
    no una ventana generica), 'ring' (entorno inmediato sin lesion) y
    'background' (parches aleatorios fuera de lesion y de la marca)."""
    regions: dict[str, np.ndarray] = {}
    occupied = lesion_mask.copy()

    if mark_mask is not None and np.any(mark_mask):
        ys, xs = np.nonzero(mark_mask)
        cx, cy = float(xs.mean()), float(ys.mean())
        side = max(MIN_RING_WINDOW, int(xs.max() - xs.min()), int(ys.max() - ys.min())) + 2 * RING_MARGIN
        ring_outer = _square_mask(image_shape, cx, cy, side)
        ring = ring_outer & ~mark_mask & ~lesion_mask
        regions["mark"] = mark_mask
        regions["ring"] = ring
        occupied = occupied | ring_outer

    background = np.zeros(image_shape, dtype=bool)
    height, width = image_shape
    attempts = 0
    collected = 0
    while collected < N_BACKGROUND_PATCHES and attempts < 300:
        attempts += 1
        x = rng.randint(0, max(0, width - BACKGROUND_PATCH_SIZE))
        y = rng.randint(0, max(0, height - BACKGROUND_PATCH_SIZE))
        patch = np.zeros(image_shape, dtype=bool)
        patch[y : y + BACKGROUND_PATCH_SIZE, x : x + BACKGROUND_PATCH_SIZE] = True
        if np.any(patch & occupied):
            continue
        background |= patch
        collected += 1
    regions["background"] = background
    regions["lesion"] = lesion_mask
    return regions


# ---------------------------------------------------------------------------
# Metricas
# ---------------------------------------------------------------------------

def region_intensity_stats(image: np.ndarray, region: np.ndarray) -> dict[str, float]:
    values = image[region]
    if values.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "n_pixels": 0}
    return {"mean": float(values.mean()), "std": float(values.std()), "n_pixels": int(values.size)}


def region_sharpness(laplacian: np.ndarray, region: np.ndarray) -> float:
    values = laplacian[region]
    return float(values.var()) if values.size else float("nan")


def compute_condition_metrics(image: np.ndarray, regions: dict[str, np.ndarray]) -> dict:
    laplacian = cv2.Laplacian(image, cv2.CV_64F)
    metrics: dict = {}
    for name in ("mark", "ring", "lesion", "background"):
        region = regions.get(name)
        stats = region_intensity_stats(image, region) if region is not None else {
            "mean": float("nan"), "std": float("nan"), "n_pixels": 0
        }
        metrics[f"{name}_mean"] = stats["mean"]
        metrics[f"{name}_std"] = stats["std"]
        metrics[f"{name}_n_pixels"] = stats["n_pixels"]
        if region is not None:
            metrics[f"{name}_sharpness"] = region_sharpness(laplacian, region)
        else:
            metrics[f"{name}_sharpness"] = float("nan")

    if "mark" in regions:
        metrics["mark_vs_ring_contrast"] = metrics["mark_mean"] - metrics["ring_mean"]
    metrics["lesion_vs_background_contrast"] = metrics["lesion_mean"] - metrics["background_mean"]
    return metrics


# ---------------------------------------------------------------------------
# Orquestacion por imagen
# ---------------------------------------------------------------------------

def analyze_image(row: pd.Series, root: Path, rng: random.Random) -> dict:
    image_id = row["ID"]
    image = cv2.imread(str(root / "Images" / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
    mask_name = "mask_" + image_id[len("bus_"):] + ".png"
    mask = cv2.imread(str(root / "Masks" / mask_name), cv2.IMREAD_GRAYSCALE)
    lesion_mask = mask > 0

    processed = preprocess(image)

    # La mascara de la marca se detecta UNA SOLA VEZ sobre la imagen
    # original (valores de adquisicion reales) y se reutiliza igual para
    # medir la imagen procesada: evita el problema de re-detectar marcas
    # con un umbral relativo sobre una imagen ya renormalizada, que es
    # circular (el recorte de percentiles fuerza por construccion a que al
    # menos el 1% de los pixeles de CUALQUIER imagen procesada alcance 255).
    mark_mask = None
    if not pd.isna(row["blob_x"]):
        mark_mask = detect_blob_component_mask(image, row["blob_x"], row["blob_y"])

    regions = build_regions(image.shape, lesion_mask, mark_mask, rng)

    before = compute_condition_metrics(image, regions)
    after = compute_condition_metrics(processed, regions)

    result = {"ID": image_id, "stratum": row["stratum"], "Pathology": row["Pathology"]}
    for key, value in before.items():
        result[f"before_{key}"] = value
    for key, value in after.items():
        result[f"after_{key}"] = value

    if "mark" in regions:
        before_contrast = before["mark_vs_ring_contrast"]
        after_contrast = after["mark_vs_ring_contrast"]
        if not np.isnan(before_contrast) and before_contrast != 0:
            result["mark_contrast_reduction_pct"] = (
                (before_contrast - after_contrast) / abs(before_contrast) * 100.0
            )
        else:
            result["mark_contrast_reduction_pct"] = float("nan")

        # Chequeo NO circular: mismos pixeles de marca, ¿siguen saturados
        # (>=250) en la imagen procesada?
        mark_values_after = processed[regions["mark"]]
        result["frac_mark_pixels_still_saturated"] = float(np.mean(mark_values_after >= 250))
    else:
        result["mark_contrast_reduction_pct"] = float("nan")
        result["frac_mark_pixels_still_saturated"] = float("nan")

    return result


# ---------------------------------------------------------------------------
# Visualizaciones
# ---------------------------------------------------------------------------

def render_panel(row: pd.Series, root: Path, output_dir: Path) -> Path:
    image_id = row["ID"]
    image = cv2.imread(str(root / "Images" / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
    mask_name = "mask_" + image_id[len("bus_"):] + ".png"
    mask = cv2.imread(str(root / "Masks" / mask_name), cv2.IMREAD_GRAYSCALE)
    processed = preprocess(image)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    def _annotated(img: np.ndarray) -> np.ndarray:
        canvas = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(canvas, contours, -1, (0, 200, 0), 1)
        if not pd.isna(row["blob_x"]):
            cv2.circle(canvas, (int(round(row["blob_x"])), int(round(row["blob_y"]))), 4, (0, 0, 255), 1)
        return canvas

    before_canvas = _annotated(image)
    after_canvas = _annotated(processed)
    panel = np.hstack([before_canvas, np.full((before_canvas.shape[0], 4, 3), 255, dtype=np.uint8), after_canvas])

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{image_id}_before_after.png"
    cv2.imwrite(str(output_path), panel)
    return output_path


def render_mark_histogram(row: pd.Series, root: Path, output_dir: Path) -> Path | None:
    if pd.isna(row["blob_x"]):
        return None
    image_id = row["ID"]
    image = cv2.imread(str(root / "Images" / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
    processed = preprocess(image)
    mark = detect_blob_component_mask(image, row["blob_x"], row["blob_y"])
    if mark is None:
        return None

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.hist(image[mark], bins=32, alpha=0.5, label="original", color="tab:blue")
    ax.hist(processed[mark], bins=32, alpha=0.5, label="preprocesada", color="tab:orange")
    ax.set_xlabel("Intensidad")
    ax.set_ylabel("Nº de píxeles")
    ax.set_title(f"{image_id} — píxeles exactos de la marca")
    ax.legend()
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{image_id}_mark_histogram.png"
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path


def render_line_profile(row: pd.Series, root: Path, output_dir: Path) -> Path | None:
    if pd.isna(row["blob_x"]):
        return None
    image_id = row["ID"]
    image = cv2.imread(str(root / "Images" / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
    mask_name = "mask_" + image_id[len("bus_"):] + ".png"
    mask = cv2.imread(str(root / "Masks" / mask_name), cv2.IMREAD_GRAYSCALE)
    processed = preprocess(image)

    ys, xs = np.nonzero(mask)
    lesion_cx, lesion_cy = (float(xs.mean()), float(ys.mean())) if len(xs) else (row["blob_x"], row["blob_y"])

    n_points = 60
    t = np.linspace(0, 1, n_points)
    line_x = np.clip((row["blob_x"] + t * (lesion_cx - row["blob_x"])).round().astype(int), 0, image.shape[1] - 1)
    line_y = np.clip((row["blob_y"] + t * (lesion_cy - row["blob_y"])).round().astype(int), 0, image.shape[0] - 1)

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.plot(t, image[line_y, line_x], label="original", color="tab:blue")
    ax.plot(t, processed[line_y, line_x], label="preprocesada", color="tab:orange")
    ax.set_xlabel("posición relativa (marca -> centroide de la lesión)")
    ax.set_ylabel("Intensidad")
    ax.set_title(f"{image_id} — perfil de intensidad")
    ax.legend()
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{image_id}_line_profile.png"
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path


def render_contrast_reduction_boxplot(metrics: pd.DataFrame, output_dir: Path) -> Path:
    subset = metrics.dropna(subset=["mark_contrast_reduction_pct"])
    fig, ax = plt.subplots(figsize=(6, 4))
    order = ["A_sobre_contorno", "B_proximas", "C_alejadas"]
    data = [subset.loc[subset["stratum"] == s, "mark_contrast_reduction_pct"] for s in order]
    ax.boxplot(data, tick_labels=order)
    ax.axhline(0, color="gray", linewidth=0.8)
    ax.set_ylabel("% de reducción del contraste marca-vs-entorno")
    ax.set_title("Efecto del preprocesado por estrato")
    fig.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "contrast_reduction_by_stratum.png"
    fig.savefig(output_path, dpi=120)
    plt.close(fig)
    return output_path


def render_contact_sheet(sample: pd.DataFrame, root: Path, output_dir: Path) -> list[Path]:
    """Una hoja de contacto por estrato con los pares antes/despues."""
    thumb = 140
    paths = []
    for stratum, group in sample.groupby("stratum"):
        rows_per_sheet = len(group)
        sheet = np.full((rows_per_sheet * (thumb + 16), thumb * 2 + 8, 3), 255, dtype=np.uint8)
        for i, (_, row) in enumerate(group.iterrows()):
            image_id = row["ID"]
            image = cv2.imread(str(root / "Images" / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
            processed = preprocess(image)
            before_thumb = cv2.resize(image, (thumb, thumb), interpolation=cv2.INTER_AREA)
            after_thumb = cv2.resize(processed, (thumb, thumb), interpolation=cv2.INTER_AREA)
            y = i * (thumb + 16)
            sheet[y : y + thumb, 0:thumb] = cv2.cvtColor(before_thumb, cv2.COLOR_GRAY2BGR)
            sheet[y : y + thumb, thumb + 8 : thumb * 2 + 8] = cv2.cvtColor(after_thumb, cv2.COLOR_GRAY2BGR)
            cv2.putText(
                sheet, image_id, (2, y + thumb + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1, cv2.LINE_AA
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"contact_sheet_{stratum}.png"
        cv2.imwrite(str(output_path), sheet)
        paths.append(output_path)
    return paths


# ---------------------------------------------------------------------------
# Plantilla de revision humana
# ---------------------------------------------------------------------------

REVIEW_QUESTIONS = [
    "marca_sigue_visible",  # si / parcial / no
    "contorno_lesion_distincion",  # igual / mejor / peor
    "artefacto_nuevo_introducido",  # si / no
    "marca_y_lesion_mas_dificiles_de_distinguir",  # si / no
]


def build_review_template(sample: pd.DataFrame) -> pd.DataFrame:
    template = sample[["stratum", "ID", "Pathology", "distance_to_mask_px"]].copy()
    for question in REVIEW_QUESTIONS:
        template[question] = ""
    template["revisado_por"] = ""
    return template


# ---------------------------------------------------------------------------
# Orquestador principal
# ---------------------------------------------------------------------------

def main() -> None:
    root = busbra_io.default_busbra_root()
    output_dir = busbra_io.REPO_ROOT / "reports" / "data_audit" / OUTPUT_DIR_NAME
    output_dir.mkdir(parents=True, exist_ok=True)

    sample = select_stratified_sample(root)
    sample.to_csv(output_dir / "sample.csv", index=False)

    rng = random.Random(SEED)
    metric_rows = [analyze_image(row, root, rng) for _, row in sample.iterrows()]
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(output_dir / "metrics.csv", index=False)

    panels_dir = output_dir / "panels"
    hist_dir = output_dir / "histograms"
    profiles_dir = output_dir / "line_profiles"
    for _, row in sample.iterrows():
        render_panel(row, root, panels_dir)
        render_mark_histogram(row, root, hist_dir)
        render_line_profile(row, root, profiles_dir)

    render_contrast_reduction_boxplot(metrics, output_dir)
    render_contact_sheet(sample, root, output_dir / "contact_sheets")

    review_template = build_review_template(sample)
    review_template.to_csv(output_dir / "human_review_template.csv", index=False)

    print(f"Muestra: {len(sample)} imágenes -> {output_dir / 'sample.csv'}")
    print(f"Métricas -> {output_dir / 'metrics.csv'}")
    with_mark = metrics.dropna(subset=["mark_contrast_reduction_pct"])
    print(with_mark.groupby("stratum")["mark_contrast_reduction_pct"].describe())
    print()
    print(with_mark.groupby("stratum")["frac_mark_pixels_still_saturated"].describe())
    print(f"Plantilla de revisión humana -> {output_dir / 'human_review_template.csv'}")


if __name__ == "__main__":
    main()
