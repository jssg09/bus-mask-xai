"""Tarea 1 del encargo del usuario (2026-10-14): caracterizar las marcas.

Cuantifica, sobre las 1875 imagenes reales de BUS-BRA:
  - que proporcion de imagenes contiene >=1 marca candidata (cruces de
    calibre/texto/logo, deteccion heuristica de marker_mask_correlation);
  - cuantas marcas por imagen, y si caen dentro o fuera del contorno de la
    lesion;
  - si la presencia/cantidad/posicion varia segun Pathology, Device o
    BIRADS, con un test de independencia chi-cuadrado (tablas de
    contingencia) y Kruskal-Wallis para conteos.

Limitacion heredada de marker_mask_correlation.py: el heuristico detecta
CUALQUIER componente conexa brillante y pequena (umbral de intensidad +
area), no distingue cruces de calibre de letras de texto o del logo del
fabricante. Los resultados de este modulo son sobre "marcas candidatas"
en ese sentido amplio, no sobre cruces de calibre verificadas una a una.

Solo lectura: no se modifica ninguna imagen ni etiqueta.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import busbra_io

INSIDE_DISTANCE_PX = 0
CLOSE_DISTANCE_PX = 5


def load_merged(root: Path | None = None) -> pd.DataFrame:
    root = root or busbra_io.default_busbra_root()
    bus_data = busbra_io.read_bus_data(root)
    bus_data = bus_data.assign(Pathology=bus_data["Pathology"].str.strip())

    blobs_path = busbra_io.REPO_ROOT / "reports" / "data_audit" / "bus_bra_marker_mask_distance.csv"
    blobs = pd.read_csv(blobs_path)

    per_image = blobs.groupby("ID").agg(
        n_blobs=("blob_area", "size"),
        min_dist_px=("distance_to_mask_px", "min"),
        n_inside=("distance_to_mask_px", lambda s: int((s == INSIDE_DISTANCE_PX).sum())),
    )
    merged = bus_data.set_index("ID").join(per_image, how="left")
    merged["n_blobs"] = merged["n_blobs"].fillna(0).astype(int)
    merged["n_inside"] = merged["n_inside"].fillna(0).astype(int)
    merged["has_blob"] = merged["n_blobs"] > 0
    merged["has_inside"] = merged["n_inside"] > 0
    merged["has_close"] = merged["min_dist_px"] <= CLOSE_DISTANCE_PX
    return merged


def chi2_table(merged: pd.DataFrame, group_col: str, value_col: str) -> tuple[pd.DataFrame, float, int, float]:
    """Tabla de contingencia group_col x value_col + chi2 de independencia (scipy)."""
    crosstab = pd.crosstab(merged[group_col], merged[value_col])
    chi2, p, dof, _expected = stats.chi2_contingency(crosstab)
    return crosstab, chi2, dof, p


def kruskal_n_blobs(merged: pd.DataFrame, group_col: str) -> tuple[float, float]:
    groups = [g["n_blobs"].to_numpy() for _, g in merged.groupby(group_col)]
    stat, p = stats.kruskal(*groups)
    return stat, p


def summarize_by(merged: pd.DataFrame, group_col: str) -> pd.DataFrame:
    return merged.groupby(group_col).agg(
        n_images=("has_blob", "size"),
        pct_with_blob=("has_blob", "mean"),
        mean_n_blobs=("n_blobs", "mean"),
        pct_close_5px=("has_close", "mean"),
        pct_with_blob_inside=("has_inside", "mean"),
        median_min_dist_px=("min_dist_px", "median"),
    )


def main() -> None:
    merged = load_merged()
    output_dir = busbra_io.REPO_ROOT / "reports" / "data_audit"
    output_dir.mkdir(parents=True, exist_ok=True)

    total = len(merged)
    n_with_blob = int(merged["has_blob"].sum())
    print(f"Imagenes totales: {total}")
    print(f"Con >=1 marca candidata: {n_with_blob} ({n_with_blob / total:.1%})")
    print(f"Con marca a <= {CLOSE_DISTANCE_PX}px de la mascara: {int(merged['has_close'].sum())} "
          f"({merged['has_close'].mean():.1%})")
    print(f"Con marca literalmente DENTRO de la mascara: {int(merged['has_inside'].sum())} "
          f"({merged['has_inside'].mean():.1%})")
    print(f"Marcas totales detectadas: {int(merged['n_blobs'].sum())}")
    print(
        "De las marcas DETECTADAS (no por imagen, por marca individual), "
        f"dentro vs fuera: {int(merged['n_inside'].sum())} dentro, "
        f"{int(merged['n_blobs'].sum()) - int(merged['n_inside'].sum())} fuera "
        f"({merged['n_inside'].sum() / merged['n_blobs'].sum():.1%} dentro)"
    )
    print()

    for group_col in ["Pathology", "Device", "BIRADS"]:
        print(f"=== Por {group_col} ===")
        summary = summarize_by(merged, group_col)
        print(summary)
        summary.to_csv(output_dir / f"marker_characterization_by_{group_col.lower()}.csv")

        _ct, chi2, dof, p = chi2_table(merged, group_col, "has_blob")
        print(f"chi2 independencia (has_blob x {group_col}): chi2={chi2:.3f}, dof={dof}, p={p:.4f}")
        _ct2, chi2b, dofb, pb = chi2_table(merged, group_col, "has_inside")
        print(f"chi2 independencia (has_inside x {group_col}): chi2={chi2b:.3f}, dof={dofb}, p={pb:.4f}")
        kstat, kp = kruskal_n_blobs(merged, group_col)
        print(f"Kruskal-Wallis (n_blobs x {group_col}): H={kstat:.3f}, p={kp:.4f}")
        print()

    print(f"-> CSVs en {output_dir}")


if __name__ == "__main__":
    main()
