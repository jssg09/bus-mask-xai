"""Diagnostico exploratorio: las marcas brillantes detectadas por
``marker_mask_correlation`` (cruces de calibre/texto/logo candidatos), se
distribuyen de forma distinta entre imagenes benignas y malignas?

Esto importa para el riesgo de atajo de aprendizaje: si las marcas
estuvieran fuertemente sesgadas hacia una sola clase, un clasificador
benigno/maligno podria aprender a usar la PRESENCIA de la marca (en vez
de la lesion en si) como atajo para predecir la clase. Si la distribucion
es parecida entre clases, ese atajo concreto de clasificacion no existe
(aunque el riesgo de atajo de LOCALIZACION, ya cuantificado en
``marker_mask_correlation``, sigue siendo independiente de este analisis).

No se modifica ninguna imagen ni etiqueta; es solo lectura y cruce de
tablas ya calculadas.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import busbra_io

CLOSE_DISTANCE_PX = 5


def chi2_1dof(crosstab: pd.DataFrame) -> float:
    """Chi-cuadrado de independencia para una tabla 2x2, sin depender de scipy."""
    observed = crosstab.to_numpy(dtype=float)
    row_totals = observed.sum(axis=1, keepdims=True)
    col_totals = observed.sum(axis=0, keepdims=True)
    expected = row_totals @ col_totals / observed.sum()
    return float(((observed - expected) ** 2 / expected).sum())


def build_bias_table(root: Path | None = None) -> pd.DataFrame:
    root = root or busbra_io.default_busbra_root()
    bus_data = busbra_io.read_bus_data(root)
    bus_data = bus_data.assign(Pathology=bus_data["Pathology"].str.strip())

    blobs_path = busbra_io.REPO_ROOT / "reports" / "data_audit" / "bus_bra_marker_mask_distance.csv"
    blobs = pd.read_csv(blobs_path)
    per_image_min = blobs.groupby("ID")["distance_to_mask_px"].min()

    merged = bus_data.set_index("ID").join(per_image_min.rename("min_dist_px"), how="left")
    merged["has_blob"] = merged["min_dist_px"].notna()
    merged[f"close_{CLOSE_DISTANCE_PX}px"] = merged["min_dist_px"] <= CLOSE_DISTANCE_PX
    merged["inside_mask"] = merged["min_dist_px"] == 0

    summary = merged.groupby("Pathology").agg(
        n_images=("has_blob", "size"),
        pct_with_blob=("has_blob", "mean"),
        pct_close_5px=(f"close_{CLOSE_DISTANCE_PX}px", "mean"),
        pct_inside_mask=("inside_mask", "mean"),
    )
    return summary, merged


def main() -> None:
    summary, merged = build_bias_table()

    output_dir = busbra_io.REPO_ROOT / "reports" / "data_audit"
    output_path = output_dir / "marker_pathology_bias.csv"
    summary.to_csv(output_path)

    print("Resumen por Pathology (fraccion sobre TODAS las imagenes de esa clase):")
    print(summary)
    print()

    for metric, label in [
        ("has_blob", "con >=1 blob candidato"),
        (f"close_{CLOSE_DISTANCE_PX}px", f"con blob a <= {CLOSE_DISTANCE_PX}px de la mascara"),
        ("inside_mask", "con blob literalmente DENTRO de la mascara"),
    ]:
        crosstab = pd.crosstab(merged["Pathology"], merged[metric])
        chi2 = chi2_1dof(crosstab)
        print(f"Tabla de contingencia ({label}):")
        print(crosstab)
        print(f"chi2 (1 g.l.) = {chi2:.3f}")
        print()

    print(f"-> {output_path}")


if __name__ == "__main__":
    main()
