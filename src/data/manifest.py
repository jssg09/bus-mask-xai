"""Construccion del manifiesto por imagen de BUS-BRA.

Separa explicitamente:
  - columnas ORIGINALES: vienen literalmente de bus_data.csv o de los csv
    de validacion cruzada publicados. Se devuelven con el nombre de columna
    de origen documentado aqui, nunca inventado.
  - columnas CALCULADAS (prefijo `calc_`): se obtienen abriendo cada imagen
    y mascara y midiendo propiedades reales (dimensiones, canales, tipo de
    dato, hash, valores de la mascara). Sirven para contrastar lo declarado
    contra lo real, no para sustituirlo.

Cualquier discrepancia entre lo declarado y lo calculado, o cualquier
archivo que falte o no se pueda leer, se registra como incidencia
(ver incidents.py) y NO interrumpe el resto del recorrido: la auditoria
debe terminar y mostrar todas las anomalias encontradas, no solo la primera.

La union con los folds de validacion cruzada (5-fold-cv.csv, 10-fold-cv.csv)
se deja como columnas `cv5_*` / `cv10_*` sin interpretar su significado: la
semantica exacta de las columnas `valid_i` no esta confirmada todavia contra
la publicacion original (ver memoria del proyecto) y no debe usarse para
construir particiones mientras siga pendiente.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd

from . import busbra_io
from .hashing import sha256_of_file
from .incidents import incidents_to_frame, make_incident

BBOX_PATTERN = re.compile(r"^\[(-?\d+),(-?\d+),(-?\d+),(-?\d+)\]$")


def parse_bbox(raw: str) -> tuple[int, int, int, int]:
    match = BBOX_PATTERN.match(raw.strip())
    if not match:
        raise ValueError(f"BBOX con formato inesperado: {raw!r}")
    x, y, w, h = (int(value) for value in match.groups())
    return x, y, w, h


def _mask_path_for(image_id: str) -> str:
    if not image_id.startswith("bus_"):
        raise ValueError(f"ID no empieza por 'bus_': {image_id!r}")
    return "mask_" + image_id[len("bus_"):] + ".png"


def _read_array(path: Path) -> Optional[np.ndarray]:
    if not path.is_file():
        return None
    array = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return array  # None si OpenCV no pudo decodificarlo (archivo corrupto)


def _rename_cv_columns(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    rename_map = {"kFold": f"{prefix}_kfold"}
    rename_map.update(
        {c: f"{prefix}_{c}" for c in df.columns if c.startswith("valid_")}
    )
    return df.rename(columns=rename_map)[["ID"] + list(rename_map.values())]


def build_image_manifest(root: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = root or busbra_io.default_busbra_root()
    root = Path(root)

    bus_data = busbra_io.read_bus_data(root)
    cv5 = _rename_cv_columns(busbra_io.read_cv_folds("5-fold-cv.csv", root), "cv5")
    cv10 = _rename_cv_columns(busbra_io.read_cv_folds("10-fold-cv.csv", root), "cv10")

    merged = bus_data.merge(cv5, on="ID", how="left", indicator="cv5_merge")
    merged = merged.merge(cv10, on="ID", how="left", indicator="cv10_merge")

    incidents: list[dict] = []
    for merge_col, label in (("cv5_merge", "5-fold-cv.csv"), ("cv10_merge", "10-fold-cv.csv")):
        missing_ids = merged.loc[merged[merge_col] != "both", "ID"].tolist()
        if missing_ids:
            incidents.append(
                make_incident("missing_cv_fold_entry", missing_ids, f"ID ausente en {label}")
            )
    merged = merged.drop(columns=["cv5_merge", "cv10_merge"])

    rows = []
    for record in merged.to_dict(orient="records"):
        image_id = record["ID"]
        image_path = root / "Images" / f"{image_id}.png"
        mask_path = root / "Masks" / _mask_path_for(image_id)

        row = dict(record)
        row["calc_image_relpath"] = str(image_path.relative_to(root).as_posix())
        row["calc_mask_relpath"] = str(mask_path.relative_to(root).as_posix())

        image_array = _read_array(image_path)
        if image_array is None:
            incidents.append(
                make_incident(
                    "missing_or_unreadable_image",
                    image_id,
                    f"No se pudo leer {image_path}",
                )
            )
            row.update(
                calc_height=None, calc_width=None, calc_channels=None,
                calc_dtype=None, calc_intensity_min=None, calc_intensity_max=None,
                calc_image_sha256=None, calc_dims_match_declared=None,
                calc_bbox_within_bounds=None,
            )
        else:
            height, width = image_array.shape[0], image_array.shape[1]
            channels = 1 if image_array.ndim == 2 else image_array.shape[2]
            row["calc_height"] = height
            row["calc_width"] = width
            row["calc_channels"] = channels
            row["calc_dtype"] = str(image_array.dtype)
            row["calc_intensity_min"] = int(image_array.min())
            row["calc_intensity_max"] = int(image_array.max())
            row["calc_image_sha256"] = sha256_of_file(image_path)

            dims_match = (width == int(record["Width"])) and (height == int(record["Height"]))
            row["calc_dims_match_declared"] = dims_match
            if not dims_match:
                incidents.append(
                    make_incident(
                        "dimension_mismatch",
                        image_id,
                        f"CSV declara {record['Width']}x{record['Height']}, "
                        f"imagen real {width}x{height}",
                    )
                )

            try:
                x, y, w, h = parse_bbox(record["BBOX"])
                within_bounds = (
                    0 <= x and 0 <= y and x + w <= width and y + h <= height
                )
                row["calc_bbox_within_bounds"] = within_bounds
                if not within_bounds:
                    incidents.append(
                        make_incident(
                            "bbox_out_of_bounds",
                            image_id,
                            f"BBOX {record['BBOX']} excede la imagen {width}x{height}",
                        )
                    )
            except ValueError as error:
                row["calc_bbox_within_bounds"] = None
                incidents.append(make_incident("bbox_unparseable", image_id, str(error)))

        mask_array = _read_array(mask_path)
        if mask_array is None:
            incidents.append(
                make_incident(
                    "missing_or_unreadable_mask",
                    image_id,
                    f"No se pudo leer {mask_path}",
                )
            )
            row.update(
                calc_mask_height=None, calc_mask_width=None,
                calc_mask_unique_values=None, calc_mask_sha256=None,
                calc_mask_dims_match_image=None,
            )
        else:
            mask_height, mask_width = mask_array.shape[0], mask_array.shape[1]
            row["calc_mask_height"] = mask_height
            row["calc_mask_width"] = mask_width
            unique_values = sorted(np.unique(mask_array).tolist())
            row["calc_mask_unique_values"] = ",".join(str(v) for v in unique_values)
            row["calc_mask_sha256"] = sha256_of_file(mask_path)
            if 255 not in unique_values:
                incidents.append(
                    make_incident(
                        "empty_mask",
                        image_id,
                        f"La mascara no contiene ningun pixel de primer plano "
                        f"(valores encontrados: {unique_values})",
                    )
                )
            if image_array is not None:
                dims_match_image = (mask_height == height) and (mask_width == width)
                row["calc_mask_dims_match_image"] = dims_match_image
                if not dims_match_image:
                    incidents.append(
                        make_incident(
                            "mask_dimension_mismatch",
                            image_id,
                            f"Mascara {mask_width}x{mask_height} != "
                            f"imagen {width}x{height}",
                        )
                    )
            else:
                row["calc_mask_dims_match_image"] = None

        rows.append(row)

    manifest = pd.DataFrame(rows)
    return manifest, incidents_to_frame(incidents)


def main() -> None:
    root = busbra_io.default_busbra_root()
    manifest, incidents = build_image_manifest(root)

    output_dir = busbra_io.REPO_ROOT / "reports" / "data_audit"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output_dir / "bus_bra_image_manifest.csv", index=False)
    incidents.to_csv(output_dir / "bus_bra_incidents.csv", index=False)

    print(f"Manifiesto: {len(manifest)} filas -> {output_dir / 'bus_bra_image_manifest.csv'}")
    print(f"Incidencias: {len(incidents)} filas -> {output_dir / 'bus_bra_incidents.csv'}")


if __name__ == "__main__":
    main()
