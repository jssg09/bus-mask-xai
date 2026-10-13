"""Copias de trabajo ANOTADAS para revisar a ojo las incidencias de
`dimension_mismatch`. Nunca se modifica el archivo original: cada llamada
genera un duplicado nuevo en reports/data_audit/dimension_mismatch_review/.

Convenio de colores (BGR):
  - azul:  marco de las dimensiones DECLARADAS en bus_data.csv.
  - verde: borde de la imagen REAL tal como se descargo.
  - rojo:  BBOX de la lesion, tal como viene declarado en el csv.
Si el real es mas pequeno que lo declarado, el fondo gris oscuro muestra la
zona que el csv afirma que existe pero que no esta en el archivo descargado.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import busbra_io
from .manifest import parse_bbox

DECLARED_COLOR = (255, 0, 0)
REAL_COLOR = (0, 200, 0)
BBOX_COLOR = (0, 0, 255)
MISSING_AREA_BACKGROUND = 40

OUTPUT_DIR_NAME = "dimension_mismatch_review"


def render_dimension_mismatch(image_id: str, root: Path, manifest_row: pd.Series, output_dir: Path) -> Path:
    image_path = root / "Images" / f"{image_id}.png"
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"No se pudo leer {image_path}")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    real_h, real_w = image.shape[:2]
    declared_w = int(manifest_row["Width"])
    declared_h = int(manifest_row["Height"])

    canvas_w = max(real_w, declared_w)
    canvas_h = max(real_h, declared_h)
    canvas = np.full((canvas_h, canvas_w, 3), MISSING_AREA_BACKGROUND, dtype=np.uint8)
    canvas[:real_h, :real_w] = image

    cv2.rectangle(canvas, (0, 0), (declared_w - 1, declared_h - 1), DECLARED_COLOR, 2)
    cv2.rectangle(canvas, (0, 0), (real_w - 1, real_h - 1), REAL_COLOR, 2)

    bbox_text = "BBOX no parseable"
    try:
        x, y, w, h = parse_bbox(manifest_row["BBOX"])
        cv2.rectangle(canvas, (x, y), (x + w, y + h), BBOX_COLOR, 2)
        bbox_text = f"BBOX declarado: x={x} y={y} w={w} h={h}"
    except ValueError:
        pass

    legend_lines = [
        image_id,
        f"Declarado (azul): {declared_w}x{declared_h}",
        f"Real (verde): {real_w}x{real_h}",
        bbox_text,
    ]
    legend_h = 20 * len(legend_lines) + 10
    framed = np.full((canvas_h + legend_h, canvas_w, 3), 255, dtype=np.uint8)
    framed[:canvas_h] = canvas
    for i, line in enumerate(legend_lines):
        cv2.putText(
            framed, line, (5, canvas_h + 15 + i * 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{image_id}_annotated.png"
    cv2.imwrite(str(output_path), framed)
    return output_path


def main() -> None:
    root = busbra_io.default_busbra_root()
    audit_dir = busbra_io.REPO_ROOT / "reports" / "data_audit"
    incidents = pd.read_csv(audit_dir / "bus_bra_incidents.csv")
    manifest = pd.read_csv(audit_dir / "bus_bra_image_manifest.csv")

    mismatch_ids: set[str] = set()
    for affected in incidents.loc[incidents["incident_type"] == "dimension_mismatch", "affected_ids"]:
        mismatch_ids.update(affected.split(";"))

    output_dir = audit_dir / OUTPUT_DIR_NAME
    for image_id in sorted(mismatch_ids):
        row = manifest.loc[manifest["ID"] == image_id].iloc[0]
        output_path = render_dimension_mismatch(image_id, root, row, output_dir)
        print(f"{image_id} -> {output_path}")


if __name__ == "__main__":
    main()
