"""Aplica, de forma trazable, la correccion acordada con el usuario el
2026-10-13 para las 4 filas con `dimension_mismatch` detectadas en la
auditoria (ver bus_bra_incidents.csv). La correccion sustituye el
Width/Height DECLARADO en bus_data.csv por el medido realmente sobre el
archivo PNG (columnas calc_width/calc_height del manifiesto), que es lo
unico que existe de verdad en disco.

No se modifica el CSV original (data/raw/ es intocable). Se genera:
  - reports/data_audit/corrected_metadata/bus_data_corrected.xlsx: copia
    completa de bus_data.csv con esas 4 celdas corregidas, resaltadas y
    con un comentario que explica el cambio.
  - reports/data_audit/corrected_metadata/bus_data_corrections_log.csv:
    registro fila a fila de la correccion (valor original, valor corregido,
    motivo, evidencia visual, quien decidio, cuando).
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

import pandas as pd
from openpyxl.comments import Comment
from openpyxl.styles import PatternFill

from . import busbra_io
from .manifest import build_image_manifest
from .visualize_incidents import OUTPUT_DIR_NAME as REVIEW_DIR_NAME

CORRECTION_FILL = PatternFill(start_color="FFF59D", end_color="FFF59D", fill_type="solid")
DECISION_DATE = "2026-10-13"
DECIDED_BY = "Pablo (revision visual de las imagenes anotadas en dimension_mismatch_review/)"


def build_corrected_bus_data(root: Path | None = None):
    """Devuelve (bus_data_original, bus_data_corregido, log_de_cambios)."""
    root = root or busbra_io.default_busbra_root()
    bus_data = busbra_io.read_bus_data(root)
    manifest, incidents = build_image_manifest(root)

    mismatch_ids: list[str] = []
    for affected in incidents.loc[incidents["incident_type"] == "dimension_mismatch", "affected_ids"]:
        mismatch_ids.extend(affected.split(";"))

    corrected = bus_data.copy()
    corrected["Width"] = corrected["Width"].astype(int)
    corrected["Height"] = corrected["Height"].astype(int)
    log_rows = []
    for image_id in mismatch_ids:
        manifest_row = manifest.loc[manifest["ID"] == image_id].iloc[0]
        original_row_number = bus_data.index[bus_data["ID"] == image_id][0] + 2  # +1 header, +1 1-based
        for field, declared_col, calc_col in (
            ("Width", "Width", "calc_width"),
            ("Height", "Height", "calc_height"),
        ):
            original_value = bus_data.loc[bus_data["ID"] == image_id, declared_col].iloc[0]
            measured_value = manifest_row[calc_col]
            if str(original_value) == str(int(measured_value)):
                continue
            corrected.loc[corrected["ID"] == image_id, declared_col] = int(measured_value)
            log_rows.append(
                {
                    "id": image_id,
                    "field": field,
                    "original_value": original_value,
                    "corrected_value": int(measured_value),
                    "rationale": (
                        "El PNG real tiene estas dimensiones (medido con OpenCV); "
                        "el csv original declaraba otras. Revisado visualmente por "
                        "el usuario sobre la imagen anotada antes de corregir."
                    ),
                    "evidence_image": f"reports/data_audit/{REVIEW_DIR_NAME}/{image_id}_annotated.png",
                    "original_csv_row_number": original_row_number,
                    "decided_by": DECIDED_BY,
                    "decision_date": DECISION_DATE,
                    "status": "resuelto",
                }
            )

    log = pd.DataFrame(
        log_rows,
        columns=[
            "id", "field", "original_value", "corrected_value", "rationale",
            "evidence_image", "original_csv_row_number", "decided_by",
            "decision_date", "status",
        ],
    )
    return bus_data, corrected, log


def _write_highlighted_excel(corrected: pd.DataFrame, log: pd.DataFrame, output_path: Path) -> None:
    corrected.to_excel(output_path, index=False, sheet_name="bus_data_corrected")

    import openpyxl

    workbook = openpyxl.load_workbook(output_path)
    sheet = workbook["bus_data_corrected"]
    header = [cell.value for cell in sheet[1]]
    id_column = header.index("ID") + 1

    for _, entry in log.iterrows():
        column_index = header.index(entry["field"]) + 1
        for row_index in range(2, sheet.max_row + 1):
            if sheet.cell(row=row_index, column=id_column).value == entry["id"]:
                cell = sheet.cell(row=row_index, column=column_index)
                cell.fill = CORRECTION_FILL
                cell.comment = Comment(
                    f"Corregido {entry['decision_date']} por {entry['decided_by']}.\n"
                    f"Valor original: {entry['original_value']}\n"
                    f"Evidencia: {entry['evidence_image']}",
                    "auditoria bus-mask-xai",
                )
                break

    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    workbook.save(output_path)


def main() -> None:
    _, corrected, log = build_corrected_bus_data()

    output_dir = busbra_io.REPO_ROOT / "reports" / "data_audit" / "corrected_metadata"
    output_dir.mkdir(parents=True, exist_ok=True)

    excel_path = output_dir / "bus_data_corrected.xlsx"
    _write_highlighted_excel(corrected, log, excel_path)

    log_path = output_dir / "bus_data_corrections_log.csv"
    log.to_csv(log_path, index=False)

    print(f"Excel corregido ({len(corrected)} filas, {len(log)} celdas resaltadas) -> {excel_path}")
    print(f"Registro de correcciones -> {log_path}")
    print(f"Generado el {_dt.date.today().isoformat()}")


if __name__ == "__main__":
    main()
