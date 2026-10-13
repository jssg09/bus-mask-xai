"""Pruebas de la correccion trazable de dimensiones declaradas incorrectas."""

from __future__ import annotations

from pathlib import Path

import openpyxl

from src.data.apply_corrections import build_corrected_bus_data, main as apply_corrections_main


def test_corrected_values_match_real_image_dimensions(synthetic_busbra: Path):
    original, corrected, log = build_corrected_bus_data(synthetic_busbra)

    # bus_0002-s declaraba 99x99 y la imagen real es 10x8: debe corregirse.
    row = corrected.loc[corrected["ID"] == "bus_0002-s"].iloc[0]
    assert int(row["Width"]) == 10
    assert int(row["Height"]) == 8

    # El resto de filas no cambia.
    unaffected_ids = ["bus_0001-l", "bus_0001-r", "bus_0003-s"]
    for image_id in unaffected_ids:
        original_row = original.loc[original["ID"] == image_id].iloc[0]
        corrected_row = corrected.loc[corrected["ID"] == image_id].iloc[0]
        assert int(original_row["Width"]) == corrected_row["Width"]
        assert int(original_row["Height"]) == corrected_row["Height"]


def test_log_registers_both_changed_fields_with_evidence(synthetic_busbra: Path):
    _, _, log = build_corrected_bus_data(synthetic_busbra)

    assert set(log["id"]) == {"bus_0002-s"}
    assert set(log["field"]) == {"Width", "Height"}
    width_entry = log.loc[log["field"] == "Width"].iloc[0]
    assert width_entry["original_value"] == "99"
    assert width_entry["corrected_value"] == 10
    assert width_entry["status"] == "resuelto"
    assert "dimension_mismatch_review" in width_entry["evidence_image"]


def test_corrected_excel_highlights_changed_cells(synthetic_busbra: Path, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        "src.data.apply_corrections.busbra_io.default_busbra_root",
        lambda: synthetic_busbra,
    )
    monkeypatch.setattr(
        "src.data.apply_corrections.busbra_io.REPO_ROOT", tmp_path
    )

    apply_corrections_main()

    excel_path = tmp_path / "reports" / "data_audit" / "corrected_metadata" / "bus_data_corrected.xlsx"
    assert excel_path.is_file()

    workbook = openpyxl.load_workbook(excel_path)
    sheet = workbook["bus_data_corrected"]
    header = [cell.value for cell in sheet[1]]
    id_col = header.index("ID") + 1
    width_col = header.index("Width") + 1

    for row_index in range(2, sheet.max_row + 1):
        if sheet.cell(row=row_index, column=id_col).value == "bus_0002-s":
            cell = sheet.cell(row=row_index, column=width_col)
            assert cell.fill.start_color.rgb == "00FFF59D"
            assert cell.comment is not None
            break
    else:
        raise AssertionError("fila bus_0002-s no encontrada en el excel corregido")
