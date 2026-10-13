"""Pruebas con una mini-version sintetica de BUS-BRA (no requiere el dataset real).

El fixture `synthetic_busbra` (definido en conftest.py) construye, en un
directorio temporal, la misma estructura de archivos que el dataset real
(bus_data.csv, 5-fold-cv.csv, 10-fold-cv.csv, Images/, Masks/) pero con 4
filas fabricadas a mano, varias de ellas con anomalias deliberadas para
comprobar que el modulo las detecta sin lanzar una excepcion y sin excluir
la fila del manifiesto.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.manifest import build_image_manifest, parse_bbox


def test_parse_bbox_valid():
    assert parse_bbox("[91,24,103,79]") == (91, 24, 103, 79)


def test_parse_bbox_rejects_malformed_input():
    with pytest.raises(ValueError):
        parse_bbox("91,24,103,79")


def test_manifest_has_one_row_per_image(synthetic_busbra: Path):
    manifest, _ = build_image_manifest(synthetic_busbra)
    assert len(manifest) == 4
    assert set(manifest["ID"]) == {"bus_0001-l", "bus_0001-r", "bus_0002-s", "bus_0003-s"}


def test_empty_mask_is_logged_and_row_kept(synthetic_busbra: Path):
    manifest, incidents = build_image_manifest(synthetic_busbra)
    row = manifest.loc[manifest["ID"] == "bus_0003-s"].iloc[0]
    assert row["calc_mask_unique_values"] == "0"
    assert (incidents["incident_type"] == "empty_mask").any()
    empty_mask_incident = incidents.loc[incidents["incident_type"] == "empty_mask"].iloc[0]
    assert empty_mask_incident["affected_ids"] == "bus_0003-s"


def test_manifest_computes_real_dimensions(synthetic_busbra: Path):
    manifest, _ = build_image_manifest(synthetic_busbra)
    row = manifest.loc[manifest["ID"] == "bus_0001-l"].iloc[0]
    assert row["calc_width"] == 10
    assert row["calc_height"] == 8
    assert row["calc_dims_match_declared"] is np.True_ or row["calc_dims_match_declared"] is True


def test_dimension_mismatch_is_logged_not_silently_fixed(synthetic_busbra: Path):
    manifest, incidents = build_image_manifest(synthetic_busbra)
    row = manifest.loc[manifest["ID"] == "bus_0002-s"].iloc[0]
    # La fila sigue presente con las dimensiones calculadas reales...
    assert row["calc_width"] == 10
    assert row["calc_height"] == 8
    assert row["calc_dims_match_declared"] is np.False_ or row["calc_dims_match_declared"] is False
    # ...y la discrepancia queda registrada como incidencia, no corregida.
    assert (incidents["incident_type"] == "dimension_mismatch").any()
    assert (incidents["incident_type"] == "bbox_out_of_bounds").any()


def test_missing_mask_is_logged_and_row_kept(synthetic_busbra: Path):
    manifest, incidents = build_image_manifest(synthetic_busbra)
    row = manifest.loc[manifest["ID"] == "bus_0001-r"].iloc[0]
    assert pd.isna(row["calc_mask_unique_values"])
    assert (incidents["incident_type"] == "missing_or_unreadable_mask").any()


def test_missing_cv_fold_entry_is_logged(synthetic_busbra: Path):
    _, incidents = build_image_manifest(synthetic_busbra)
    cv5_incidents = incidents.loc[incidents["incident_type"] == "missing_cv_fold_entry"]
    assert cv5_incidents["affected_ids"].str.contains("bus_0002-s").any()


def test_mask_unique_values_detected(synthetic_busbra: Path):
    manifest, _ = build_image_manifest(synthetic_busbra)
    row = manifest.loc[manifest["ID"] == "bus_0001-l"].iloc[0]
    assert row["calc_mask_unique_values"] == "0,255"
