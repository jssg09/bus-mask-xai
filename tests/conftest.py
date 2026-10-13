"""Fixtures compartidos entre pruebas de src/data."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest


@pytest.fixture
def synthetic_busbra(tmp_path: Path) -> Path:
    """Mini-version sintetica de BUS-BRA con 4 filas y varias anomalias
    deliberadas, usada por varias pruebas de src/data (manifest, correcciones).
    """
    root = tmp_path / "bus_bra"
    (root / "Images").mkdir(parents=True)
    (root / "Masks").mkdir(parents=True)

    image = np.full((8, 10), 128, dtype=np.uint8)  # height=8, width=10
    mask = np.zeros((8, 10), dtype=np.uint8)
    mask[2:5, 2:5] = 255

    # Fila 1: todo correcto, con mascara.
    cv2.imwrite(str(root / "Images" / "bus_0001-l.png"), image)
    cv2.imwrite(str(root / "Masks" / "mask_0001-l.png"), mask)

    # Fila 2: mismo caso, sin mascara (anomalia: missing_or_unreadable_mask).
    cv2.imwrite(str(root / "Images" / "bus_0001-r.png"), image)

    # Fila 3: dimensiones declaradas y BBOX incorrectos a proposito.
    cv2.imwrite(str(root / "Images" / "bus_0002-s.png"), image)
    cv2.imwrite(str(root / "Masks" / "mask_0002-s.png"), mask)

    # Fila 4: mascara presente pero completamente vacia (anomalia: empty_mask).
    empty_mask = np.zeros((8, 10), dtype=np.uint8)
    cv2.imwrite(str(root / "Images" / "bus_0003-s.png"), image)
    cv2.imwrite(str(root / "Masks" / "mask_0003-s.png"), empty_mask)

    bus_data_csv = (
        "ID,Case,Histology,Pathology,BIRADS,Device,Width,Height,Side,BBOX\n"
        "bus_0001-l,1,fibroadenoma,benign,3,Test Device,10,8,left,\"[1,1,4,4]\"\n"
        "bus_0001-r,1,fibroadenoma,benign,3,Test Device,10,8,right,\"[1,1,4,4]\"\n"
        "bus_0002-s,2,invasive ductal carcinoma,malignant,5,Test Device,99,99,single,\"[5,5,50,50]\"\n"
        "bus_0003-s,3,hyperplasia,benign,3,Test Device,10,8,single,\"[1,1,4,4]\"\n"
    )
    (root / "bus_data.csv").write_text(bus_data_csv, encoding="utf-8")

    # 5-fold-cv.csv deja fuera a bus_0002-s a proposito (missing_cv_fold_entry).
    cv5_csv = (
        "ID,Pathology,kFold,valid_1,valid_2\n"
        "bus_0001-l,benign,1,NaN,1\n"
        "bus_0001-r,benign,1,NaN,1\n"
        "bus_0003-s,benign,1,NaN,1\n"
    )
    (root / "5-fold-cv.csv").write_text(cv5_csv, encoding="utf-8")

    cv10_csv = (
        "ID,Pathology,kFold,valid_1,valid_2\n"
        "bus_0001-l,benign,1,NaN,1\n"
        "bus_0001-r,benign,1,NaN,1\n"
        "bus_0002-s,malignant,2,1,NaN\n"
        "bus_0003-s,benign,1,NaN,1\n"
    )
    (root / "10-fold-cv.csv").write_text(cv10_csv, encoding="utf-8")

    return root
