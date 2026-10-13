"""Lectura de los metadatos ORIGINALES de BUS-BRA, sin calcular nada.

Cada funcion valida que las columnas esperadas existan y falla con un
mensaje explicito si no: no se asume silenciosamente que un campo esta
presente solo porque lo estaba la ultima vez que se inspecciono el dataset.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

BUS_DATA_COLUMNS = {
    "ID", "Case", "Histology", "Pathology", "BIRADS", "Device",
    "Width", "Height", "Side", "BBOX",
}
CV_BASE_COLUMNS = {"ID", "Pathology", "kFold"}


def default_busbra_root() -> Path:
    return REPO_ROOT / "data" / "raw" / "bus_bra"


def _require_columns(df: pd.DataFrame, required: set[str], source: Path) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{source} no contiene las columnas esperadas: {sorted(missing)}")


def read_bus_data(root: Path | None = None) -> pd.DataFrame:
    root = root or default_busbra_root()
    path = root / "bus_data.csv"
    df = pd.read_csv(path, dtype=str)
    _require_columns(df, BUS_DATA_COLUMNS, path)
    return df


def read_cv_folds(filename: str, root: Path | None = None) -> pd.DataFrame:
    """Lee 5-fold-cv.csv o 10-fold-cv.csv. Las columnas valid_* se dejan tal
    cual, sin usarlas para construir particiones todavia (decision
    pendiente del equipo). Semantica confirmada contra el texto completo de
    Gomez-Flores et al. (2024): kFold indica en que fold la fila es test;
    para el resto de folds, valid_i=1 -> se usa para entrenar en el fold i,
    valid_i=0 -> se usa para validar en el fold i, NaN en la columna del
    propio fold de test (no aplica)."""
    root = root or default_busbra_root()
    path = root / filename
    df = pd.read_csv(path, dtype=str)
    _require_columns(df, CV_BASE_COLUMNS, path)
    valid_columns = [c for c in df.columns if c.startswith("valid_")]
    if not valid_columns:
        raise ValueError(f"{path} no contiene ninguna columna valid_*")
    return df
