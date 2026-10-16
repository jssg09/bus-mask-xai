"""Etiquetas visuales de cruces (Sí/No/Ambiguo) por imagen, versionadas en el repo.

La fuente es el Excel de la revisión visual completa (fuera del repo, en
TFM/outputs/revision_cruces_bus_bra). `import_labels` lo copia una vez a un CSV
versionado con el hash de la fuente; el resto del piloto lee solo ese CSV.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.data import busbra_io
from src.data.hashing import sha256_of_file

PILOT_DIR = busbra_io.REPO_ROOT / "reports" / "pilot_crosses"
LABELS_CSV = PILOT_DIR / "cross_labels.csv"
DEFAULT_XLSX = busbra_io.REPO_ROOT.parent / "outputs" / "revision_cruces_bus_bra" / "clasificacion_cruces_bus_bra.xlsx"
LABEL_MAP = {"Sí": "si", "No": "no", "Ambiguo": "ambiguo"}


def import_labels(xlsx: Path = DEFAULT_XLSX) -> pd.DataFrame:
    raw = pd.read_excel(xlsx, sheet_name="Clasificación")
    unknown = set(raw["Cruces"]) - set(LABEL_MAP)
    if unknown:
        raise ValueError(f"Etiquetas no reconocidas en {xlsx}: {unknown}")
    labels = pd.DataFrame(
        {
            "ID": raw["Archivo"].str.replace(".png", "", regex=False),
            "cruces": raw["Cruces"].map(LABEL_MAP),
            "segunda_revision": raw["Segunda revisión"].eq("Sí"),
            "observacion": raw["Observación"],
        }
    )
    PILOT_DIR.mkdir(parents=True, exist_ok=True)
    labels.to_csv(LABELS_CSV, index=False)
    (PILOT_DIR / "cross_labels_provenance.json").write_text(
        json.dumps({"source": str(xlsx.name), "sha256": sha256_of_file(xlsx), "rows": len(labels)}, indent=2),
        encoding="utf-8",
    )
    return labels


def load_labeled_metadata() -> pd.DataFrame:
    """bus_data.csv + etiqueta de cruces; falla si falta alguna imagen."""
    bus_data = busbra_io.read_bus_data()
    bus_data = bus_data.assign(Pathology=bus_data["Pathology"].str.strip())
    labels = pd.read_csv(LABELS_CSV)
    merged = bus_data.merge(labels[["ID", "cruces"]], on="ID", how="left", validate="one_to_one")
    if merged["cruces"].isna().any():
        raise ValueError("Hay imágenes sin etiqueta de cruces")
    return merged


if __name__ == "__main__":
    print(import_labels()["cruces"].value_counts())
