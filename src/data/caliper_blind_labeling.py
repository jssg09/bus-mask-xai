"""Preparacion del conjunto CIEGO de imagenes para el etiquetado manual de
calipers (protocolo de auditoria de elegibilidad, 2026-10-14, parte 1
aprobada por el usuario).

Disenio ciego: cada imagen seleccionada se copia tal cual (sin contorno de
mascara, sin marcador del detector, sin nombre de archivo original, sin
Device/Pathology/BIRADS visibles) a un nombre anonimo y en orden
ALEATORIO, para que el usuario etiquete presente/ausente/ambiguo sin saber
que aparato, clase o resultado del detector corresponde a cada imagen. La
clave que permite reunir despues la etiqueta con esos metadatos
(`key_NO_ABRIR_hasta_etiquetar.csv`) es un archivo aparte, pensado para no
consultarse mientras se etiqueta.

Estratificacion aprobada (Device x Pathology x resultado del detector
actual, `has_blob`), con los tamanios de celda ya acordados con el
usuario (ver reports/data_audit/README.md, seccion de auditoria de
elegibilidad). Las celdas vacias (Toshiba "presente", al no haber ninguna
deteccion en ese aparato) se omiten.

Solo lectura sobre las imagenes originales: se copian, nunca se modifican
ni se excluyen de data/raw/.
"""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import pandas as pd

from . import busbra_io

SEED = 20261014
OUTPUT_DIR_NAME = "caliper_blind_labeling"

# (Device, Pathology, has_blob) -> n deseado. None = census completo (todas las disponibles).
CELL_TARGETS: dict[tuple[str, str, bool], int | None] = {
    ("GE Logiq 5 @10-12MHz", "benign", False): None,
    ("GE Logiq 5 @10-12MHz", "benign", True): 15,
    ("GE Logiq 5 @10-12MHz", "malignant", False): None,
    ("GE Logiq 5 @10-12MHz", "malignant", True): 15,
    ("GE Logiq 7 @10-14MHz", "benign", False): 30,
    ("GE Logiq 7 @10-14MHz", "benign", True): 15,
    ("GE Logiq 7 @10-14MHz", "malignant", False): 30,
    ("GE Logiq 7 @10-14MHz", "malignant", True): 15,
    ("Toshiba Aplio 300 @12-14 MHz", "benign", False): 35,
    ("Toshiba Aplio 300 @12-14 MHz", "malignant", False): 35,
    ("U-Systems @10-14MHz", "benign", False): None,
    ("U-Systems @10-14MHz", "benign", True): None,
    ("U-Systems @10-14MHz", "malignant", False): None,
    ("U-Systems @10-14MHz", "malignant", True): None,
}


def build_sample(root: Path | None = None) -> pd.DataFrame:
    root = root or busbra_io.default_busbra_root()
    bus_data = busbra_io.read_bus_data(root)
    bus_data = bus_data.assign(Pathology=bus_data["Pathology"].str.strip())

    known_devices = set(bus_data["Device"].unique())
    requested_devices = {device for device, _, _ in CELL_TARGETS}
    missing = requested_devices - known_devices
    if missing:
        raise ValueError(f"Device(s) no encontrados en bus_data.csv: {missing}")

    blobs = pd.read_csv(
        busbra_io.REPO_ROOT / "reports" / "data_audit" / "bus_bra_marker_mask_distance.csv"
    )
    has_blob_ids = set(blobs["ID"].unique())
    bus_data["has_blob"] = bus_data["ID"].isin(has_blob_ids)

    rng = random.Random(SEED)
    rows = []
    for (device, pathology, has_blob), target_n in CELL_TARGETS.items():
        candidates = bus_data[
            (bus_data["Device"] == device)
            & (bus_data["Pathology"] == pathology)
            & (bus_data["has_blob"] == has_blob)
        ]
        ids = list(candidates["ID"])
        n = len(ids) if target_n is None else min(target_n, len(ids))
        chosen = rng.sample(ids, n)
        for image_id in chosen:
            rows.append(
                {
                    "ID": image_id,
                    "Device": device,
                    "Pathology": pathology,
                    "has_blob_detector": has_blob,
                    "cell_target_n": "todas" if target_n is None else target_n,
                    "cell_available_n": len(ids),
                }
            )
    sample = pd.DataFrame(rows)
    # orden de presentacion aleatorio, independiente del orden de muestreo por celda
    return sample.sample(frac=1.0, random_state=SEED).reset_index(drop=True)


def prepare_blind_set(sample: pd.DataFrame, root: Path, output_dir: Path) -> tuple[Path, Path, Path]:
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    key_rows = []
    template_rows = []
    width = len(str(len(sample)))
    for i, row in sample.iterrows():
        blind_id = f"blind_{i + 1:0{width}d}"
        src = root / "Images" / f"{row['ID']}.png"
        dst = images_dir / f"{blind_id}.png"
        shutil.copyfile(src, dst)
        key_rows.append({"blind_id": blind_id, **row.to_dict()})
        template_rows.append({"blind_id": blind_id, "clasificacion_manual": "", "notas": ""})

    key_path = output_dir / "key_NO_ABRIR_hasta_etiquetar.csv"
    template_path = output_dir / "labeling_template.csv"
    pd.DataFrame(key_rows).to_csv(key_path, index=False)
    pd.DataFrame(template_rows).to_csv(template_path, index=False)
    return images_dir, key_path, template_path


def main() -> None:
    root = busbra_io.default_busbra_root()
    sample = build_sample(root)

    output_dir = busbra_io.REPO_ROOT / "reports" / "data_audit" / OUTPUT_DIR_NAME
    images_dir, key_path, template_path = prepare_blind_set(sample, root, output_dir)

    print(f"Muestra ciega preparada: {len(sample)} imagenes")
    print(sample.groupby(["Device", "Pathology", "has_blob_detector"]).size())
    print()
    print(f"Imagenes (anonimas, orden aleatorio): {images_dir}")
    print(f"Plantilla para etiquetar (abrir y rellenar 'clasificacion_manual' con "
          f"presente/ausente/ambiguo): {template_path}")
    print(f"Clave de correspondencia (NO abrir hasta terminar de etiquetar): {key_path}")


if __name__ == "__main__":
    main()
