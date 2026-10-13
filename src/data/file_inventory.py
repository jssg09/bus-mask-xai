"""Inventario plano de archivos en disco, independiente de cualquier metadato.

Recorre un directorio y registra, para cada archivo, su ruta relativa, tamaño,
extension y hash SHA-256. No interpreta nombres ni los relaciona entre si:
esa interpretacion (que archivo es imagen, cual es mascara, a que caso
pertenece) vive en manifest.py. Mantener esta separacion permite detectar
archivos huerfanos o inesperados que un manifiesto construido a partir de
un csv de metadatos nunca veria.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .hashing import sha256_of_file

INVENTORY_COLUMNS = ["path", "extension", "size_bytes", "sha256"]


def build_file_inventory(root: Path) -> pd.DataFrame:
    """Lista cada archivo bajo `root` con su hash, tamano y extension.

    `root` debe ser la carpeta del dataset (p.ej. data/raw/bus_bra), no
    data/raw/ completo, para no mezclar inventarios de datasets distintos.
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"No existe el directorio raiz del dataset: {root}")

    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rows.append(
                {
                    "path": str(path.relative_to(root).as_posix()),
                    "extension": path.suffix.lower(),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_of_file(path),
                }
            )
    return pd.DataFrame(rows, columns=INVENTORY_COLUMNS)


def find_duplicate_files(inventory: pd.DataFrame) -> pd.DataFrame:
    """Filas cuyo hash SHA-256 se repite dentro del mismo inventario.

    Un hash repetido significa el mismo contenido de archivo guardado bajo
    rutas distintas: no se decide aqui si es un error, una convencion del
    dataset (p.ej. una mascara vacia reutilizada) u otra cosa. Solo se
    informa para que el equipo lo revise.
    """
    if inventory.empty:
        return inventory.iloc[0:0]
    return inventory.groupby("sha256").filter(lambda group: len(group) > 1).sort_values("sha256")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    datasets = {
        "bus_bra": repo_root / "data" / "raw" / "bus_bra",
        "breast_external": repo_root / "data" / "raw" / "breast_external",
    }
    output_dir = repo_root / "reports" / "data_audit"
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, root in datasets.items():
        inventory = build_file_inventory(root)
        inventory_path = output_dir / f"{name}_file_inventory.csv"
        inventory.to_csv(inventory_path, index=False)

        duplicates = find_duplicate_files(inventory)
        duplicates_path = output_dir / f"{name}_duplicate_files.csv"
        duplicates.to_csv(duplicates_path, index=False)

        print(f"{name}: {len(inventory)} archivos -> {inventory_path}")
        print(
            f"{name}: {duplicates['sha256'].nunique()} grupos de hash duplicado "
            f"({len(duplicates)} archivos) -> {duplicates_path}"
        )


if __name__ == "__main__":
    main()
