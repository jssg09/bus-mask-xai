"""Descarga y verifica BUS-BRA (Zenodo 8231412, CC BY 4.0) en `data/raw/bus_bra/`.

    python -m src.data.bus_bra.download            # descarga, verifica SHA-256 y extrae (omite lo ya hecho)
    python -m src.data.bus_bra.download --check    # solo comprueba el contenido local, sin descargar
    python -m src.data.bus_bra.download --zip RUTA # usa un BUSBRA.zip ya descargado

El zip se borra tras extraerlo (usa --keep-zip para conservarlo).
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from src.data import busbra_io

URL = "https://zenodo.org/records/8231412/files/BUSBRA.zip?download=1"
SHA256 = "ba3e6ed19cc37c682d8d39e25435bbf8a555a12cb7e641b5f2117685c95580ff"
TOP = "BUSBRA/"  # carpeta raiz dentro del zip
N_IMAGES = 1875
REQUIRED = ("bus_data.csv", "5-fold-cv.csv", "10-fold-cv.csv", "LICENSE.txt")


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def check_local(root: Path) -> list[str]:
    """Devuelve la lista de problemas del contenido local (vacia si esta completo)."""
    problems = [f"falta {n}" for n in REQUIRED if not (root / n).is_file()]
    for sub in ("Images", "Masks"):
        n = len(list((root / sub).glob("*.png"))) if (root / sub).is_dir() else 0
        if n != N_IMAGES:
            problems.append(f"{sub}/ tiene {n} imagenes, se esperaban {N_IMAGES}")
    return problems


def download(url: str, dest: Path) -> None:
    def progress(blocks: int, size: int, total: int) -> None:
        if total > 0:
            print(f"\r  {min(blocks * size, total) / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", file=sys.stderr)

    urllib.request.urlretrieve(url, dest, progress)
    print(file=sys.stderr)


def extract(zip_path: Path, root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as z:
        for member in z.infolist():
            if not member.filename.startswith(TOP) or member.is_dir():
                continue
            target = (root / member.filename[len(TOP):]).resolve()
            if root.resolve() not in target.parents:  # evita rutas fuera de `root`
                raise ValueError(f"ruta sospechosa en el zip: {member.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="solo comprobar el contenido local")
    ap.add_argument("--zip", type=Path, help="usar un BUSBRA.zip ya descargado")
    ap.add_argument("--keep-zip", action="store_true")
    args = ap.parse_args()
    root = busbra_io.default_busbra_root()

    problems = check_local(root)
    if args.check:
        print("OK: BUS-BRA completo en", root if not problems else "")
        if problems:
            raise SystemExit("\n".join(problems))
        return
    if not problems:
        print("BUS-BRA ya esta completo en", root, "- nada que hacer")
        return
    print("Contenido local incompleto:", "; ".join(problems))

    with tempfile.TemporaryDirectory() as tmp:
        zip_path = args.zip or Path(tmp) / "BUSBRA.zip"
        if not args.zip:
            print("Descargando", URL)
            download(URL, zip_path)
        digest = sha256_of(zip_path)
        if digest != SHA256:
            raise SystemExit(f"SHA-256 distinto del esperado:\n  obtenido {digest}\n  esperado {SHA256}")
        print("SHA-256 verificado. Extrayendo en", root)
        extract(zip_path, root)
        if args.keep_zip:
            shutil.copy(zip_path, root / "BUSBRA.zip")
    problems = check_local(root)
    if problems:
        raise SystemExit("Extraccion incompleta: " + "; ".join(problems))
    print("Listo: BUS-BRA completo.")


if __name__ == "__main__":
    main()
