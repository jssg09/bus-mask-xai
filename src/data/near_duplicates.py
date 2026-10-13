"""Deteccion de posibles duplicados VISUALES (no exactos), mediante un hash
perceptual simple (average hash sobre una reduccion a 8x8). Un hash muy
parecido entre dos imagenes distintas es solo un CANDIDATO a revisar a
mano: no implica que sean el mismo caso, y no se fusiona ni excluye nada
automaticamente.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import pandas as pd

HASH_SIZE = 8
DEFAULT_MAX_DISTANCE = 5


def average_hash(image_path: Path, hash_size: int = HASH_SIZE) -> int:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"No se pudo leer {image_path}")
    resized = cv2.resize(image, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
    mean = resized.mean()
    value = 0
    for pixel in resized.flatten():
        value = (value << 1) | int(pixel > mean)
    return value


def hamming_distance(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def compute_hashes(image_dir: Path, ids: list[str]) -> dict[str, int]:
    return {image_id: average_hash(image_dir / f"{image_id}.png") for image_id in ids}


def find_near_duplicate_pairs(
    hashes: dict[str, int], max_distance: int = DEFAULT_MAX_DISTANCE
) -> pd.DataFrame:
    ids = list(hashes.keys())
    rows = []
    for i in range(len(ids)):
        hash_i = hashes[ids[i]]
        for j in range(i + 1, len(ids)):
            distance = hamming_distance(hash_i, hashes[ids[j]])
            if distance <= max_distance:
                rows.append({"id_a": ids[i], "id_b": ids[j], "hamming_distance": distance})
    return pd.DataFrame(rows, columns=["id_a", "id_b", "hamming_distance"]).sort_values(
        "hamming_distance"
    )


def main() -> None:
    from . import busbra_io

    root = busbra_io.default_busbra_root()
    bus_data = busbra_io.read_bus_data(root)
    ids = bus_data["ID"].tolist()
    case_by_id = dict(zip(bus_data["ID"], bus_data["Case"]))

    hashes = compute_hashes(root / "Images", ids)
    candidates = find_near_duplicate_pairs(hashes)

    # Dos imagenes (izquierda/derecha) del mismo Case son visualmente
    # parecidas por construccion: no son una anomalia. Lo que interesa
    # revisar con prioridad son coincidencias entre Case distintos, posible
    # indicio de un mismo caso subido dos veces con identificadores distintos.
    candidates["same_case"] = [
        case_by_id[a] == case_by_id[b] for a, b in zip(candidates["id_a"], candidates["id_b"])
    ]
    candidates = candidates.sort_values(["same_case", "hamming_distance"])

    output_dir = busbra_io.REPO_ROOT / "reports" / "data_audit"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "bus_bra_near_duplicate_candidates.csv"
    candidates.to_csv(output_path, index=False)

    cross_case = candidates.loc[~candidates["same_case"]]
    print(f"{len(ids)} imagenes comparadas, {len(candidates)} pares candidatos -> {output_path}")
    print(
        f"  de ellos, {len(candidates) - len(cross_case)} son del mismo Case (esperable, "
        f"vistas izquierda/derecha de la misma lesion) y {len(cross_case)} son entre Case "
        f"distintos (revisar con prioridad)."
    )


if __name__ == "__main__":
    main()
