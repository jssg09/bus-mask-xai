"""Muestra del piloto de tratamiento de cruces (nota de decisión del 14/10/2026):
60 pacientes, una imagen principal por paciente, 40 desarrollo + 20 comprobación.

Cuotas: 36 con cruces (GE5/GE7/Toshiba x benigno/maligno, 6 por celda) y 24 sin
cruces (4 dispositivos x 2 clases, 3 por celda). Si una celda no llega, el
déficit se pasa a la misma clase y estado de cruces en el dispositivo con más
disponibilidad (se registra). La posición de la cruz (interior/borde/exterior)
no se conoce hasta anotar los puntos; se registra después, no se fuerza.

Selección sin usar máscaras. Ambiguos excluidos. Determinista (SEED).
"""

from __future__ import annotations

import random
import shutil

import pandas as pd

from src.data import busbra_io

from .labels import PILOT_DIR, load_labeled_metadata

SEED = 20261016
DEV_FRACTION = 2 / 3
CROSS_DEVICES = ["GE Logiq 5 @10-12MHz", "GE Logiq 7 @10-14MHz", "Toshiba Aplio 300 @12-14 MHz"]
ALL_DEVICES = CROSS_DEVICES + ["U-Systems @10-14MHz"]
QUOTAS = (
    [(d, p, "si", 6) for d in CROSS_DEVICES for p in ("benign", "malignant")]
    + [(d, p, "no", 3) for d in ALL_DEVICES for p in ("benign", "malignant")]
)
SAMPLE_CSV = PILOT_DIR / "pilot_sample.csv"


def exclude_holdout_patients(df: pd.DataFrame) -> pd.DataFrame:
    """Quita todas las vistas de los pacientes de comprobación, no solo su imagen del piloto."""
    holdout = set(pd.read_csv(SAMPLE_CSV, dtype={"Case": str}).query("split == 'comprobacion'")["Case"])
    return df[~df["Case"].astype(str).isin(holdout)]


def eligible_patients(df: pd.DataFrame, device: str, pathology: str, label: str) -> list:
    sub = df[(df["Device"] == device) & (df["Pathology"] == pathology) & (df["cruces"] == label)]
    return sorted(sub["Case"].unique())


def select_sample(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    rng = random.Random(SEED)
    used: set = set()
    notes: list[str] = []
    rows = []
    deficits: dict[tuple[str, str], int] = {}

    def take(device, pathology, label, n):
        pool = [c for c in eligible_patients(df, device, pathology, label) if c not in used]
        chosen = rng.sample(pool, min(n, len(pool)))
        for case in chosen:
            images = sorted(df[(df["Case"] == case) & (df["cruces"] == label)]["ID"])
            rows.append({"Case": case, "ID": rng.choice(images), "Device": device, "Pathology": pathology,
                         "cruces": label, "cell_device": device})
            used.add(case)
        return len(chosen)

    for device, pathology, label, n in QUOTAS:
        got = take(device, pathology, label, n)
        if got < n:
            deficits[(pathology, label)] = deficits.get((pathology, label), 0) + n - got
            notes.append(f"{device}/{pathology}/{label}: {got} de {n} disponibles")

    devices_for = {"si": CROSS_DEVICES, "no": ALL_DEVICES}
    for (pathology, label), missing in deficits.items():
        richest = max(devices_for[label], key=lambda d: len(eligible_patients(df, d, pathology, label)))
        got = take(richest, pathology, label, missing)
        notes.append(f"déficit {pathology}/{label} ({missing}) cubierto con {got} de {richest}")

    sample = pd.DataFrame(rows)
    sample["split"] = "comprobacion"
    for _, group in sample.groupby(["Device", "Pathology", "cruces"]):
        idx = list(group.index)
        rng.shuffle(idx)
        sample.loc[idx[: round(len(idx) * DEV_FRACTION)], "split"] = "desarrollo"

    order = list(sample.index)
    rng.shuffle(order)
    sample = sample.loc[order].reset_index(drop=True)
    sample.insert(0, "pilot_id", [f"P{i + 1:02d}" for i in range(len(sample))])
    return sample, notes


def main() -> None:
    df = load_labeled_metadata()
    sample, notes = select_sample(df)
    sample.to_csv(SAMPLE_CSV, index=False)

    images_dir = PILOT_DIR / "images_original"
    images_dir.mkdir(parents=True, exist_ok=True)
    root = busbra_io.default_busbra_root()
    for _, row in sample.iterrows():
        shutil.copyfile(root / "Images" / f"{row['ID']}.png", images_dir / f"{row['pilot_id']}.png")

    print(pd.crosstab([sample["Device"], sample["Pathology"]], [sample["cruces"], sample["split"]], margins=True))
    print("\n".join(notes))
    print(f"-> {SAMPLE_CSV}")


if __name__ == "__main__":
    main()
