"""Piloto 3 ampliado: O frente a aug_cruces con 3 semillas (partición, inicialización,
orden y aumentos cambian con la semilla) y confirmación en la partición de comprobación.

Regla de decisión, fijada con el usuario el 18/10/2026 ANTES de ejecutar. El objetivo de
Q1/Q2 es la supervisión espacial, no el mejor modelo: el rendimiento se informa pero no
decide. Dependencia de las cruces = efecto de quitarlas (T frente a placebo P) por imagen.
- Primaria (localización, Q1): |ΔDice|. Se adopta aug_cruces si la media pareada
  aug − O es < 0 en las 3 semillas sobre las 24 imágenes de desarrollo Y, agrupando las
  semillas, también es < 0 en las 12 de comprobación (que no se usan para nada más).
- Secundaria (clase): |Δp(maligno)|; se informa y se marca si aug la empeora.

Reanudable: cada (semilla, brazo) terminado deja `hecho.json` y se salta al relanzar.
Mantiene el equipo despierto mientras corre (no impide un apagado o suspensión manual).

    python -X utf8 -m src.pilot.model_probe_seeds
"""

from __future__ import annotations

import ctypes
import json
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from .labels import load_labeled_metadata
from .model_probe import (
    OUT_DIR as SINGLE_RUN_DIR,
    build_probes,
    build_removal,
    evaluate_arm,
    evaluate_removal,
    load_native,
    make_split,
    train_arm,
)
from .sample import SAMPLE_CSV

SEEDS = (20261101, 20261102, 20261103)
ARMS = ("O", "aug_cruces")
OUT_DIR = SINGLE_RUN_DIR.parent / "model_probe_seeds"
CKPT_DIR = SINGLE_RUN_DIR.parents[2] / "checkpoints" / "pilot3_seeds"
DEV_PROBE, CONF_PROBE = "retirada_desarrollo", "retirada_comprobacion"
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def keep_awake(on: bool) -> None:
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


def log(msg: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    print(line, flush=True)
    with open(OUT_DIR / "log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_seed(seed: int, df: pd.DataFrame) -> None:
    seed_dir = OUT_DIR / f"seed_{seed}"
    pending = [a for a in ARMS if not (seed_dir / a / "hecho.json").exists()]
    if not pending:
        log(f"semilla {seed}: ya completa")
        return
    split = make_split(df, seed)
    seed_dir.mkdir(parents=True, exist_ok=True)
    split[["ID", "Case", "Device", "Pathology", "cruces", "split"]].to_csv(seed_dir / "split.csv", index=False)
    conf_ids = pd.read_csv(SAMPLE_CSV).query("split == 'comprobacion' and cruces == 'si'")["ID"]
    native = load_native(list(split["ID"]) + list(conf_ids))
    test = split[split["split"] == "test"]
    probes = build_probes(test, native)
    removal_dev = build_removal(test, native, "desarrollo")
    removal_conf = build_removal(test, native, "comprobacion")
    log(f"semilla {seed}: {split.groupby('split')['Case'].nunique().to_dict()} pacientes; "
        f"retirada {len(removal_dev)} desarrollo / {len(removal_conf)} comprobación; pendientes {pending}")

    for arm in pending:
        arm_dir = seed_dir / arm
        arm_dir.mkdir(exist_ok=True)
        t0 = time.time()
        model = train_arm(arm, split, native, lambda m: log(f"semilla {seed} {m}"), seed=seed,
                          ckpt_path=CKPT_DIR / f"seed_{seed}_{arm}.pt")
        metrics, rows = evaluate_arm(arm, model, test, native, probes, removal_dev)
        rows = [dict(r, sonda=DEV_PROBE) if r["sonda"] == "retirada_T_vs_P" else r for r in rows]
        rows += evaluate_removal(arm, model, native, removal_conf, CONF_PROBE)
        pd.DataFrame(metrics).assign(semilla=seed).to_csv(arm_dir / "metricas.csv", index=False)
        pd.DataFrame(rows).assign(semilla=seed).to_csv(arm_dir / "sondas.csv", index=False)
        (arm_dir / "hecho.json").write_text(json.dumps({"segundos": round(time.time() - t0)}), encoding="utf-8")
        log(f"semilla {seed} brazo {arm} terminado en {(time.time() - t0) / 60:.0f} min")


def reliance(rows: pd.DataFrame) -> pd.DataFrame:
    rem = rows[rows["sonda"].isin([DEV_PROBE, CONF_PROBE])].copy()
    rem["abs_delta_dice"] = (rem["dice_despues"] - rem["dice_antes"]).abs()
    rem["abs_delta_p"] = (rem["p_despues"] - rem["p_antes"]).abs()
    wide = rem.pivot_table(index=["semilla", "sonda", "ID"], columns="brazo", values=["abs_delta_dice", "abs_delta_p"])
    out = pd.DataFrame({
        "dif_abs_delta_dice": wide[("abs_delta_dice", "aug_cruces")] - wide[("abs_delta_dice", "O")],
        "dif_abs_delta_p": wide[("abs_delta_p", "aug_cruces")] - wide[("abs_delta_p", "O")],
        "O_abs_delta_dice": wide[("abs_delta_dice", "O")], "aug_abs_delta_dice": wide[("abs_delta_dice", "aug_cruces")],
        "O_abs_delta_p": wide[("abs_delta_p", "O")], "aug_abs_delta_p": wide[("abs_delta_p", "aug_cruces")],
    })
    return out.reset_index()


def decide() -> dict:
    rows = pd.concat(pd.read_csv(p) for p in OUT_DIR.glob("seed_*/*/sondas.csv"))
    metrics = pd.concat(pd.read_csv(p) for p in OUT_DIR.glob("seed_*/*/metricas.csv"))
    per_image = reliance(rows)
    per_image.to_csv(OUT_DIR / "dependencia_por_imagen.csv", index=False)
    by_seed = per_image.groupby(["sonda", "semilla"]).mean(numeric_only=True).reset_index()
    by_seed.to_csv(OUT_DIR / "dependencia_por_semilla.csv", index=False)
    perf = metrics[metrics["subgrupo"] == "todas"].pivot_table(index="semilla", columns="brazo", values=["auroc", "dice"])
    perf.to_csv(OUT_DIR / "rendimiento_por_semilla.csv")

    dev = by_seed[by_seed["sonda"] == DEV_PROBE]
    conf = per_image[per_image["sonda"] == CONF_PROBE]
    primary_dev = bool((dev["dif_abs_delta_dice"] < 0).all()) and len(dev) == len(SEEDS)
    primary_conf = bool(conf["dif_abs_delta_dice"].mean() < 0)
    decision = {
        "semillas_completas": int(len(dev)),
        "primaria_desarrollo_todas_las_semillas": primary_dev,
        "primaria_confirmacion": primary_conf,
        "secundaria_empeora_p": bool(per_image[per_image["sonda"] == DEV_PROBE]["dif_abs_delta_p"].mean() > 0),
        "adoptar_aug_cruces": primary_dev and primary_conf,
        "dif_abs_delta_dice_por_semilla": dev.set_index("semilla")["dif_abs_delta_dice"].round(4).to_dict(),
        "dif_abs_delta_dice_confirmacion": round(float(conf["dif_abs_delta_dice"].mean()), 4),
        "dif_abs_delta_p_desarrollo": round(float(per_image[per_image["sonda"] == DEV_PROBE]["dif_abs_delta_p"].mean()), 4),
    }
    (OUT_DIR / "decision.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")
    log("dependencia por semilla:\n" + by_seed.round(4).to_string(index=False))
    log("rendimiento:\n" + perf.round(3).to_string())
    log("decisión: " + json.dumps(decision, ensure_ascii=False))
    return decision


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(12)
    keep_awake(True)
    try:
        df = load_labeled_metadata()
        for seed in SEEDS:
            run_seed(seed, df)
        decide()
    except Exception as exc:
        log(f"ERROR: {exc!r}")
        raise
    finally:
        keep_awake(False)


if __name__ == "__main__":
    main()
