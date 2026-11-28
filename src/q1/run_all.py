"""Lanza los entrenamientos de Q1: niveles x semillas, uno tras otro. Omite los ya terminados.

    python -m src.q1.run_all --series control      # BUS-BRA original, solo flip (prefijo q1)
    python -m src.q1.run_all --series main         # + cruces sinteticas al azar en train (aug_cruces, prefijo q1aug)
    python -m src.q1.run_all --series main --dry-run
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from src.q1.train import OUT_DIR

BUDGETS = (0, 10, 25, 100)
SEEDS = (20261018, 20261019, 20261020, 20261023, 20261024)  # 5 semillas (acordado el 21/10); 20261021-22 ya usadas por presupuestos y bootstrap
SERIES = {"control": "q1", "main": "q1aug"}
PREFIX = SERIES["control"]  # compatibilidad con evaluate/calibrate/summarize (serie de control)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", choices=list(SERIES), required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    prefix = SERIES[args.series]
    for seed in SEEDS:
        for budget in BUDGETS:
            if (OUT_DIR / f"{prefix}_budget{budget}_seed{seed}.json").exists():
                print(f"ya hecho: {args.series}, presupuesto {budget} %, semilla {seed}")
                continue
            cmd = [sys.executable, "-m", "src.q1.train", "--budget", str(budget), "--seed", str(seed),
                   "--epochs", str(args.epochs), "--lr", str(args.lr), "--lam", str(args.lam), "--prefix", prefix]
            if args.series == "main":
                cmd.append("--cross-aug")
            print(" ".join(cmd))
            if not args.dry_run:
                subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
