"""Lanza los entrenamientos de Q1: niveles x semillas, uno tras otro. Omite los ya terminados.

    python -m src.q1.run_all                                # 4 niveles x 3 semillas = 12, config fijada (README)
    python -m src.q1.run_all --dry-run                     # solo lista lo que haria
"""

from __future__ import annotations

import argparse
import subprocess
import sys

from src.q1.train import OUT_DIR

BUDGETS = (0, 10, 25, 100)
SEEDS = (20261018, 20261019, 20261020)
PREFIX = "q1"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    for seed in SEEDS:
        for budget in BUDGETS:
            if (OUT_DIR / f"{PREFIX}_budget{budget}_seed{seed}.json").exists():
                print(f"ya hecho: presupuesto {budget} %, semilla {seed}")
                continue
            cmd = [sys.executable, "-m", "src.q1.train", "--budget", str(budget), "--seed", str(seed),
                   "--epochs", str(args.epochs), "--lr", str(args.lr), "--lam", str(args.lam), "--prefix", PREFIX]
            print(" ".join(cmd))
            if not args.dry_run:
                subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
