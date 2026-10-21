"""Resumen por nivel (media y rango de las semillas) de la serie principal, solo con metricas de validacion."""

from __future__ import annotations

import json

import numpy as np

from src.q1.run_all import BUDGETS, PREFIX, SEEDS
from src.q1.train import OUT_DIR

METRICS = ("val_cls_loss", "val_auroc", "val_brier", "val_dice")


def main() -> None:
    table = {}
    for b in BUDGETS:
        rs = [json.loads((OUT_DIR / f"{PREFIX}_budget{b}_seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS
              if (OUT_DIR / f"{PREFIX}_budget{b}_seed{s}.json").exists()]
        row = {"semillas": len(rs), "mejor_epoca": [r["best_epoch"] for r in rs]}
        for m in METRICS:
            v = np.array([r["best"][m] for r in rs])
            row[m] = {"media": round(float(v.mean()), 4), "min": round(float(v.min()), 4), "max": round(float(v.max()), 4)}
        table[str(b)] = row
    (OUT_DIR / "val_summary.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    print("| Nivel | Mejor epoca | Perdida clas. | AUROC | Brier | Dice |\n|---|---|---|---|---|---|")
    for b, r in table.items():
        f = lambda m: f"{r[m]['media']:.3f} ({r[m]['min']:.3f}-{r[m]['max']:.3f})"
        print(f"| {b} % | {r['mejor_epoca']} | {f('val_cls_loss')} | {f('val_auroc')} | {f('val_brier')} | {f('val_dice')} |")


if __name__ == "__main__":
    main()
