"""Evaluacion de la serie principal de Q1 con los checkpoints elegidos por validacion.

    python -m src.q1.evaluate --split val                      # depuracion del codigo (validacion)
    python -m src.q1.evaluate --split test --confirm-test      # evaluacion final: UNA sola vez

Guarda predicciones por imagen y metricas con IC95 % por bootstrap a nivel de paciente. Sobre `test` exige
`--confirm-test` y se niega a sobrescribir un resultado de prueba ya generado.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from src.data.bus_bra.budgets import BUDGET_CSV
from src.data.bus_bra.dataset import BusBraDataset
from src.q1.model import ClassSegNet
from src.q1.run_all import BUDGETS, PREFIX, SEEDS
from src.q1.train import CKPT_DIR, OUT_DIR
from src.train import pick_device

N_BOOT = 2000
N_BINS = 10
BOOT_SEED = 20261022
METRIC_KEYS = ("auroc", "auprc", "brier", "ece", "dice")
COMPARISONS = ((100, 0), (25, 0), (10, 0), (100, 10), (100, 25))


def ece(y: np.ndarray, p: np.ndarray, bins: int = N_BINS) -> float:
    """Error de calibracion esperado con `bins` intervalos de igual anchura."""
    idx = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum((idx == k).mean() * abs(y[idx == k].mean() - p[idx == k].mean())
                     for k in range(bins) if (idx == k).any()))


def metrics(y: np.ndarray, p: np.ndarray, dice: np.ndarray) -> dict:
    return {"auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p)),
            "brier": float(((p - y) ** 2).mean()), "ece": ece(y, p), "dice": float(dice.mean())}


def mean_over_seeds(preds: dict, y: np.ndarray, budget: int, idx: np.ndarray) -> tuple[dict, list]:
    per_seed = [metrics(y[idx], preds[(budget, s)][0][idx], preds[(budget, s)][1][idx]) for s in SEEDS]
    return {k: float(np.mean([r[k] for r in per_seed])) for k in METRIC_KEYS}, per_seed


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ids, ps, ds = [], [], []
    for b in loader:
        logit, seg = model(b["image"].to(device))
        m = b["mask"].to(device)
        pred = (torch.sigmoid(seg) > 0.5).float()
        d = (2 * (pred * m).sum((1, 2, 3)) + 1e-6) / (pred.sum((1, 2, 3)) + m.sum((1, 2, 3)) + 1e-6)
        ids += list(b["id"])
        ps.append(torch.sigmoid(logit).cpu())
        ds.append(d.cpu())
    return ids, torch.cat(ps).numpy(), torch.cat(ds).numpy()


def bootstrap(preds: dict, y: np.ndarray, cases: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Remuestrea PACIENTES con reemplazo; en cada remuestreo recalcula la media de semillas de cada nivel."""
    by_case = [np.where(cases == c)[0] for c in np.unique(cases)]
    rng = np.random.default_rng(seed)
    boot = {b: [] for b in BUDGETS}
    for _ in range(n_boot):
        idx = np.concatenate([by_case[i] for i in rng.integers(0, len(by_case), len(by_case))])
        if y[idx].min() == y[idx].max():
            continue
        for b in BUDGETS:
            boot[b].append(mean_over_seeds(preds, y, b, idx)[0])
    return boot


def percentile_ci(values) -> list[float]:
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--confirm-test", action="store_true", help="necesario para evaluar en prueba")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()
    out_json = OUT_DIR / f"{args.split}_eval.json"
    if args.split == "test":
        if not args.confirm_test:
            raise SystemExit("La prueba se evalua una sola vez: anade --confirm-test si estas seguro.")
        if out_json.exists():
            raise SystemExit(f"{out_json} ya existe: la prueba ya se evaluo. No se sobrescribe.")

    split = pd.read_csv(BUDGET_CSV, dtype={"Case": str})
    data = split[split.split == args.split].reset_index(drop=True)
    loader = DataLoader(BusBraDataset(data), batch_size=32, num_workers=0)
    device = pick_device()
    preds = {}
    for b in BUDGETS:
        for s in SEEDS:
            model = ClassSegNet(pretrained=False).to(device)
            model.load_state_dict(torch.load(CKPT_DIR / f"{PREFIX}_budget{b}_seed{s}.pt", map_location=device))
            ids, p, d = predict(model, loader, device)
            assert ids == list(data.ID)
            preds[(b, s)] = (p, d)
    y = data.Pathology.eq("malignant").to_numpy().astype(float)
    pd.DataFrame({"ID": data.ID, "Case": data.Case, "y": y,
                  **{f"p_b{b}_s{s}": v[0] for (b, s), v in preds.items()},
                  **{f"dice_b{b}_s{s}": v[1] for (b, s), v in preds.items()}}
                 ).to_csv(OUT_DIR / f"{args.split}_predictions.csv", index=False)

    everyone = np.arange(len(data))
    point = {b: mean_over_seeds(preds, y, b, everyone) for b in BUDGETS}
    boot = bootstrap(preds, y, data.Case.to_numpy(), args.n_boot)
    out = {"split": args.split, "n_images": len(data), "n_patients": int(data.Case.nunique()),
           "n_malignant_images": int(y.sum()), "n_boot": args.n_boot, "boot_seed": BOOT_SEED, "ece_bins": N_BINS,
           "primary_comparison": "100_vs_0 / brier", "levels": {}, "comparisons_level_minus_level": {}}
    for b in BUDGETS:
        out["levels"][str(b)] = {
            "mean_over_seeds": point[b][0],
            "ci95": {k: percentile_ci([r[k] for r in boot[b]]) for k in METRIC_KEYS},
            "per_seed": {str(s): m for s, m in zip(SEEDS, point[b][1])}}
    for a, c in COMPARISONS:
        out["comparisons_level_minus_level"][f"{a}_vs_{c}"] = {
            k: {"diff": point[a][0][k] - point[c][0][k],
                "ci95": percentile_ci([ra[k] - rc[k] for ra, rc in zip(boot[a], boot[c])])}
            for k in ("brier", "auroc", "auprc", "ece", "dice")}
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for b, v in out["levels"].items():
        print(f"{b:>3} %", {k: round(x, 3) for k, x in v["mean_over_seeds"].items()})
    print("100 vs 0, Brier:", {k: (round(x, 4) if isinstance(x, float) else [round(i, 4) for i in x])
                               for k, x in out["comparisons_level_minus_level"]["100_vs_0"]["brier"].items()})


if __name__ == "__main__":
    main()
