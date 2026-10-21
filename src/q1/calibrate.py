"""Temperature scaling de los 12 modelos de Q1: T por entrenamiento, ajustado en validacion y aplicado a prueba.

    python -m src.q1.calibrate

Solo BUS-BRA. Guarda `reports/q1_runs/calibration_eval.json` y `calibration_temperatures.json`.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from torch.utils.data import DataLoader

from src.data.bus_bra.budgets import BUDGET_CSV
from src.data.bus_bra.dataset import BusBraDataset
from src.q1.evaluate import BOOT_SEED, COMPARISONS, METRIC_KEYS, N_BOOT, bootstrap, mean_over_seeds, percentile_ci
from src.q1.model import ClassSegNet
from src.q1.run_all import BUDGETS, PREFIX, SEEDS
from src.q1.train import CKPT_DIR, OUT_DIR
from src.train import pick_device

EPS = 1e-12


@torch.no_grad()
def predict_logits(model, loader, device):
    model.eval()
    ids, zs, ds = [], [], []
    for b in loader:
        logit, seg = model(b["image"].to(device))
        m = b["mask"].to(device)
        pred = (torch.sigmoid(seg) > 0.5).float()
        ds.append(((2 * (pred * m).sum((1, 2, 3)) + 1e-6) / (pred.sum((1, 2, 3)) + m.sum((1, 2, 3)) + 1e-6)).cpu())
        ids += list(b["id"])
        zs.append(logit.cpu().double())
    return ids, torch.cat(zs).numpy(), torch.cat(ds).numpy()


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def nll(z: np.ndarray, y: np.ndarray, t: float) -> float:
    p = np.clip(sigmoid(z / t), EPS, 1 - EPS)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def fit_temperature(z: np.ndarray, y: np.ndarray) -> float:
    """T que minimiza la entropia cruzada; se busca log T en [-3, 3] (T entre 0,05 y 20)."""
    r = minimize_scalar(lambda lt: nll(z, y, float(np.exp(lt))), bounds=(-3, 3), method="bounded")
    return float(np.exp(r.x))


def main() -> None:
    split = pd.read_csv(BUDGET_CSV, dtype={"Case": str})
    parts = {k: split[split.split == k].reset_index(drop=True) for k in ("val", "test")}
    loaders = {k: DataLoader(BusBraDataset(v), batch_size=32, num_workers=0) for k, v in parts.items()}
    y = {k: v.Pathology.eq("malignant").to_numpy().astype(float) for k, v in parts.items()}
    device = pick_device()

    logits, dice, temps = {}, {}, {}
    for b in BUDGETS:
        for s in SEEDS:
            model = ClassSegNet(pretrained=False).to(device)
            model.load_state_dict(torch.load(CKPT_DIR / f"{PREFIX}_budget{b}_seed{s}.pt", map_location=device))
            for k in parts:
                ids, z, d = predict_logits(model, loaders[k], device)
                assert ids == list(parts[k].ID)
                logits[(k, b, s)], dice[(k, b, s)] = z, d
            temps[(b, s)] = fit_temperature(logits[("val", b, s)], y["val"])

    def preds(k: str, calibrated: bool) -> dict:
        return {(b, s): (sigmoid(logits[(k, b, s)] / (temps[(b, s)] if calibrated else 1.0)), dice[(k, b, s)])
                for b in BUDGETS for s in SEEDS}

    cases = parts["test"].Case.to_numpy()
    everyone = np.arange(len(parts["test"]))
    out = {"method": "temperature_scaling", "fit_on": "val", "applied_to": "test", "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
           "temperatures": {f"{b}_{s}": temps[(b, s)] for b in BUDGETS for s in SEEDS}, "validation_in_sample": {},
           "test": {}, "comparisons_level_minus_level": {}, "calibrated_minus_uncalibrated": {}}
    for k, label in ((False, "uncalibrated"), (True, "calibrated")):
        p_val = preds("val", k)
        out["validation_in_sample"][label] = {str(b): mean_over_seeds(p_val, y["val"], b, np.arange(len(parts["val"])))[0]
                                              for b in BUDGETS}
    boots = {}
    for k, label in ((False, "uncalibrated"), (True, "calibrated")):
        p_test = preds("test", k)
        point = {b: mean_over_seeds(p_test, y["test"], b, everyone) for b in BUDGETS}
        boots[label] = (point, bootstrap(p_test, y["test"], cases))  # misma semilla: mismos remuestreos
        out["test"][label] = {str(b): {"mean_over_seeds": point[b][0],
                                       "ci95": {m: percentile_ci([r[m] for r in boots[label][1][b]]) for m in METRIC_KEYS}}
                              for b in BUDGETS}
        out["comparisons_level_minus_level"][label] = {
            f"{a}_vs_{c}": {m: {"diff": point[a][0][m] - point[c][0][m],
                                "ci95": percentile_ci([ra[m] - rc[m] for ra, rc in zip(boots[label][1][a], boots[label][1][c])])}
                            for m in ("brier", "auroc", "ece", "dice")} for a, c in COMPARISONS}
    (pu, bu), (pc, bc) = boots["uncalibrated"], boots["calibrated"]
    for b in BUDGETS:
        out["calibrated_minus_uncalibrated"][str(b)] = {
            m: {"diff": pc[b][0][m] - pu[b][0][m],
                "ci95": percentile_ci([rc[m] - ru[m] for rc, ru in zip(bc[b], bu[b])])} for m in ("brier", "ece")}
    (OUT_DIR / "calibration_eval.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("T por entrenamiento:", {k: round(v, 2) for k, v in out["temperatures"].items()})
    for label in ("uncalibrated", "calibrated"):
        print(label, {b: {m: round(v["mean_over_seeds"][m], 3) for m in ("brier", "ece", "auroc")} for b, v in out["test"][label].items()})
        d = out["comparisons_level_minus_level"][label]["100_vs_0"]["brier"]
        print("  100 vs 0 Brier", round(d["diff"], 4), [round(x, 4) for x in d["ci95"]])


if __name__ == "__main__":
    main()
