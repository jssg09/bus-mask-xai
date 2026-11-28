"""Evaluacion final de Q1 (5 semillas por nivel) para una serie: control (q1) o principal con cruces (q1aug).

    python -m src.q1.final_eval --series main --split val                    # depuracion en validacion
    python -m src.q1.final_eval --series main --split test --confirm-test    # prueba: UNA vez por serie

Por cada entrenamiento (nivel x semilla): logits en validacion y prueba, T por temperature scaling ajustado en
validacion, umbral de decision comun a Q1 y Q2 (el mas alto con sensibilidad del 90 % en validacion, con
probabilidades calibradas) y metricas AUROC, AUPRC, Brier, ECE, NLL, sensibilidad, especificidad y Dice.

Intervalos de confianza al 95 %: bootstrap de 2.000 remuestreos que remuestrea PACIENTES y SEMILLAS (por nivel,
con reemplazo entre las 5 semillas). Se informa tambien el intervalo que solo remuestrea pacientes.

Salidas (reports/q1_runs/): final_<serie>_predictions.csv (formato largo: ID, Case, split, y, serie, nivel,
semilla, logit, T, p_cal, dice) para validacion y prueba, final_<serie>_temperatures.json y
final_<serie>_<split>_metrics.json. La prueba se niega a sobrescribir un resultado existente.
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
from src.q1.calibrate import fit_temperature, predict_logits, sigmoid
from src.q1.evaluate import BOOT_SEED, N_BINS, N_BOOT, COMPARISONS, ece
from src.q1.model import ClassSegNet
from src.q1.run_all import BUDGETS, SEEDS, SERIES
from src.q1.train import CKPT_DIR, OUT_DIR
from src.q2.threshold import RULE, TARGET_SENSITIVITY, threshold_for_sensitivity, youden_threshold
from src.train import pick_device

EPS = 1e-12
METRICS = ("auroc", "auprc", "brier", "ece", "nll", "sens", "spec", "dice")
CAL_METRICS = ("brier", "ece", "nll", "sens", "spec")  # las demas no cambian con T (o se informan sin calibrar)


def compute_metrics(y: np.ndarray, p: np.ndarray, dice: np.ndarray, thr: float | None) -> dict:
    pc = np.clip(p, EPS, 1 - EPS)
    out = {"auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p)),
           "brier": float(((p - y) ** 2).mean()), "ece": ece(y, p),
           "nll": float(-(y * np.log(pc) + (1 - y) * np.log(1 - pc)).mean()), "dice": float(dice.mean())}
    if thr is not None:
        pred = p >= thr
        out["sens"] = float(pred[y == 1].mean())
        out["spec"] = float((~pred[y == 0]).mean())
    return out


def ci(values) -> list[float]:
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def run_bootstrap(per_model: dict, y: np.ndarray, cases: np.ndarray, metric_names, n_boot: int, seed: int) -> dict:
    """per_model[(nivel, semilla)] = (p, dice, thr). Devuelve, por replica, la matriz [nivel][semilla][metrica]
    calculada sobre los pacientes remuestreados."""
    by_case = [np.where(cases == c)[0] for c in np.unique(cases)]
    rng = np.random.default_rng(seed)
    reps = []
    while len(reps) < n_boot:
        idx = np.concatenate([by_case[i] for i in rng.integers(0, len(by_case), len(by_case))])
        if y[idx].min() == y[idx].max():
            continue
        reps.append({k: compute_metrics(y[idx], p[idx], d[idx], thr) for k, (p, d, thr) in per_model.items()})
    seed_rng = np.random.default_rng(seed + 1)
    seed_idx = [{b: seed_rng.integers(0, len(SEEDS), len(SEEDS)) for b in BUDGETS} for _ in range(n_boot)]
    return {"reps": reps, "seed_idx": seed_idx}


def level_value(rep: dict, b: int, m: str, seed_idx=None) -> float:
    vals = np.array([rep[(b, s)][m] for s in SEEDS])
    return float(vals.mean() if seed_idx is None else vals[seed_idx].mean())


def summarize(per_model, boot, y, metric_names) -> dict:
    point = {k: compute_metrics(y, p, d, thr) for k, (p, d, thr) in per_model.items()}
    out = {"levels": {}, "comparisons": {}, "trend": {}}
    for b in BUDGETS:
        out["levels"][str(b)] = {"per_seed": {str(s): point[(b, s)] for s in SEEDS}, "mean_over_seeds": {}}
        for m in metric_names:
            mean = float(np.mean([point[(b, s)][m] for s in SEEDS]))
            vp = [level_value(r, b, m) for r in boot["reps"]]
            vs = [level_value(r, b, m, si[b]) for r, si in zip(boot["reps"], boot["seed_idx"])]
            out["levels"][str(b)]["mean_over_seeds"][m] = {"mean": mean, "ci95_patients": ci(vp), "ci95_patients_seeds": ci(vs),
                                                           "seed_min": float(min(point[(b, s)][m] for s in SEEDS)),
                                                           "seed_max": float(max(point[(b, s)][m] for s in SEEDS))}
    for a, c in COMPARISONS:
        res = {}
        for m in metric_names:
            diff = float(np.mean([point[(a, s)][m] for s in SEEDS]) - np.mean([point[(c, s)][m] for s in SEEDS]))
            dp = [level_value(r, a, m) - level_value(r, c, m) for r in boot["reps"]]
            ds = [level_value(r, a, m, si[a]) - level_value(r, c, m, si[c]) for r, si in zip(boot["reps"], boot["seed_idx"])]
            res[m] = {"diff": diff, "ci95_patients": ci(dp), "ci95_patients_seeds": ci(ds)}
        out["comparisons"][f"{a}_vs_{c}"] = res
    xs = np.array(BUDGETS, dtype=float) / 100
    for m in ("brier", "nll", "auroc", "dice"):
        if m not in metric_names:
            continue
        slope = lambda vals: float(np.polyfit(xs, vals, 1)[0])
        pt = slope([np.mean([point[(b, s)][m] for s in SEEDS]) for b in BUDGETS])
        sl_p = [slope([level_value(r, b, m) for b in BUDGETS]) for r in boot["reps"]]
        sl_s = [slope([level_value(r, b, m, si[b]) for b in BUDGETS]) for r, si in zip(boot["reps"], boot["seed_idx"])]
        out["trend"][m] = {"slope_per_100pct": pt, "ci95_patients": ci(sl_p), "ci95_patients_seeds": ci(sl_s)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", choices=list(SERIES), required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    prefix = SERIES[args.series]
    metrics_json = OUT_DIR / f"final_{args.series}_{args.split}_metrics.json"
    if args.split == "test":
        if not args.confirm_test:
            raise SystemExit("La prueba se evalua una sola vez por serie: anade --confirm-test.")
        if metrics_json.exists():
            raise SystemExit(f"{metrics_json} ya existe: la prueba de esta serie ya se evaluo. No se sobrescribe.")

    split = pd.read_csv(BUDGET_CSV, dtype={"Case": str})
    parts = {k: split[split.split == k].reset_index(drop=True) for k in ("val", "test")}
    loaders = {k: DataLoader(BusBraDataset(v), batch_size=32, num_workers=0) for k, v in parts.items()}
    y = {k: v.Pathology.eq("malignant").to_numpy().astype(float) for k, v in parts.items()}
    device = torch.device("cpu") if args.cpu else pick_device()

    logits, dice, temps, thr, thr_youden = {}, {}, {}, {}, {}
    for b in BUDGETS:
        for s in SEEDS:
            model = ClassSegNet(pretrained=False).to(device)
            model.load_state_dict(torch.load(CKPT_DIR / f"{prefix}_budget{b}_seed{s}.pt", map_location=device))
            for k in parts:
                ids, z, d = predict_logits(model, loaders[k], device)
                assert ids == list(parts[k].ID)
                logits[(k, b, s)], dice[(k, b, s)] = z, d
            temps[(b, s)] = fit_temperature(logits[("val", b, s)], y["val"])
            p_val = sigmoid(logits[("val", b, s)] / temps[(b, s)])
            thr[(b, s)] = threshold_for_sensitivity(y["val"], p_val)
            thr_youden[(b, s)] = youden_threshold(y["val"], p_val)

    rows = []
    for k in parts:
        for (kk, b, s), z in logits.items():
            if kk != k:
                continue
            t = temps[(b, s)]
            rows.append(pd.DataFrame({"ID": parts[k].ID, "Case": parts[k].Case, "split": k, "y": y[k].astype(int),
                                      "serie": args.series, "nivel": b, "semilla": s, "logit": z, "T": t,
                                      "p_cal": sigmoid(z / t), "dice": dice[(k, b, s)]}))
    long = pd.concat(rows, ignore_index=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pred_csv = OUT_DIR / f"final_{args.series}_predictions.csv"
    if args.split == "val" and pred_csv.exists() and (long.split == "test").any() and not args.confirm_test:
        long = long[long.split == "val"]
        old = pd.read_csv(pred_csv, dtype={"Case": str})
        long = pd.concat([long, old[old.split == "test"]], ignore_index=True)  # no tocar lo ya guardado de prueba
    elif args.split == "val":
        long = long[long.split == "val"]  # en depuracion no se escribe la prueba
    long.to_csv(pred_csv, index=False)
    (OUT_DIR / f"final_{args.series}_temperatures.json").write_text(json.dumps({
        "temperatures": {f"{b}_{s}": temps[(b, s)] for b in BUDGETS for s in SEEDS},
        "threshold_rule": RULE, "target_sensitivity": TARGET_SENSITIVITY,
        "threshold_sens90": {f"{b}_{s}": thr[(b, s)] for b in BUDGETS for s in SEEDS},
        "threshold_youden": {f"{b}_{s}": thr_youden[(b, s)] for b in BUDGETS for s in SEEDS}}, indent=2), encoding="utf-8")

    k = args.split
    data, yy = parts[k], y[k]
    out = {"series": args.series, "split": k, "n_images": len(data), "n_patients": int(data.Case.nunique()),
           "n_malignant_images": int(yy.sum()), "seeds": list(SEEDS), "n_boot": args.n_boot, "boot_seed": BOOT_SEED,
           "ece_bins": N_BINS, "threshold_rule": RULE, "primary_comparison": "100_vs_0 / brier calibrado, IC patients_seeds"}
    for label, calibrated in (("uncalibrated", False), ("calibrated", True)):
        per_model = {(b, s): (sigmoid(logits[(k, b, s)] / (temps[(b, s)] if calibrated else 1.0)), dice[(k, b, s)],
                              thr[(b, s)] if calibrated else None) for b in BUDGETS for s in SEEDS}
        names = METRICS if calibrated else tuple(m for m in METRICS if m not in ("sens", "spec"))
        boot = run_bootstrap(per_model, yy, data.Case.to_numpy(), names, args.n_boot, BOOT_SEED)
        out[label] = summarize(per_model, boot, yy, names)
    metrics_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for label in ("uncalibrated", "calibrated"):
        d = out[label]["comparisons"]["100_vs_0"]["brier"]
        print(label, "Brier 100-0:", round(d["diff"], 4), "IC pacientes", [round(x, 4) for x in d["ci95_patients"]],
              "IC pacientes+semillas", [round(x, 4) for x in d["ci95_patients_seeds"]])
        print({b: round(v["mean_over_seeds"]["brier"]["mean"], 4) for b, v in out[label]["levels"].items()})


if __name__ == "__main__":
    main()
