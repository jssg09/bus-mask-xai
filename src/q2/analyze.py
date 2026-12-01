"""Análisis de Q2: AURC por conjunto de señales, contraste principal y abstención a cobertura fijada.

    python -m src.q2.analyze --split val                    # comprobación del pipeline (cross-fitting en validación)
    python -m src.q2.analyze --split test --confirm-test    # combinador y umbral de abstención ajustados en validación
    python -m src.q2.analyze --split breast --confirm-breast [--biopsia]

Opciones: --level 0|100, --rule sens90|youden, --x x_corr|x_iou, --sin-degenerados, --entre-semillas.
Señales: U = |logit(p_cal) − logit(umbral)| (riesgo = −U), PΔ y X; las combinaciones son regresiones
logísticas. Resultado: AURC por semilla y media de las cinco; diferencias con IC 95 % por bootstrap de
pacientes y semillas (y solo pacientes).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data import busbra_io

from .run_series import BREAST_ROOT, SEEDS, THRESHOLD_KEY, model_threshold, output_csv
from .run_series import OUT_ROOT as SIGNALS_ROOT
from .seed_instability import seed_csv
from .selective import aurc, crossfit_risk, fit_combiner

RESULTS_DIR = busbra_io.REPO_ROOT / "reports" / "q2" / "results"
SIGNAL_SETS = {"U": ["u"], "X": ["x"], "U+X": ["u", "x"], "U+PΔ": ["u", "p_delta"], "U+PΔ+X": ["u", "p_delta", "x"]}
CONTRASTS = {"principal: U+PΔ+X − U+PΔ": ("U+PΔ+X", "U+PΔ"), "U+X − U": ("U+X", "U")}
SEED_SETS = {"U": ["u"], "X_sem": ["x_sem"], "U+σp": ["u", "sigma_p"], "U+σp+X_sem": ["u", "sigma_p", "x_sem"]}
SEED_CONTRASTS = {"exploratorio: U+σp+X_sem − U+σp": ("U+σp+X_sem", "U+σp")}
TARGET_COVERAGE = 0.80
N_BOOT = 2000
EPS = 1e-12


def signals_root(split: str):
    return BREAST_ROOT if split == "breast" else SIGNALS_ROOT


def risks_csv(split: str, variant: str):
    return RESULTS_DIR / f"{split}_{variant}_riesgos.csv"


def load_signals(rule: str, level: int, seed: int, split: str, x_col: str, threshold: float,
                 between_seeds: bool = False) -> pd.DataFrame:
    df = pd.read_csv(output_csv(rule, level, seed, split, signals_root(split)), dtype={"Case": str})
    p = df.p_cal.clip(EPS, 1 - EPS)
    df["u"] = np.abs(logit(p) - logit(threshold))
    df["x"] = df[x_col]
    df["error"] = (df.pred != df.y).astype(int)
    df["degenerado_alguno"] = df.degenerado | (df.n_degenerados_pert > 0)
    if between_seeds:
        sem = pd.read_csv(seed_csv(level, split, signals_root(split) / "semillas"))
        sem["x_sem"] = sem["x_sem" if x_col == "x_corr" else "x_sem_iou"]
        df = df.merge(sem[["ID", "sigma_p", "x_sem"]], on="ID", how="left", validate="one_to_one")
    return df


def risks(dev: pd.DataFrame, ev: pd.DataFrame | None, cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Riesgo en desarrollo y evaluación; sin `ev`, el de desarrollo es fuera de pliegue y se devuelve dos veces."""
    if len(cols) == 1:
        sign = -1.0 if cols == ["u"] else 1.0
        r_dev = sign * dev[cols[0]].to_numpy()
        return r_dev, r_dev if ev is None else sign * ev[cols[0]].to_numpy()
    if ev is None:
        r = crossfit_risk(dev[cols].to_numpy(), dev.error.to_numpy(), dev.Case.to_numpy())
        return r, r
    model = fit_combiner(dev[cols].to_numpy(), dev.error.to_numpy())
    return model.predict_proba(dev[cols].to_numpy())[:, 1], model.predict_proba(ev[cols].to_numpy())[:, 1]


def detection(error: np.ndarray, risk: np.ndarray) -> dict:
    """Discriminación del error por el riesgo: AUROC y AUPRC (precisión media) de detección."""
    if error.min() == error.max():
        return {"auroc_deteccion": None, "auprc_deteccion": None}
    return {"auroc_deteccion": float(roc_auc_score(error, risk)),
            "auprc_deteccion": float(average_precision_score(error, risk))}


def abstention(ev: pd.DataFrame, risk: np.ndarray, cutoff: float) -> dict:
    accepted = risk <= cutoff
    fn = (ev.y == 1) & (ev.pred == 0)
    err = ev.error.to_numpy().astype(bool)
    return {"cobertura": float(accepted.mean()), "riesgo_selectivo": float(err[accepted].mean()) if accepted.any() else None,
            "errores": int(err.sum()), "errores_rechazados": int((err & ~accepted).sum()),
            "falsos_negativos": int(fn.sum()), "fn_rechazados": int((fn.to_numpy() & ~accepted).sum()),
            "aciertos_rechazados": int((~err & ~accepted).sum())}


def bootstrap_diff(error, risk, keep, groups, a: str, b: str, resample_seeds: bool, n_boot: int = N_BOOT, seed: int = 0) -> list[float]:
    """IC 95 % de la media entre semillas de AURC(a) − AURC(b), remuestreando pacientes (y semillas)."""
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    n_seeds = len(error)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(len(uniq), size=len(uniq))])
        chosen = rng.integers(n_seeds, size=n_seeds) if resample_seeds else range(n_seeds)
        vals = []
        for s in chosen:
            j = idx[keep[s][idx]]
            vals.append(aurc(error[s][j], risk[s][a][j]) - aurc(error[s][j], risk[s][b][j]))
        diffs[i] = np.mean(vals)
    return np.percentile(diffs, [2.5, 97.5]).tolist()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test", "breast"], required=True)
    ap.add_argument("--level", type=int, choices=[0, 100], default=0)
    ap.add_argument("--rule", choices=list(THRESHOLD_KEY), default="sens90")
    ap.add_argument("--x", dest="x_col", choices=["x_corr", "x_iou"], default="x_corr")
    ap.add_argument("--sin-degenerados", action="store_true", help="excluye imágenes con algún mapa degenerado")
    ap.add_argument("--entre-semillas", action="store_true", help="exploratorio: U+σp+X_semillas frente a U+σp")
    ap.add_argument("--biopsia", action="store_true", help="BrEaST: solo lesiones confirmadas por biopsia")
    ap.add_argument("--confirm-test", action="store_true")
    ap.add_argument("--confirm-breast", action="store_true")
    args = ap.parse_args()
    if args.split == "test" and not args.confirm_test:
        raise SystemExit("El análisis de prueba es con el procedimiento congelado: añade --confirm-test.")
    if args.split == "breast" and not args.confirm_breast:
        raise SystemExit("El análisis de BrEaST es con el procedimiento congelado: añade --confirm-breast.")
    if args.biopsia and args.split != "breast":
        raise SystemExit("--biopsia solo se aplica a BrEaST.")
    signal_sets, contrast_sets = (SEED_SETS, SEED_CONTRASTS) if args.entre_semillas else (SIGNAL_SETS, CONTRASTS)
    biopsy = None
    if args.biopsia:
        cohort = pd.read_csv(BREAST_ROOT / "cohorte.csv")
        biopsy = dict(zip(cohort.ID, cohort.biopsia.astype(bool)))

    per_seed, error, risk, keep, per_image = {}, [], [], [], []
    for seed in SEEDS:
        threshold = model_threshold(args.rule, args.level, seed)
        dev = load_signals(args.rule, args.level, seed, "val", args.x_col, threshold, args.entre_semillas)
        ev = None if args.split == "val" else load_signals(args.rule, args.level, seed, args.split, args.x_col,
                                                         threshold, args.entre_semillas)
        target = dev if ev is None else ev
        # Las imágenes excluidas se marcan en `keep` y no se quitan, para que todas las semillas compartan pacientes.
        k = ~target.degenerado_alguno.to_numpy() if args.sin_degenerados else np.ones(len(target), dtype=bool)
        if biopsy is not None:
            k &= target.ID.map(biopsy).to_numpy(dtype=bool)
        dev_fit = dev[~dev.degenerado_alguno].reset_index(drop=True) if args.sin_degenerados else dev
        r_seed, rows = {}, {}
        for name, cols in signal_sets.items():
            r_dev, r_ev = risks(dev_fit, ev, cols)
            if ev is None:
                r_ev = np.full(len(target), np.nan)
                r_ev[k] = r_dev
            r_seed[name] = r_ev
            rows[name] = {"aurc": aurc(target.error.to_numpy()[k], r_ev[k]),
                          **detection(target.error.to_numpy()[k], r_ev[k]),
                          **abstention(target[k], r_ev[k], float(np.quantile(r_dev, TARGET_COVERAGE)))}
        per_seed[seed] = {"n": int(k.sum()), "errores": int(target.error.to_numpy()[k].sum()), "conjuntos": rows}
        error.append(target.error.to_numpy())
        risk.append(r_seed)
        keep.append(k)
        groups = target.Case.to_numpy()
        per_image.append(pd.DataFrame({"semilla": seed, "ID": target.ID, "Case": target.Case, "y": target.y,
                                       "pred": target.pred, "error": target.error, "incluida": k, **r_seed}))

    mean_aurc = {name: float(np.mean([per_seed[s]["conjuntos"][name]["aurc"] for s in SEEDS])) for name in signal_sets}
    contrasts = {}
    for label, (a, b) in contrast_sets.items():
        per = [per_seed[s]["conjuntos"][a]["aurc"] - per_seed[s]["conjuntos"][b]["aurc"] for s in SEEDS]
        contrasts[label] = {
            "diferencia_media": float(np.mean(per)), "por_semilla": dict(zip(map(str, SEEDS), per)),
            "ic95_pacientes_y_semillas": bootstrap_diff(error, risk, keep, groups, a, b, resample_seeds=True),
            "ic95_pacientes": bootstrap_diff(error, risk, keep, groups, a, b, resample_seeds=False)}

    variant = (f"b{args.level}_{args.rule}_{args.x_col}" + ("_sin_degenerados" if args.sin_degenerados else "")
               + ("_entre_semillas" if args.entre_semillas else "") + ("_biopsia" if args.biopsia else ""))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{args.split}_{variant}.json"
    out.write_text(json.dumps({
        "split": args.split, "nivel": args.level, "regla_umbral": args.rule, "x": args.x_col,
        "sin_degenerados": args.sin_degenerados, "entre_semillas": args.entre_semillas, "biopsia": args.biopsia,
        "cobertura_objetivo": TARGET_COVERAGE, "n_boot": N_BOOT,
        "riesgo": "validación fuera de pliegue (cross-fitting)" if args.split == "val" else "combinador ajustado en toda la validación",
        "fuente_senales": str(signals_root(args.split).relative_to(busbra_io.REPO_ROOT)),
        "aurc_media": mean_aurc, "contrastes": contrasts, "por_semilla": per_seed,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.concat(per_image, ignore_index=True).to_csv(risks_csv(args.split, variant), index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
