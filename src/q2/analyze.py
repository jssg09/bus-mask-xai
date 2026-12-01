"""Análisis de Q2: AURC por conjunto de señales, contraste principal y abstención a cobertura fijada.

    python -m src.q2.analyze --split val                    # comprobación del pipeline (cross-fitting en validación)
    python -m src.q2.analyze --split test --confirm-test    # combinador y umbral de abstención ajustados en validación

Opciones: --level 0|100, --rule sens90|youden, --x x_corr|x_iou, --sin-degenerados.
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

from src.data import busbra_io

from .run_series import OUT_ROOT as SIGNALS_ROOT
from .run_series import SEEDS, THRESHOLD_KEY, model_threshold, output_csv
from .selective import aurc, crossfit_risk, fit_combiner

RESULTS_DIR = busbra_io.REPO_ROOT / "reports" / "q2" / "results"
SIGNAL_SETS = {"U": ["u"], "X": ["x"], "U+X": ["u", "x"], "U+PΔ": ["u", "p_delta"], "U+PΔ+X": ["u", "p_delta", "x"]}
CONTRASTS = {"principal: U+PΔ+X − U+PΔ": ("U+PΔ+X", "U+PΔ"), "U+X − U": ("U+X", "U")}
TARGET_COVERAGE = 0.80
N_BOOT = 2000
EPS = 1e-12


def load_signals(rule: str, level: int, seed: int, split: str, x_col: str, threshold: float) -> pd.DataFrame:
    df = pd.read_csv(output_csv(rule, level, seed, split), dtype={"Case": str})
    p = df.p_cal.clip(EPS, 1 - EPS)
    df["u"] = np.abs(logit(p) - logit(threshold))
    df["x"] = df[x_col]
    df["error"] = (df.pred != df.y).astype(int)
    df["degenerado_alguno"] = df.degenerado | (df.n_degenerados_pert > 0)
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
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--level", type=int, choices=[0, 100], default=0)
    ap.add_argument("--rule", choices=list(THRESHOLD_KEY), default="sens90")
    ap.add_argument("--x", dest="x_col", choices=["x_corr", "x_iou"], default="x_corr")
    ap.add_argument("--sin-degenerados", action="store_true", help="excluye imágenes con algún mapa degenerado")
    ap.add_argument("--confirm-test", action="store_true")
    args = ap.parse_args()
    if args.split == "test" and not args.confirm_test:
        raise SystemExit("El análisis de prueba es con el procedimiento congelado: añade --confirm-test.")

    per_seed, error, risk, keep = {}, [], [], []
    for seed in SEEDS:
        threshold = model_threshold(args.rule, args.level, seed)
        dev = load_signals(args.rule, args.level, seed, "val", args.x_col, threshold)
        ev = None if args.split == "val" else load_signals(args.rule, args.level, seed, args.split, args.x_col, threshold)
        target = dev if ev is None else ev
        # Las imágenes excluidas se marcan en `keep` y no se quitan, para que todas las semillas compartan pacientes.
        k = ~target.degenerado_alguno.to_numpy() if args.sin_degenerados else np.ones(len(target), dtype=bool)
        dev_fit = dev[~dev.degenerado_alguno].reset_index(drop=True) if args.sin_degenerados else dev
        r_seed, rows = {}, {}
        for name, cols in SIGNAL_SETS.items():
            r_dev, r_ev = risks(dev_fit, ev, cols)
            if ev is None:
                r_ev = np.full(len(target), np.nan)
                r_ev[k] = r_dev
            r_seed[name] = r_ev
            rows[name] = {"aurc": aurc(target.error.to_numpy()[k], r_ev[k]),
                          **abstention(target[k], r_ev[k], float(np.quantile(r_dev, TARGET_COVERAGE)))}
        per_seed[seed] = {"n": int(k.sum()), "errores": int(target.error.to_numpy()[k].sum()), "conjuntos": rows}
        error.append(target.error.to_numpy())
        risk.append(r_seed)
        keep.append(k)
        groups = target.Case.to_numpy()

    mean_aurc = {name: float(np.mean([per_seed[s]["conjuntos"][name]["aurc"] for s in SEEDS])) for name in SIGNAL_SETS}
    contrasts = {}
    for label, (a, b) in CONTRASTS.items():
        per = [per_seed[s]["conjuntos"][a]["aurc"] - per_seed[s]["conjuntos"][b]["aurc"] for s in SEEDS]
        contrasts[label] = {
            "diferencia_media": float(np.mean(per)), "por_semilla": dict(zip(map(str, SEEDS), per)),
            "ic95_pacientes_y_semillas": bootstrap_diff(error, risk, keep, groups, a, b, resample_seeds=True),
            "ic95_pacientes": bootstrap_diff(error, risk, keep, groups, a, b, resample_seeds=False)}

    variant = f"b{args.level}_{args.rule}_{args.x_col}" + ("_sin_degenerados" if args.sin_degenerados else "")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{args.split}_{variant}.json"
    out.write_text(json.dumps({
        "split": args.split, "nivel": args.level, "regla_umbral": args.rule, "x": args.x_col,
        "sin_degenerados": args.sin_degenerados, "cobertura_objetivo": TARGET_COVERAGE, "n_boot": N_BOOT,
        "riesgo": "validación fuera de pliegue (cross-fitting)" if args.split == "val" else "combinador ajustado en toda la validación",
        "fuente_senales": str(SIGNALS_ROOT.relative_to(busbra_io.REPO_ROOT)),
        "aurc_media": mean_aurc, "contrastes": contrasts, "por_semilla": per_seed,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
