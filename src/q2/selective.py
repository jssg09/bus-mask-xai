"""Prediccion selectiva: curva riesgo-cobertura, AURC y combinacion de senales con cross-fitting.

Convencion: una puntuacion mayor indica mayor riesgo de error; se aceptan primero los casos de
menor riesgo. Los empates se aceptan o rechazan en bloque (Jaeger et al., 2023), de modo que el
AURC no depende del orden arbitrario dentro de un empate.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def risk_coverage(error: np.ndarray, risk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cobertura y riesgo selectivo en cada umbral distinto de la puntuacion."""
    error = np.asarray(error, dtype=float)
    risk = np.asarray(risk, dtype=float)
    order = np.argsort(risk, kind="stable")
    r, e = risk[order], error[order]
    last_of_block = np.r_[r[1:] != r[:-1], True]
    accepted = np.arange(1, len(r) + 1)[last_of_block]
    errors = np.cumsum(e)[last_of_block]
    return accepted / len(r), errors / accepted


def aurc(error: np.ndarray, risk: np.ndarray) -> float:
    """Area bajo la curva riesgo-cobertura como funcion escalonada; sin empates es la media de los riesgos."""
    coverage, sel_risk = risk_coverage(error, risk)
    return float(np.sum(sel_risk * np.diff(np.r_[0.0, coverage])))


def bootstrap_aurc_diff(error, risk_a, risk_b, groups, n_boot: int = 2000, seed: int = 0) -> dict:
    """AURC(a) - AURC(b) con IC 95 % remuestreando grupos (pacientes); negativo = a ordena mejor."""
    error, risk_a, risk_b, groups = map(np.asarray, (error, risk_a, risk_b, groups))
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(len(uniq))]
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(len(uniq), size=len(uniq))])
        diffs[i] = aurc(error[idx], risk_a[idx]) - aurc(error[idx], risk_b[idx])
    return {"diff": aurc(error, risk_a) - aurc(error, risk_b), "ci95": np.percentile(diffs, [2.5, 97.5]).tolist()}


def _combiner():
    return make_pipeline(StandardScaler(), LogisticRegression())


def fit_combiner(features: np.ndarray, error: np.ndarray):
    """Regresion logistica sobre senales estandarizadas; devuelve el modelo ajustado."""
    return _combiner().fit(np.asarray(features, dtype=float), np.asarray(error, dtype=int))


def crossfit_risk(features: np.ndarray, error: np.ndarray, groups: np.ndarray, n_splits: int = 5, seed: int = 0) -> np.ndarray:
    """Riesgo fuera de muestra por cross-fitting: cada caso lo puntua un modelo que no lo vio.

    Los pliegues agrupan por paciente y se estratifican por error.
    """
    features = np.asarray(features, dtype=float)
    error = np.asarray(error, dtype=int)
    out = np.empty(len(error))
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train, test in folds.split(features, error, groups):
        out[test] = fit_combiner(features[train], error[train]).predict_proba(features[test])[:, 1]
    return out
