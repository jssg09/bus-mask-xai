"""Tarea 2 del encargo del usuario (2026-10-14): evaluar la capacidad
predictiva de caracteristicas SIMPLES derivadas de las marcas (presencia,
numero, posicion, separacion entre marcas) sobre la clase diagnostica
(Pathology), por encima del azar.

Importante (ver marker_characterization.py): el Device correlaciona con
ambas cosas, la Pathology (chi2 p<0.0001) y la cantidad de marcas
detectadas (GE Logiq 5 ~53 marcas/imagen de media, Toshiba Aplio 300: 0).
Por eso se entrenan y comparan TRES modelos, no uno solo:
  A) solo Device (one-hot)                  -> cuanto predice el aparato por si solo
  B) solo caracteristicas de marca           -> lo que pide el usuario
  C) marca + Device                         -> si la marca aporta algo MAS ALLA del aparato

Evaluacion: regresion logistica con validacion cruzada agrupada por
paciente (Case), 5 folds (GroupKFold, no se mezclan imagenes del mismo
paciente entre train/test). Significancia: test de permutacion manual,
barajando la Pathology A NIVEL DE PACIENTE (no de imagen, para no romper
que ambas imagenes de un mismo caso comparten clase) y repitiendo la
validacion cruzada 200 veces para construir una distribucion nula del AUC.

No se entrena NINGUN modelo sobre contenido de imagen aqui: todas las
variables de entrada son metadatos/marcas ya calculadas en
bus_bra_marker_mask_distance.csv, no pixeles.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from . import busbra_io

N_SPLITS = 5
N_PERMUTATIONS = 200
SEED = 20261014


def build_features(root: Path | None = None) -> pd.DataFrame:
    root = root or busbra_io.default_busbra_root()
    bus_data = busbra_io.read_bus_data(root)
    bus_data = bus_data.assign(Pathology=bus_data["Pathology"].str.strip())
    bus_data["Width"] = bus_data["Width"].astype(float)
    bus_data["Height"] = bus_data["Height"].astype(float)
    bus_data["diag"] = np.sqrt(bus_data["Width"] ** 2 + bus_data["Height"] ** 2)

    blobs_path = busbra_io.REPO_ROOT / "reports" / "data_audit" / "bus_bra_marker_mask_distance.csv"
    blobs = pd.read_csv(blobs_path)

    def _agg(group: pd.DataFrame) -> pd.Series:
        xs, ys = group["blob_x"].to_numpy(), group["blob_y"].to_numpy()
        if len(xs) >= 2:
            # separacion maxima entre cualquier par de marcas de la imagen (proxy
            # de "las dos puntas de una medida con calibre")
            dx = xs[:, None] - xs[None, :]
            dy = ys[:, None] - ys[None, :]
            max_sep = float(np.sqrt(dx ** 2 + dy ** 2).max())
        else:
            max_sep = 0.0
        closest_idx = group["distance_to_mask_px"].idxmin()
        return pd.Series(
            {
                "n_blobs": len(group),
                "mean_blob_area": group["blob_area"].mean(),
                "max_blob_area": group["blob_area"].max(),
                "min_dist_px": group["distance_to_mask_px"].min(),
                "frac_inside": float((group["distance_to_mask_px"] == 0).mean()),
                "max_pairwise_separation_px": max_sep,
                "closest_blob_x": group.loc[closest_idx, "blob_x"],
                "closest_blob_y": group.loc[closest_idx, "blob_y"],
            }
        )

    per_image = blobs.groupby("ID").apply(_agg, include_groups=False)
    merged = bus_data.set_index("ID").join(per_image, how="left")

    merged["has_blob"] = merged["n_blobs"].notna()
    merged["n_blobs"] = merged["n_blobs"].fillna(0)
    merged["mean_blob_area"] = merged["mean_blob_area"].fillna(0)
    merged["max_blob_area"] = merged["max_blob_area"].fillna(0)
    merged["frac_inside"] = merged["frac_inside"].fillna(0)
    merged["max_pairwise_separation_norm"] = (merged["max_pairwise_separation_px"].fillna(0) / merged["diag"])
    merged["min_dist_norm"] = (merged["min_dist_px"] / merged["diag"]).fillna(1.0).clip(upper=1.0)
    merged["closest_blob_x_norm"] = (merged["closest_blob_x"] / merged["Width"]).fillna(0.5)
    merged["closest_blob_y_norm"] = (merged["closest_blob_y"] / merged["Height"]).fillna(0.5)
    merged["y"] = (merged["Pathology"] == "malignant").astype(int)
    return merged


MARK_FEATURES = [
    "has_blob",
    "n_blobs",
    "mean_blob_area",
    "max_blob_area",
    "frac_inside",
    "min_dist_norm",
    "max_pairwise_separation_norm",
    "closest_blob_x_norm",
    "closest_blob_y_norm",
]


def _make_design(merged: pd.DataFrame, feature_cols: list[str], with_device: bool) -> pd.DataFrame:
    X = merged[feature_cols].astype(float).copy()
    if with_device:
        device_dummies = pd.get_dummies(merged["Device"], prefix="device", drop_first=True)
        X = pd.concat([X, device_dummies.astype(float)], axis=1)
    return X


def grouped_cv_auc(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = SEED) -> float:
    gkf = GroupKFold(n_splits=N_SPLITS)
    aucs = []
    for train_idx, test_idx in gkf.split(X, y, groups):
        if len(np.unique(y[train_idx])) < 2 or len(np.unique(y[test_idx])) < 2:
            continue
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X[train_idx])
        X_test = scaler.transform(X[test_idx])
        model = LogisticRegression(max_iter=1000, random_state=seed)
        model.fit(X_train, y[train_idx])
        proba = model.predict_proba(X_test)[:, 1]
        aucs.append(roc_auc_score(y[test_idx], proba))
    return float(np.mean(aucs)) if aucs else float("nan")


def permutation_test(
    X: np.ndarray, y: np.ndarray, groups: pd.Series, case_pathology: pd.Series, rng: np.random.Generator
) -> tuple[float, np.ndarray]:
    observed = grouped_cv_auc(X, y, groups.to_numpy())
    cases = case_pathology.index.to_numpy()
    null_aucs = np.empty(N_PERMUTATIONS)
    for i in range(N_PERMUTATIONS):
        shuffled_values = rng.permutation(case_pathology.to_numpy())
        shuffled_case_map = pd.Series(shuffled_values, index=cases)
        y_perm = groups.map(shuffled_case_map).to_numpy()
        null_aucs[i] = grouped_cv_auc(X, y_perm, groups.to_numpy())
    return observed, null_aucs


def run_model(name: str, merged: pd.DataFrame, feature_cols: list[str], with_device: bool, rng: np.random.Generator) -> dict:
    X = _make_design(merged, feature_cols, with_device).to_numpy()
    y = merged["y"].to_numpy()
    groups = merged["Case"]
    case_pathology = merged.groupby("Case")["y"].first()

    observed, null_aucs = permutation_test(X, y, groups, case_pathology, rng)
    p_value = (1 + int((null_aucs >= observed).sum())) / (N_PERMUTATIONS + 1)
    print(f"--- Modelo {name} ---")
    print(f"  Variables: {feature_cols if not with_device else feature_cols + ['Device (one-hot)']}")
    print(f"  AUC observado (CV agrupada por paciente, {N_SPLITS} folds): {observed:.4f}")
    print(f"  AUC nulo (permutacion a nivel paciente, n={N_PERMUTATIONS}): "
          f"media={null_aucs.mean():.4f}, sd={null_aucs.std():.4f}")
    print(f"  p-valor (fraccion de permutaciones con AUC >= observado): {p_value:.4f}")
    print()
    return {
        "modelo": name,
        "auc_observado": observed,
        "auc_nulo_media": null_aucs.mean(),
        "auc_nulo_sd": null_aucs.std(),
        "p_valor": p_value,
    }


def report_coefficients(name: str, merged: pd.DataFrame, feature_cols: list[str], with_device: bool) -> None:
    """Ajusta UNA vez sobre todos los datos (no es la evaluacion de generalizacion,
    solo para inspeccionar que variables pesan mas en el modelo B)."""
    design = _make_design(merged, feature_cols, with_device)
    X = StandardScaler().fit_transform(design.to_numpy())
    y = merged["y"].to_numpy()
    model = LogisticRegression(max_iter=1000, random_state=SEED).fit(X, y)
    coefs = pd.Series(model.coef_[0], index=design.columns).sort_values(key=np.abs, ascending=False)
    print(f"  Coeficientes estandarizados ({name}, ajuste sobre todos los datos, solo para inspeccion):")
    print(coefs.to_string())
    print()


def main() -> None:
    merged = build_features()
    rng = np.random.default_rng(SEED)

    results = [
        run_model("A_solo_device", merged, [], with_device=True, rng=rng),
        run_model("B_solo_marcas", merged, MARK_FEATURES, with_device=False, rng=rng),
        run_model("C_marcas_mas_device", merged, MARK_FEATURES, with_device=True, rng=rng),
    ]
    report_coefficients("B_solo_marcas", merged, MARK_FEATURES, with_device=False)

    output_path = busbra_io.REPO_ROOT / "reports" / "data_audit" / "marker_predictive_power.csv"
    pd.DataFrame(results).to_csv(output_path, index=False)
    print(f"-> {output_path}")


if __name__ == "__main__":
    main()
