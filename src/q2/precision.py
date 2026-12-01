"""Precisión esperable del contraste principal de Q2 en BrEaST y en la prueba interna, antes de abrirlas.

    python -m src.q2.precision [--split test]

Simula cohortes con los riesgos de la validación de BUS-BRA (fuera de pliegue) o, cuando exista, de la
prueba interna: del tamaño de BrEaST (252
pacientes con una imagen al azar cada uno) y de la prueba interna (159 pacientes con todas sus imágenes),
remuestreando pacientes y semillas con reemplazo. En cada cohorte simulada se calcula la diferencia emparejada
AURC(U+PΔ+X) − AURC(U+PΔ) sobre las mismas imágenes y semillas, promediada entre semillas. Con α = 0,05
bilateral, la semianchura del IC 95 % es 1,96 · DE y el efecto mínimo detectable con potencia del 80 % es
(1,96 + 0,84) · DE, donde DE es la desviación típica de esa diferencia entre simulaciones (aproximación
normal). Supone que la cohorte se parece a la validación en
tasa de error y en la relación entre señales; con desplazamiento de dominio puede ser otra.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .analyze import RESULTS_DIR, risks_csv
from .selective import aurc

VARIANT = "b0_sens90_x_corr"
CONTRAST = ("U+PΔ+X", "U+PΔ")
SCENARIOS = {"breast": (252, True), "prueba_interna": (159, False)}
N_SIM = 2000
Z95, Z_POWER80 = 1.959964, 0.841621


def simulate(per_image: pd.DataFrame, a: str, b: str, n_patients: int, one_image: bool,
             n_sim: int = N_SIM, seed: int = 0) -> np.ndarray:
    seeds = sorted(per_image.semilla.unique())
    by_seed = [per_image[per_image.semilla == s].reset_index(drop=True) for s in seeds]
    if any(not g.ID.equals(by_seed[0].ID) for g in by_seed):
        raise ValueError("Las semillas no comparten el orden de imágenes.")
    members = [np.flatnonzero(by_seed[0].Case.to_numpy() == c) for c in by_seed[0].Case.unique()]
    arrays = [(g.error.to_numpy(), g[a].to_numpy(), g[b].to_numpy()) for g in by_seed]
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_sim)
    for i in range(n_sim):
        chosen = rng.integers(len(members), size=n_patients)
        if one_image:
            idx = np.array([rng.choice(members[c]) for c in chosen])
        else:
            idx = np.concatenate([members[c] for c in chosen])
        vals = []
        for s in rng.integers(len(seeds), size=len(seeds)):
            err, ra, rb = arrays[s]
            vals.append(aurc(err[idx], ra[idx]) - aurc(err[idx], rb[idx]))
        diffs[i] = np.mean(vals)
    return diffs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], default="val")
    split = ap.parse_args().split
    per_image = pd.read_csv(risks_csv(split, VARIANT))
    res = json.loads((RESULTS_DIR / f"{split}_{VARIANT}.json").read_text(encoding="utf-8"))
    out = {"fuente": f"riesgos de {split} ({VARIANT}; {res['riesgo']})", "contraste": " − ".join(CONTRAST),
           "n_sim": N_SIM, "aurc_referencia": res["aurc_media"][CONTRAST[1]],
           "diferencia_observada": res["contrastes"]["principal: U+PΔ+X − U+PΔ"]["diferencia_media"],
           "escenarios": {}}
    for name, (n_patients, one_image) in SCENARIOS.items():
        sd = float(np.std(simulate(per_image, *CONTRAST, n_patients, one_image), ddof=1))
        out["escenarios"][name] = {"pacientes": n_patients, "una_imagen_por_paciente": one_image, "de": sd,
                                   "semianchura_ic95": Z95 * sd, "efecto_minimo_detectable_80": (Z95 + Z_POWER80) * sd}
        print(f"{name}: DE {sd:.4f}, semianchura IC 95 % ±{Z95 * sd:.4f}, "
              f"efecto mínimo detectable (80 %) {(Z95 + Z_POWER80) * sd:.4f}")
    (RESULTS_DIR / f"precision_esperable_{split}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
