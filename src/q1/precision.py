"""Precision esperable del contraste principal de Q1 en BrEaST, antes de abrirla.

    python -m src.q1.precision

Con las predicciones calibradas de la prueba interna (serie principal) se simulan cohortes del tamano de
BrEaST (252 pacientes, una imagen al azar cada uno), remuestreando pacientes y semillas con reemplazo, y en
cada una se calcula la diferencia emparejada de Brier 100 % - 0 %. Mismo criterio que src/q2/precision.py:
semianchura = 1,96 DE y efecto minimo detectable (80 %) = (1,96 + 0,84) DE. Las semillas se remuestrean
juntas para los dos niveles. Supone que BrEaST se parece a la prueba interna.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .train import OUT_DIR

N_PATIENTS, N_SIM = 252, 4000
Z95, Z_POWER80 = 1.959964, 0.841621


def main() -> None:
    d = pd.read_csv(OUT_DIR / "final_main_predictions.csv", dtype={"Case": str})
    x = d[(d.split == "test") & d.nivel.isin([0, 100])].copy()
    x["se"] = (x.p_cal - x.y) ** 2
    p = x.pivot_table(index=["Case", "ID"], columns=["semilla", "nivel"], values="se")
    seeds = sorted(x.semilla.unique())
    diff = np.stack([(p[(s, 100)] - p[(s, 0)]).to_numpy() for s in seeds], axis=1)
    cases = p.index.get_level_values(0).to_numpy()
    members = [np.flatnonzero(cases == c) for c in pd.unique(cases)]
    rng = np.random.default_rng(0)
    sims = np.empty(N_SIM)
    for i in range(N_SIM):
        idx = np.array([rng.choice(members[c]) for c in rng.integers(len(members), size=N_PATIENTS)])
        sims[i] = diff[idx][:, rng.integers(len(seeds), size=len(seeds))].mean()
    sd = float(sims.std(ddof=1))
    out = {"fuente": "prueba interna, serie principal, p calibrada", "contraste": "Brier 100 % - 0 %",
           "pacientes": N_PATIENTS, "n_sim": N_SIM, "diferencia_observada": float(diff.mean()), "de": sd,
           "semianchura_ic95": Z95 * sd, "efecto_minimo_detectable_80": (Z95 + Z_POWER80) * sd}
    (OUT_DIR / "precision_esperable_breast.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
