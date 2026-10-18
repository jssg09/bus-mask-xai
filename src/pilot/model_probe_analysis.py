"""Análisis del piloto 3 a partir de los pesos guardados: Dice por imagen y comparación
con/sin cruces DENTRO de cada dispositivo (la comparación global está confundida con el
ecógrafo), e intervalos bootstrap por paciente para la sonda de retirada (T frente a P).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .labels import load_labeled_metadata
from .model_probe import ARMS, CKPT_DIR, OUT_DIR, ClassSegNet, dice, load_native, predict

N_BOOT = 2000
SEED = 20261016


def bootstrap_ci(values: np.ndarray, groups: np.ndarray, rng) -> tuple[float, float]:
    unique = np.unique(groups)
    by_group = {g: values[groups == g] for g in unique}
    stats = [np.concatenate([by_group[g] for g in rng.choice(unique, len(unique))]).mean() for _ in range(N_BOOT)]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def main() -> None:
    rng = np.random.default_rng(SEED)
    split = pd.read_csv(OUT_DIR / "split.csv", dtype={"Case": str})
    test = split[split["split"] == "test"].reset_index(drop=True)
    native = load_native(test["ID"])

    per_image = []
    for arm in ARMS:
        model = ClassSegNet()
        model.load_state_dict(torch.load(CKPT_DIR / f"{arm}.pt"))
        model.eval()
        prob, seg = predict(model, [native[i][0] for i in test["ID"]])
        per_image.append(test.assign(brazo=arm, p_maligno=prob,
                                     dice=[dice(s, native[i][1]) for s, i in zip(seg, test["ID"])]))
    per_image = pd.concat(per_image)
    per_image.to_csv(OUT_DIR / "por_imagen.csv", index=False)

    rows = []
    for (arm, device), g in per_image[per_image["cruces"] != "ambiguo"].groupby(["brazo", "Device"]):
        with_c, without = g[g["cruces"] == "si"], g[g["cruces"] == "no"]
        if len(with_c) < 5 or len(without) < 5:
            continue
        rows.append({"brazo": arm, "Device": device, "n_con": len(with_c), "n_sin": len(without),
                     "dice_con": with_c["dice"].mean(), "dice_sin": without["dice"].mean(),
                     "dif": with_c["dice"].mean() - without["dice"].mean(),
                     "ic95_dice_con": bootstrap_ci(with_c["dice"].to_numpy(), with_c["Case"].to_numpy(), rng),
                     "ic95_dice_sin": bootstrap_ci(without["dice"].to_numpy(), without["Case"].to_numpy(), rng)})
    within = pd.DataFrame(rows)
    within.to_csv(OUT_DIR / "dice_con_sin_cruces_por_dispositivo.csv", index=False)
    print(within.round(3).to_string(index=False))

    probes = pd.read_csv(OUT_DIR / "sondas.csv")
    removal = probes[probes["sonda"] == "retirada_T_vs_P"].copy()
    removal["delta_dice"] = removal["dice_despues"] - removal["dice_antes"]
    removal["abs_delta_p"] = (removal["p_despues"] - removal["p_antes"]).abs()
    out = []
    for arm, g in removal.groupby("brazo"):
        for col in ("delta_dice", "abs_delta_p"):
            out.append({"brazo": arm, "medida": col, "media": g[col].mean(),
                        "ic95": bootstrap_ci(g[col].to_numpy(), g["ID"].to_numpy(), rng),
                        "imagenes_con_caida_dice_>0.05": int((g["delta_dice"] < -0.05).sum()) if col == "delta_dice" else None})
    out = pd.DataFrame(out)
    out.to_csv(OUT_DIR / "retirada_ic95.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
