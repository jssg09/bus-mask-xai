"""Tablas y curvas riesgo–cobertura de Q2 a partir de las salidas de `analyze`.

    python -m src.q2.report --split val

Para cada resultado `reports/q2/results/{split}_{variante}.json` escribe en reports/q2/tables/ la tabla de
conjuntos de señales (AURC y abstención, resumidos sobre las cinco semillas) y la de contrastes, en CSV y
en Markdown con coma decimal, y en reports/q2/figures/ la curva riesgo–cobertura media de las semillas.
Además, una tabla resumen del contraste de cada variante.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data import busbra_io  # noqa: E402

from .analyze import RESULTS_DIR, TARGET_COVERAGE, risks_csv  # noqa: E402
from .selective import risk_coverage  # noqa: E402

Q2_DIR = busbra_io.REPO_ROOT / "reports" / "q2"
TABLES_DIR = Q2_DIR / "tables"
FIGURES_DIR = Q2_DIR / "figures"
SPLIT_NAME = {"val": "validación (fuera de pliegue)", "test": "prueba interna", "breast": "BrEaST"}
GRID = np.linspace(0.05, 1.0, 96)


def fmt(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def fmt_ci(ci) -> str:
    return f"[{fmt(ci[0], 4)}; {fmt(ci[1], 4)}]"


def to_markdown(df: pd.DataFrame) -> str:
    rows = [df.columns.tolist(), ["---"] * len(df.columns), *df.astype(str).values.tolist()]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n"


def signal_table(res: dict) -> pd.DataFrame:
    seeds = list(res["por_semilla"].values())
    rows = []
    for name in res["aurc_media"]:
        sets = [s["conjuntos"][name] for s in seeds]
        aurcs = [c["aurc"] for c in sets]
        rows.append({
            "Señales": name, "AURC (media)": fmt(np.mean(aurcs)),
            "AURC (rango semillas)": f"{fmt(min(aurcs))}–{fmt(max(aurcs))}",
            "AUROC detección": fmt(np.mean([c["auroc_deteccion"] for c in sets])),
            "AUPRC detección": fmt(np.mean([c["auprc_deteccion"] for c in sets])),
            "Cobertura": fmt(np.mean([c["cobertura"] for c in sets]), 2),
            "Riesgo selectivo": fmt(np.mean([c["riesgo_selectivo"] for c in sets])),
            "Errores rechazados": f"{fmt(np.mean([c['errores_rechazados'] for c in sets]), 1)} de "
                                  f"{fmt(np.mean([c['errores'] for c in sets]), 1)}",
            "FN rechazados": f"{fmt(np.mean([c['fn_rechazados'] for c in sets]), 1)} de "
                             f"{fmt(np.mean([c['falsos_negativos'] for c in sets]), 1)}",
        })
    return pd.DataFrame(rows)


def contrast_table(res: dict) -> pd.DataFrame:
    return pd.DataFrame([{
        "Contraste": label, "Diferencia de AURC (media)": fmt(c["diferencia_media"], 4),
        "IC 95 % pacientes y semillas": fmt_ci(c["ic95_pacientes_y_semillas"]),
        "IC 95 % pacientes": fmt_ci(c["ic95_pacientes"]),
        "Rango por semilla": f"{fmt(min(c['por_semilla'].values()), 4)}–{fmt(max(c['por_semilla'].values()), 4)}",
    } for label, c in res["contrastes"].items()])


def mean_curves(per_image: pd.DataFrame, sets: list[str]) -> dict[str, np.ndarray]:
    curves = {}
    for name in sets:
        seed_curves = []
        for _, g in per_image[per_image.incluida].groupby("semilla"):
            coverage, sel_risk = risk_coverage(g.error.to_numpy(), g[name].to_numpy())
            seed_curves.append(np.interp(GRID, coverage, sel_risk))
        curves[name] = np.mean(seed_curves, axis=0)
    return curves


def plot_curves(res: dict, per_image: pd.DataFrame, title: str, out: Path) -> None:
    sets = list(res["aurc_media"])
    curves = mean_curves(per_image, sets)
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for name in sets:
        ax.plot(GRID, curves[name], label=f"{name} (AURC {fmt(res['aurc_media'][name])})", lw=1.8)
    base = per_image[per_image.incluida].groupby("semilla").error.mean().mean()
    ax.axhline(base, color="grey", ls=":", lw=1, label=f"Sin abstención ({fmt(base)})")
    ax.axvline(TARGET_COVERAGE, color="grey", ls="--", lw=0.8)
    ax.set_xlabel("Cobertura")
    ax.set_ylabel("Riesgo selectivo (tasa de error aceptada)")
    ax.set_title(title, fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(bottom=0)
    comma = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    ax.xaxis.set_major_formatter(comma)
    ax.yaxis.set_major_formatter(comma)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def main_contrast(res: dict) -> tuple[str, dict]:
    return next(iter(res["contrastes"].items()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=list(SPLIT_NAME), required=True)
    args = ap.parse_args()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    summary = []
    for path in sorted(RESULTS_DIR.glob(f"{args.split}_*.json")):
        res = json.loads(path.read_text(encoding="utf-8"))
        variant = path.stem.removeprefix(f"{args.split}_")
        signals, contrasts = signal_table(res), contrast_table(res)
        signals.to_csv(TABLES_DIR / f"{path.stem}_senales.csv", index=False)
        contrasts.to_csv(TABLES_DIR / f"{path.stem}_contrastes.csv", index=False)
        title = f"{SPLIT_NAME[args.split]} · nivel {res['nivel']} % · {variant}"
        (TABLES_DIR / f"{path.stem}.md").write_text(
            f"## {title}\n\n{to_markdown(signals)}\n{to_markdown(contrasts)}", encoding="utf-8")
        per_image = pd.read_csv(risks_csv(args.split, variant))
        plot_curves(res, per_image, title, FIGURES_DIR / f"{path.stem}_riesgo_cobertura.png")
        label, c = main_contrast(res)
        summary.append({"Variante": variant, "Nivel": res["nivel"], "Contraste": label,
                        "Diferencia de AURC": fmt(c["diferencia_media"], 4),
                        "IC 95 % pacientes y semillas": fmt_ci(c["ic95_pacientes_y_semillas"]),
                        "n por semilla": "/".join(str(s["n"]) for s in res["por_semilla"].values())})
    if not summary:
        raise SystemExit(f"No hay resultados de {args.split} en {RESULTS_DIR}.")
    summary = pd.DataFrame(summary)
    summary.to_csv(TABLES_DIR / f"{args.split}_resumen_variantes.csv", index=False)
    (TABLES_DIR / f"{args.split}_resumen_variantes.md").write_text(
        f"## {SPLIT_NAME[args.split]}: contraste de cada variante\n\n{to_markdown(summary)}", encoding="utf-8")
    print(to_markdown(summary))


if __name__ == "__main__":
    main()
