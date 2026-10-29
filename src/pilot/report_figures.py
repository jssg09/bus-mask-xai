"""Figuras de la memoria a partir de resultados ya existentes de los pilotos (no entrena nada).

- Figura de cruces reales: un ejemplo por desenlace de la revisión ciega (sin residuo,
  cruz residual, dígito residual, artefacto), el primero de cada uno en el orden aleatorio
  de la revisión; así la selección no depende de cuál se ve mejor. La ampliación se centra
  en la primera marca del revisor en un sitio tratado o, si no hay, en la primera cruz anotada.
- Figura sintética: imagen sin cruces elegida al azar con semilla fija entre las
  elegibles (sin pacientes de comprobación), con referencia conocida y mapas de error.
- Figura del piloto 3: diferencia emparejada aug_cruces − O por semilla y agrupada, con
  IC 95 % bootstrap por imagen (cada imagen es un paciente distinto).

    python -X utf8 -m src.pilot.report_figures
"""

from __future__ import annotations

import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from src.data import busbra_io  # noqa: E402

from .blind_review_analysis import EDIT_TOLERANCE_PX, TREATED_SITE_PX  # noqa: E402
from .cross_treatment import METHODS, inpaint, mark_mask_from_points, render_synthetic_cross  # noqa: E402
from .labels import PILOT_DIR, load_labeled_metadata  # noqa: E402
from .real_treatment import POINTS_JSON  # noqa: E402
from .sample import exclude_holdout_patients  # noqa: E402
from .synthetic_insertion import caliper_points  # noqa: E402

OUT_DIR = PILOT_DIR / "figures"
SEED = 20261020
N_BOOT = 5000
ZOOM_PX = 56
WIDTH_IN = 6.3
METHOD_NAMES = {"telea": "Telea", "ns": "Navier-Stokes", "biharmonic": "Biarmónico", "telea_speckle": "Telea + speckle"}
OUTCOMES = [
    ("Sin residuo ni artefacto", lambda r: r.cruz == "no" and r.simbolo == "no" and r.artefacto == "no"),
    ("Cruz residual", lambda r: r.cruz == "sí"),
    ("Dígito residual", lambda r: r.cruz == "no" and r.simbolo == "sí"),
    ("Artefacto visible", lambda r: r.cruz == "no" and r.simbolo == "no" and r.artefacto == "sí"),
]

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "font.family": "DejaVu Sans"})


def _read_gray(path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return image


def _square_box(mask: np.ndarray, margin: int, shape: tuple[int, int], side: int | None = None):
    ys, xs = np.nonzero(mask)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    if side is None:
        side = int(max(ys.max() - ys.min(), xs.max() - xs.min()) + 2 * margin)
    side = min(side, *shape)
    y0 = int(np.clip(cy - side / 2, 0, shape[0] - side))
    x0 = int(np.clip(cx - side / 2, 0, shape[1] - side))
    return y0, x0, side


def _show(ax, image, title=None, box=None, contour=None, color="red"):
    crop = image if box is None else image[box[0]:box[0] + box[2], box[1]:box[1] + box[2]]
    ax.imshow(crop, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    if contour is not None:
        c = contour if box is None else contour[box[0]:box[0] + box[2], box[1]:box[1] + box[2]]
        ax.contour(c.astype(float), levels=[0.5], colors=color, linewidths=0.6)
    if title:
        ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])


def _zoom_site(review_points: list[dict], annotations: list[dict], edited: np.ndarray) -> tuple[int, int]:
    """Primera marca del revisor en un sitio tratado (misma regla que blind_review_analysis);
    si no hay, primer punto anotado de tipo cruz."""
    dist_edit = cv2.distanceTransform((~edited).astype(np.uint8), cv2.DIST_L2, 5)
    for p in review_points:
        x = min(int(round(p["x"])), edited.shape[1] - 1)
        y = min(int(round(p["y"])), edited.shape[0] - 1)
        near = min((np.hypot(a["x"] - p["x"], a["y"] - p["y"]) for a in annotations), default=np.inf)
        if dist_edit[y, x] <= EDIT_TOLERANCE_PX and near <= TREATED_SITE_PX:
            return x, y
    first = next(a for a in annotations if a["kind"] == "cruz")
    return int(round(first["x"])), int(round(first["y"]))


def _matching_placebo(graphic: np.ndarray, placebo: np.ndarray, x: int, y: int) -> tuple[int, int]:
    """Centro del componente placebo con la misma forma que el componente editado más cercano a (x, y)."""
    n, labels = cv2.connectedComponents(graphic.astype(np.uint8), connectivity=8)
    comps = [np.argwhere(labels == k) for k in range(1, n)]
    site = min(comps, key=lambda c: np.hypot(*(c.mean(axis=0) - (y, x))))
    shape = {tuple(v) for v in site - site.min(axis=0)}
    n, labels = cv2.connectedComponents(placebo.astype(np.uint8), connectivity=8)
    for k in range(1, n):
        c = np.argwhere(labels == k)
        if {tuple(v) for v in c - c.min(axis=0)} == shape:
            cy, cx = c.mean(axis=0)
            return int(cx), int(cy)
    raise ValueError("Sin componente placebo equivalente")


def _point_box(x: int, y: int, side: int, shape: tuple[int, int]):
    side = min(side, *shape)
    return (int(np.clip(y - side // 2, 0, shape[0] - side)), int(np.clip(x - side // 2, 0, shape[1] - side)), side)


def real_treatment_figure() -> pd.DataFrame:
    root = busbra_io.default_busbra_root()
    review = pd.read_csv(PILOT_DIR / "blind_review" / "resultado_por_imagen.csv")
    review = review[review["cruces"] == "si"].sort_values("review_id")
    answers = json.loads((PILOT_DIR / "blind_review" / "blind_review.json").read_text(encoding="utf-8"))
    annotations = json.loads(POINTS_JSON.read_text(encoding="utf-8"))
    chosen = []
    for label, rule in OUTCOMES:
        row = next(r for r in review.itertuples() if rule(r))
        chosen.append((label, row))

    real_dir = PILOT_DIR / "real_treatment" / "desarrollo"
    fig, axes = plt.subplots(len(chosen), 5, figsize=(WIDTH_IN, 1.35 * len(chosen) + 0.3))
    records = []
    for i, (label, r) in enumerate(chosen):
        original = _read_gray(root / "Images" / f"{r.ID}.png")
        lesion = _read_gray(root / "Masks" / ("mask_" + r.ID[4:] + ".png")) > 0
        graphic = _read_gray(real_dir / f"{r.pilot_id}_mascara_grafica.png") > 0
        placebo = _read_gray(real_dir / f"{r.pilot_id}_mascara_placebo.png") > 0
        reviewed = _read_gray(PILOT_DIR / "blind_review" / "images" / f"{r.review_id}.png")
        edited = _read_gray(PILOT_DIR / "blind_review" / "images" / f"{r.review_id}_mascara_editada.png") > 0
        placebo_img = inpaint(original, placebo, "telea")
        x, y = _zoom_site(answers[r.review_id].get("points", []), annotations[r.pilot_id]["points"], edited)
        box = _point_box(x, y, ZOOM_PX, original.shape)
        pbox = _point_box(*_matching_placebo(graphic, placebo, x, y), ZOOM_PX, original.shape)

        ax = axes[i, 0]
        _show(ax, original, contour=lesion, color="lime")
        ax.add_patch(Rectangle((box[1], box[0]), box[2], box[2], fill=False, edgecolor="yellow", linewidth=0.9))
        ax.set_ylabel(f"{label}\n{r.pilot_id} · {r.Device.split(' @')[0]}", fontsize=6.5)
        _show(axes[i, 1], original, box=box)
        _show(axes[i, 2], original, box=box, contour=graphic, color="red")
        _show(axes[i, 3], reviewed, box=box)
        _show(axes[i, 4], placebo_img, box=pbox, contour=placebo, color="deepskyblue")
        records.append({"desenlace": label, "review_id": r.review_id, "pilot_id": r.pilot_id, "ID": r.ID,
                        "Device": r.Device, "cruz": r.cruz, "simbolo": r.simbolo, "artefacto": r.artefacto,
                        "sitio_x": x, "sitio_y": y})
    for j, title in enumerate(["Imagen completa", "Original", "Máscara gráfica (T)",
                               "T + R, Telea (revisada)", "Placebo P, Telea"]):
        axes[0, j].set_title(title)
    fig.tight_layout(pad=0.3, h_pad=0.4, w_pad=0.3)
    fig.savefig(OUT_DIR / "fig_tratamiento_real.png", dpi=220)
    plt.close(fig)
    return pd.DataFrame(records)


def synthetic_figure() -> dict:
    root = busbra_io.default_busbra_root()
    rng = np.random.default_rng(SEED)
    pool = exclude_holdout_patients(load_labeled_metadata())
    pool = pool[pool["cruces"] == "no"].sort_values("ID")
    image_id = str(rng.choice(pool["ID"].to_numpy()))
    clean = _read_gray(root / "Images" / f"{image_id}.png")
    lesion = _read_gray(root / "Masks" / ("mask_" + image_id[4:] + ".png")) > 0

    background = cv2.medianBlur(clean, 15).astype(np.float32)
    points = caliper_points(lesion, 2, rng)
    marked, truth = clean.copy(), np.zeros_like(clean, dtype=bool)
    for x, y in points:
        marked, m = render_synthetic_cross(marked, x, y, 5, "+", float(min(255, background[y, x] + 45)))
        truth |= m
    clicks = [(x + rng.normal(0, 1.5), y + rng.normal(0, 1.5)) for x, y in points]
    edit_mask, _ = mark_mask_from_points(marked, clicks)
    treated = {m: inpaint(marked, edit_mask, m, np.random.default_rng(SEED)) for m in METHODS}

    x, y = points[0]
    anchor = np.zeros_like(truth)
    anchor[y, x] = True
    box = _square_box(anchor, 18, clean.shape)
    panels = [("Referencia", clean), ("Con cruz", marked)] + \
             [(METHOD_NAMES[m], treated[m]) for m in METHODS]
    vmax = 60
    ref_crop = clean[box[0]:box[0] + box[2], box[1]:box[1] + box[2]]
    lo, hi = np.percentile(ref_crop, [1, 99.5])
    fig, axes = plt.subplots(2, len(panels), figsize=(WIDTH_IN, 2.6))
    mae = {}
    for j, (name, img) in enumerate(panels):
        crop = img[box[0]:box[0] + box[2], box[1]:box[1] + box[2]]
        axes[0, j].imshow(crop, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        axes[0, j].set_title(name)
        err = np.abs(img.astype(float) - clean)
        im = axes[1, j].imshow(err[box[0]:box[0] + box[2], box[1]:box[1] + box[2]], cmap="magma", vmin=0,
                               vmax=vmax, interpolation="nearest")
        mae[name] = float(err[truth].mean())
        axes[1, j].set_title(f"MAE {mae[name]:.1f}".replace(".", ","))
        for ax in axes[:, j]:
            ax.set_xticks([])
            ax.set_yticks([])
    axes[1, 0].set_ylabel("|imagen − referencia|")
    fig.subplots_adjust(left=0.04, right=0.9, top=0.9, bottom=0.03, wspace=0.05, hspace=0.25)
    cax = fig.add_axes([0.915, 0.05, 0.015, 0.38])
    fig.colorbar(im, cax=cax).set_label("niveles de gris", fontsize=6)
    fig.savefig(OUT_DIR / "fig_insercion_sintetica.png", dpi=220)
    plt.close(fig)
    return {"ID": image_id, "puntos": points, "contraste_visualizacion": [float(lo), float(hi)],
            **{f"mae_{k}": v for k, v in mae.items()}}


def _boot_ci(values: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    idx = rng.integers(0, len(values), size=(N_BOOT, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def seeds_effect_figure() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    per_image = pd.read_csv(PILOT_DIR / "model_probe_seeds" / "dependencia_por_imagen.csv")
    rows = []
    for probe, part in (("retirada_desarrollo", "Desarrollo"), ("retirada_comprobacion", "Comprobación")):
        sub = per_image[per_image["sonda"] == probe]
        for col, measure in (("dif_abs_delta_dice", "|ΔDice|"), ("dif_abs_delta_p", "|Δp|")):
            for seed, g in sub.groupby("semilla"):
                v = g[col].to_numpy()
                lo, hi = _boot_ci(v, rng)
                rows.append({"particion": part, "medida": measure, "grupo": f"Semilla {str(seed)[-1]}",
                             "n_imagenes": len(v), "media": v.mean(), "ic_inf": lo,
                             "ic_sup": hi, "mejora_en": int((v < 0).sum())})
            pooled = sub.groupby("ID")[col].mean().to_numpy()
            lo, hi = _boot_ci(pooled, rng)
            rows.append({"particion": part, "medida": measure, "grupo": "Agrupado", "n_imagenes": len(pooled),
                         "media": pooled.mean(), "ic_inf": lo, "ic_sup": hi, "mejora_en": int((pooled < 0).sum())})
    effects = pd.DataFrame(rows)

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_IN, 2.9), sharey=True)
    order = ["Semilla 1", "Semilla 2", "Semilla 3", "Agrupado"]
    for i, measure in enumerate(["|ΔDice|", "|Δp|"]):
        for j, part in enumerate(["Desarrollo", "Comprobación"]):
            ax = axes[i, j]
            e = effects[(effects["medida"] == measure) & (effects["particion"] == part)].set_index("grupo").loc[order]
            ypos = np.arange(len(order))[::-1]
            colors = ["#4C72B0"] * 3 + ["black"]
            for y, (_, r), c in zip(ypos, e.iterrows(), colors):
                ax.errorbar(r["media"], y, xerr=[[r["media"] - r["ic_inf"]], [r["ic_sup"] - r["media"]]],
                            fmt="o" if c == "black" else "s", color=c, ms=3.5, capsize=2, lw=0.9)
            ax.axvline(0, color="grey", lw=0.8, ls="--")
            ax.set_yticks(ypos)
            ax.set_yticklabels(order)
            n = int(e["n_imagenes"].iloc[0])
            ax.set_title(f"{measure} · {part} (n = {n} imágenes)")
            ax.tick_params(axis="x", labelsize=6.5)
            ax.xaxis.set_major_locator(mticker.MaxNLocator(5))
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.3f}".replace(".", ",")))
    fig.supxlabel("Diferencia emparejada aug_cruces − O (valores negativos: menor sensibilidad a la retirada de cruces)",
                  fontsize=7)
    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.8)
    fig.savefig(OUT_DIR / "fig_piloto3_efectos.png", dpi=220)
    plt.close(fig)
    return effects


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    chosen = real_treatment_figure()
    chosen.to_csv(OUT_DIR / "fig_tratamiento_real_ejemplos.csv", index=False)
    print(chosen.to_string(index=False))
    synth = synthetic_figure()
    pd.Series(synth).to_json(OUT_DIR / "fig_insercion_sintetica.json", force_ascii=False, indent=2)
    print(synth)
    effects = seeds_effect_figure()
    effects.to_csv(OUT_DIR / "piloto3_efectos.csv", index=False)
    print(effects.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
