"""Piloto 3: efecto de las cruces y de la firma de edición en un modelo (aprobado por el
usuario el 16/10/2026). No elige tratamiento: caracteriza el riesgo para Q1/Q2.

Modelo: ResNet-18 ImageNet + cabeza de clasificación + cabeza auxiliar de segmentación
(supervisión espacial al 100 %, solo como lectura de localización). Una partición por
paciente, una semilla: es un piloto, no la estimación final.

Brazos de entrenamiento (mismos pacientes, semilla, épocas y aumentos):
- O: imágenes originales (con sus cruces).
- E_borde: simulación de la firma que dejaría T: ediciones telea en cruz en 2-4 puntos
  aleatorios del contorno de la lesión (la máscara se usa SOLO para simular dónde caería
  T; no es un tratamiento desplegable).
- E_borde_R: lo anterior + ediciones de relleno aleatorias (R, sin máscara tumoral).
- aug_cruces: O + cruces sintéticas insertadas al azar en entrenamiento (sin máscara).

Sondas en test (pacientes no vistos; nunca la partición de comprobación del piloto):
- edicion: ediciones telea en cruz a >= 30 px de la lesión; ¿sube la segmentación allí?
- cruz: cruces sintéticas (brillante/tenue) a >= 30 px de la lesión; ¿sube la
  segmentación allí, cambia p(maligno)?
- retirada: en las imágenes de desarrollo del piloto con puntos anotados, T (telea)
  frente a P (placebo); cambio de segmentación en los sitios de cruz, Dice y p(maligno).
"""

from __future__ import annotations

import argparse
import json
import time
import zlib

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import roc_auc_score

from src.data import busbra_io

from .cross_treatment import inpaint, mark_mask_from_points, placebo_mask, random_edit_mask, render_synthetic_cross
from .labels import PILOT_DIR, load_labeled_metadata
from .real_treatment import POINTS_JSON
from .sample import SAMPLE_CSV

SEED = 20261016
SIZE = 224
EPOCHS = 10
BATCH = 32
LR = 3e-4
TEST_FRACTION = 0.18
VAL_FRACTION = 0.10
PROBE_SITES = 4
PROBE_MIN_DIST = 30
PROBE_WINDOW = 4  # radio en píxeles a 224
ARMS = ("O", "E_borde", "E_borde_R", "aug_cruces")
OUT_DIR = PILOT_DIR / "model_probe"
CKPT_DIR = busbra_io.REPO_ROOT / "checkpoints" / "pilot3"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------

def image_rng(image_id: str, salt: str) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(f"{image_id}|{salt}|{SEED}".encode()))


def make_split(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    pilot = pd.read_csv(SAMPLE_CSV, dtype={"Case": str})
    excluded = set(pilot.query("split == 'comprobacion'")["Case"])
    forced_test = set(pilot.query("split == 'desarrollo'")["Case"])
    if not (excluded | forced_test) <= set(df["Case"]):
        raise ValueError("Pacientes del piloto que no casan con bus_data.csv (¿tipo de Case?)")
    patients = df.groupby("Case").agg(Device=("Device", "first"), Pathology=("Pathology", "first")).reset_index()
    patients = patients[~patients["Case"].isin(excluded)]
    rng = np.random.default_rng(seed)
    split = {}
    for _, g in patients.groupby(["Device", "Pathology"]):
        cases = list(g["Case"])
        rng.shuffle(cases)
        n_test = round(len(cases) * TEST_FRACTION)
        n_val = round(len(cases) * VAL_FRACTION)
        for i, c in enumerate(cases):
            split[c] = "test" if i < n_test else ("val" if i < n_test + n_val else "train")
    for c in forced_test:
        split[c] = "test"
    out = df[df["Case"].isin(split)].copy()
    out["split"] = out["Case"].map(split)
    return out


def load_native(ids) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    root = busbra_io.default_busbra_root()
    cache = {}
    for image_id in ids:
        img = cv2.imread(str(root / "Images" / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(root / "Masks" / ("mask_" + image_id[4:] + ".png")), cv2.IMREAD_GRAYSCALE) > 0
        cache[image_id] = (img, mask)
    return cache


def stencils_at(shape, points, rng) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    for x, y in points:
        half = int(rng.integers(3, 7))
        if rng.random() < 0.5:
            cv2.line(mask, (x - half, y), (x + half, y), 1, 1)
            cv2.line(mask, (x, y - half), (x, y + half), 1, 1)
        else:
            cv2.line(mask, (x - half, y - half), (x + half, y + half), 1, 1)
            cv2.line(mask, (x - half, y + half), (x + half, y - half), 1, 1)
    return cv2.dilate(mask, np.ones((3, 3), np.uint8)).astype(bool)


def contour_points(lesion: np.ndarray, rng, n: int) -> list[tuple[int, int]]:
    contours, _ = cv2.findContours(lesion.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = max(contours, key=cv2.contourArea)[:, 0, :]
    return [tuple(int(v) for v in pts[i]) for i in rng.choice(len(pts), size=n, replace=False)]


def far_points(lesion: np.ndarray, rng, n: int, min_dist: int = PROBE_MIN_DIST, margin: int = 15) -> list[tuple[int, int]]:
    dist = cv2.distanceTransform((~lesion).astype(np.uint8), cv2.DIST_L2, 5)
    dist[:margin], dist[-margin:], dist[:, :margin], dist[:, -margin:] = 0, 0, 0, 0
    ys, xs = np.nonzero(dist >= min_dist)
    if len(xs) < n:
        return []
    idx = rng.choice(len(xs), size=n, replace=False)
    return [(int(xs[i]), int(ys[i])) for i in idx]


def arm_image(arm: str, image_id: str, img: np.ndarray, lesion: np.ndarray) -> np.ndarray:
    if arm in ("O", "aug_cruces"):
        return img
    rng = image_rng(image_id, "E_borde")
    edits = stencils_at(img.shape, contour_points(lesion, rng, int(rng.integers(2, 5))), rng)
    if arm == "E_borde_R":
        edits |= random_edit_mask(img.shape, image_rng(image_id, "R"), forbidden=edits)
    return inpaint(img, edits, "telea")


def insert_random_crosses(img: np.ndarray, rng) -> np.ndarray:
    h, w = img.shape
    out = img
    background = cv2.medianBlur(img, 15)
    for _ in range(int(rng.integers(2, 5))):
        half = int(rng.integers(3, 6))
        x, y = int(rng.integers(half + 10, w - half - 10)), int(rng.integers(half + 10, h - half - 10))
        level = 250.0 if rng.random() < 0.4 else min(255.0, float(background[y, x]) + rng.uniform(35, 60))
        out, _ = render_synthetic_cross(out, x, y, half, "+" if rng.random() < 0.7 else "x", level)
    return out


def to_tensor(img: np.ndarray) -> torch.Tensor:
    x = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = (np.repeat(x[..., None], 3, axis=2) - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def mask_tensor(mask: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(cv2.resize(mask.astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)[None].astype(np.float32))


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------

class ClassSegNet(nn.Module):
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1)
        self.layer2, self.layer3, self.layer4 = r.layer2, r.layer3, r.layer4
        self.cls = nn.Linear(512, 1)
        self.lat = nn.ModuleList([nn.Conv2d(c, 64, 1) for c in (128, 256, 512)])
        self.seg = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 1, 1))

    def forward(self, x):
        f2 = self.layer2(self.stem(x))
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        logit = self.cls(F.adaptive_avg_pool2d(f4, 1).flatten(1)).squeeze(1)
        size = f2.shape[-2:]
        fused = sum(F.interpolate(l(f), size=size, mode="bilinear", align_corners=False)
                    for l, f in zip(self.lat, (f2, f3, f4)))
        seg = F.interpolate(self.seg(fused), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logit, seg


def dice_loss(seg_logit, target):
    p = torch.sigmoid(seg_logit)
    inter = (p * target).sum((1, 2, 3))
    return (1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)).mean()


def batches(items, shuffle, rng):
    order = rng.permutation(len(items)) if shuffle else np.arange(len(items))
    for i in range(0, len(items), BATCH):
        yield [items[j] for j in order[i:i + BATCH]]


def train_arm(arm: str, split: pd.DataFrame, native: dict, log, seed: int = SEED, ckpt_path=None) -> ClassSegNet:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows = {s: split[split["split"] == s] for s in ("train", "val")}
    prepared = {}
    for s, g in rows.items():
        prepared[s] = [(r.ID, arm_image(arm if s == "train" else "O", r.ID, *native[r.ID]), native[r.ID][1],
                        float(r.Pathology == "malignant")) for r in g.itertuples()]
    pos_weight = torch.tensor((1 - rows["train"]["Pathology"].eq("malignant").mean())
                              / rows["train"]["Pathology"].eq("malignant").mean())
    model = ClassSegNet()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    best, best_loss = None, np.inf
    for epoch in range(EPOCHS):
        model.train()
        t0, total = time.time(), 0.0
        for batch in batches(prepared["train"], True, rng):
            imgs = []
            for image_id, img, _, _ in batch:
                if arm == "aug_cruces" and rng.random() < 0.5:
                    img = insert_random_crosses(img, rng)
                imgs.append(img)
            flip = rng.random(len(batch)) < 0.5
            x = torch.stack([to_tensor(np.fliplr(im) if f else im) for im, f in zip(imgs, flip)])
            m = torch.stack([mask_tensor(np.fliplr(b[2]) if f else b[2]) for b, f in zip(batch, flip)])
            y = torch.tensor([b[3] for b in batch])
            logit, seg = model(x)
            loss = (F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_weight)
                    + F.binary_cross_entropy_with_logits(seg, m) + dice_loss(seg, m))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(batch)
        sched.step()
        val_loss = evaluate_loss(model, prepared["val"], pos_weight)
        log(f"[{arm}] época {epoch + 1}/{EPOCHS} train={total / len(prepared['train']):.3f} "
            f"val={val_loss:.3f} ({time.time() - t0:.0f}s)")
        if val_loss < best_loss:
            best_loss, best = val_loss, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best)
    model.eval()
    ckpt_path = ckpt_path or CKPT_DIR / f"{arm}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best, ckpt_path)
    return model


@torch.no_grad()
def evaluate_loss(model, items, pos_weight) -> float:
    model.eval()
    total = 0.0
    for batch in batches(items, False, None):
        x = torch.stack([to_tensor(b[1]) for b in batch])
        m = torch.stack([mask_tensor(b[2]) for b in batch])
        y = torch.tensor([b[3] for b in batch])
        logit, seg = model(x)
        total += (F.binary_cross_entropy_with_logits(logit, y, pos_weight=pos_weight)
                  + F.binary_cross_entropy_with_logits(seg, m) + dice_loss(seg, m)).item() * len(batch)
    return total / len(items)


@torch.no_grad()
def predict(model, imgs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    probs, segs = [], []
    for i in range(0, len(imgs), BATCH):
        logit, seg = model(torch.stack([to_tensor(im) for im in imgs[i:i + BATCH]]))
        probs.append(torch.sigmoid(logit).numpy())
        segs.append(torch.sigmoid(seg)[:, 0].numpy())
    return np.concatenate(probs), np.concatenate(segs)


# ---------------------------------------------------------------------------
# Evaluación y sondas
# ---------------------------------------------------------------------------

def scale_points(points, shape):
    h, w = shape
    return [(int(round(x * SIZE / w)), int(round(y * SIZE / h))) for x, y in points]


def site_mean(seg: np.ndarray, pts) -> float:
    vals = []
    for x, y in pts:
        y0, y1, x0, x1 = max(0, y - PROBE_WINDOW), y + PROBE_WINDOW + 1, max(0, x - PROBE_WINDOW), x + PROBE_WINDOW + 1
        vals.append(seg[y0:y1, x0:x1].mean())
    return float(np.mean(vals))


def dice(seg: np.ndarray, mask: np.ndarray) -> float:
    target = cv2.resize(mask.astype(np.uint8), (SIZE, SIZE), interpolation=cv2.INTER_NEAREST).astype(bool)
    pred = seg > 0.5
    return float(2 * (pred & target).sum() / (pred.sum() + target.sum() + 1e-6))


def build_probes(test: pd.DataFrame, native: dict) -> dict:
    """Versiones de test fijas para todas las arquitecturas (misma semilla por imagen)."""
    probes = {"edicion": [], "cruz_brillante": [], "cruz_tenue": []}
    for r in test.itertuples():
        img, lesion = native[r.ID]
        rng = image_rng(r.ID, "probe")
        pts = far_points(lesion, rng, PROBE_SITES)
        if not pts:
            continue
        probes["edicion"].append((r.ID, inpaint(img, stencils_at(img.shape, pts, rng), "telea"), pts))
        background = cv2.medianBlur(img, 15)
        for kind in ("cruz_brillante", "cruz_tenue"):
            out = img
            for x, y in pts:
                level = 250.0 if kind == "cruz_brillante" else min(255.0, float(background[y, x]) + 45.0)
                out, _ = render_synthetic_cross(out, x, y, 4, "+", level)
            probes[kind].append((r.ID, out, pts))
    return probes


def build_removal(test: pd.DataFrame, native: dict, pilot_split: str = "desarrollo") -> list:
    annotations = json.loads(POINTS_JSON.read_text(encoding="utf-8"))
    pilot = pd.read_csv(SAMPLE_CSV).query("split == @pilot_split and cruces == 'si'")
    out = []
    for p in pilot.itertuples():
        img, lesion = native[p.ID]
        ann = annotations[p.pilot_id]["points"]
        marks, _ = mark_mask_from_points(img, [(a["x"], a["y"]) for a in ann], kinds=[a["kind"] for a in ann])
        rng = image_rng(p.ID, "placebo")
        plc = placebo_mask(img, marks, forbidden=marks, rng=rng, lesion=lesion)
        cross_pts = [(a["x"], a["y"]) for a in ann if a["kind"] == "cruz"]
        out.append((p.ID, inpaint(img, marks, "telea"), inpaint(img, plc, "telea") if plc is not None else img, cross_pts))
    return out


def evaluate_arm(arm, model, test, native, probes, removal) -> tuple[list[dict], list[dict]]:
    ids = list(test["ID"])
    prob, seg = predict(model, [native[i][0] for i in ids])
    base = {i: (p, s) for i, p, s in zip(ids, prob, seg)}
    y = test["Pathology"].eq("malignant").to_numpy()
    metrics = []
    dices = np.array([dice(base[i][1], native[i][1]) for i in ids])
    for name, sel in [("todas", np.ones(len(ids), bool)), ("con_cruces", test["cruces"].eq("si").to_numpy()),
                      ("sin_cruces", test["cruces"].eq("no").to_numpy())] + \
                     [(d.split(" @")[0], test["Device"].eq(d).to_numpy()) for d in sorted(test["Device"].unique())]:
        auc = roc_auc_score(y[sel], prob[sel]) if len(set(y[sel])) == 2 else np.nan
        metrics.append({"brazo": arm, "subgrupo": name, "n": int(sel.sum()), "auroc": auc, "dice": dices[sel].mean()})

    rows = []
    for kind, items in probes.items():
        p_prob, p_seg = predict(model, [im for _, im, _ in items])
        for (image_id, img, pts), pp, ps in zip(items, p_prob, p_seg):
            sp = scale_points(pts, native[image_id][0].shape)
            rows.append({"brazo": arm, "sonda": kind, "ID": image_id,
                         "seg_sitio_antes": site_mean(base[image_id][1], sp), "seg_sitio_despues": site_mean(ps, sp),
                         "p_antes": base[image_id][0], "p_despues": float(pp)})
    rows += evaluate_removal(arm, model, native, removal)
    return metrics, rows


def evaluate_removal(arm, model, native, removal, probe_name: str = "retirada_T_vs_P") -> list[dict]:
    rows = []
    t_prob, t_seg = predict(model, [t for _, t, _, _ in removal])
    p_prob, p_seg = predict(model, [p for _, _, p, _ in removal])
    for (image_id, _, _, pts), tp, ts, pp, ps in zip(removal, t_prob, t_seg, p_prob, p_seg):
        sp = scale_points(pts, native[image_id][0].shape)
        lesion = native[image_id][1]
        rows.append({"brazo": arm, "sonda": probe_name, "ID": image_id,
                     "seg_sitio_antes": site_mean(ps, sp), "seg_sitio_despues": site_mean(ts, sp),
                     "p_antes": float(pp), "p_despues": float(tp),
                     "dice_antes": dice(ps, lesion), "dice_despues": dice(ts, lesion)})
    return rows


def summarize(probes: pd.DataFrame) -> pd.DataFrame:
    probes = probes.assign(delta_seg=probes["seg_sitio_despues"] - probes["seg_sitio_antes"],
                           delta_p=probes["p_despues"] - probes["p_antes"])
    agg = {"n": ("ID", "size"), "delta_seg_media": ("delta_seg", "mean"),
           "delta_seg_p90": ("delta_seg", lambda s: s.quantile(0.9)),
           "frac_sitio_supera_0_5": ("seg_sitio_despues", lambda s: (s > 0.5).mean()),
           "delta_p_media": ("delta_p", "mean"), "abs_delta_p_media": ("delta_p", lambda s: s.abs().mean())}
    out = probes.groupby(["sonda", "brazo"]).agg(**agg)
    if "dice_antes" in probes:
        rem = probes.dropna(subset=["dice_antes"])
        out = out.join((rem["dice_despues"] - rem["dice_antes"]).groupby([rem["sonda"], rem["brazo"]]).mean()
                       .rename("delta_dice_media"))
    return out


def main(arms) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "log.txt"

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    torch.set_num_threads(12)
    df = load_labeled_metadata()
    split = make_split(df)
    split[["ID", "Case", "Device", "Pathology", "cruces", "split"]].to_csv(OUT_DIR / "split.csv", index=False)
    log(f"Partición: {split.groupby('split')['Case'].nunique().to_dict()} pacientes; "
        f"{split['split'].value_counts().to_dict()} imágenes")
    native = load_native(split["ID"])
    test = split[split["split"] == "test"]
    probes = build_probes(test, native)
    removal = build_removal(test, native)
    log(f"Sondas: { {k: len(v) for k, v in probes.items()} }, retirada: {len(removal)} imágenes")

    all_metrics, all_rows = [], []
    for arm in arms:
        model = train_arm(arm, split, native, log)
        metrics, rows = evaluate_arm(arm, model, test, native, probes, removal)
        all_metrics += metrics
        all_rows += rows
        pd.DataFrame(all_metrics).to_csv(OUT_DIR / "metricas.csv", index=False)
        pd.DataFrame(all_rows).to_csv(OUT_DIR / "sondas.csv", index=False)
        log(pd.DataFrame(metrics).round(3).to_string(index=False))
    summary = summarize(pd.DataFrame(all_rows))
    summary.to_csv(OUT_DIR / "resumen_sondas.csv")
    log(summary.round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    main(parser.parse_args().arms)
