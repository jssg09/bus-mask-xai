"""Entrenamiento de Q1 para un presupuesto de supervision espacial (0/10/25/100 %).

    python -m src.q1.train --budget 100 --epochs 5 --limit 200      # prueba corta
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.data import busbra_io
from src.data.bus_bra.budgets import BUDGET_CSV
from src.data.bus_bra.dataset import BusBraDataset
from src.q1.losses import LAMBDA, q1_loss
from src.q1.model import ClassSegNet
from src.train import pick_device

OUT_DIR = busbra_io.REPO_ROOT / "reports" / "q1_runs"
CKPT_DIR = busbra_io.REPO_ROOT / "checkpoints" / "q1"
SELECT_BY = "val_cls_loss"  # regla de seleccion de checkpoint: minima BCE de clasificacion en validacion


def dice_score(seg_logit: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    p = (torch.sigmoid(seg_logit) > 0.5).float()
    inter = (p * mask).sum((1, 2, 3))
    return (2 * inter + 1e-6) / (p.sum((1, 2, 3)) + mask.sum((1, 2, 3)) + 1e-6)


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    ys, ps, dices, l_cls = [], [], [], []
    for b in loader:
        logit, seg = model(b["image"].to(device))
        y = b["label"].to(device)
        l_cls.append(torch.nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none").cpu())
        ps.append(torch.sigmoid(logit).cpu())
        ys.append(b["label"])
        dices.append(dice_score(seg, b["mask"].to(device)).cpu())
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    return {"val_cls_loss": float(torch.cat(l_cls).mean()), "val_auroc": float(roc_auc_score(y, p)),
            "val_brier": float(((p - y) ** 2).mean()), "val_dice": float(torch.cat(dices).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, choices=[0, 10, 25, 100], required=True)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lam", type=float, default=LAMBDA)
    ap.add_argument("--seed", type=int, default=20261018)
    ap.add_argument("--limit", type=int, default=0, help="N imagenes por particion (depuracion)")
    ap.add_argument("--prefix", default="short", help="prefijo del JSON de salida (short = prueba corta)")
    ap.add_argument("--tag", default="")
    ap.add_argument("--cross-aug", action="store_true", help="serie principal: cruces sinteticas al azar en train (aug_cruces)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    split = pd.read_csv(BUDGET_CSV, dtype={"Case": str})
    split["sup"] = split[f"sup_{args.budget}"] if args.budget else False
    parts = {k: split[split.split == k] for k in ("train", "val")}
    if args.limit:
        parts = {k: v.sample(min(args.limit, len(v)), random_state=args.seed) for k, v in parts.items()}
    train_dl = DataLoader(BusBraDataset(parts["train"], augment=True, seed=args.seed, cross_aug=args.cross_aug), batch_size=args.batch,
                          shuffle=True, num_workers=0)
    val_dl = DataLoader(BusBraDataset(parts["val"]), batch_size=args.batch, num_workers=0)

    device = pick_device()
    model = ClassSegNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    n_sup = int(parts["train"]["sup"].sum())
    print(f"presupuesto {args.budget} %: {n_sup}/{len(parts['train'])} imagenes de train con mascara; dispositivo {device}")

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{args.prefix}_budget{args.budget}{args.tag}_seed{args.seed}"
    best = None
    log = []
    t_start = time.time()
    for epoch in range(args.epochs):
        model.train()
        t0, acc = time.time(), {"loss": [], "cls": [], "seg": [], "n_sup": 0, "batches": 0, "batches_seg": 0}
        for b in train_dl:
            logit, seg = model(b["image"].to(device))
            loss, l_cls, l_seg = q1_loss(logit, seg, b["label"].to(device), b["mask"].to(device),
                                         b["has_mask"].to(device), args.lam)
            opt.zero_grad()
            loss.backward()
            opt.step()
            acc["loss"].append(loss.item()), acc["cls"].append(l_cls.item()), acc["seg"].append(l_seg.item())
            acc["n_sup"] += int(b["has_mask"].sum())
            acc["batches"] += 1
            acc["batches_seg"] += int(b["has_mask"].any())
        row = {"epoch": epoch + 1, "train_loss": float(np.mean(acc["loss"])), "train_cls": float(np.mean(acc["cls"])),
               "train_seg": float(np.mean(acc["seg"])), "imagenes_supervisadas": acc["n_sup"],
               "lotes": acc["batches"], "lotes_con_seg": acc["batches_seg"], "epoca_s": round(time.time() - t0, 1),
               **evaluate(model, val_dl, device)}
        log.append(row)
        if best is None or row[SELECT_BY] < best[SELECT_BY]:
            best = row
            torch.save(model.state_dict(), CKPT_DIR / f"{stem}.pt")
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}, f"{time.time() - t0:.0f}s")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / f"{stem}.json").write_text(json.dumps(
        {"config": vars(args), "device": str(device), "train_images": len(parts["train"]), "supervised_images": n_sup,
         "select_by": SELECT_BY, "train_seconds": round(time.time() - t_start, 1), "best_epoch": best["epoch"], "best": best, "log": log}, indent=2), encoding="utf-8")
    print(f"mejor epoca {best['epoch']} ({SELECT_BY} = {best[SELECT_BY]:.4f}) -> {CKPT_DIR / (stem + '.pt')}")


if __name__ == "__main__":
    main()
