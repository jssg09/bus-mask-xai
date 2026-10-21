"""Smoke test: ResNet18 (ImageNet) clasifica benigno/maligno en BUS-BRA original.

No es el modelo de referencia: pocas epocas, una semilla. Comprueba que la loss baja y
que el AUROC en validacion es razonable. Registra la configuracion en un JSON.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.data import busbra_io
from src.data.bus_bra.dataset import BusBraDataset
from src.data.bus_bra.splits import SPLIT_CSV


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def evaluate(model, loader, device) -> float:
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for b in loader:
            ps.append(torch.sigmoid(model(b["image"].to(device)).squeeze(1)).cpu())
            ys.append(b["label"])
    return roc_auc_score(torch.cat(ys).numpy(), torch.cat(ps).numpy())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=20261018)
    ap.add_argument("--limit", type=int, default=0, help="usa solo N imagenes por particion (depuracion)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    split = pd.read_csv(SPLIT_CSV, dtype={"Case": str})
    parts = {k: split[split.split == k] for k in ("train", "val")}
    if args.limit:
        parts = {k: v.sample(min(args.limit, len(v)), random_state=args.seed) for k, v in parts.items()}
    train_ds = BusBraDataset(parts["train"], augment=True, seed=args.seed)
    val_ds = BusBraDataset(parts["val"])
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0)
    val_dl = DataLoader(val_ds, batch_size=args.batch, num_workers=0)

    device = pick_device()
    model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, 1)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()

    log = []
    for epoch in range(args.epochs):
        model.train()
        t0, losses = time.time(), []
        for b in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(b["image"].to(device)).squeeze(1), b["label"].to(device))
            loss.backward()
            opt.step()
            losses.append(loss.item())
        auc = evaluate(model, val_dl, device)
        log.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_auroc": float(auc)})
        print(log[-1], f"{time.time() - t0:.0f}s")

    out = busbra_io.REPO_ROOT / "reports" / "smoke_test"
    out.mkdir(parents=True, exist_ok=True)
    (out / "smoke_resnet18.json").write_text(
        json.dumps({"config": vars(args), "device": str(device), "log": log}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
