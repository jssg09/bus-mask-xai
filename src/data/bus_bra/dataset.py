"""Dataset de BUS-BRA original: imagen preprocesada + etiqueta + mascara (como objetivo, nunca entrada)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data import busbra_io
from src.data.bus_bra.transforms import SIZE, letterbox_image, letterbox_mask, normalize

MANIFEST_CSV = busbra_io.REPO_ROOT / "reports" / "data_audit" / "bus_bra_image_manifest.csv"


class BusBraDataset(Dataset):
    """`split_df`: salida de `make_split` filtrada a una particion. `augment` solo en train."""

    def __init__(self, split_df: pd.DataFrame, root: Path | None = None, size: int = SIZE,
                 augment: bool = False, manifest: pd.DataFrame | None = None, seed: int = 0,
                 crop_margins: bool = True):
        manifest = pd.read_csv(MANIFEST_CSV) if manifest is None else manifest
        cols = ["ID", "calc_image_relpath", "calc_mask_relpath"]
        self.df = split_df.merge(manifest[cols], on="ID", how="left", validate="one_to_one").reset_index(drop=True)
        self.root = root or busbra_io.default_busbra_root()
        self.size = size
        self.augment = augment
        self.crop_margins = crop_margins
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.df)

    def _read(self, relpath: str) -> np.ndarray:
        img = cv2.imread(str(self.root / relpath), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(self.root / relpath)
        return img

    def __getitem__(self, i: int) -> dict:
        row = self.df.iloc[i]
        image, info = letterbox_image(self._read(row.calc_image_relpath), self.size, self.crop_margins)
        mask = letterbox_mask((self._read(row.calc_mask_relpath) > 127).astype(np.uint8), info)
        if self.augment and self.rng.random() < 0.5:  # flip horizontal; sin rotaciones que deformen la lesion
            image, mask = image[:, ::-1], mask[:, ::-1]
        x = normalize(np.ascontiguousarray(image))
        return {
            "image": torch.from_numpy(np.ascontiguousarray(x)),
            "mask": torch.from_numpy(np.ascontiguousarray(mask)).float().unsqueeze(0),
            "label": torch.tensor(float(row.Pathology == "malignant")),
            # True si este paciente tiene supervision espacial en el presupuesto (sin columna `sup`: siempre)
            "has_mask": torch.tensor(bool(getattr(row, "sup", True))),
            "id": row.ID,
        }
