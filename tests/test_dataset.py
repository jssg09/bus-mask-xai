import pandas as pd

from src.data.bus_bra.dataset import BusBraDataset


def test_dataset_item_shapes_and_label(synthetic_busbra):
    split = pd.DataFrame({"ID": ["bus_0001-l"], "Case": [1], "Pathology": ["malignant"], "split": ["train"]})
    manifest = pd.DataFrame({"ID": ["bus_0001-l"], "calc_image_relpath": ["Images/bus_0001-l.png"],
                             "calc_mask_relpath": ["Masks/mask_0001-l.png"]})
    ds = BusBraDataset(split, root=synthetic_busbra, size=32, manifest=manifest)
    item = ds[0]
    assert item["image"].shape == (3, 32, 32)
    assert item["mask"].shape == (1, 32, 32) and item["mask"].sum() > 0
    assert item["label"] == 1.0
