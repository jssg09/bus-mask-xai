import numpy as np

from src.data.bus_bra.transforms import letterbox_image, letterbox_mask, normalize, unletterbox


def _scene(h=60, w=100):
    img = np.zeros((h, w), np.uint8)
    mask = np.zeros((h, w), np.uint8)
    img[20:40, 30:70] = 200
    mask[20:40, 30:70] = 1
    return img, mask


def test_output_size_and_aspect_ratio_kept():
    img, _ = _scene()
    out, info = letterbox_image(img, 224)
    assert out.shape == (224, 224)
    assert abs(info.new_w / info.new_h - 100 / 60) < 0.03
    assert max(info.new_h, info.new_w) == 224


def test_padding_is_black_and_centered():
    img, _ = _scene()
    out, info = letterbox_image(np.full((60, 100), 90, np.uint8), 224)
    assert out[:info.top].sum() == 0 and out[info.top + info.new_h:].sum() == 0
    assert abs(info.top - (224 - info.new_h - info.top)) <= 1


def test_mask_aligned_with_image():
    img, mask = _scene()
    out, info = letterbox_image(img, 224)
    m = letterbox_mask(mask, info)
    assert set(np.unique(m)) <= {0, 1}
    bright = out > 100
    assert (bright & (m == 1)).sum() / max(bright.sum(), 1) > 0.9  # lo brillante cae dentro de la mascara
    assert (m == 1).sum() / max(bright.sum(), 1) < 1.1


def test_unletterbox_recovers_mask():
    _, mask = _scene()
    _, info = letterbox_image(mask * 255, 224)
    back = unletterbox(letterbox_mask(mask, info).astype(np.float32), info, interpolation=0)
    assert back.shape == mask.shape
    inter = ((back > 0.5) & (mask == 1)).sum()
    assert inter / ((back > 0.5) | (mask == 1)).sum() > 0.8


def test_normalize_has_no_contrast_adjustment():
    x = normalize(np.array([[0, 255]], np.uint8))
    assert x.shape == (3, 1, 2)
    assert np.isclose(x[0, 0, 0], (0 - 0.485) / 0.229) and np.isclose(x[0, 0, 1], (1 - 0.485) / 0.229)


def test_crop_removes_black_margins_and_roundtrips():
    from src.data.bus_bra.transforms import crop_box

    img = np.zeros((100, 140), np.uint8)
    img[:, 20:120] = 120
    mask = np.zeros((100, 140), np.uint8)
    mask[40:60, 50:90] = 1
    assert crop_box(img) == (0, 0, 20, 20)
    lb, info = letterbox_image(img, 224, crop_margins=True)
    assert (info.crop_left, info.crop_right) == (20, 20) and info.new_w == info.new_h == 224
    lm = letterbox_mask(mask, info)
    assert lm.sum() > 0 and (lm.astype(bool) & (lb == 0)).sum() == 0  # mascara solo sobre imagen
    back = unletterbox(lm.astype(np.float32), info, interpolation=0)
    assert back.shape == mask.shape  # vuelve al espacio ORIGINAL, no al recortado
    assert ((back > 0.5) & (mask == 1)).sum() / ((back > 0.5) | (mask == 1)).sum() > 0.8


def test_crop_never_touches_content_or_small_margins():
    from src.data.bus_bra.transforms import crop_box

    img = np.full((100, 100), 90, np.uint8)
    assert crop_box(img) == (0, 0, 0, 0)
    img[:, :1] = 0  # margen de 1 px (< 2 %): no se recorta
    assert crop_box(img) == (0, 0, 0, 0)
    assert crop_box(np.zeros((50, 50), np.uint8)) == (0, 0, 0, 0)  # imagen vacia: no tocar
