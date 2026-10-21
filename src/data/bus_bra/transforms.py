"""Preprocesamiento comun de Q1: recorte conservador de margenes negros + letterbox + normalizacion
(sin CLAHE ni ajuste de contraste).

Imagen (uint8, gris) -> recorte de margenes negros (solo pixeles, nunca la mascara) -> letterbox a SIZE x SIZE (proporcion conservada, relleno negro) ->
/255 -> 3 canales -> normalizacion ImageNet. La mascara recibe la misma transformacion
geometrica (vecino mas cercano, relleno 0). `LetterboxInfo` permite deshacerla.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

SIZE = 224
DARK_MAX = 10          # un pixel <= DARK_MAX cuenta como "negro"
MIN_MARGIN_FRAC = 0.02  # solo se recorta un eje si el margen total quitado es >= 2 % de su tamano
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class LetterboxInfo:
    orig_h: int
    orig_w: int
    new_h: int
    new_w: int
    top: int
    left: int
    size: int = SIZE
    crop_top: int = 0
    crop_bottom: int = 0
    crop_left: int = 0
    crop_right: int = 0


def _lead(flags: np.ndarray) -> int:
    idx = np.flatnonzero(~flags)
    return len(flags) if len(idx) == 0 else int(idx[0])


def crop_box(image: np.ndarray, dark_max: int = DARK_MAX, min_frac: float = MIN_MARGIN_FRAC) -> tuple[int, int, int, int]:
    """(top, bottom, left, right) = filas/columnas a quitar por lado. Solo mira los pixeles de la imagen."""
    h, w = image.shape
    dark_rows, dark_cols = image.max(axis=1) <= dark_max, image.max(axis=0) <= dark_max
    t, b = _lead(dark_rows), _lead(dark_rows[::-1])
    l, r = _lead(dark_cols), _lead(dark_cols[::-1])
    if t + b >= h or l + r >= w:  # imagen casi vacia: no tocar
        return 0, 0, 0, 0
    if (t + b) < min_frac * h:
        t = b = 0
    if (l + r) < min_frac * w:
        l = r = 0
    return t, b, l, r


def letterbox_params(h: int, w: int, size: int = SIZE, crop: tuple[int, int, int, int] = (0, 0, 0, 0)) -> LetterboxInfo:
    """h, w = tamano ORIGINAL; `crop` = (top, bottom, left, right) ya aplicado antes del letterbox."""
    t, b, l, r = crop
    ch, cw = h - t - b, w - l - r
    scale = size / max(ch, cw)
    new_h, new_w = max(1, round(ch * scale)), max(1, round(cw * scale))
    return LetterboxInfo(h, w, new_h, new_w, (size - new_h) // 2, (size - new_w) // 2, size, t, b, l, r)


def _apply(arr: np.ndarray, info: LetterboxInfo, interpolation: int) -> np.ndarray:
    resized = cv2.resize(arr, (info.new_w, info.new_h), interpolation=interpolation)
    out = np.zeros((info.size, info.size), dtype=arr.dtype)
    out[info.top:info.top + info.new_h, info.left:info.left + info.new_w] = resized
    return out


def _crop(arr: np.ndarray, info: LetterboxInfo) -> np.ndarray:
    h, w = arr.shape[:2]
    return arr[info.crop_top:h - info.crop_bottom, info.crop_left:w - info.crop_right]


def letterbox_image(image: np.ndarray, size: int = SIZE, crop_margins: bool = False) -> tuple[np.ndarray, LetterboxInfo]:
    """Recorte opcional de margenes negros + letterbox. `info` registra ambos para poder deshacerlos."""
    crop = crop_box(image) if crop_margins else (0, 0, 0, 0)
    info = letterbox_params(*image.shape[:2], size, crop)
    return _apply(_crop(image, info), info, cv2.INTER_AREA), info


def letterbox_mask(mask: np.ndarray, info: LetterboxInfo) -> np.ndarray:
    """Misma caja de recorte y mismo letterbox que la imagen (vecino mas cercano, relleno 0)."""
    return _apply(_crop(mask, info), info, cv2.INTER_NEAREST)


def unletterbox(arr: np.ndarray, info: LetterboxInfo, interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    """Devuelve un mapa SIZE x SIZE (p. ej. Grad-CAM) al espacio de la imagen ORIGINAL, rellenando con 0
    los margenes que se recortaron."""
    crop = arr[info.top:info.top + info.new_h, info.left:info.left + info.new_w]
    ch = info.orig_h - info.crop_top - info.crop_bottom
    cw = info.orig_w - info.crop_left - info.crop_right
    back = cv2.resize(crop, (cw, ch), interpolation=interpolation)
    out = np.zeros((info.orig_h, info.orig_w), dtype=back.dtype)
    out[info.crop_top:info.crop_top + ch, info.crop_left:info.crop_left + cw] = back
    return out


def normalize(image_u8: np.ndarray) -> np.ndarray:
    """uint8 HxW -> float32 3xHxW normalizado con ImageNet. Sin recorte de percentiles ni CLAHE."""
    x = image_u8.astype(np.float32) / 255.0
    return (np.stack([x] * 3, axis=0) - MEAN[:, None, None]) / STD[:, None, None]
