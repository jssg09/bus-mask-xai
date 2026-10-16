"""Tratamiento de cruces: máscara gráfica a partir de puntos semilla, inpainting
y placebo. Nunca usa la máscara tumoral para decidir dónde editar; el placebo
experimental sí puede usarla para elegir tejido comparable (nota de decisión).

La detección global de cruces falló frente al speckle (ver data_audit/README);
aquí la búsqueda se restringe a una ventana alrededor de cada punto anotado.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.restoration import inpaint_biharmonic

BACKGROUND_MEDIAN = 9
SYMBOL_BACKGROUND_MEDIAN = 15
MIN_RESIDUAL = 10.0
RESIDUAL_MAD_K = 3.0
SYMBOL_RADIUS = 6
MIN_STROKE_PX = 2
FALLBACK_HALF_ARM = 4
DILATE_PX = 1
CROSS_DECORATIONS = False
NOISE_CORRELATION_SIGMA = 1.0
NOISE_AMPLITUDE = 1.0
METHODS = ("telea", "ns", "biharmonic", "telea_speckle")


# ---------------------------------------------------------------------------
# Máscara gráfica
# ---------------------------------------------------------------------------

def _cross_stencil(shape: tuple[int, int], x: int, y: int, half_arm: int) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    h, w = shape
    mask[max(0, y - half_arm): min(h, y + half_arm + 1), min(max(x, 0), w - 1)] = True
    mask[min(max(y, 0), h - 1), max(0, x - half_arm): min(w, x + half_arm + 1)] = True
    return mask


def seeded_mark_mask(image: np.ndarray, x: float, y: float) -> tuple[np.ndarray, bool]:
    """Símbolo junto a la cruz (dígito, asterisco): píxeles de la caja de radio
    SYMBOL_RADIUS cuyo residuo supera el ruido del anillo exterior, cerrando huecos
    entre trazos. Si no hay nada claro, plantilla en cruz. Devuelve (máscara, usó_plantilla)."""
    h, w = image.shape
    xi, yi = int(round(x)), int(round(y))
    outer = 2 * SYMBOL_RADIUS
    x0, x1 = max(0, xi - outer), min(w, xi + outer + 1)
    y0, y1 = max(0, yi - outer), min(h, yi + outer + 1)

    # mediana ancha: con 9x9 el propio dígito sube el fondo y se pierden trazos
    background = cv2.medianBlur(image, SYMBOL_BACKGROUND_MEDIAN).astype(np.float32)
    residual = np.abs(image.astype(np.float32) - background)[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0 - yi: y1 - yi, x0 - xi: x1 - xi]
    box = (np.abs(yy) <= SYMBOL_RADIUS) & (np.abs(xx) <= SYMBOL_RADIUS)
    ring = residual[~box]
    threshold = max(MIN_RESIDUAL, float(np.median(ring) + RESIDUAL_MAD_K * ring.std()))

    candidate = ((residual > threshold) & box).astype(np.uint8)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) & box
    n, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), connectivity=8)
    keep = [lab for lab in range(1, n) if stats[lab, cv2.CC_STAT_AREA] >= MIN_STROKE_PX]

    mask = np.zeros_like(image, dtype=bool)
    if keep:
        mask[y0:y1, x0:x1] = np.isin(labels, keep)
        return mask, False
    return _cross_stencil(image.shape, xi, yi, FALLBACK_HALF_ARM), True


def mark_mask_from_points(image: np.ndarray, points: list[tuple[float, float]], dilate_px: int = DILATE_PX,
                          kinds: list[str] | None = None,
                          cross_decorations: bool = CROSS_DECORATIONS) -> tuple[np.ndarray, int]:
    """'cruz' -> ajuste paramétrico de cruz (+ adornos: círculos, puntos y muescas que
    algunos calibres llevan alrededor); 'otro' (dígitos, asteriscos) -> caja semilla."""
    kinds = kinds or ["cruz"] * len(points)
    mask = np.zeros_like(image, dtype=bool)
    n_fallback = 0
    for (x, y), kind in zip(points, kinds):
        if kind == "cruz":
            m = fit_cross_mask(image, x, y)
            used_fallback = False
            if cross_decorations:
                decorations, no_symbol = seeded_mark_mask(image, x, y)
                if not no_symbol:
                    m |= decorations
        else:
            m, used_fallback = seeded_mark_mask(image, x, y)
        mask |= m
        n_fallback += int(used_fallback)
    if dilate_px:
        mask = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=dilate_px).astype(bool)
    return mask, n_fallback


ARM_DIRECTIONS = {"+": [(1, 0), (-1, 0), (0, 1), (0, -1)], "x": [(1, 1), (-1, -1), (1, -1), (-1, 1)]}
CENTER_SEARCH_PX = 3
MIN_HALF_ARM = 2
MAX_HALF_ARM = 9
ARM_STOP_K = 1.0


def fit_cross_mask(image: np.ndarray, x: float, y: float) -> np.ndarray:
    """Ajusta una cruz '+' o 'x' de 1 px cerca del clic: elige centro, forma y signo
    (más clara u oscura que el fondo) por respuesta media sobre brazos cortos, y luego
    alarga cada brazo mientras el residuo supere ARM_STOP_K desviaciones del entorno.
    Funciona con cruces tenues porque solo compara contra el fondo inmediato."""
    h, w = image.shape
    residual = image.astype(np.float32) - cv2.medianBlur(image, BACKGROUND_MEDIAN).astype(np.float32)
    xi, yi = int(round(x)), int(round(y))
    y0, y1 = max(0, yi - 15), min(h, yi + 16)
    x0, x1 = max(0, xi - 15), min(w, xi + 16)
    local_std = float(np.std(residual[y0:y1, x0:x1])) + 1e-6

    def inside(px, py):
        return 0 <= px < w and 0 <= py < h

    best = None
    for sign in (1.0, -1.0):
        for shape, dirs in ARM_DIRECTIONS.items():
            for cy in range(yi - CENTER_SEARCH_PX, yi + CENTER_SEARCH_PX + 1):
                for cx in range(xi - CENTER_SEARCH_PX, xi + CENTER_SEARCH_PX + 1):
                    pts = [(cx + dx * k, cy + dy * k) for dx, dy in dirs for k in range(1, MIN_HALF_ARM + 2)]
                    pts = [(px, py) for px, py in pts if inside(px, py)]
                    if not pts:
                        continue
                    score = sign * float(np.mean([residual[py, px] for px, py in pts]))
                    if best is None or score > best[0]:
                        best = (score, sign, shape, cx, cy)

    _, sign, shape, cx, cy = best
    mask = np.zeros_like(image, dtype=bool)
    if inside(cx, cy):
        mask[cy, cx] = True
    for dx, dy in ARM_DIRECTIONS[shape]:
        for k in range(1, MAX_HALF_ARM + 1):
            px, py = cx + dx * k, cy + dy * k
            if not inside(px, py):
                break
            if k > MIN_HALF_ARM and sign * residual[py, px] < ARM_STOP_K * local_std:
                break
            mask[py, px] = True
    return mask


# ---------------------------------------------------------------------------
# Inpainting
# ---------------------------------------------------------------------------

def inpaint(image: np.ndarray, mask: np.ndarray, method: str, rng: np.random.Generator | None = None) -> np.ndarray:
    if not mask.any():
        return image.copy()
    m8 = mask.astype(np.uint8) * 255
    if method == "telea":
        out = cv2.inpaint(image, m8, 3, cv2.INPAINT_TELEA)
    elif method == "ns":
        out = cv2.inpaint(image, m8, 3, cv2.INPAINT_NS)
    elif method == "biharmonic":
        out = np.clip(inpaint_biharmonic(image.astype(np.float64) / 255.0, mask) * 255.0, 0, 255).astype(np.uint8)
    elif method == "telea_speckle":
        out = _telea_speckle_fill(image, mask, rng or np.random.default_rng(0))
    else:
        raise ValueError(f"Método desconocido: {method}")
    result = image.copy()
    result[mask] = out[mask]
    return result


def _telea_speckle_fill(image: np.ndarray, mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Telea como fondo suave + ruido con la desviación del speckle del anillo vecino
    (evita la mancha lisa que delata la edición)."""
    smooth = cv2.inpaint(image, mask.astype(np.uint8) * 255, 3, cv2.INPAINT_TELEA).astype(np.float32)
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=4).astype(bool) & ~mask
    background = cv2.medianBlur(image, BACKGROUND_MEDIAN).astype(np.float32)
    sigma = float(np.std(image[ring].astype(np.float32) - background[ring])) if ring.any() else 0.0
    # ruido correlacionado espacialmente: el speckle no es ruido blanco píxel a píxel
    white = rng.normal(0.0, 1.0, size=image.shape).astype(np.float32)
    correlated = cv2.GaussianBlur(white, (0, 0), NOISE_CORRELATION_SIGMA)
    correlated *= NOISE_AMPLITUDE * sigma / (correlated.std() + 1e-6)
    noisy = smooth + correlated
    return np.clip(noisy, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Ediciones de relleno aleatorias (descorrelación de la firma de edición)
# ---------------------------------------------------------------------------

RANDOM_EDITS_RANGE = (3, 6)
RANDOM_EDIT_HALF_ARM = (3, 6)
RANDOM_EDIT_MARGIN = 10


def random_edit_mask(shape: tuple[int, int], rng: np.random.Generator, forbidden: np.ndarray | None = None,
                     n_sites: int | None = None) -> np.ndarray:
    """Plantillas en cruz (+/x, 1 px, dilatadas como la máscara gráfica) en posiciones
    uniformes de la imagen. Nunca recibe la máscara tumoral: la firma de edición deja de
    concentrarse en el borde de la lesión. `forbidden` evita caer sobre marcas reales."""
    h, w = shape
    blocked = np.zeros(shape, dtype=bool) if forbidden is None else cv2.dilate(
        forbidden.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=3).astype(bool)
    n_sites = int(rng.integers(RANDOM_EDITS_RANGE[0], RANDOM_EDITS_RANGE[1] + 1)) if n_sites is None else n_sites
    mask = np.zeros(shape, dtype=bool)
    placed = 0
    for _ in range(n_sites * 50):
        if placed == n_sites:
            break
        half_arm = int(rng.integers(RANDOM_EDIT_HALF_ARM[0], RANDOM_EDIT_HALF_ARM[1] + 1))
        lo = RANDOM_EDIT_MARGIN + half_arm
        if h - lo <= lo or w - lo <= lo:
            break
        x, y = int(rng.integers(lo, w - lo)), int(rng.integers(lo, h - lo))
        stencil = np.zeros(shape, dtype=np.uint8)
        if rng.random() < 0.5:
            cv2.line(stencil, (x - half_arm, y), (x + half_arm, y), 1, 1)
            cv2.line(stencil, (x, y - half_arm), (x, y + half_arm), 1, 1)
        else:
            cv2.line(stencil, (x - half_arm, y - half_arm), (x + half_arm, y + half_arm), 1, 1)
            cv2.line(stencil, (x - half_arm, y + half_arm), (x + half_arm, y - half_arm), 1, 1)
        stencil = cv2.dilate(stencil, np.ones((3, 3), np.uint8), iterations=DILATE_PX).astype(bool)
        if (stencil & (blocked | mask)).any():
            continue
        mask |= stencil
        placed += 1
    return mask


def treat_with_random_edits(image: np.ndarray, mark_mask: np.ndarray, rng: np.random.Generator,
                            method: str = "telea") -> tuple[np.ndarray, np.ndarray]:
    """T+R: borra las marcas (mark_mask, puede estar vacía) y añade ediciones de relleno
    aleatorias con el mismo método. Devuelve (imagen, máscara total editada)."""
    edits = mark_mask | random_edit_mask(image.shape, rng, forbidden=mark_mask)
    return inpaint(image, edits, method, rng), edits


# ---------------------------------------------------------------------------
# Placebo: misma forma, otra posición en tejido comparable sin símbolos
# ---------------------------------------------------------------------------

def placebo_mask(image: np.ndarray, edit_mask: np.ndarray, forbidden: np.ndarray,
                 rng: np.random.Generator, lesion: np.ndarray | None = None, tries: int = 400) -> np.ndarray | None:
    """Traslada cada componente de edit_mask a una posición sin marcas con intensidad
    media del anillo parecida y, si hay máscara tumoral, distancia al borde parecida."""
    h, w = image.shape
    blocked = cv2.dilate(forbidden.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=6).astype(bool)
    background = cv2.medianBlur(image, 15).astype(np.float32)
    border_dist = None
    if lesion is not None and lesion.any():
        edge = cv2.morphologyEx(lesion.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        border_dist = cv2.distanceTransform((edge == 0).astype(np.uint8), cv2.DIST_L2, 5)

    out = np.zeros_like(edit_mask, dtype=bool)
    n, labels = cv2.connectedComponents(edit_mask.astype(np.uint8), connectivity=8)
    for label in range(1, n):
        ys, xs = np.nonzero(labels == label)
        cy, cx = int(ys.mean()), int(xs.mean())
        target_mean = background[cy, cx]
        target_dist = border_dist[cy, cx] if border_dist is not None else None
        best, best_score = None, np.inf
        for _ in range(tries):
            dy, dx = rng.integers(-h, h), rng.integers(-w, w)
            ny, nx = ys + dy, xs + dx
            if ny.min() < 0 or nx.min() < 0 or ny.max() >= h or nx.max() >= w:
                continue
            if blocked[ny, nx].any() or out[ny, nx].any():
                continue
            score = abs(background[cy + dy, cx + dx] - target_mean) / 10.0
            if target_dist is not None:
                score += abs(border_dist[cy + dy, cx + dx] - target_dist) / 5.0
            if score < best_score:
                best, best_score = (ny, nx), score
        if best is None:
            return None
        out[best] = True
    return out


# ---------------------------------------------------------------------------
# Cruces sintéticas (piloto de inserción con anatomía conocida)
# ---------------------------------------------------------------------------

def render_synthetic_cross(image: np.ndarray, x: int, y: int, half_arm: int, shape: str,
                           intensity: float) -> tuple[np.ndarray, np.ndarray]:
    """Dibuja '+' o 'x' de 1 px con ligero antialias. Devuelve (imagen, máscara exacta)."""
    layer = np.zeros(image.shape, dtype=np.float32)
    if shape == "+":
        cv2.line(layer, (x - half_arm, y), (x + half_arm, y), 1.0, 1, cv2.LINE_AA)
        cv2.line(layer, (x, y - half_arm), (x, y + half_arm), 1.0, 1, cv2.LINE_AA)
    else:
        cv2.line(layer, (x - half_arm, y - half_arm), (x + half_arm, y + half_arm), 1.0, 1, cv2.LINE_AA)
        cv2.line(layer, (x - half_arm, y + half_arm), (x + half_arm, y - half_arm), 1.0, 1, cv2.LINE_AA)
    alpha = np.clip(layer, 0, 1)
    out = image.astype(np.float32) * (1 - alpha) + intensity * alpha
    return np.clip(out, 0, 255).astype(np.uint8), alpha > 0.15
