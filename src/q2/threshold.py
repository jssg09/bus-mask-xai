"""Umbral de decision comun a Q1 y Q2: el mas alto que alcanza una sensibilidad del 90 % en validacion.

Se fija por modelo con las probabilidades calibradas de validacion y se aplica sin cambios a prueba
y a BrEaST. Prioriza la sensibilidad (un falso negativo retrasa el diagnostico de un cancer) y deja
todos los modelos en el mismo punto de operacion, de modo que semillas y niveles se comparan con el
mismo tipo de errores. El indice de Youden (Youden, 1950) se informa como analisis de sensibilidad.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_curve

TARGET_SENSITIVITY = 0.90
RULE = "sensibilidad_90"


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Umbral t (prediccion maligna si p >= t) que maximiza el indice de Youden; empates hacia mas sensibilidad."""
    fpr, tpr, thresholds = roc_curve(np.asarray(y).astype(int), np.asarray(p, dtype=float), drop_intermediate=False)
    j = tpr - fpr
    best = np.flatnonzero(np.isclose(j, j.max()))
    return float(thresholds[best].min())


def threshold_for_sensitivity(y: np.ndarray, p: np.ndarray, target: float = TARGET_SENSITIVITY) -> float:
    """Mayor umbral t tal que la fraccion de malignas con p >= t es al menos `target`."""
    y = np.asarray(y).astype(bool)
    malignant = np.sort(np.asarray(p, dtype=float)[y])[::-1]
    k = int(np.ceil(target * len(malignant)))
    return float(malignant[k - 1])
