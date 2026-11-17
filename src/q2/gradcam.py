"""Grad-CAM de la clase predicha por `ClassSegNet` con la libreria grad-cam (pytorch-grad-cam).

El modelo tiene un unico logit de malignidad: la clase maligna se explica con el logit y la benigna
con el logit cambiado de signo (indicios a favor de benigno). Asi el mapa explica la decision tomada
tambien en las predicciones benignas, que con el logit de malignidad salen vacias. La libreria aplica
ReLU, normaliza cada mapa a [0, 1] y lo lleva al tamano de la entrada. Capa `layer4`.
"""

from __future__ import annotations

import numpy as np
import torch
from pytorch_grad_cam import GradCAM

EPS = 1e-6


class SignedLogitTarget:
    def __init__(self, sign: float):
        self.sign = sign

    def __call__(self, model_output):
        return self.sign * model_output[0]


class _LogitOnly(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)[0][:, None]


class ClassGradCAM:
    def __init__(self, model: torch.nn.Module, layer: str = "layer4"):
        self.wrapper = _LogitOnly(model).eval()
        self.cam = GradCAM(model=self.wrapper, target_layers=[getattr(model, layer)])

    def __call__(self, x: torch.Tensor, signs=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """x: (B, 3, H, W) normalizado; `signs`: +1 (explicar maligna) o -1 (benigna) por imagen, +1 por defecto.

        Devuelve mapas (B, H, W) en [0, 1], logits (B,) y mapas degenerados (B,): nulos o constantes,
        sin informacion espacial.
        """
        signs = np.ones(len(x)) if signs is None else np.asarray(signs, dtype=float)
        maps = self.cam(input_tensor=x, targets=[SignedLogitTarget(float(s)) for s in signs])
        logits = self.cam.outputs[:, 0].detach().cpu().numpy()
        degenerate = maps.reshape(len(maps), -1).max(axis=1) <= EPS
        return maps, logits, degenerate
