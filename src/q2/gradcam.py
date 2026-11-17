"""Grad-CAM sobre el logit de malignidad de `ClassSegNet` con la libreria grad-cam (pytorch-grad-cam).

La libreria aplica ReLU, normaliza cada mapa a [0, 1] y lo lleva al tamano de la entrada. El
modelo devuelve (logit, seg), asi que se envuelve para exponer solo el logit. Capa por defecto
`layer4` (mapa 7x7 con entrada 224): propuesta pendiente de confirmar con Johan.
"""

from __future__ import annotations

import numpy as np
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

EPS = 1e-6


class _LogitOnly(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)[0][:, None]


class MalignancyGradCAM:
    def __init__(self, model: torch.nn.Module, layer: str = "layer4"):
        self.wrapper = _LogitOnly(model).eval()
        self.cam = GradCAM(model=self.wrapper, target_layers=[getattr(model, layer)])

    def __call__(self, x: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """x: (B, 3, H, W) normalizado. Devuelve mapas (B, H, W) en [0, 1], logits (B,) y mapas degenerados (B,).

        Degenerado = mapa nulo o constante tras la normalizacion: no aporta informacion espacial.
        """
        maps = self.cam(input_tensor=x, targets=[ClassifierOutputTarget(0)] * len(x))
        logits = self.cam.outputs[:, 0].detach().cpu().numpy()
        degenerate = maps.reshape(len(maps), -1).max(axis=1) <= EPS
        return maps, logits, degenerate
