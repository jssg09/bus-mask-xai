"""ResNet18 (ImageNet) con cabeza de clasificacion y cabeza auxiliar de segmentacion.

La mascara nunca es entrada: solo objetivo de la cabeza de segmentacion, que comparte el tronco con
la clasificacion. Con presupuesto 0 % la cabeza de segmentacion existe pero no recibe gradiente.
"""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F
import torchvision


class ClassSegNet(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1)
        self.layer2, self.layer3, self.layer4 = r.layer2, r.layer3, r.layer4
        self.cls = nn.Linear(512, 1)
        self.lat = nn.ModuleList([nn.Conv2d(c, 64, 1) for c in (128, 256, 512)])
        self.seg = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 1, 1))

    def forward(self, x):
        f2 = self.layer2(self.stem(x))
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        logit = self.cls(F.adaptive_avg_pool2d(f4, 1).flatten(1)).squeeze(1)
        size = f2.shape[-2:]
        fused = sum(F.interpolate(l(f), size=size, mode="bilinear", align_corners=False)
                    for l, f in zip(self.lat, (f2, f3, f4)))
        seg = F.interpolate(self.seg(fused), size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logit, seg
