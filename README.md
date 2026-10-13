# bus-mask-xai

Clasificación benigno/maligno en ecografía mamaria: estudio de ablación sobre supervisión espacial (máscaras de lesión) y abstención basada en estabilidad de explicaciones XAI — entrenamiento en BUS-BRA, validación externa en BrEaST.

## Contexto

Trabajo Fin de Máster (TFM). El proyecto combina dos preguntas de investigación sobre un mismo pipeline (clasificador benigno/maligno + localización + calibración + evaluación externa):

- **Eje principal:** valor marginal de la supervisión espacial. Comparación de distintos porcentajes de máscaras de lesión disponibles durante el entrenamiento (0%, 10%, 25%, 100%) y su efecto en localización, calibración y generalización externa.
- **Eje secundario:** estabilidad de las explicaciones del modelo (mapas de localización) ante perturbaciones como señal de abstención, para detectar casos donde el sistema debería derivar a revisión humana.

## Datasets

- **BUS-BRA** — entrenamiento y desarrollo.
- **BrEaST** — validación externa.

## Stack técnico

- **Lenguaje:** Python 3.10+
- **Deep learning:** PyTorch + torchvision
- **Imagen/preprocesado:** OpenCV, scikit-image, Albumentations
- **XAI:** Grad-CAM / Grad-CAM++ (`grad-cam`)
- **Métricas y calibración:** scikit-learn, temperature scaling, ECE

## Pipeline

1. Preprocesado y split paciente-wise de BUS-BRA.
2. Clasificador benigno/maligno (CNN, fine-tuning sobre ImageNet).
3. Mapas de localización (Grad-CAM) y comparación contra máscara real (IoU/Dice).
4. Calibración de la probabilidad de salida (temperature scaling, ECE).
5. Evaluación externa sobre BrEaST (mismo pipeline, sin reentrenar).

Sobre este pipeline se ejecutan dos experimentos:

- **Ablación de máscaras:** entrenamiento con 0%, 10%, 25% y 100% de pacientes con máscara disponible, comparando localización, calibración y generalización externa.
- **Abstención por estabilidad XAI:** evaluación de la estabilidad del mapa de explicación ante perturbaciones como señal para derivar casos a revisión humana.

## Estructura

```
data/           # datos crudos y procesados (no versionados)
notebooks/      # exploración y experimentos
src/            # código fuente (pipeline, modelos, evaluación)
reports/        # resultados, figuras, documentos
```

## Estado

En desarrollo inicial. Auditoría reproducible de BUS-BRA completada en una
primera pasada (manifiesto, incidencias, inventario de archivos, corrección
documentada de 4 casos con dimensión declarada incorrecta): ver
[reports/data_audit/README.md](reports/data_audit/README.md) para el detalle,
los artefactos generados y las limitaciones/pendientes conocidos.

