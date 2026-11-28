# bus-mask-xai

Clasificación benigno/maligno en ecografía mamaria con una red neuronal, y estudio de cuánta **supervisión espacial** (máscaras que delimitan la lesión) hace falta durante el entrenamiento. Trabajo Fin de Máster (UNIR).

## Qué se está construyendo

### El modelo

Una red neuronal convolucional (**ResNet18**) que recibe una ecografía de mama y devuelve la probabilidad de que la lesión sea maligna. Es *deep learning*: la red aprende por sí sola, a partir de los píxeles, qué características distinguen una lesión benigna de una maligna, sin que nadie le dé medidas calculadas a mano.

No se entrena desde cero. Se parte de una ResNet18 ya entrenada con ImageNet (millones de fotografías generales) y se reentrena con ecografías (*transfer learning*). Con solo unas 1.300 imágenes de entrenamiento, esto funciona mejor que inicializar la red al azar.

A la red se le añade una **segunda salida** (un *decoder* de segmentación) que, además de la probabilidad, dibuja la región donde cree que está la lesión. Las dos salidas comparten las mismas capas de análisis de imagen y se entrenan a la vez con una pérdida combinada:

```
pérdida = pérdida de clasificación + λ · pérdida de segmentación        (λ = 1)
```

La máscara real de la lesión **nunca es una entrada del modelo**. Solo se usa como respuesta correcta de la segunda salida durante el entrenamiento. Al evaluar, el modelo recibe únicamente la imagen.

### La pregunta de investigación (Q1)

Dibujar máscaras de lesión es trabajo clínico caro. Q1 mide cuánto aporta ese trabajo:

> Si solo una parte de los pacientes de entrenamiento tiene máscara, ¿empeoran la clasificación, la calibración de las probabilidades y la localización respecto a tener todas las máscaras? ¿Y respecto a no tener ninguna?

Para responderlo se entrena el mismo modelo con cuatro niveles de supervisión espacial: **0 %, 10 %, 25 % y 100 %** de los pacientes de entrenamiento con máscara. En los pacientes sin máscara, la imagen sigue contando para la clasificación y solo se omite el término de segmentación de la pérdida. Cada nivel se repite con 5 semillas aleatorias (20 entrenamientos por serie). La comparación principal es el error de calibración (Brier) entre el 100 % y el 0 %.

### Datos

- **BUS-BRA** (1.875 imágenes, 1.064 pacientes, 4 ecógrafos): entrenamiento, validación y prueba interna. Fuente: [Zenodo 8231412](https://zenodo.org/records/8231412).
- **BrEaST**: cohorte externa, congelada. No se usa para tomar decisiones de diseño, solo para medir la generalización al final.

### Segunda línea (Q2, fuera de la entrega actual)

Usar la estabilidad de los mapas de explicación (Grad-CAM) ante perturbaciones como señal para que el sistema se abstenga y derive el caso a revisión humana.

## Cómo es el proceso de entrenamiento

```
Ecografía → recorte de bordes negros → letterbox 224×224 → normalización (ImageNet)
          → (aumento: flip horizontal, solo en entrenamiento)
          → ResNet18 → probabilidad de maligno
                     → decoder → máscara estimada  (solo se penaliza si el paciente tiene máscara)
```

- **Letterbox:** se escala la imagen manteniendo su proporción y se rellena con negro hasta 224×224. Así no se deforma la lesión. La máscara recibe la misma transformación.
- **Recorte de bordes negros:** quita franjas negras de los extremos de la imagen de forma conservadora (afecta al 0,6 % de las imágenes y nunca elimina lesión).
- **Normalización:** escala de intensidades a [0, 1] y media/desviación de ImageNet. No se aplica CLAHE ni recorte por percentiles.
- **Particiones por paciente:** 70 % entrenamiento, 15 % validación, 15 % prueba, estratificadas por ecógrafo y diagnóstico. Ningún paciente aparece en dos particiones.
- **Presupuestos anidados:** los pacientes con máscara al 10 % están incluidos en el 25 %, y estos en el 100 %.

El detalle de cada decisión, con su evidencia y limitaciones, está en [reports/preprocessing/README.md](reports/preprocessing/README.md).

## Cómo ejecutarlo

Todos los comandos se lanzan desde la raíz del repo. Requiere Python 3.10+. El entrenamiento usa GPU Apple (MPS) o CUDA si hay, y si no la CPU (más lento). Una época con el 100 % de train tarda unos 10 s en un Mac con MPS.

### 1. Preparar (una vez)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Datos: BUS-BRA (Zenodo 8231412, CC BY 4.0, ~134 MB). Descarga, verifica el SHA-256 y extrae en data/raw/bus_bra/
.venv/bin/python -m src.data.bus_bra.download          # idempotente: si ya está completo, no hace nada
.venv/bin/python -m src.data.bus_bra.download --check  # solo comprueba el contenido local (1.875 imágenes y máscaras + CSV)
```

### 2. Generar particiones y presupuestos (en este orden)

```bash
.venv/bin/python -m src.data.bus_bra.splits    # -> reports/splits/reference_split.csv
.venv/bin/python -m src.data.bus_bra.budgets   # -> reports/splits/supervision_budgets.csv (necesita el paso anterior)
.venv/bin/python -m pytest -q                  # comprobar que todo está en orden
```

Ambos son deterministas (semilla fija): regenerarlos da el mismo resultado.

### 3. Entrenar

Un nivel de supervisión:

```bash
.venv/bin/python -m src.q1.train --budget 100 --epochs 8
```

| Opción | Significado | Por defecto |
| --- | --- | --- |
| `--budget` | % de pacientes de train con máscara: 0, 10, 25 o 100 (obligatorio) | — |
| `--epochs` | pasadas completas sobre el train | 5 (la serie final usa 15) |
| `--lr` | learning rate | 1e-4 (la serie final usa 3e-5) |
| `--lam` | peso λ de la pérdida de segmentación | 1.0 |
| `--seed` | semilla de entrenamiento (inicialización de la cabeza y orden de lotes) | 20261018 |
| `--limit N` | usa solo N imágenes por partición (depuración rápida) | todas |
| `--prefix`, `--tag` | nombre del archivo de salida | `short`, vacío |

Cada ejecución imprime por época la pérdida de entrenamiento (total, clasificación y segmentación) y, en validación, AUROC, Brier, pérdida de clasificación y Dice. Guarda el registro en `reports/q1_runs/<prefix>_budget<N>_seed<S>.json` (incluye `best_epoch`) y los pesos de la mejor época —la de menor pérdida de clasificación en validación— en `checkpoints/q1/<prefix>_budget<N>_seed<S>.pt` (ignorados por git).

Los 20 entrenamientos de cada serie (4 niveles × 5 semillas), uno tras otro y omitiendo los ya hechos, con la configuración fijada (15 épocas, lr 3e-5, λ = 1). `--series main` añade cruces sintéticas al azar en entrenamiento; `--series control` no:

```bash
.venv/bin/python -m src.q1.run_all --series main --dry-run   # lista lo que ejecutaría
.venv/bin/python -m src.q1.run_all --series main             # unos 3 min por entrenamiento en Mac con MPS
.venv/bin/python -m src.q1.run_all --series control
.venv/bin/python -m src.q1.final_eval --series main --split val   # depuración; --split test --confirm-test: una sola vez
.venv/bin/python -m src.q1.gradcam_loc --series main --split val
```

Los archivos `q1aug_*` (serie principal) y `q1_*` (control) de `reports/q1_runs/` son los de la serie final; los `short_*` y `sweep_*` son pruebas y el barrido de configuración.

### 4. Visor del pipeline

```bash
.venv/bin/streamlit run src/viewer.py    # http://localhost:8501
```

Muestra el flujo de preprocesamiento con lotes reales de imágenes y las verificaciones. Se detiene con `Ctrl+C`; si el puerto está ocupado, añade `--server.port 8502`.

Para regenerar el resto de artefactos de preprocesamiento (`border_audit`, `checks`) y ver el detalle de cada decisión: [reports/preprocessing/README.md](reports/preprocessing/README.md).

### Qué se versiona y qué no

- **Sí:** código, tests, CSV/JSON de resultados (`reports/`), particiones y presupuestos, predicciones por imagen, figuras y las bitácoras.
- **No (en `.gitignore`):** las imágenes y máscaras de BUS-BRA (`data/raw/`, se bajan con el comando de arriba), los pesos de los modelos (`checkpoints/`, se regeneran con `python -m src.q1.run_all`, ≈ 35 min) y los logs.
- **Git LFS** queda configurado en `.gitattributes` (`*.pt`, `*.pth`, `*.ckpt`, `*.h5`, `*.zip` e imágenes bajo `data/raw/`) como red de seguridad: si alguien fuerza la subida de un binario pesado con `git add -f`, irá a LFS y no al historial normal. No hay ningún archivo en LFS hoy. Quien quiera usarlo: `git lfs install` una vez por equipo. El plan gratuito de GitHub da 1 GB de almacenamiento y 1 GB de transferencia al mes.

## Estructura

```
data/raw/            datos originales (no versionados)
src/data/bus_bra/    preprocesamiento, particiones, presupuestos y verificaciones de Q1
src/q1/              modelo (ResNet18 + decoder), pérdida, entrenamiento y lanzador de Q1
src/viewer.py        visor interactivo del pipeline
src/pilot/           pilotos previos sobre cruces de medición en las imágenes
src/data/            auditoría y herramientas de BUS-BRA
reports/             resultados y documentación de cada etapa
tests/               pruebas automáticas
```

## Estado (28 nov 2026)

Hecho: auditoría de BUS-BRA, preprocesamiento y verificaciones, particiones por paciente (70/15/15, congeladas), presupuestos anidados, configuración fijada con validación, y **dos series de 20 entrenamientos** (4 niveles × 5 semillas): la **principal con cruces sintéticas** y el **control sin cruces**. Ambas evaluadas una vez en prueba, con temperature scaling, umbral de sensibilidad del 90 % y Grad-CAM en los cuatro niveles (apartados 11 a 13 de la bitácora).

Resultado interno de Q1 (detalle e intervalos en [reports/preprocessing/README.md](reports/preprocessing/README.md) apartado 13): la supervisión espacial mejora claramente la localización de la cabeza de segmentación (Dice en prueba 0,07 → 0,58 → 0,64 → 0,68 con 0, 10, 25 y 100 % de máscaras) y apunta a una mejora pequeña de las métricas de probabilidad (Brier calibrado 100 % − 0 %: −0,008, IC95 % pacientes y semillas −0,024 a +0,006), no concluyente. La localización con Grad-CAM no mejora con la supervisión.

Pendiente: evaluación en BrEaST (protocolo en [reports/breast_protocol/README.md](reports/breast_protocol/README.md)) y Q2.

## Documentación

- [reports/preprocessing/README.md](reports/preprocessing/README.md): bitácora de decisiones de Q1 (preprocesamiento, particiones, presupuestos, prueba corta).
- [reports/data_audit/README.md](reports/data_audit/README.md): auditoría de BUS-BRA.
- `PROJECT_SETUP.md`: guía de trabajo local (no versionada).
