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

Para responderlo se entrena el mismo modelo con cuatro niveles de supervisión espacial: **0 %, 10 %, 25 % y 100 %** de los pacientes de entrenamiento con máscara. En los pacientes sin máscara, la imagen sigue contando para la clasificación y solo se omite el término de segmentación de la pérdida. Cada nivel se repite con 3 semillas aleatorias (12 entrenamientos). La comparación principal es el error de calibración (Brier) entre el 100 % y el 0 %.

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

# Datos: BUS-BRA (Zenodo 8231412, licencia CC BY 4.0, ~134 MB)
mkdir -p data/raw/bus_bra
curl -L -o /tmp/BUSBRA.zip "https://zenodo.org/records/8231412/files/BUSBRA.zip?download=1"
shasum -a 256 /tmp/BUSBRA.zip     # debe ser ba3e6ed19cc37c682d8d39e25435bbf8a555a12cb7e641b5f2117685c95580ff
unzip -q /tmp/BUSBRA.zip -d /tmp && cp -R /tmp/BUSBRA/. data/raw/bus_bra/    # deja Images/, Masks/ y bus_data.csv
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

Los 12 entrenamientos (4 niveles × 3 semillas), uno tras otro y omitiendo los ya hechos, con la configuración fijada (15 épocas, lr 3e-5, λ = 1):

```bash
.venv/bin/python -m src.q1.run_all --dry-run   # lista lo que ejecutaría
.venv/bin/python -m src.q1.run_all             # ~35-40 min en Mac con MPS
```

Los archivos `q1_*` de `reports/q1_runs/` son los de la serie final; los `short_*` y `sweep_*` son pruebas y el barrido de configuración.

### 4. Visor del pipeline

```bash
.venv/bin/streamlit run src/viewer.py    # http://localhost:8501
```

Muestra el flujo de preprocesamiento con lotes reales de imágenes y las verificaciones. Se detiene con `Ctrl+C`; si el puerto está ocupado, añade `--server.port 8502`.

Para regenerar el resto de artefactos de preprocesamiento (`border_audit`, `checks`) y ver el detalle de cada decisión: [reports/preprocessing/README.md](reports/preprocessing/README.md).

### Git LFS

Los binarios pesados (pesos de modelos y datos crudos) se versionan con [Git LFS](https://git-lfs.com). Patrones en `.gitattributes`: `*.pt`, `*.pth`, `*.ckpt`, `*.h5`, `*.zip` y las imágenes (`png`, `jpg`, `jpeg`) bajo `data/raw/`. El resto de archivos (código, CSV, JSON, figuras de `reports/`) va en git normal.

```bash
brew install git-lfs && git lfs install      # una vez por equipo (en Linux: apt install git-lfs)
git clone https://github.com/jssg09/bus-mask-xai.git
git lfs pull                                 # descarga pesos y datos si no se bajaron al clonar
git lfs ls-files                             # lista lo que está en LFS
```

- Sin `git lfs install`, esos archivos aparecen como punteros de texto de ~130 bytes y el entrenamiento falla al cargarlos.
- Las reglas están configuradas, pero **ningún archivo está todavía en LFS**: los pesos (`checkpoints/`, ≈ 530 MB) y `data/raw/` siguen fuera del repositorio. Para subirlos hay que quitar `*.pt`, `*.pth`, `*.h5` y `*.ckpt` del `.gitignore`, o añadirlos con `git add -f`, y revisar la cuota de LFS del remoto (el plan gratuito de GitHub da 1 GB de almacenamiento y 1 GB de transferencia al mes).
- Si ya hubiera binarios grandes en el historial, no basta con añadir `.gitattributes`: hay que migrarlos con `git lfs migrate import --include="*.pt"`, lo que reescribe el historial.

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

## Estado (20 oct 2026)

Hecho: auditoría de BUS-BRA, preprocesamiento y verificaciones, particiones por paciente (70/15/15, congeladas), presupuestos de supervisión anidados, configuración de entrenamiento fijada con validación, los 12 entrenamientos de la serie principal y su evaluación en prueba (una sola vez).

Resultado interno de Q1 (detalle e intervalos en [reports/preprocessing/README.md](reports/preprocessing/README.md) apartado 11): la supervisión espacial mejora claramente la localización (Dice en prueba 0,06 → 0,63 → 0,65 → 0,71 con 0, 10, 25 y 100 % de máscaras) y no produce un cambio detectable en clasificación ni calibración (Brier 100 % − 0 %: −0,003, IC95 % −0,014 a +0,010).

Calibración posterior (apartado 12): temperature scaling por entrenamiento, ajustado en validación. Mejora el Brier ≈ 0,004 en los niveles con máscara y no cambia el del 0 %; la comparación principal tras calibrar sigue sin ser detectable (Brier 100 % − 0 %: −0,007, IC95 % −0,018 a +0,004).

Pendiente: evaluación en BrEaST, análisis secundario con cruces sintéticas y Q2.

## Documentación

- [reports/preprocessing/README.md](reports/preprocessing/README.md): bitácora de decisiones de Q1 (preprocesamiento, particiones, presupuestos, prueba corta).
- [reports/data_audit/README.md](reports/data_audit/README.md): auditoría de BUS-BRA.
- `PROJECT_SETUP.md`: guía de trabajo local (no versionada).
