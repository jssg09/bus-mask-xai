# bus-mask-xai

Clasificación benigno/maligno en ecografía mamaria con una red neuronal, con dos preguntas: cuánta **supervisión espacial** (máscaras que delimitan la lesión) hace falta durante el entrenamiento (Q1) y si la **estabilidad de las explicaciones** (Grad-CAM) ayuda a detectar errores del modelo (Q2). Trabajo Fin de Máster (UNIR).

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

Para responderlo se entrena el mismo modelo con cuatro niveles de supervisión espacial: **0 %, 10 %, 25 % y 100 %** de los pacientes de entrenamiento con máscara. En los pacientes sin máscara, la imagen sigue contando para la clasificación y solo se omite el término de segmentación de la pérdida. Cada nivel se repite con 5 semillas aleatorias (20 entrenamientos por serie). La comparación principal es la puntuación de Brier calibrada entre el 100 % y el 0 % en BrEaST, sobre la media de las 5 semillas.

### Datos

- **BUS-BRA** (1.875 imágenes, 1.064 pacientes, 4 ecógrafos): entrenamiento, validación y prueba interna. Fuente: [Zenodo 8231412](https://zenodo.org/records/8231412).
- **BrEaST**: cohorte externa, congelada. No se usa para tomar decisiones de diseño, solo para medir la generalización al final.

### La segunda pregunta (Q2)

> ¿Aporta la inestabilidad de los mapas de Grad-CAM ante pequeñas perturbaciones información para detectar errores de clasificación, una vez conocidas la confianza calibrada del modelo y la variación de su probabilidad bajo las mismas perturbaciones?

- **Clasificador base:** serie principal de Q1 en el nivel del 0 %, con sus 5 semillas (el 100 % es exploratorio).
- **Señales por imagen:** U, cercanía de la probabilidad calibrada al umbral de decisión (sensibilidad del 90 % en validación); PΔ, cambio medio de la probabilidad bajo 10 perturbaciones de intensidad y textura; X, inestabilidad media del mapa de Grad-CAM de la clase predicha (1 − correlación).
- **Comparación principal:** área bajo la curva riesgo–cobertura (AURC) de U+PΔ+X frente a U+PΔ, con combinaciones logísticas ajustadas solo en validación y aplicadas sin cambios a la prueba interna y a BrEaST.
- **Abstención:** se simula derivar a revisión el 20 % de los casos de mayor riesgo; se informan los errores y los falsos negativos rechazados.

Diseño y decisiones fechadas: [reports/q2/README.md](reports/q2/README.md).

### Evaluación externa en BrEaST

Se rige por un protocolo escrito y fechado antes de abrir BrEaST, con una sección para Q1 y otra para Q2: [reports/breast_protocol/README.md](reports/breast_protocol/README.md). La directora del TFM le dio el visto bueno el 10/12/2026. BrEaST se evalúa **una sola vez**, con modelos, temperaturas y umbrales congelados, y los scripts se niegan a repetir la evaluación.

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

### 4. Q2: señales y análisis

Necesita los pesos de la serie principal en `checkpoints/q1/` y sus temperaturas en `reports/q1_runs/final_main_temperatures.json`.

```bash
.venv/bin/python -m src.q2.run_series --split val                # señales de los 10 modelos (0 y 100 %, 5 semillas)
.venv/bin/python -m src.q2.run_series --split val --rule youden  # análisis de sensibilidad con el umbral de Youden
.venv/bin/python -m src.q2.seed_instability --split val          # inestabilidad entre semillas (exploratorio)
.venv/bin/python -m src.q2.analyze --split val                   # AURC, contrastes y abstención (opciones: --x x_iou, --sin-degenerados, --rule youden, --level 100, --entre-semillas)
.venv/bin/python -m src.q2.report --split val                    # tablas y curvas riesgo–cobertura
.venv/bin/python -m src.q2.precision                             # precisión esperable en BrEaST
```

La prueba interna usa los mismos comandos con `--split test` (y `--confirm-test` en `run_series`, `seed_instability` y `analyze`) y se evalúa una sola vez.

### 5. Evaluación única en BrEaST

Solo con el protocolo aprobado y en una misma sesión para Q1 y Q2. Ambos scripts comprueban antes los hashes de BrEaST, registran los hashes de los modelos, las temperaturas y los umbrales, y guardan los resultados antes de analizarlos:

```bash
.venv/bin/python -m src.q1.breast_eval --confirm-breast
.venv/bin/python -m src.q2.breast_signals --confirm-breast
.venv/bin/python -m src.q2.analyze --split breast --confirm-breast   # y las variantes prefijadas, incluida --biopsia
```

### 6. Visor del pipeline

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
src/q1/              modelo (ResNet18 + decoder), pérdida, entrenamiento, evaluación y lanzador de Q1
src/q2/              Grad-CAM, perturbaciones, señales, análisis riesgo–cobertura y evaluación de Q2
src/viewer.py        visor interactivo del pipeline
src/pilot/           pilotos previos sobre cruces de medición en las imágenes
src/data/            auditoría y herramientas de BUS-BRA
reports/             resultados y documentación de cada etapa (q1_runs/, q2/, breast_protocol/, pilot_crosses/...)
tests/               pruebas automáticas
```

## Estado (14 dic 2026)

**Q1.** Hecho: auditoría de BUS-BRA, preprocesamiento y verificaciones, particiones por paciente (70/15/15, congeladas), presupuestos anidados, configuración fijada con validación, y **dos series de 20 entrenamientos** (4 niveles × 5 semillas): la **principal con cruces sintéticas** y el **control sin cruces**. Ambas evaluadas una vez en prueba, con temperature scaling, umbral de sensibilidad del 90 % y Grad-CAM en los cuatro niveles (apartados 11 a 13 de la bitácora).

Resultado interno de Q1 (detalle e intervalos en [reports/preprocessing/README.md](reports/preprocessing/README.md) apartado 13): la supervisión espacial mejora claramente la localización de la cabeza de segmentación (Dice en prueba 0,07 → 0,58 → 0,64 → 0,68 con 0, 10, 25 y 100 % de máscaras) y apunta a una mejora pequeña de las métricas de probabilidad (Brier calibrado 100 % − 0 %: −0,008, IC95 % pacientes y semillas −0,024 a +0,006), no concluyente. La localización con Grad-CAM no mejora con la supervisión.

**Q2.** Hecho: diseño fijado y fechado, implementación con pruebas automáticas y comprobación del procedimiento en validación con la serie principal (solo para comprobar que funciona; no es el resultado de Q2): la diferencia de AURC entre U+PΔ+X y U+PΔ fue de −0,002 (IC95 % −0,007 a +0,002). Tablas y curvas en `reports/q2/tables/` y `reports/q2/figures/`.

**BrEaST.** Protocolo aprobado por la directora (10/12/2026). Los scripts de evaluación única de Q1 y Q2 están escritos y probados con datos sintéticos, y no se han ejecutado.

Pendiente, por orden: prueba interna de Q2 (una sola vez) y recálculo de su precisión esperable; después, evaluación única en BrEaST de Q1 y Q2 en la misma sesión.

## Documentación

- [reports/breast_protocol/README.md](reports/breast_protocol/README.md): protocolo de evaluación externa (Q1 y Q2) con su registro de cambios.
- [reports/q2/README.md](reports/q2/README.md): nota de diseño de Q2, con decisiones fechadas.
- [reports/preprocessing/README.md](reports/preprocessing/README.md): bitácora de decisiones de Q1 (preprocesamiento, particiones, presupuestos, prueba corta, series y evaluación).
- [reports/pilot_crosses/README.md](reports/pilot_crosses/README.md): pilotos sobre las cruces de medición y verificación ciega de sus etiquetas.
- [reports/data_audit/README.md](reports/data_audit/README.md): auditoría de BUS-BRA.
- `PROJECT_SETUP.md`: guía de trabajo local (no versionada).
