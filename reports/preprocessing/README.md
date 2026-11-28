# Preprocesamiento y particiones de Q1 — BUS-BRA

Bitácora técnica de las decisiones previas a Q1 (documentación para la memoria/paper). Cada sección lleva fecha, decisión, evidencia reproducible y limitaciones. La auditoría de datos y el tratamiento de marcas están en [`../data_audit/README.md`](../data_audit/README.md) y los pilotos de cruces en [`../pilot_crosses/README.md`](../pilot_crosses/README.md).

## Cómo ejecutar

Desde la raíz del repo (`bus-mask-xai/`):

```bash
# 1. Entorno (una vez). Requiere Python 3.10+
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Datos (una vez): descarga y verifica BUS-BRA en data/raw/bus_bra/
#    Fuente: https://zenodo.org/records/8231412  (BUSBRA.zip, SHA-256 BA3E6ED1...580FF)
.venv/bin/python -m src.data.bus_bra.download

# 3. Regenerar artefactos
.venv/bin/python -m src.data.bus_bra.splits         # reports/splits/reference_split.csv
.venv/bin/python -m src.data.bus_bra.budgets        # reports/splits/supervision_budgets.csv
.venv/bin/python -m src.data.bus_bra.border_audit   # reports/preprocessing/black_border_audit.csv
.venv/bin/python -m src.data.bus_bra.checks         # reports/preprocessing/checks.json

# 3b. Prueba corta 0 % vs 100 %  (reports/q1_runs/short_budget*.json)
.venv/bin/python -m src.q1.train --budget 0 --epochs 8
.venv/bin/python -m src.q1.train --budget 100 --epochs 8

# 4. Tests
.venv/bin/python -m pytest -q

# 5. Visor interactivo -> http://localhost:8501
.venv/bin/streamlit run src/viewer.py
```

El visor se detiene con `Ctrl+C`. Si el puerto está ocupado: `--server.port 8502`. Sin navegador automático (servidor o segundo plano): `--server.headless true`. Para dejarlo en segundo plano: `nohup .venv/bin/streamlit run src/viewer.py --server.headless true --server.port 8501 > /tmp/viewer.log 2>&1 &`.

## Pipeline vigente (2026-10-20)

```
PNG original (gris, tamaño variable)
  → recorte conservador de márgenes negros        (solo píxeles; adoptado, ver apartado 2)
  → letterbox a 224×224 (proporción conservada, relleno 0)
  → /255 → 3 canales → media/desviación de ImageNet   (sin CLAHE ni ajuste de contraste, ver apartado 3)
  → flip horizontal p = 0,5 (solo entrenamiento)
La imagen se reduce con interpolación por área (cv2.INTER_AREA); la máscara recibe el mismo recorte y letterbox (vecino más cercano, relleno 0) y es solo objetivo auxiliar, nunca entrada.
```

Código: `src/data/bus_bra/transforms.py`, `dataset.py`, `splits.py`, `border_audit.py`, `checks.py`; visor `src/viewer.py`.

## 1. Letterbox en lugar de redimensión directa (2026-10-19/20)

- **Problema:** las imágenes tienen tamaños distintos (p. ej. 274×353, 387×405). Forzarlas a 224×224 las estira y deforma la lesión.
- **Decisión:** reducir manteniendo la proporción hasta que el lado largo mida 224 y centrar sobre lienzo negro. La máscara usa la misma transformación con interpolación de vecino más cercano.
- **Interpolación de la imagen (documentado el 21/10):** se usa interpolación por área (`cv2.INTER_AREA`) en lugar de la bilineal que proponía la revisión metodológica del 19/10. En BUS-BRA todas las imágenes se reducen (ninguna tiene el lado largo menor de 224), y para reducir el promedio por área evita el *aliasing* que produce la bilineal al saltarse píxeles, lo que conserva mejor el speckle. Es una desviación menor y favorable; se mantiene igual en BrEaST.
- **Reversibilidad:** `LetterboxInfo` guarda escala, relleno y recorte; `unletterbox` devuelve un mapa 224×224 (p. ej. Grad-CAM) al espacio de la imagen original si se necesita. Las métricas de localización de Q1 (Dice) se calculan en el espacio 224×224, el mismo para los cuatro niveles; el relleno no las infla porque el Dice no cuenta el fondo.
- **Evidencia:** `tests/test_transforms.py` (proporción, relleno centrado, máscara alineada, ida y vuelta) y las verificaciones del apartado 4.

## 2. Recorte conservador de márgenes negros (2026-10-20) — ADOPTADO

- **Regla:** se eliminan filas/columnas contiguas al borde cuyo máximo sea ≤ 10, y solo si el margen total quitado en ese eje es ≥ 2 % del tamaño. Usa únicamente los píxeles de la imagen; **la máscara nunca interviene en la decisión** (solo se usa después, para auditar).
- **Auditoría en BUS-BRA** (`black_border_audit.csv`): 11 de 1.875 imágenes (0,6 %; 9 U-Systems, 2 GE Logiq 7); área quitada media 6,8 %, máxima 12,2 %; **0 recortes pierden máscara y 0 pierden píxeles claros (> 40)**.
- **Valor real:** casi nulo en BUS-BRA; la motivación es BrEaST (52 tamaños distintos, ~18 % con franjas negras grandes).
- **Limitación:** la regla se validó solo en BUS-BRA, donde apenas actúa. No se comprueba en BrEaST ni se ajustará con él (cohorte congelada); su efecto allí se evalúa una sola vez, con la regla ya fijada. Alternativa descartada: no recortar y documentar la diferencia de bordes como limitación.

## 3. Normalización sin CLAHE ni ajuste de contraste (2026-10-19)

- **Decisión:** escala /255, 3 canales y normalización de ImageNet. Se descarta el recorte por percentiles 1/99 y CLAHE del preprocesamiento de Diptho et al. que se había implementado inicialmente (`src/data/bus_preprocessing.py`, sin uso en Q1).
- **Justificación (para la memoria):** esos ajustes cambian contraste y textura de forma distinta según el escáner y pueden resaltar marcas o artefactos (ver el análisis de percentiles en `data_audit/README.md`); añaden decisiones que habría que defender y la red preentrenada no las necesita. El tratamiento de textos/logotipos de GE5 queda como limitación documentada.

## 4. Verificaciones del preprocesamiento (2026-10-20)

Sobre las 1.875 imágenes (`checks.json`, `python -m src.data.bus_bra.checks`). Validan el preprocesamiento, **no** la calidad del modelo.

| Verificación | Resultado |
| --- | --- |
| Proporción conservada (±3 %) | 100 % |
| Máscara no vacía tras letterbox | 100 % |
| Área de lesión coherente (±15 %) | 100 % |
| Alineación imagen–máscara (IoU de ida y vuelta ≥ 0,85) | 98,5 % (IoU medio 0,933; percentil 5: 0,881) |
| Tensores sin NaN/infinitos | 100 % |
| Relleno del letterbox sin patrón por clase (añadido el 21/10, lo pedía la revisión metodológica del 19/10) | fracción media 0,217 benignas / 0,213 malignas; AUROC del relleno para predecir malignidad 0,498 (por ecógrafo 0,49-0,55; U-Systems 0,33 con solo 25 imágenes) |

El 1,5 % bajo 0,85 es pérdida de borde en lesiones pequeñas al reducir y ampliar, no un error de alineación. El tensor normalizado no queda centrado en 0 (media por canal ≈ −1,0/−0,9/−0,7) porque las ecografías son oscuras; es esperable.

## 5. Particiones por paciente (2026-10-20) — CONGELADAS (decisión del 20 oct: 70/15/15, semilla 20261020, no se vuelven a sortear)

- **Qué cambió:** la primera versión reutilizaba la partición del piloto 3 (excluía los 20 pacientes de comprobación y forzaba 40 a prueba). Se descartó porque el README del piloto establece que las particiones de Q1 se definen **sin tener en cuenta la selección del piloto** (cuotas por dispositivo, clase y cruces; muestra no representativa).
- **Diseño actual** (`splits.py`, semilla 20261020): unidad = paciente (`Case`); estratificada por dispositivo × patología; 70 % entrenamiento / 15 % validación / 15 % prueba. Los 60 pacientes del piloto solo se **marcan** (columna `pilot`) para reportar con y sin ellos.
- **Por qué no los folds publicados:** `cv5_valid_`* separa train/val por imagen y mezcla imágenes del mismo paciente (210 casos en el fold 1) → fuga.
- **Resultado** (`reference_split.csv`, `reference_split_provenance.json`):

| Partición | Imágenes | Pacientes | Malignos (imágenes) | Pacientes piloto |
| --- | --- | --- | --- | --- |
| train | 1.322 | 746 | 32,5 % | 41 |
| val | 273 | 159 | 33,0 % | 8 |
| test | 280 | 159 | 31,4 % | 11 |

- **Pacientes por dispositivo** (train/val/test): GE Logiq 5 344/73/73; GE Logiq 7 342/73/73; Toshiba 50/11/11; U-Systems 10/2/2.
- **Limitaciones:** U-Systems solo tiene 2 pacientes en validación y 2 en prueba (no permite conclusiones por dispositivo); la validación (159 pacientes) es ruidosa. Test automático de cero pacientes compartidos (`tests/test_splits.py`).

## 6. Entrenamiento de prueba (smoke test)

`python -m src.train` entrena ResNet18 (ImageNet) con BCE y AdamW (lr 3e-4, lote 32) sobre la partición de referencia y registra la pérdida y el AUROC de validación por época. Solo comprueba que el pipeline entrena; **no** es el modelo de referencia (que se seleccionará por validación y se evaluará una vez en prueba). Una ejecución previa de 8 épocas mostró pérdida de entrenamiento decreciente y AUROC de validación entre 0,81 y 0,94 (ruidoso y con sobreajuste).

## 7. Presupuestos de supervisión espacial anidados (2026-10-20) — CERRADOS (decisión 1 de apartado 10)

`src/data/bus_bra/budgets.py` define qué pacientes de **train** tienen máscara disponible en cada nivel: 0 ⊂ 10 ⊂ 25 ⊂ 100 %. Salidas: `reports/splits/supervision_budgets.csv` (columnas booleanas `sup_10`, `sup_25`, `sup_100`; el 0 % es «ninguno») y `supervision_budgets_provenance.json` (recuentos).

- **Unidad:** paciente. Si un paciente está supervisado, lo están todas sus imágenes.
- **Anidado por construcción:** dentro de cada estrato Device × Pathology se fija un único orden aleatorio (semilla 20261021) y cada nivel toma su prefijo (redondeo hacia arriba, mínimo 1 paciente por estrato). Así cada nivel contiene al anterior y el diagnóstico y el dispositivo quedan equilibrados.
- **Solo train.** Validación y prueba nunca se supervisan; el 100 % equivale a todo train.

| Nivel | Pacientes | Imágenes | Malignas | Pacientes GE5 / GE7 / Toshiba / U-Systems |
| --- | --- | --- | --- | --- |
| 0 % | 0 | 0 | 0 | — |
| 10 % | 78 | 143 | 48 (33,6 %) | 35 / 35 / 6 / 2 |
| 25 % | 191 | 342 | 113 (33,0 %) | 87 / 87 / 14 / 3 |
| 100 % | 746 | 1.322 | 429 (32,5 %) | 344 / 342 / 50 / 10 |

- **Decisión:** el mismo subconjunto para las 3 semillas de entrenamiento (la semilla de entrenamiento varía inicialización y orden de lotes, no el presupuesto). Así la comparación entre niveles no mezcla variación de datos con variación de entrenamiento. Limitación: los resultados dependen de este sorteo; se puede repetir con otro orden de presupuesto como análisis de sensibilidad.
- **Importante para el entrenamiento:** las imágenes sin máscara siguen entrando a la clasificación; solo se les quita el término de segmentación de la pérdida (pérdida enmascarada). La máscara nunca es entrada del modelo.
- Tests: `tests/test_budgets.py` (anidamiento, solo train, paciente completo, proporción de malignas dentro de 6 pts).

## 8. Modelo con cabeza de segmentación y prueba corta 0 % vs 100 % (2026-10-20)

Código: `src/q1/model.py` (ResNet18 ImageNet + cabeza de clasificación + decoder FPN ligero sobre layer2-4), `src/q1/losses.py` (`L = L_clas + λ·L_seg`, λ = 1; `L_seg` = BCE + Dice por imagen, **promediada solo sobre imágenes con máscara disponible**), `src/q1/train.py` (`--budget 0|10|25|100`). La máscara nunca entra al modelo. AdamW, lr 1e-4, lote 32, aumento = flip horizontal.

Prueba corta (1 semilla, 8 épocas, partición apartado 5, presupuestos apartado 7), validación de 159 pacientes:

| Comprobación | 0 % | 100 % |
| --- | --- | --- |
| Imágenes de train con supervisión espacial | 0 / 1.322 | 1.322 / 1.322 |
| `L_seg` de entrenamiento | 0 (no aporta gradiente) | 0,94 → 0,21 |
| `L_clas` de entrenamiento | 0,54 → 0,02 | 0,54 → 0,03 |
| Dice de validación (decoder) | ≈ 0,01–0,05 (azar) | 0,56 → 0,81 |
| AUROC de validación (última época; rango) | 0,91 (0,87–0,93) | 0,93 (0,87–0,93) |
| Brier de validación (última época; rango) | 0,127 (0,104–0,139) | 0,108 (0,100–0,153) |

Lectura (**solo comprobación de funcionamiento, no resultado de Q1**):

- El 0 % no recibe supervisión espacial (contador = 0, `L_seg` = 0) y el 100 % sí; las escalas de pérdida son comparables (`L_seg` no domina a `L_clas` al final, aunque al inicio es ~1,7× mayor).
- El decoder del 100 % aprende (Dice de validación 0,81); el del 0 % se queda en nivel de azar, como se espera.
- La alineación imagen-máscara ya está verificada en `checks.json` (apartado 4); además el Dice sube de forma sostenida, lo que no ocurriría con máscaras desalineadas.
- Una semilla, validación ruidosa (el AUROC oscila ±0,03 entre épocas) y sobreajuste visible (`L_clas` de entrenamiento → 0,02 mientras la de validación sube desde la época 2-6). **No se debe concluir nada sobre el efecto de la supervisión espacial** con esta prueba; para Q1 se usará selección de checkpoint por clasificación en validación y 3 semillas por nivel.
- Observación para el diseño: dado el sobreajuste, el número de épocas y la regla de selección de checkpoint deben fijarse antes de los 12 entrenamientos, con la validación, sin mirar prueba.

## 9. Configuración de entrenamiento de Q1 fijada con la validación (2026-10-20)

Barrido de learning rate con el nivel 100 %, semilla 20261018, 15 épocas, **solo con la partición de validación** (no se miró prueba ni BrEaST). Selección de checkpoint: época de menor pérdida de clasificación (BCE) en validación. Archivos: `reports/q1_runs/sweep_*.json`.

| lr | Mejor época | Pérdida clas. val | AUROC val | Brier val | Dice val |
| --- | --- | --- | --- | --- | --- |
| 3e-5 | 12 | **0,303** | 0,937 | 0,090 | 0,765 |
| 1e-4 | 10 | 0,328 | 0,946 | 0,094 | 0,798 |
| 3e-4 | 3 | 0,340 | 0,921 | 0,105 | 0,817 |

- **Decisión:** lr 3e-5, 15 épocas, λ = 1 (fijado por el diseño de Q1), lote 32, AdamW (weight decay 1e-4), flip horizontal. Con lr 3e-5 la curva de validación es la más estable (con lr 3e-4 oscila entre 0,34 y 0,74), lo que hace menos dependiente del azar la elección de la mejor época.
- **Regla de selección:** pérdida de clasificación en validación (no AUROC, que es más ruidoso). La misma regla y configuración para los cuatro niveles; no se ajusta por nivel.
- **Limitaciones:** el barrido se hizo solo con el nivel 100 % y una semilla, así que la configuración podría favorecer ligeramente a ese nivel frente al 0 %. El Dice de validación es algo menor con lr 3e-5 (0,765 frente a 0,798-0,817); si la localización es resultado principal, conviene reportar este efecto. Las diferencias de pérdida entre lr (0,30-0,34) están dentro del ruido de una sola semilla; la elección se apoya sobre todo en la estabilidad, no en una ventaja clara.

## 10. Decisiones de diseño cerradas (2026-10-20)

Decididas por el equipo del TFM antes de lanzar los 12 entrenamientos, con su razón y su límite. Ninguna se modifica después de ver resultados de prueba o de BrEaST; si hubiera que cambiarla, se registra aquí con fecha y motivo.

| #   | Decisión                                                                                                                                                                                                                                     | Razón                                                                                                                                                                                                                                                                                                                                                                                                            | Límite                                                                                                                                                                                                 |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 1   | **Presupuestos apartado 7 tal cual** (semilla 20261021), mismo subconjunto para las 3 semillas de entrenamiento.                                                                                                                                     | La semilla de entrenamiento varía inicialización y orden de lotes; el subconjunto es una variable del diseño, no ruido. Fijarlo evita mezclar ambas fuentes de variación y mantiene los niveles anidados.                                                                                                                                                                                                        | Los resultados dependen de un único sorteo de pacientes. Si el efecto de Q1 resultara pequeño, se repetirá con otro orden como análisis de sensibilidad.                                               |
| 2   | **Configuración apartado 9**: 15 épocas, lr 3e-5, λ = 1, lote 32, AdamW, checkpoint de menor pérdida de clasificación en validación; igual para los cuatro niveles.                                                                                  | λ = 1 viene del diseño de Q1. lr 3e-5 dio la curva de validación más estable. La pérdida de clasificación es menos ruidosa que el AUROC como criterio de selección. Una configuración común evita que el ajuste favorezca a un nivel.                                                                                                                                                                            | Se ajustó solo con el nivel 100 % y una semilla; podría favorecerlo levemente. Las diferencias entre lr estaban dentro del ruido.                                                                      |
| 3   | **La serie principal no usa aumentación con cruces sintéticas**: BUS-BRA original, solo flip horizontal. Como análisis secundario, **0 % y 100 % con** `aug_cruces` **× 3 semillas (6 entrenamientos)**, después de la serie principal.      | El piloto 3 dejó `aug_cruces` como provisional con control obligatorio: el efecto sobre la dependencia de las cruces es pequeño, ningún intervalo excluye el cero y su regla solo exigía el signo. Si entrara en la serie principal habría que duplicarla (24 entrenamientos) para tener control; así la serie principal ya es el control y el secundario solo comprueba si la conclusión de Q1 cambia. | La serie principal puede conservar dependencia de las cruces (el 87,5 % de las imágenes las tiene). Se declara como limitación, no se descarta. El secundario cubre solo los extremos, no 10 % y 25 %. |
| 4   | **Recorte de bordes negros adoptado** (apartado 2), regla fijada.                                                                                                                                                                                    | Afecta al 0,6 % de las imágenes, nunca pierde máscara ni píxeles brillantes, y se aplica solo a píxeles.                                                                                                                                                                                                                                                                                                         | Validado únicamente en BUS-BRA; no se reajusta con BrEaST.                                                                                                                                             |
| 5   | **Alcance del entregable del 25 oct**: pipeline y verificaciones, particiones, presupuestos, configuración, los 12 entrenamientos con sus métricas de validación y una evaluación única en prueba. BrEaST y calibración quedan para después. | Es lo que se puede defender con la validación ya congelada. Evaluar prueba una sola vez, con todo fijado, evita ajustes sobre ella.                                                                                                                                                                                                                                                                              | El IC de prueba (159 pacientes) será ancho; se reportará con bootstrap por paciente y sin afirmar diferencias que los intervalos no sostengan.                                                         |
| 6   | **Evaluación de Q1**: AUROC, AUPRC, Brier, ECE y Dice. Intervalos por bootstrap a nivel de paciente. Comparación principal: Brier 100 % frente a 0 %; el resto es secundario.                                                                | Brier es la medida de calibración fijada en el diseño de Q1, y el bootstrap por paciente respeta que un paciente aporta varias imágenes.                                                                                                                                                                                                                                                                         | ECE con ~280 imágenes es inestable; se reporta como secundaria.                                                                                                                                        |
| 7   | **BrEaST congelada**: no se usa para decidir nada y se evalúa al final, una vez, sin reentrenar.                                                                                                                                             | Mantiene la cohorte externa realmente independiente.                                                                                                                                                                                                                                                                                                                                                             | —                                                                                                                                                                                                      |
| 8   | **Cruces en la redacción**: se dice que la dependencia del modelo respecto a las cruces reales es pequeña en media pero heterogénea, que no se evaluó con Grad-CAM y que no se puede descartar un atajo.                                     | Es lo que sostienen los datos del piloto 3 (README de pilotos), sin afirmar más.                                                                                                                                                                                                                                                                                                                                 | Hay que mantenerla igual en la memoria.                                                                                                                                                                |

## 11. Resultados de la serie principal de Q1 (2026-10-20)

Serie principal: 4 niveles × 3 semillas = 12 entrenamientos, configuración del apartado 9 sin cambios, checkpoint de menor pérdida de clasificación en validación. Código: `src/q1/run_all.py`, `summarize.py`, `evaluate.py`. Archivos: `reports/q1_runs/q1_budget*_seed*.json` (entrenamiento), `val_summary.json`, `test_eval.json` y `test_predictions.csv`.

**Verificación previa a la prueba (solo con validación).** 12 JSON y 12 checkpoints; 15 épocas en todos; sin `nan` ni errores en el log; imágenes supervisadas por época = 0, 143, 342 y 1.322 según el nivel; Dice de validación ≈ 0,06 con el 0 % y 0,65-0,73 con máscara; la semilla 20261018 del 100 % reproduce el barrido del apartado 9 (pérdida 0,303). La prueba se evaluó **una sola vez** (2026-10-20), con `--confirm-test`, sin ajustar nada después.

### Validación (media y rango de 3 semillas; la mejor época se eligió aquí, así que está favorecida)

| Nivel | Pérdida clas. | AUROC | Brier | Dice |
| --- | --- | --- | --- | --- |
| 0 % | 0,334 (0,326-0,347) | 0,922 | 0,104 | 0,062 |
| 10 % | 0,313 (0,290-0,326) | 0,932 | 0,095 | 0,648 |
| 25 % | 0,315 (0,298-0,324) | 0,931 | 0,097 | 0,676 |
| 100 % | 0,318 (0,303-0,335) | 0,929 | 0,098 | 0,729 |

### Prueba (280 imágenes, 159 pacientes, 88 imágenes malignas; media de 3 semillas e IC95 % por bootstrap de pacientes, 2.000 remuestreos)

| Nivel | AUROC | AUPRC | Brier | ECE | Dice |
| --- | --- | --- | --- | --- | --- |
| 0 % | 0,863 [0,807-0,908] | 0,762 [0,654-0,850] | 0,140 [0,109-0,173] | 0,077 [0,064-0,123] | 0,060 [0,051-0,070] |
| 10 % | 0,864 [0,809-0,910] | 0,779 [0,676-0,862] | 0,145 [0,113-0,183] | 0,101 [0,078-0,151] | 0,627 [0,594-0,659] |
| 25 % | 0,874 [0,823-0,916] | 0,787 [0,685-0,866] | 0,143 [0,110-0,180] | 0,100 [0,078-0,151] | 0,651 [0,617-0,684] |
| 100 % | 0,877 [0,824-0,921] | 0,791 [0,685-0,872] | 0,137 [0,104-0,175] | 0,090 [0,067-0,141] | 0,712 [0,682-0,738] |

### Diferencias entre niveles (nivel A menos nivel B, IC95 % por bootstrap de pacientes; para Brier y ECE, negativo = mejora)

| Comparación | Brier | AUROC | AUPRC | ECE | Dice |
| --- | --- | --- | --- | --- | --- |
| **100 % − 0 % (principal)** | **−0,0027 [−0,0142, +0,0096]** | +0,014 [−0,006, +0,034] | +0,029 [+0,003, +0,056] | +0,013 [−0,010, +0,033] | +0,651 [+0,623, +0,678] |
| 25 % − 0 % | +0,0030 [−0,0080, +0,0153] | +0,011 [−0,008, +0,029] | +0,025 [0,000, +0,050] | +0,023 [+0,001, +0,045] | +0,591 [+0,556, +0,624] |
| 10 % − 0 % | +0,0055 [−0,0051, +0,0172] | +0,001 [−0,016, +0,017] | +0,017 [−0,007, +0,041] | +0,024 [−0,001, +0,044] | +0,567 [+0,534, +0,598] |
| 100 % − 10 % | −0,0082 [−0,0184, +0,0015] | +0,013 [+0,001, +0,026] | +0,012 [−0,008, +0,033] | −0,011 [−0,032, +0,011] | +0,085 [+0,069, +0,102] |
| 100 % − 25 % | −0,0057 [−0,0135, +0,0025] | +0,003 [−0,006, +0,013] | +0,004 [−0,010, +0,020] | −0,010 [−0,028, +0,006] | +0,060 [+0,049, +0,073] |

### Lectura

- **Localización: efecto claro.** El Dice pasa de 0,06 (0 %) a 0,63, 0,65 y 0,71 (10, 25 y 100 %). Todos los intervalos de diferencia excluyen el cero y crecen de forma ordenada con la supervisión. Es el resultado esperado: sin máscara el decoder no aprende, y con ella aprende más cuanto más hay.
- **Comparación principal (Brier 100 % − 0 %): sin efecto detectable.** La diferencia es −0,0027 y el intervalo [−0,014, +0,010] incluye el cero. Con esta muestra y esta configuración no se puede afirmar que la supervisión espacial mejore ni empeore la calibración medida con Brier. El intervalo no descarta efectos de hasta ≈ ±0,01.
- **Clasificación (AUROC): sin diferencia clara.** Los puntos van de 0,863 (0 %) a 0,877 (100 %), en el sentido esperado, pero los intervalos de las diferencias con el 0 % incluyen el cero. Solo 100 % − 10 % excluye el cero por poco (+0,013 [+0,001, +0,026]).
- **AUPRC y ECE, exploratorios.** AUPRC 100 % − 0 % tiene intervalo que excluye el cero (+0,029 [+0,003, +0,056]); ECE 25 % − 0 % también (+0,023 [+0,001, +0,045]), pero en sentido de peor calibración. Son 25 intervalos (5 comparaciones × 5 métricas) sin corrección por comparaciones múltiples, con límites que rozan el cero: se tratan como indicios a confirmar, no como resultados. Los ECE de los niveles con máscara (0,090-0,101) son algo mayores que el del 0 % (0,077), pero el Brier no lo confirma.
- **El ruido entre semillas es del tamaño de las diferencias.** El Brier por semilla en un mismo nivel varía entre 0,126 y 0,162, más que la diferencia entre niveles (0,137-0,145). Con 3 semillas no se separan los efectos pequeños del azar del entrenamiento.
- **Caída de validación a prueba.** El AUROC pasa de ≈ 0,93 en validación a 0,86-0,88 en prueba, y el Brier de ≈ 0,10 a 0,14. Parte es optimismo esperable por haber elegido la mejor época en validación, y parte es variación entre dos muestras pequeñas de pacientes. Se reportan las cifras de prueba.
- **Sesgo del ECE con bootstrap.** El valor puntual del ECE queda cerca del límite inferior de su intervalo (p. ej. 0,077 [0,064-0,123]), porque el ECE calculado sobre remuestreos con pocos casos por intervalo tiende a inflarse. Los intervalos de ECE son aproximados.

### Conclusión para Q1 (parte interna, solo BUS-BRA)

La supervisión espacial mejora claramente la **localización** y no produce un cambio detectable en **clasificación ni calibración** con 159 pacientes de prueba, 3 semillas y esta configuración. «No detectable» no equivale a «no existe»: el intervalo de la comparación principal permite efectos pequeños en cualquier sentido. Con 10 % de máscaras ya se obtiene la mayor parte de la ganancia de localización que alcanza el 100 % (0,63 frente a 0,71), sin que el 100 % mejore de forma clara la calibración.

### Limitaciones específicas de estos resultados

- Una sola partición y un solo sorteo de presupuestos; la configuración se ajustó con el nivel 100 % y una semilla (apartado 9).
- Prueba pequeña (159 pacientes, 88 imágenes malignas): intervalos anchos.
- El Dice es el de la cabeza auxiliar de segmentación a umbral 0,5, calculado en el espacio 224×224 tras el letterbox (no en la resolución original), no de Grad-CAM; no dice nada sobre explicaciones (Q2).
- No se evaluó dependencia de las cruces de medición ni rendimiento por ecógrafo.
- La generalización externa (BrEaST) y la calibración posterior quedan pendientes: sin ellas, Q1 no está cerrado.

## 12. Calibración posterior con BUS-BRA (2026-10-20)

### Diseño, fijado antes de ejecutar

Pregunta: ¿mejora un ajuste posterior de las probabilidades la calibración de los 12 modelos, y cambia eso la comparación entre niveles? El ajuste se hace solo con BUS-BRA; BrEaST no interviene.

- **Método:** *temperature scaling*. El logit `z` del modelo se divide por un único número `T > 0`: `p = sigmoide(z / T)`. No cambia el orden de los casos (el AUROC y el AUPRC no varían), solo la confianza. `T > 1` suaviza probabilidades demasiado extremas; `T < 1` las acentúa.
- **Un `T` por entrenamiento** (por nivel y semilla), ajustado en **validación** minimizando la entropía cruzada binaria. Se aplica sin más ajuste a la prueba. Los pesos de las redes no cambian.
- **Evaluación:** mismas métricas, mismos intervalos (bootstrap por paciente, 2.000 remuestreos, misma semilla) que el apartado 11, antes y después de calibrar; diferencias entre niveles y diferencia antes-después. Comparación principal: Brier 100 % − 0 % tras calibrar.
- **Qué decide el resultado:** nada de lo anterior se modifica si la calibración sale mejor o peor. Se reportan ambos escenarios (sin calibrar y calibrado), y la elección de método y de conjunto de ajuste ya no cambia.
- **Limitaciones previstas:** la validación ya se usó para elegir la mejor época, de modo que el ajuste de `T` en ese mismo conjunto es algo optimista; un único parámetro con 273 imágenes es estable pero limitado (no corrige descalibraciones que dependan de la zona de probabilidad); la prueba ya se había visto (apartado 11), aunque el método se fijó sin ajustar nada sobre ella.

### Resultados

Código: `src/q1/calibrate.py` (tests en `tests/test_q1_calibrate.py`). Archivo: `reports/q1_runs/calibration_eval.json`. Ejecutado una vez, tal como se describe arriba. La versión sin calibrar reproduce exactamente las cifras del apartado 11, lo que confirma que la inferencia es la misma.

**Temperaturas ajustadas en validación.** Media 1,14; rango 0,75-1,34. Once de los doce modelos tienen `T > 1` (probabilidades algo demasiado extremas, es decir, ligera sobreconfianza). La excepción es el 0 %, semilla 20261019 (`T` = 0,75). Por nivel (semillas 18, 19, 20): 0 %: 1,00 / 0,75 / 1,16; 10 %: 1,22 / 1,22 / 1,13; 25 %: 1,29 / 1,09 / 1,18; 100 %: 1,34 / 1,15 / 1,17.

**Prueba, antes y después de calibrar** (media de 3 semillas; IC95 % por bootstrap de pacientes):

| Nivel | Brier sin calibrar | Brier calibrado | ECE sin calibrar | ECE calibrado |
| --- | --- | --- | --- | --- |
| 0 % | 0,140 [0,109-0,173] | 0,140 [0,109-0,174] | 0,077 [0,064-0,123] | 0,068 [0,058-0,120] |
| 10 % | 0,145 [0,113-0,183] | 0,141 [0,111-0,176] | 0,101 [0,078-0,151] | 0,084 [0,065-0,135] |
| 25 % | 0,143 [0,110-0,180] | 0,138 [0,108-0,173] | 0,100 [0,078-0,151] | 0,085 [0,068-0,136] |
| 100 % | 0,137 [0,104-0,175] | 0,133 [0,101-0,168] | 0,090 [0,067-0,141] | 0,063 [0,053-0,117] |

**Efecto de calibrar** (calibrado − sin calibrar, IC95 % pareado; negativo = mejora):

| Nivel | Brier | ECE |
| --- | --- | --- |
| 0 % | +0,0004 [−0,0008, +0,0016] | −0,009 [−0,016, +0,008] |
| 10 % | −0,0041 [−0,0068, −0,0018] | −0,017 [−0,028, −0,0004] |
| 25 % | −0,0043 [−0,0069, −0,0019] | −0,015 [−0,025, +0,001] |
| 100 % | −0,0044 [−0,0072, −0,0018] | −0,026 [−0,031, −0,003] |

**Diferencias entre niveles tras calibrar** (IC95 %; Brier y ECE, negativo = mejora):

| Comparación | Brier | ECE |
| --- | --- | --- |
| **100 % − 0 % (principal)** | **−0,0074 [−0,0178, +0,0038]** | −0,004 [−0,022, +0,018] |
| 25 % − 0 % | −0,0017 [−0,0123, +0,0093] | +0,018 [−0,005, +0,036] |
| 10 % − 0 % | +0,0011 [−0,0091, +0,0117] | +0,017 [−0,012, +0,034] |
| 100 % − 10 % | −0,0085 [−0,0176, +0,0001] | −0,021 [−0,038, +0,008] |
| 100 % − 25 % | −0,0057 [−0,0125, +0,0013] | −0,022 [−0,034, −0,001] |

**Lectura**

- **La calibración mejora los modelos con supervisión espacial y no cambia el del 0 %.** El Brier baja ≈ 0,004 en los niveles 10, 25 y 100 %, con intervalos pareados que excluyen el cero; en el 0 % no cambia (`T` ≈ 1 de media). El ECE baja en los cuatro niveles, con intervalos que en algunos casos rozan el cero. La mejora es pequeña frente al ancho de los intervalos de cada nivel (≈ 0,07), pero consistente en los tres niveles con máscara.
- **Comparación principal tras calibrar: sigue sin ser detectable.** Brier 100 % − 0 % = −0,0074, con intervalo [−0,018, +0,004] que incluye el cero. El valor puntual es casi tres veces el de antes (−0,0027) y va en el sentido de mejorar con más supervisión, pero no alcanza para afirmar un efecto. No debe presentarse como positivo.
- **Un indicio exploratorio, no un resultado.** Tras calibrar, 100 % − 25 % da ECE −0,022 [−0,034, −0,001] y 100 % − 10 % da Brier −0,0085 [−0,0176, +0,0001]. Son límites que rozan el cero dentro de un conjunto grande de comparaciones sin corrección por comparaciones múltiples; solo orientan sobre qué mirar en BrEaST.
- **No cambia la conclusión de Q1.** La supervisión espacial mejora claramente la localización; para clasificación y calibración, el efecto, si existe, es pequeño y no se separa del ruido de 3 semillas y 159 pacientes. La calibración con un único parámetro corrige parte de la sobreconfianza, sobre todo en los modelos con máscara, pero no altera esa lectura.
- **Coherencia de `T`.** En validación (ajuste dentro de la muestra) la ganancia es pequeña (Brier 0,104 → 0,103 en el 0 %; 0,098 → 0,097 en el 100 %), y en prueba es mayor (≈ 0,004) en los niveles con máscara. Que la mejora se mantenga fuera de la muestra de ajuste indica que `T` generaliza en BUS-BRA; el ajuste en validación no es la causa.

**Limitaciones adicionales.** `T` se ajustó en el mismo conjunto de validación que eligió la mejor época; se reporta el resultado con ese diseño. Un solo parámetro no corrige descalibraciones que dependan de la zona de probabilidad. La prueba ya se había visto en el apartado 11. La calibración es un ajuste posterior a los modelos y no sustituye a medir la calibración del modelo sin ajustar, que se reporta aparte.

## 13. Serie principal con cruces sintéticas, 5 semillas, umbral y Grad-CAM (2026-11-28)

**Cambio de diseño respecto al apartado 10 (decisión 3), acordado con el equipo el 21/10/2026 y registrado aquí con fecha.** La serie **principal** pasa a ser `aug_cruces` (cruces sintéticas al azar en entrenamiento, con probabilidad 0,5 y 2 a 4 cruces, función `insert_random_crosses` del piloto 3) y la serie sin cruces del apartado 11 queda como **control**. Se entrenan **5 semillas por nivel** (20261018 a 20261020, 20261023 y 20261024) en ambas series: 40 entrenamientos, 20 por serie. Todo lo demás se mantiene (15 épocas, lr 3e-5, λ = 1, lote 32, AdamW, checkpoint de menor pérdida de clasificación en validación). Prefijos `q1aug_*` (principal) y `q1_*` (control). Código: `src/q1/run_all.py --series main|control`, `final_eval.py`, `gradcam_loc.py`.

**Verificación previa a la prueba (solo con validación).** 40 JSON y 40 checkpoints, 15 épocas en todos, sin `nan` ni errores en el log. Tiempo por entrenamiento (guardado ahora en `train_seconds`): media de 181 s en la serie principal (20 entrenamientos, MPS, unos 11 s por época). Cada época registra `lotes` y `lotes_con_seg` (lotes con al menos una imagen con máscara): con el 0 % son 0 de 42, y con el 100 % son 42 de 42.

**Evaluación (`final_eval.py`).** Cada serie se evaluó **una sola vez** en prueba (`--confirm-test`, se niega a repetirse). `T` por entrenamiento (temperature scaling en validación). Umbral por entrenamiento: el más alto con **sensibilidad del 90 % en validación** con probabilidades calibradas (regla común con Q2, `src/q2/threshold.py`); Youden se guarda como sensibilidad. Métricas: AUROC, AUPRC, Brier, ECE (10 intervalos), **NLL, sensibilidad y especificidad** y Dice. IC 95 % por bootstrap de 2.000 remuestreos que **remuestrean pacientes y semillas** (también se guarda el que solo remuestrea pacientes). Archivos: `reports/q1_runs/final_{main,control}_{val,test}_metrics.json`, `final_*_temperatures.json` y `final_*_predictions.csv` (formato largo: `ID, Case, split, y, serie, nivel, semilla, logit, T, p_cal, dice`, validación y prueba).

**Resultados en prueba (280 imágenes, 159 pacientes, 88 malignas), media de 5 semillas, tras calibrar:**

| Serie | Nivel | AUROC | Brier | ECE | NLL | Sens. | Espec. | Dice |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Principal (cruces) | 0 % | 0,873 | 0,134 | 0,074 | 0,423 | 0,834 | 0,717 | 0,069 |
| | 10 % | 0,876 | 0,133 | 0,075 | 0,406 | 0,852 | 0,695 | 0,581 |
| | 25 % | 0,884 | 0,129 | 0,073 | 0,397 | 0,839 | 0,740 | 0,643 |
| | 100 % | 0,890 | 0,126 | 0,067 | 0,389 | 0,889 | 0,702 | 0,684 |
| Control (sin cruces) | 0 % | 0,863 | 0,141 | 0,071 | 0,433 | 0,827 | 0,692 | 0,082 |
| | 10 % | 0,865 | 0,140 | 0,077 | 0,432 | 0,825 | 0,720 | 0,612 |
| | 25 % | 0,877 | 0,136 | 0,080 | 0,421 | 0,834 | 0,741 | 0,647 |
| | 100 % | 0,881 | 0,130 | 0,062 | 0,407 | 0,848 | 0,744 | 0,696 |

**Comparación principal (Brier calibrado, 100 % − 0 %).**

| Serie | Diferencia | IC 95 % pacientes | IC 95 % pacientes y semillas |
| --- | --- | --- | --- |
| Principal | −0,0082 | [−0,0179, +0,0014] | [−0,0236, +0,0059] |
| Control | −0,0113 | [−0,0212, −0,0007] | [−0,0250, +0,0024] |

- **Dirección coherente, no concluyente.** En las dos series y en todas las métricas de probabilidad el 100 % queda mejor que el 0 %, y la pendiente del Brier frente al porcentaje de máscaras es negativa (principal −0,0075 por cada 100 % de máscaras, IC pacientes [−0,0147, −0,000003], IC pacientes y semillas [−0,0211, +0,0044]). El intervalo que solo remuestrea pacientes roza o excluye el cero en el control, pero **al incluir la variabilidad entre semillas todos los intervalos de Brier incluyen el cero**. Se informa como estimación del efecto, no como contraste.
- **El valor de la serie de control cambió al pasar de 3 a 5 semillas** (Brier calibrado 100 % − 0 %: −0,0074 con 3 semillas, −0,0113 con 5). Es una muestra de la variabilidad entre entrenamientos que los intervalos solo de pacientes no recogían.
- **NLL.** 100 % − 0 % en la serie principal: −0,034 [−0,062, −0,007] solo con pacientes y [−0,079, +0,007] con pacientes y semillas.
- **La serie principal no empeora la clasificación respecto al control**: AUROC 0,873 a 0,890 frente a 0,863 a 0,881 (la comparación entre series es descriptiva, no preespecificada).
- **Temperaturas.** Media 1,09 (0,83 a 1,32) en la serie principal y 1,16 (0,75 a 1,34) en el control.
- **Sensibilidad y especificidad** con el umbral del 90 % de validación: en prueba la sensibilidad queda entre 0,83 y 0,89 (por debajo del 90 % buscado, es decir, el umbral de validación no se transfiere exactamente), con especificidad entre 0,69 y 0,74.

**Localización con Grad-CAM (`gradcam_loc.py`)**, clase predicha, `layer4`, binarización al 50 % del máximo, comparada con la máscara dentro de la región con imagen (224 × 224). Prueba, serie principal, media de 5 semillas (IC pacientes y semillas):

| Nivel | Dice del mapa | Energía dentro de la lesión |
| --- | --- | --- |
| 0 % | 0,279 [0,241, 0,318] | 0,174 [0,148, 0,201] |
| 10 % | 0,252 [0,218, 0,288] | 0,157 [0,133, 0,184] |
| 25 % | 0,267 [0,231, 0,304] | 0,160 [0,135, 0,187] |
| 100 % | 0,275 [0,237, 0,313] | 0,164 [0,137, 0,192] |

**La localización de Grad-CAM no mejora con la supervisión espacial** (100 % − 0 %: Dice −0,004 [−0,013, +0,005], energía −0,011 [−0,016, −0,006]). Es un resultado distinto del Dice de la cabeza de segmentación (0,07 a 0,68). El control da lo mismo (100 % − 0 %: Dice −0,007, energía −0,012). Una interpretación posible, no probada: la supervisión espacial enseña al tronco compartido a segmentar, pero la decisión de clasificación sigue apoyándose en regiones que Grad-CAM de `layer4` no concentra sobre la lesión. Hay entre 0 y 2 mapas degenerados por nivel en prueba. La energía esperable de un mapa uniforme sería la fracción de área de la lesión, que no se calculó y debería añadirse como referencia.

**Limitaciones.** (1) Las dos series se evaluaron en prueba una vez cada una, tras fijar todo, pero la elección de la serie principal depende del piloto 3, de efecto pequeño e incierto. (2) El intervalo con semillas remuestrea 5 semillas con reemplazo, una aproximación. (3) El subconjunto de pacientes con máscara es un único sorteo (apartado 10, decisión 1). (4) El umbral del 90 % de sensibilidad no se mantuvo en prueba. (5) Las comparaciones entre niveles forman un conjunto sin corrección por comparaciones múltiples.

## Pendiente (siguiente en el plan)

1. Evaluación en BrEaST, una sola vez, con las 5 semillas y sin reentrenar, según `reports/breast_protocol/README.md` (falta la sección Q2 y el visto bueno del equipo). Reportar sin calibrar y calibrado.
2. Escribir y probar el script de una sola pasada para BrEaST (`src/q1/breast_eval.py`), y comparar el Excel clínico nuevo con el descargado en octubre (su hash cambió).
3. Informar a Elsa de las decisiones y resultados de los apartados 10 a 13.
