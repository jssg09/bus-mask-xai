# Q2: estabilidad de las explicaciones y detección de errores

Nota de diseño fechada el **17/11/2026**, antes de cualquier evaluación sobre BrEaST y antes de usar la
partición de prueba para Q2. Fija lo decidido y deja a la vista lo pendiente. Cualquier cambio posterior
se añade al registro del final con su fecha, sin reescribir lo anterior.

## Pregunta

¿Aporta la inestabilidad espacial de los mapas de Grad-CAM (X) información para detectar errores de
clasificación una vez conocidas la confianza calibrada del clasificador (U) y la variación de su
probabilidad bajo las mismas perturbaciones (PΔ)? Contraste principal: **U+PΔ+X frente a U+PΔ**, con
curvas riesgo–cobertura y AURC. U, X y U+X se informan para interpretar el resultado. Los falsos
negativos son un resultado secundario, con denominadores explícitos.

## Decisiones fijadas (17/11/2026)

| Elemento | Decisión |
|---|---|
| Clasificador base | Serie principal de Q1 (aug_cruces), nivel 0 %, cinco semillas. Señales y AURC por semilla y su media. Elegido por diseño, no por rendimiento, y sin usar BrEaST: es el caso sin máscaras y separa Q2 de la intervención de Q1. |
| Análisis exploratorio | Mismo procedimiento con el nivel 100 % de la serie principal; si la aportación de X cambia con la supervisión espacial. |
| Modelo de desarrollo | Serie de control, 0 %, semilla 20261018 (y 100 % para pruebas), mientras no exista la serie principal. Sus pesos reproducen `reports/q1_runs/test_predictions.csv` (diferencia máxima de probabilidad < 0,001). |
| Grad-CAM | Librería `grad-cam`, capa `layer4` (confirmada por Johan). Explica la **clase predicha** en la imagen original al umbral de decisión (logit si es maligna, −logit si es benigna) y mantiene esa clase en todas sus perturbaciones. Mapa en el espacio 224 × 224 del letterbox, normalizado a [0, 1], comparado solo dentro de la región con imagen. |
| Umbral de decisión | El más alto que alcanza una **sensibilidad del 90 %** en validación, por modelo, con probabilidades calibradas; se aplica sin cambios a prueba y a BrEaST. Define la clase predicha, el error y U. Prioriza la sensibilidad, porque un falso negativo retrasa el diagnóstico de un cáncer, y deja todos los modelos (semillas y niveles) en el mismo punto de operación. El índice de Youden (Youden, 1950) se informa como análisis de sensibilidad. |
| Perturbaciones | Brillo ±10 %, contraste ±10 %, speckle multiplicativo 0,05, resolución ×0,75, ganancia por profundidad (TGC) ±10 % y gamma 0,9/1,1. Se aplican tras el letterbox y solo dentro de la región, sin cambiar la geometría. No se eligen según el acierto ni la conservación de la clase. Magnitudes en `perturbation_magnitudes.csv`. |
| Control aparte | La retirada de cruces (T frente a P) se mantiene como sonda de atajos, separada de estas perturbaciones. |
| PΔ | Media sobre las perturbaciones de \|p perturbada − p original\|, con probabilidades calibradas. |
| X | Media sobre las perturbaciones de la inestabilidad entre el mapa original y el perturbado. **Principal: 1 − correlación de Pearson** entre mapas (`x_corr`), sin umbral. Sensibilidad: 1 − IoU de los mapas binarizados al 50 % del máximo (`x_iou`). |
| Mapas degenerados | Mapa nulo o constante tras una perturbación: cuenta como inestabilidad máxima (1 − correlación = 1), porque la explicación ha desaparecido. Se informa su frecuencia y se repite el análisis sin esas imágenes como sensibilidad. En desarrollo: 0 mapas originales y 8 de 2.730 perturbados. |
| Combinación | Regresión logística sobre señales estandarizadas, con como mucho tres coeficientes. Ajuste en validación con cross-fitting (5 pliegues agrupados por paciente y estratificados por error); el modelo final se ajusta en toda la validación y se aplica a prueba y a BrEaST. |
| Particiones | Desarrollo solo con validación. La prueba interna y BrEaST se usan una vez cada una, con el procedimiento congelado. |
| Incertidumbre | Diferencias de AURC con IC 95 % remuestreando pacientes; con cinco semillas, también las semillas. |
| Ampliación aprobada | Inestabilidad de los mapas entre las cinco semillas, cuando estén los modelos de la serie principal. |

## Implicaciones para Q1 (pendiente de que Johan las adopte)

- **Umbral:** la sensibilidad y la especificidad de Q1 se calculan con la misma regla (sensibilidad del
  90 % en validación, por modelo), con `src/q2/threshold.py`; Youden como sensibilidad.
- **Localización con Grad-CAM en los cuatro niveles:** misma función (`src/q2/gradcam.py`, capa `layer4`,
  clase predicha) y mismas métricas (`src/q2/maps.localization`: Dice e IoU del mapa binarizado al 50 % y
  fracción de energía dentro de la lesión). No requiere reentrenar: Grad-CAM se calcula sobre los pesos.
- **Memoria:** donde se dice que Grad-CAM se calcula sobre el logit de malignidad (fase 6 de 3.3 y
  apartado 4.5.2) y donde el umbral aparece como "fijado en validación" sin regla (fase 5), cambiar a
  lo anterior.

## Código y resultados

| Archivo | Contenido |
|---|---|
| `src/q2/gradcam.py` | Grad-CAM de la clase predicha con el modelo de Q1 |
| `src/q2/threshold.py` | Umbral de decisión (sensibilidad del 90 %) e índice de Youden para la sensibilidad |
| `src/q2/maps.py` | Región válida, binarización, X y localización frente a la máscara |
| `src/q2/perturbations.py` | Las diez perturbaciones, reproducibles por imagen |
| `src/q2/extract.py` | Señales por imagen (probabilidad calibrada original y perturbada, PΔ, X, localización) |
| `src/q2/magnitudes.py` | PSNR y SSIM de cada perturbación en validación, sin modelo |
| `src/q2/selective.py` | Curva riesgo–cobertura, AURC, bootstrap por paciente y combinación con cross-fitting |
| `src/q2/run_series.py` | Señales de los 10 modelos de la serie principal con las T y umbrales de Q1; comprueba que reproducen sus probabilidades |
| `src/q2/analyze.py` | U, combinaciones, AURC por semilla y media, contrastes con bootstrap de pacientes y semillas, abstención |
| `src/q2/seed_instability.py` | Inestabilidad de los mapas entre las cinco semillas (X_semillas) y σp, por imagen |
| `src/q2/breast_signals.py` | Pasada única sobre BrEaST (hashes, cohorte de 252 lesiones, señales y semillas); probado solo con datos sintéticos |
| `src/q2/report.py` | Tablas (CSV y Markdown con coma decimal) y curvas riesgo–cobertura por partición y variante → `tables/`, `figures/` |
| `src/q2/precision.py` | Precisión esperable del contraste principal en BrEaST y en la prueba interna, por simulación |
| `reports/q2/perturbation_magnitudes.csv` | Percentiles 10, 50 y 90 de PSNR y SSIM por perturbación |
| `reports/q2/dev/` | Señales de validación con el modelo de desarrollo y su procedencia |
| `reports/q2/signals/{sens90,youden}/` | Señales por imagen de la serie principal (0 % y 100 %, 5 semillas) y su procedencia |
| `reports/q2/results/` | Resultados de `analyze` por partición y variante |

## Registro de cambios

- 17/11/2026: nota inicial.
- 17/11/2026: tras la primera extracción en validación con el modelo de desarrollo. Con el logit de
  malignidad, 41 de 273 mapas salieron vacíos (todos benignos bien clasificados) y en los benignos el mapa
  no tocaba la lesión (Dice mediano 0); se pasa a explicar la clase predicha, porque las predicciones
  benignas incluyen los falsos negativos, que son los errores de mayor interés. La resolución ×0,5
  saturaba X (`x_iou` mediano 0,98) y se suaviza a ×0,75. Se fijan X principal (`x_corr`), umbral
  (sensibilidad del 90 %) y regla de mapas degenerados. Ninguna decisión usó la prueba ni BrEaST, ni
  métricas de detección de errores. Para diagnosticar los mapas vacíos se miró en validación una tabla
  descriptiva por clase real y predicha que incluía medianas de X y PΔ por grupo.
- 17/11/2026: el umbral pasa de sensibilidad del 90 % a índice de Youden, por ser un criterio
  estándar y citable; con el modelo de desarrollo ambos daban umbrales casi iguales en validación.
- 17/11/2026: se vuelve a la sensibilidad del 90 % como regla principal. Youden da el mismo peso a
  falsos negativos y positivos y su punto de operación puede variar entre semillas y niveles; la
  sensibilidad fija prioriza no perder malignas y compara todos los modelos con el mismo tipo de
  errores. Youden queda como análisis de sensibilidad. Se confirma la regla de mapas degenerados.
- 01/12/2026: llegan los pesos de la serie principal (0 % y 100 %, 5 semillas). Las temperaturas se
  toman de `reports/q1_runs/final_main_temperatures.json`.
  Nuestro preprocesamiento da exactamente las mismas probabilidades que `final_eval` de Johan en CPU; el
  CSV de Johan difiere hasta 5·10⁻³ (mediana 2·10⁻⁷), y la comprobación exige diferencia < 0,01. Como
  la regla del umbral devuelve la probabilidad de una imagen, esa imagen frontera cambiaba de clase con
  el umbral de Johan en algunos modelos; el umbral (sensibilidad del 90 % y Youden) se recalcula con la
  misma regla sobre nuestras probabilidades de validación, y la procedencia guarda el de Q1 y cuántas
  clases difieren. Antes de calcular ningún AURC con estos modelos se
  fijan: **U = |logit(p) − logit(umbral)|** (riesgo −U; con un umbral cercano a 0,2 la probabilidad de
  la clase predicha no mide la cercanía a la decisión); **abstención** con el percentil 80 del riesgo en
  validación de cada modelo y conjunto, aplicado sin cambios; **Youden** con mapas recalculados para las
  imágenes cuya clase cambia; U y X solos se ordenan por su valor y las combinaciones con la regresión
  logística. La validación queda solo como comprobación del pipeline. Sección Q2 del protocolo de BrEaST
  redactada (`reports/breast_protocol/README.md`).
- 01/12/2026: añadidos el AUROC y el AUPRC de detección de errores como resultados secundarios, prometidos en la
  memoria (2.9 y Tabla 3); registrado en el protocolo antes de abrir la prueba y BrEaST.
