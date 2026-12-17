# Protocolo de evaluación externa en BrEaST

Documento fechado el **28/11/2026**, antes de abrir BrEaST para ninguna evaluación. Fija lo que se hará en una única pasada y deja a la vista lo pendiente. Cualquier cambio posterior se añade al registro del final con su fecha, sin reescribir lo anterior. Tiene una sección de Q1 (Johan) y otra de Q2 (Pablo). La evaluación se ejecutará con un script que no se puede lanzar dos veces, como el de la prueba interna.

## Datos y exclusiones (común a Q1 y Q2)

- **Cohorte:** BrEaST, colección Breast-Lesions-USG (TCIA, DOI 10.7937/9WKK-Q141, CC BY 4.0), 256 exploraciones de 256 pacientes. Hay una imagen por paciente, de modo que remuestrear por paciente y por imagen coincide.
- **Exclusión:** los 4 casos normales (sin lesión ni máscara). Quedan 252 lesiones.
- **Análisis de sensibilidad:** solo las lesiones con biopsia (197). La referencia por seguimiento (55 casos) es solo de benignos.
- **Preprocesamiento:** el mismo que en BUS-BRA (recorte conservador de bordes negros, letterbox 224 × 224, INTER_AREA, normalización ImageNet, sin CLAHE). No se reajusta con BrEaST.
- **Calibración y umbral:** las temperaturas T de cada modelo y el umbral de sensibilidad del 90 % se fijan en la validación de BUS-BRA y se aplican sin cambios. BrEaST no interviene en ningún ajuste.
- **Aviso de procedencia (28/11/2026):** la carpeta local se volvió a descargar. Las imágenes y máscaras coinciden con lo registrado, pero el Excel clínico actual de TCIA tiene otro hash (89a88744…eff8bf, 40.173 bytes frente a 39.887). Hay que comparar su contenido con la versión original antes de usar etiquetas, y fijar aquí su hash definitivo.
- **Antes de ejecutar:** comprobar integridad (SHA-256 de los archivos, `reports/data_audit/provenance.json`) y la correspondencia entre archivo clínico, imágenes y máscaras. Esa comprobación no mira resultados del modelo.

## Sección Q1 (Johan)

### Pregunta y comparación principal

¿Cambia la supervisión espacial el error de calibración en una cohorte externa? **Comparación principal prefijada: Brier calibrado del nivel 100 % menos el del 0 %, serie principal (aug_cruces), media de las 5 semillas.** Se presenta como estimación del efecto con su intervalo, no como contraste de hipótesis.

Por qué 100 % frente a 0 %: es el contraste máximo de supervisión espacial y deja un único resultado principal prefijado.

### Resultados secundarios prefijados

1. Tendencia entre los cuatro niveles (0, 10, 25, 100 %): pendiente de Brier calibrado frente al porcentaje de máscaras, y las diferencias 25 − 0, 10 − 0, 100 − 10 y 100 − 25.
2. Localización con Grad-CAM (clase predicha, `layer4`, binarización al 50 % del máximo y energía dentro de la lesión) en los cuatro niveles.
3. Otras métricas: AUROC, AUPRC, ECE, NLL, sensibilidad y especificidad con el umbral de BUS-BRA, y Dice de la cabeza de segmentación.
4. Serie de control (BUS-BRA original, sin cruces sintéticas) con el mismo procedimiento, como contraste sobre la dependencia de las cruces. El Dice de BrEaST se mide en 224 × 224 con la máscara del letterbox.

### Incertidumbre

- Resultado sobre la media de las 5 semillas (acordado el 21/10/2026).
- Intervalo del 95 % por bootstrap de 2.000 remuestreos que remuestrean **pacientes y semillas** (las semillas, con reemplazo dentro de cada nivel). Se informa también el que solo remuestrea pacientes, y los valores de cada semilla.
- **Precisión esperable** (estimada con los datos de la prueba interna): semianchura del IC 95 % en BrEaST (252 lesiones) de unos ±0,011 en Brier y efecto mínimo detectable (potencia 80 %) de unos 0,016, frente al −0,007 observado en la prueba interna. El límite es el tamaño de BrEaST, no el número de semillas. Un resultado con intervalo que incluya el cero no se interpreta como ausencia de efecto.

### Qué no se hará

No se reentrena, no se cambia el umbral ni T, no se elige el nivel o la serie a la vista de BrEaST y no se repite la evaluación. Si el script falla antes de escribir resultados por un error de código y no por los resultados, se corrige y se registra aquí con fecha.

### Ejecución

`python -m src.q1.breast_eval --confirm-breast` (pendiente de escribir y de probar con datos sintéticos antes de abrir BrEaST). Se negará a ejecutarse si ya existe su resultado. Salidas en `reports/q1_runs/breast_*`.

## Sección Q2 (Pablo)

Redactada el **01/12/2026**, antes de calcular ningún AURC con los modelos de la serie principal (ni en validación) y antes de usar la prueba interna para Q2. Las decisiones de diseño y su historia están en `reports/q2/README.md`.

### Pregunta y comparación principal

¿Aporta la inestabilidad de los mapas de Grad-CAM (X) información para detectar errores una vez conocidas la confianza calibrada (U) y la variación de la probabilidad bajo las mismas perturbaciones (PΔ)? **Comparación principal prefijada: AURC(U+PΔ+X) − AURC(U+PΔ), serie principal (aug_cruces), nivel 0 %, media de las 5 semillas.** Un valor negativo indica que X mejora la ordenación de los errores. Se presenta como estimación con su intervalo, no como contraste de hipótesis.

### Definiciones fijadas

- **Error:** clase predicha distinta de la real. La clase predicha usa el umbral de sensibilidad del 90 % de cada modelo, fijado en la validación de BUS-BRA con la misma regla que Q1 y recalculado sobre las probabilidades del propio pipeline de Q2 (difieren de las de Q1 en menos de 0,01; la procedencia guarda ambos umbrales).
- **U:** distancia entre el logit de la probabilidad calibrada y el logit del umbral, |logit(p) − logit(t)|; el riesgo es −U. Con un umbral cercano a 0,2, la probabilidad de la clase predicha no mide bien la cercanía a la decisión; la distancia en escala logit sí, y trata igual a los dos lados del umbral.
- **Grad-CAM:** librería `grad-cam`, capa `layer4`, explica la clase predicha en la imagen original y mantiene esa clase en sus perturbaciones. Mapas en el espacio 224 × 224 del letterbox, comparados solo dentro de la región con imagen.
- **Perturbaciones (10):** brillo ±10 %, contraste ±10 %, speckle 0,05, resolución ×0,75, TGC ±10 % y gamma 0,9/1,1, reproducibles por imagen.
- **PΔ:** media de |p perturbada − p original|. **X:** media de 1 − correlación de Pearson entre el mapa original y cada perturbado; un mapa degenerado cuenta como 1.
- **Combinación:** regresión logística sobre las señales estandarizadas (como mucho tres coeficientes), ajustada por modelo en toda la validación de BUS-BRA y aplicada sin cambios. U y X por separado se ordenan con su valor, sin ajuste.
- **Abstención:** para cada modelo y conjunto de señales, el punto de corte del riesgo es el percentil 80 de su riesgo en validación (cobertura del 80 % en validación) y se aplica sin cambios; en BrEaST la cobertura obtenida puede ser otra y se informa.

### Resultados secundarios prefijados

1. AURC de U, X, U+X y U+PΔ, y la diferencia U+X − U.
2. Discriminación del error por cada conjunto de señales: AUROC y AUPRC de detección de errores (añadido el 01/12/2026, ver registro).
3. En el punto de abstención: cobertura obtenida, riesgo selectivo, errores rechazados y **falsos negativos rechazados**, con sus denominadores.
4. Curvas riesgo–cobertura de los cinco conjuntos de señales.

### Análisis de sensibilidad prefijados

- X como 1 − IoU de los mapas binarizados al 50 % del máximo.
- Sin las imágenes con algún mapa degenerado (se informa cuántas).
- Umbral de Youden en lugar del de sensibilidad del 90 %; los mapas se recalculan para las imágenes cuya clase predicha cambia.
- Solo lesiones con biopsia (197).
- Intervalo que solo remuestrea pacientes, y valores de cada semilla.

### Análisis exploratorios

- Nivel 100 % de la serie principal con el mismo procedimiento.
- Inestabilidad entre semillas: por imagen, media sobre los 10 pares de semillas de 1 − correlación entre los mapas originales (cada uno de la clase predicha por su modelo). Se compara U+σp+X_semillas con U+σp, donde σp es la desviación típica entre semillas de la probabilidad calibrada, con el mismo combinador y la misma abstención.

### Incertidumbre

Como en Q1: bootstrap de 2.000 remuestreos de **pacientes y semillas** (semillas con reemplazo), y también solo de pacientes. En BrEaST, una imagen por paciente. La precisión esperable se estimará con la prueba interna, que se evalúa una vez antes que BrEaST con este mismo procedimiento, y se añadirá al registro antes de abrir BrEaST.

### Qué no se hará

No se reajustan el combinador, el umbral, T, el punto de abstención ni las perturbaciones, no se cambia la definición de U ni de X a la vista de BrEaST y no se repite la evaluación. Si el script falla por un error de código antes de escribir resultados, se corrige y se registra aquí con fecha.

### Ejecución

`python -m src.q2.breast_signals --confirm-breast` (escrito y probado con datos sintéticos el 01/12/2026, `tests/test_q2_breast.py`; no se ha ejecutado sobre BrEaST): comprueba los SHA-256 de `reports/data_audit/provenance.json`, extrae las señales de los 10 modelos de la serie principal (umbral del 90 % y Youden) y la inestabilidad entre semillas con el preprocesamiento común, se niega a ejecutarse si ya existen sus salidas y las escribe en `reports/q2/breast/`. Después, `python -m src.q2.analyze --split breast --confirm-breast` (con `--biopsia`, `--x x_iou`, `--sin-degenerados`, `--rule youden`, `--level 100` y `--entre-semillas` para los análisis prefijados). Se ejecuta en la misma sesión que la sección Q1 y tras la comprobación del Excel clínico.

## Registro de cambios

- 28/11/2026: protocolo inicial, sección Q1.
- 01/12/2026: sección Q2 (Pablo).
- 01/12/2026: script de Q2 para BrEaST escrito y probado con datos sintéticos. Comprobación previa sin modelo en la copia local de Pablo: el Excel clínico y el zip coinciden con los hashes registrados el 09/10/2026 (Excel `AB1E45DA…F50B`, 39.887 bytes), y el cargador encuentra 252 lesiones (197 con biopsia) con todas sus imágenes y máscaras. La versión recién descargada de TCIA (40.173 bytes) puede compararse con esta copia original.
- 01/12/2026: **precisión esperable del contraste principal de Q2** (`src/q2/precision.py`, `reports/q2/results/precision_esperable_val.json`). Como la prueba interna de Q2 no se abrirá hasta el visto bueno, se estima con los riesgos fuera de pliegue de la validación, simulando cohortes del tamaño de BrEaST (252 pacientes, una imagen cada uno) y remuestreando pacientes y semillas; en cada simulación se calcula la diferencia emparejada de AURC entre U+PΔ+X y U+PΔ sobre las mismas imágenes y semillas, con α = 0,05 bilateral, semianchura = 1,96 · DE y efecto mínimo detectable = (1,96 + 0,84) · DE, siendo DE la desviación típica de esa diferencia entre simulaciones. Semianchura del IC 95 % en BrEaST de unos ±0,005 en AURC y efecto mínimo detectable (potencia 80 %) de unos 0,008, frente a un AURC de U+PΔ de 0,059 en validación (alrededor de un 13 % relativo). En la prueba interna, ±0,005 y 0,007. Supone una tasa de error y una relación entre señales parecidas a las de validación; con desplazamiento de dominio puede empeorar. Se recalculará con la prueba interna antes de abrir BrEaST. Un intervalo que incluya el cero no se interpreta como ausencia de efecto.
- 01/12/2026: se añaden a los resultados secundarios de Q2 el AUROC y el AUPRC de detección de errores de cada conjunto de señales, que la memoria (apartado 2.9 y Tabla 3) ya preveía y faltaban en esta sección. No cambia el resultado principal ni ningún otro análisis; la prueba interna y BrEaST siguen sin abrir.
- 05/12/2026: precisión esperable de Q1 recalculada con la serie principal de 5 semillas (`src/q1/precision.py`, `reports/q1_runs/precision_esperable_breast.json`): semianchura del IC 95 % en BrEaST de unos ±0,011 en Brier y efecto mínimo detectable (80 %) de unos 0,015, frente al −0,008 observado en la prueba interna. Sustituye las cifras de ±0,011, 0,016 y −0,007 de la sección Q1, estimadas antes de la serie principal. No cambia el resultado principal ni los secundarios; BrEaST sigue sin abrirse.
- 12/12/2026: script de Q1 para BrEaST (`src/q1/breast_eval.py`) escrito y probado con datos sintéticos (`tests/test_q1_breast.py`). No se ha ejecutado sobre BrEaST. Comprueba los SHA-256 de `reports/data_audit/provenance.json` y, en este orden, registra los hashes de los 40 modelos (series principal y control), las temperaturas y los umbrales (`breast_registro.json`), guarda los resultados por imagen y solo entonces los analiza (todas las lesiones y solo las de biopsia). Se niega a repetir la evaluación. Si el análisis falla con los resultados ya guardados, `--solo-analisis` lo rehace sin volver a pasar los modelos.
- 10/12/2026: **visto bueno de la directora** al protocolo, con estas condiciones: confirmar que los scripts de evaluación única de Q1 y Q2 están escritos y probados con datos sintéticos y enviarle el commit del protocolo y de los scripts; evaluar primero la prueba interna de Q2 y, antes de abrir BrEaST, corregir solo fallos técnicos, registrando la fecha y el motivo (un resultado malo no justifica cambiar el procedimiento); en BrEaST, registrar los hashes de los modelos, las temperaturas y los umbrales y guardar los resultados antes de analizarlos; e informar de todos los resultados prefijados, también los nulos.
- 14/12/2026: para cumplir la condición de registro previo, `src/q2/breast_signals.py` escribe ahora `reports/q2/breast/registro.json` (commit, hashes de BrEaST, SHA-256 de los 10 modelos, temperaturas y umbrales del 90 % y de Youden) antes de pasar ningún modelo; las señales se guardan antes de `analyze`. La prueba de `tests/test_q1_breast.py` crea los modelos de prueba con enlaces duros si el sistema no permite enlaces simbólicos (Windows); no cambia el script. Las 94 pruebas automáticas pasan. Ni la prueba interna de Q2 ni BrEaST se han abierto.
- 15/12/2026: **condiciones adicionales de la directora, registradas antes de ejecutar nada.**
  - **Excel clínico de BrEaST (hash definitivo).** Se usa `BrEaST-Lesions-USG-clinical-data-Dec-15-2023.xlsx` descargado el 09/10/2026: SHA-256 `AB1E45DA78AA9AF44DC3AC63DEC328F25274F711EC5D592E902C5F5C5566F50B`, 39.887 bytes, el registrado en `reports/data_audit/provenance.json`. La versión de una descarga posterior de TCIA (`89a88744…eff8bf`, 40.173 bytes) no se usa. Los scripts de Q1 y Q2 comprueban este hash, y el del zip de imágenes y máscaras, antes de abrir BrEaST, y se detienen si no coinciden.
  - **Mismo dispositivo.** La prueba interna de Q2 y las evaluaciones finales de Q1 y Q2 en BrEaST se ejecutan en el mismo equipo y en CPU (PyTorch 2.14.1+cpu, Python 3.12.10), con la que el preprocesamiento de Q2 reproduce exactamente las probabilidades de `final_eval` de Q1. `src/q1/breast_eval.py` fija la CPU, y los registros de ambos scripts anotan el dispositivo y la versión de PyTorch. Para Q1 se copian a ese equipo los 40 modelos de las dos series y se verifican sus SHA-256 antes de ejecutar.
  - **Umbral.** Q1 usa los umbrales de sensibilidad del 90 % de `final_main_temperatures.json`; Q2 los recalcula con la misma regla sobre sus probabilidades de validación, y difieren en menos de 10⁻⁶. Se mantiene cada uno y se informa de cuántas clasificaciones difieren entre Q1 y Q2 para cada modelo de la serie principal (niveles 0 y 100, cinco semillas), con `src/q2/compare_q1.py`: en la prueba interna (frente a las predicciones guardadas de Q1) y en BrEaST (frente a las de `breast_eval`). En validación difería solo la imagen situada exactamente en el umbral, en seis de los diez modelos.
  - **Orden.** 1) Prueba interna de Q2, una sola vez, y comparación de clases con Q1; 2) precisión esperable recalculada con la prueba interna y registrada aquí; 3) BrEaST, Q1 y Q2 en la misma sesión; 4) comparación de clases en BrEaST; 5) análisis.
- 16/12/2026: **modelos de Q1 recibidos y verificados en el equipo de evaluación.** Johan entregó los 40 checkpoints (serie principal y de control, 4 niveles × 5 semillas) con su lista de SHA-256, copiada en `checkpoints_q1_SHA256SUMS.txt`. Los 40 coinciden con la lista, y los 12 que ya estaban en el equipo son idénticos a los entregados y a `SHA256SUMS_main.txt`. Ningún hash se repite. En CPU, cada modelo reproduce las probabilidades calibradas de validación de `final_{main,control}_predictions.csv`: la diferencia mediana es ~2·10⁻⁷ y la máxima 8,3·10⁻³, porque esas predicciones se generaron en otro dispositivo. Con el umbral de Q1, cambia de clase como mucho una imagen de validación por modelo. Esa comprobación solo usó validación; no se abrieron ni la prueba ni BrEaST.
- 16/12/2026: **prueba interna de Q2 ejecutada una vez** (16:00–17:44, CPU de este equipo, commit `6d879df`), con el procedimiento congelado y sin correcciones técnicas: señales de los 10 modelos con el umbral del 90 % y con Youden, inestabilidad entre semillas, las 7 variantes de `analyze`, tablas y figuras (`reports/q2/results`, `tables`, `figures`, prefijo `test_`).
  - **Comparación de clases con Q1:** 0 clasificaciones distintas en los 10 modelos (280 imágenes cada uno); diferencia máxima de probabilidad calibrada de 7·10⁻⁴ a 3·10⁻³ frente a `final_main_predictions.csv` (`comparacion_q1_q2_test.json`).
  - **Contraste principal** (nivel 0 %, U+PΔ+X − U+PΔ): −0,0027 en AURC, IC 95 % [−0,0090; 0,0031] (pacientes y semillas). El resto de variantes, en `reports/q2/tables/test_resumen_variantes.md`.
  - **Precisión esperable recalculada con la prueba interna** (`precision_esperable_test.json`, mismo método que el 01/12): en BrEaST, semianchura del IC 95 % de unos ±0,006 en AURC y efecto mínimo detectable (80 %) de unos 0,009, frente a un AURC de U+PΔ de 0,094 en la prueba interna. Sustituye a las cifras de ±0,005 y 0,008 estimadas con validación. BrEaST sigue sin abrirse.
- 17/12/2026: **evaluación única de BrEaST, Q1 y Q2 en la misma sesión** (10:09–12:58, CPU de este equipo, PyTorch 2.14.1+cpu, commit `a39d382` sin cambios pendientes), sin correcciones técnicas. Antes de ejecutar se comprobaron los 95 tests, el hash del Excel clínico (`AB1E45DA…F50B`) y los 40 checkpoints frente a `checkpoints_q1_SHA256SUMS.txt`. Ambos scripts escribieron su registro (`reports/q1_runs/breast_registro.json`, `reports/q2/breast/registro.json`) antes de pasar ningún modelo; los hashes de modelos de los registros coinciden con la lista de Johan. Orden: `src.q1.breast_eval` (40 modelos), `src.q2.breast_signals` (10 modelos, umbral del 90 % y Youden, inestabilidad entre semillas), `src.q2.analyze` con las 7 variantes y `--biopsia`, `src.q2.report` y `src.q2.compare_q1`. Cohorte: 252 lesiones (98 malignas), 197 con biopsia.
  - **Comparación de clases Q1–Q2:** 0 clasificaciones distintas en los 10 modelos (252 lesiones cada uno); diferencia máxima de probabilidad calibrada < 10⁻⁷ (`comparacion_q1_q2_breast.json`).
  - **Q1, comparación principal** (Brier calibrado 100 % − 0 %, serie principal): −0,0025, IC 95 % [−0,0240; 0,0193]. Serie de control: +0,0004 [−0,0195; 0,0227].
  - **Q2, contraste principal** (nivel 0 %, U+PΔ+X − U+PΔ): +0,0009 en AURC, IC 95 % [−0,0084; 0,0127]. Resto de variantes en `reports/q2/tables/breast_resumen_variantes.md`.
  - Todos los resultados prefijados, incluidos los nulos, están en `reports/q1_runs/breast_*` y en `reports/q2/{results,tables,figures}/breast_*`.
