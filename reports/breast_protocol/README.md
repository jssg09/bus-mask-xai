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

_Pendiente de redactar por Pablo: clasificador base (aug_cruces, 0 %, 5 semillas), señales, AURC por semilla y media, y su única pasada sobre BrEaST._

## Registro de cambios

- 28/11/2026: protocolo inicial, sección Q1.
