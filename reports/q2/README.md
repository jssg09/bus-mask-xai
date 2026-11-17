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
| Grad-CAM | Librería `grad-cam`, capa `layer4` (confirmada por Johan). Mapa en el espacio 224 × 224 del letterbox, normalizado a [0, 1], comparado solo dentro de la región con imagen. |
| Perturbaciones | Brillo ±10 %, contraste ±10 %, speckle multiplicativo 0,05, resolución ×0,5, ganancia por profundidad (TGC) ±10 % y gamma 0,9/1,1. Se aplican tras el letterbox y solo dentro de la región, sin cambiar la geometría. No se eligen según el acierto ni la conservación de la clase. Magnitudes en `perturbation_magnitudes.csv` (SSIM mediano ≥ 0,88). |
| Control aparte | La retirada de cruces (T frente a P) se mantiene como sonda de atajos, separada de estas perturbaciones. |
| PΔ | Media sobre las perturbaciones de \|p perturbada − p original\|, con probabilidades calibradas. |
| X | Media sobre las perturbaciones de la inestabilidad entre el mapa original y el perturbado. Se calculan dos variantes: 1 − IoU de los mapas binarizados al 50 % del máximo (`x_iou`) y 1 − correlación de Pearson (`x_corr`). |
| Combinación | Regresión logística sobre señales estandarizadas, con como mucho tres coeficientes. Ajuste en validación con cross-fitting (5 pliegues agrupados por paciente y estratificados por error); el modelo final se ajusta en toda la validación y se aplica a prueba y a BrEaST. |
| Particiones | Desarrollo solo con validación. La prueba interna y BrEaST se usan una vez cada una, con el procedimiento congelado. |
| Incertidumbre | Diferencias de AURC con IC 95 % remuestreando pacientes; con cinco semillas, también las semillas. |
| Ampliación aprobada | Inestabilidad de los mapas entre las cinco semillas, cuando estén los modelos de la serie principal. |

## Pendiente de decidir

1. **Objetivo de Grad-CAM para las predicciones benignas.** Con el logit de malignidad, en validación el
   15 % de los mapas originales sale vacío (41 de 273, todos benignos predichos como benignos) y en los
   benignos bien clasificados el mapa apenas toca la lesión (Dice mediano 0). Opciones: mantener el logit
   de malignidad; usar la clase predicha en la imagen original (−logit si es benigna), fija para sus
   perturbaciones; o tratar los mapas vacíos como un caso aparte. Afecta también a la localización de Q1.
2. **Magnitud de la pérdida de resolución.** Con ×0,5 el mapa cambia casi por completo (`x_iou` mediano
   0,98), así que esa perturbación aporta poca variación entre imágenes.
3. **Variante principal de X.** `x_iou` y `x_corr` están muy relacionadas (Spearman 0,93).
4. **Regla del umbral que define el error.** Común con Q1 (regla pendiente con Johan).
5. **Regla de los mapas degenerados.** Provisional: inestabilidad máxima.

## Código y resultados

| Archivo | Contenido |
|---|---|
| `src/q2/gradcam.py` | Grad-CAM sobre el logit del modelo de Q1 |
| `src/q2/maps.py` | Región válida, binarización, X y localización frente a la máscara |
| `src/q2/perturbations.py` | Las diez perturbaciones, reproducibles por imagen |
| `src/q2/extract.py` | Señales por imagen (probabilidad calibrada original y perturbada, PΔ, X, localización) |
| `src/q2/magnitudes.py` | PSNR y SSIM de cada perturbación en validación, sin modelo |
| `src/q2/selective.py` | Curva riesgo–cobertura, AURC, bootstrap por paciente y combinación con cross-fitting |
| `reports/q2/perturbation_magnitudes.csv` | Percentiles 10, 50 y 90 de PSNR y SSIM por perturbación |
| `reports/q2/dev/` | Señales de validación con el modelo de desarrollo y su procedencia |

## Registro de cambios

- 17/11/2026: nota inicial.
