# Auditoría de datos — BUS-BRA / BrEaST (bus-mask-xai)

Este directorio reúne la auditoría reproducible de los datos crudos, generada
con el código de `src/data/`. Nada de lo que hay aquí modifica los archivos
originales de `data/raw/` (que no se versionan en git): todo esto son
artefactos derivados, versionados, para que el equipo pueda revisar y
reproducir los hallazgos sin tener que volver a ejecutar nada.

> **Continuación (2026-10-20):** el preprocesamiento común de Q1 (letterbox, recorte de márgenes negros, normalización sin CLAHE), sus verificaciones y las particiones por paciente se documentan en [`../preprocessing/README.md`](../preprocessing/README.md).

## Cómo se generó cada archivo

| Archivo | Generado por | Qué contiene |
|---|---|---|
| `provenance.json` | registro manual | procedencia, licencia, versión y hash de los archivos originales descargados (BUS-BRA y BrEaST) |
| `bus_bra_image_manifest.csv` | `python -m src.data.manifest` | una fila por imagen de BUS-BRA: metadatos originales de `bus_data.csv` + columnas `calc_*` medidas directamente sobre el PNG/máscara real |
| `bus_bra_incidents.csv` | `python -m src.data.manifest` | anomalías detectadas (nunca corregidas automáticamente): mismatch de dimensión, máscara vacía, fold ausente, etc. |
| `bus_bra_file_inventory.csv` / `breast_external_file_inventory.csv` | `python -m src.data.file_inventory` | inventario plano de cada archivo en disco con su hash SHA-256 |
| `bus_bra_duplicate_files.csv` / `breast_external_duplicate_files.csv` | `python -m src.data.file_inventory` | grupos de archivos con hash exactamente igual (0 encontrados en ambos datasets) |
| `bus_bra_near_duplicate_candidates.csv` | `python -m src.data.near_duplicates` | pares de imágenes visualmente parecidas (hash perceptual), **ver limitación abajo** |
| `dimension_mismatch_review/*.png` | `python -m src.data.visualize_incidents` | copias de trabajo anotadas (nunca el original) para revisar a ojo cada `dimension_mismatch` |
| `corrected_metadata/bus_data_corrected.xlsx` | `python -m src.data.apply_corrections` | copia de `bus_data.csv` con las 4 celdas corregidas, resaltadas en amarillo y con comentario |
| `corrected_metadata/bus_data_corrections_log.csv` | `python -m src.data.apply_corrections` | registro fila a fila de qué se corrigió, por qué, quién lo decidió y cuándo |
| `bus_bra_marker_mask_distance.csv` | `python -m src.data.marker_mask_correlation` | distancia de cada marca brillante candidata a la máscara, para las 1.875 imágenes |
| `marker_mask_review/*.png` | `python -m src.data.marker_mask_correlation` (función `render_review_example`) | comprobación visual de que el heurístico detecta marcas reales, no ruido |
| `caliper_treatment_experiment/` | `python -m src.data.caliper_treatment_experiment` | experimento completo de tratamiento (ver sección dedicada más abajo) |
| `intensity_threshold_tradeoff/*.png` | `python -m src.data.intensity_threshold_tradeoff` | ejemplo de por qué ningún umbral de intensidad global suprime la marca sin dañar tejido/lesión (ver sección dedicada) |
| `marker_pathology_bias.csv` | `python -m src.data.marker_pathology_bias` | ¿las marcas se reparten distinto entre benigno/maligno? (ver sección dedicada) |
| `marker_characterization_by_{pathology,device,birads}.csv` | `python -m src.data.marker_characterization` | caracterización completa de las marcas (tarea 1, ver sección dedicada) |
| `marker_predictive_power.csv` | `python -m src.data.marker_predictive_power` | capacidad predictiva de rasgos de marca sobre Pathology (tarea 2, ver sección dedicada) |
| `marker_sensitivity_probe.csv` | `python -m src.data.marker_sensitivity_probe` | sensibilidad de un clasificador a eliminar las marcas, con control placebo (tarea 3, ver sección dedicada) |
| `marker_identity_spotcheck/` | `python -m src.data.marker_identity_spotcheck` | auditoría visual manual: ¿la marca más cercana a la máscara es realmente una cruz de calibre? (ver sección dedicada) |
| `caliper_blind_labeling/` | `python -m src.data.caliper_blind_labeling` | conjunto ciego (219 imágenes, sin metadatos ni overlays) para que el usuario etiquete manualmente presente/ausente/ambiguo (parte 1 de la auditoría de elegibilidad, ver sección dedicada) |

## Incidencia resuelta: `dimension_mismatch` (4 imágenes)

El `bus_data.csv` original declara un Height distinto al de la imagen PNG
real en 4 casos. Confirmado visualmente por Pablo el 2026-10-13 sobre las
imágenes anotadas (azul = declarado, verde = borde real, rojo = BBOX de la
lesión). Decisión: el archivo PNG es la única fuente física real, así que se
corrige el valor declarado para que coincida con lo medido.

| ID | Declarado (W×H) | Real/corregido (W×H) | Fila en `bus_data.csv` **y** en `bus_data_corrected.xlsx` | Imagen anotada |
|---|---|---|---|---|
| bus_0856-l | 387×405 | 387×353 | fila 1482 | [dimension_mismatch_review/bus_0856-l_annotated.png](dimension_mismatch_review/bus_0856-l_annotated.png) |
| bus_0857-r | 384×409 | 384×393 | fila 1485 | [dimension_mismatch_review/bus_0857-r_annotated.png](dimension_mismatch_review/bus_0857-r_annotated.png) |
| bus_0912-l | 360×354 | 360×352 | fila 1588 | [dimension_mismatch_review/bus_0912-l_annotated.png](dimension_mismatch_review/bus_0912-l_annotated.png) |
| bus_0990-l | 540×354 | 540×352 | fila 1733 | [dimension_mismatch_review/bus_0990-l_annotated.png](dimension_mismatch_review/bus_0990-l_annotated.png) |

El número de fila es el mismo en el csv original y en el Excel corregido
(el orden de filas no cambia): abrid cualquiera de los dos y usad "ir a la
fila" o buscad el `ID` con Ctrl+F. En el Excel corregido, las celdas
cambiadas están resaltadas en amarillo y tienen un comentario con el valor
original y el motivo. El detalle completo (campo, valor antes/después,
evidencia, quién y cuándo) está en `corrected_metadata/bus_data_corrections_log.csv`.

Solo se corrigió `Width`/`Height`; el `BBOX` de estas 4 lesiones cae dentro de
los límites reales en los 4 casos (columna `calc_bbox_within_bounds` del
manifiesto), así que no se tocó.

**El `bus_data.csv` original en `data/raw/` no se ha modificado.** El archivo
corregido es un artefacto nuevo y separado, pensado para sustituir al
original en el pipeline una vez el equipo lo valide.

## HALLAZGO IMPORTANTE, SIN RESOLVER: marcas y texto grabados en las imágenes de BUS-BRA

Al hacer el muestreo visual que faltaba del checklist original de auditoría
(ver `src/data/visual_spotcheck.py`, semilla fija `20261013`, 48 imágenes
estratificadas benigno/maligno), la gran mayoría muestran **texto e
indicadores grabados directamente en el píxel**, no en una capa separable:

- Texto en portugués identificando mama/cuadrante (`MAMA DIR`, `MAMA
  ESQUERDA`, `QSE`, `QIE`, `UQQINF`...), a veces con la **edad de la
  paciente** (`37 ANOS`, `51 ANOS`, `34 ANOS`).
- **Cruces de calibre (`+`) que marcan la posición exacta de la lesión**,
  frecuentemente acompañadas de la medida en mm (p. ej. `0 8.7MM 9.2MM`).
- Un logotipo del fabricante (`GE`) en una esquina en buena parte de las
  imágenes.

Evidencia: [visual_spotcheck/bus_bra_contact_sheet_seed20261013.png](visual_spotcheck/bus_bra_contact_sheet_seed20261013.png).
De 48 imágenes muestreadas, se estima a ojo que unas 38-40 presentan algún
tipo de marca visible; es una estimación de una muestra, no un recuento
exhaustivo de las 1.875.

**Por qué importa especialmente para este TFM:** las cruces de calibre
marcan la lesión con precisión. Un mapa de atribución (Grad-CAM) o una
cabeza de segmentación podrían aprender a localizar la cruz en vez del
patrón de tejido real, lo que invalidaría tanto el eje Q1 (supervisión
espacial) como el Q2 (estabilidad de explicaciones) sin que las métricas lo
delaten. El logotipo del fabricante, además, correlaciona con `Device`, y
podría actuar como atajo de aprendizaje no clínico frente a BrEaST en la
validación externa.

Revisé el artículo de BrEaST (Pawłowska et al., 2024, texto completo en
PMC10830496) y confirma que ellos sí recortaron explícitamente el texto de
configuración del dispositivo y las marcas antes de publicar el dataset
("All images have been cropped to remove text annotations with device
settings on the image sides... the final dataset includes only B-mode
breast images... without measurement markers, pictograms, artifacts, and
text annotations").

**Actualización 2026-10-13 (tarde): el usuario consiguió el PDF completo de
BUS-BRA** (Gómez-Flores et al., 2024, *Medical Physics* 51(4):3110-3123,
extracción en texto en `_bus_bra_paper_extracted.txt`, fuera del repo). La
sección 2.2.2 "Data preparation" dice textualmente: *"all the images were
anonymized to protect the patient's identity by manually eliminating the
frame around the ultrasound image that contained sensitive information and
metadata. Thus, only valid ultrasound data were extracted from the original
images."* Es decir: el artículo solo reclama haber eliminado el **marco
exterior** con metadatos identificativos (nombre, fecha...), no las marcas
**dentro** de la región activa del ecógrafo (texto de cuadrante/mama, cruces
de calibre, logo del fabricante) que es justo lo que vemos en la muestra. No
hay ninguna mención en el artículo a recorte de calcos, calibres ni
pictogramas (sí la hay, en cambio, en el artículo de BrEaST). Esto confirma
directamente, con cita textual, que el hallazgo de marcas grabadas **no está
cubierto por el procesamiento de anonimización descrito** y sigue sin
resolver.

### Cuantificación (2026-10-13): la hipótesis de colocalización se confirma

`src/data/marker_mask_correlation.py` detecta componentes conexas pequeñas y
muy brillantes (candidatas a cruz de calibre/texto/logo; umbral de
intensidad + filtro de tamaño, heurístico sin validar contra verdad de
terreno) y mide la distancia de cada una a la máscara de la lesión, en las
1.875 imágenes reales. Resultado (`bus_bra_marker_mask_distance.csv`):

- **1.022/1.875 (54,5%)** imágenes tienen al menos un blob candidato
  detectado (probablemente una cuenta por defecto: el umbral es
  conservador y no captura texto tenue o antialiasing).
- De esas, el blob más cercano está **a ≤5 px de la máscara en 468 imágenes
  (25,0% del total)**, **a ≤2 px en 242 (12,9%)**, y **literalmente dentro de
  la máscara en 126 (6,7%)**.
- Mediana de la distancia mínima por imagen: **5,9 px** (en imágenes de unos
  270-580 px de lado, es prácticamente "tocando" la lesión).

Comprobé visualmente 4 casos con blob dentro de la máscara para descartar
que fuera ruido del heurístico — no lo es. Ejemplo representativo:
[marker_mask_review/bus_0008-l_marker_review.png](marker_mask_review/bus_0008-l_marker_review.png)
(contorno verde = máscara real, puntos rojos = blobs detectados): se ven
**cruces de calibre situadas literalmente sobre el contorno de la lesión**,
tal como predice la hipótesis (el sonografista mide el diámetro máximo
colocando los calibres en los extremos de la lesión). Segundo ejemplo:
[marker_mask_review/bus_0019-l_marker_review.png](marker_mask_review/bus_0019-l_marker_review.png).

**Conclusión de esta cuantificación**: la hipótesis de que las cruces de
calibre coinciden con el borde de la lesión deja de ser una sospecha visual
sobre una muestra de 48 imágenes y pasa a ser un hallazgo cuantificado sobre
el dataset completo, con al menos 1 de cada 4 imágenes mostrando una marca
casi tocando la máscara (y probablemente más, dado que el heurístico
subestima). El riesgo de atajo de aprendizaje para Q1/Q2 es real y medible,
no solo teórico. Esto no implica automáticamente descartar el dataset (ver
discusión de alternativas más abajo), pero sí que cualquier evaluación de
localización/explicabilidad con las imágenes tal cual debe tratarse con
mucha cautela.

**No he tocado ninguna imagen.** Recortar, inpintar o enmascarar estas
marcas es exactamente el tipo de transformación que, según el protocolo,
requiere tu aprobación previa y debe estudiarse antes de aplicarse (afecta
potencialmente ratio de aspecto, alineación con las máscaras existentes y
comparabilidad con BrEaST). Esto queda registrado también en la memoria
interna (ver `TFM_Memoria_Interna_Maestra_v7_2026-10-13.docx`) como hallazgo
pendiente de decisión, no como incidencia resuelta.

### Experimento de tratamiento (2026-10-13): ¿el preprocesado de Diptho et al. resuelve el problema?

Diptho, Ghosh, Chowdhury y Basak (2026, *NDT* 4(3):28, sección 3.5) proponen
un preprocesado de ecografía mamaria —recorte de intensidad a los
percentiles 1/99 de cada imagen, remapeo a [0,255] y CLAHE
(`clipLimit=2.0`, rejilla 8×8)— y afirman que *"percentile clipping
suppresses extreme intensity values associated with calipers, annotation
overlays, and transducer artifacts"*, sin demostrar que los elimine ni que
un modelo deje de usarlos. Diseñamos (`src/data/caliper_treatment_experiment.py`,
`src/data/bus_preprocessing.py`) una comparación antes/después, sin entrenar
modelos y sin usar la máscara para modificar píxeles, sobre una muestra
estratificada de 48 imágenes (12 por estrato, 6 benignas/6 malignas): marcas
sobre el contorno (≤2 px), próximas ((2,10] px), alejadas ((10,30] px) y sin
marca detectada.

**Resultado cuantitativo** (`caliper_treatment_experiment/metrics.csv`):

| Estrato | % reducción de contraste marca-entorno (mediana) | Fracción de píxeles de marca que siguen saturados (≥250) tras el preprocesado |
|---|---|---|
| Sobre el contorno | +0,04% (prácticamente nulo) | **100%** |
| Próximas | −1,1% | **100%** |
| Alejadas | −12,8% (aumenta el contraste, no lo reduce) | **100%** |

**En las 36 imágenes con marca analizadas, el 100% de los píxeles de la
marca siguen saturados a máxima intensidad después del preprocesado.** El
contraste marca-vs-entorno no se reduce de forma sistemática: la mediana
está cerca de cero en los tres estratos y en "alejadas" incluso aumenta. La
razón técnica es sencilla una vez se piensa: el recorte de percentiles 1/99
remapea el percentil 99 de **esa misma imagen** a 255; los píxeles de la
marca ya forman parte de ese 1% superior, así que no se atenúan, se
reafirman como máximo del rango. Confirmado visualmente en
[caliper_treatment_experiment/panels/bus_0752-s_before_after.png](caliper_treatment_experiment/panels/bus_0752-s_before_after.png)
y [.../bus_0540-r_before_after.png](caliper_treatment_experiment/panels/bus_0540-r_before_after.png):
el texto, los calibres y el logotipo se ven exactamente igual de nítidos
tras el preprocesado, mientras que el resto de la imagen gana mucha más
textura (speckle) — si acaso, la marca se distingue igual de bien o mejor,
nunca peor.

Donde el preprocesado sí funciona como cabría esperar es en la señal
diagnóstica general: el contraste lesión-vs-fondo casi se duplica en los 4
estratos (p. ej. en "sobre el contorno" pasa de −9,5 a −20,7) y la nitidez
local dentro de la lesión se multiplica por 2,5-4×. Es decir, **CLAHE mejora
la señal diagnóstica real, pero no resuelve el problema de las marcas**; son
dos efectos independientes, y el segundo no se puede dar por descontado
solo porque el primero se cumpla.

Plantilla de revisión humana en
`caliper_treatment_experiment/human_review_template.csv` (3 filas ya
valoradas por el agente como ejemplo, el resto en blanco para que el equipo
las complete); hojas de contacto por estrato en
`caliper_treatment_experiment/contact_sheets/`.

**Conclusión de este experimento**: el preprocesado de Diptho et al., tal
cual está descrito, **no es una solución al problema de las marcas
grabadas**. Sirve para realzar contraste diagnóstico general, pero cualquier
estrategia de mitigación real (detección + inpainting dirigido, o
enmascarado en entrenamiento) sigue siendo necesaria si se quiere usar este
dataset para los ejes Q1/Q2 con garantías.

### Por qué el recorte de percentiles no puede funcionar (2026-10-14)

El usuario preguntó, con buen criterio, qué intensidad habría que recortar
para eliminar de verdad la marca. Análisis sobre `bus_0752-s`
(474×568 = 269.232 píxeles): la cruz de calibre más cercana a la lesión
ocupa solo **11 píxeles**, con intensidad 252-255 (prácticamente blanco
puro). El percentil 99,8 de **toda la imagen** ya vale 255 por sí solo —
es decir, al menos el 0,2% de los píxeles de la imagen (~540) ya son blanco
puro antes de tocar nada.

**Razón conceptual, no solo empírica**: el recorte de percentiles seguido
de reescalado siempre mapea los píxeles más brillantes de la imagen a 255,
sea cual sea el percentil elegido — por definición, "recortar en el
percentil P y reescalar" fuerza a que el valor del percentil P se convierta
en el nuevo techo (255). Nunca "apaga" el extremo superior; solo decide qué
valor bruto pasa a ocupar ese techo. Para que una marca deje de verse
blanca pura haría falta algo distinto: recortar (capar) el valor **sin**
reescalarlo después al máximo, y hacerlo por debajo de la intensidad propia
de la marca (aquí, por debajo de 252).

**Y ahí aparece el problema real**, medido en esta misma imagen:

| Umbral | Píxeles totales ≥ umbral | ...en la marca (de 11) | ...dentro de la lesión (de 13.978) | ...en el resto del tejido |
|---|---|---|---|---|
| 252 (mínimo de la marca) | 1.309 | 11 | 2 (0,01%) | 1.296 |
| 230 | 2.368 | 11 | 22 (0,16%) | 2.335 |
| 200 | 5.433 | 11 | 82 (0,59%) | 5.340 |
| 150 | 20.107 | 11 | 183 (1,31%) | 19.913 |

Incluso al umbral más ajustado posible (252, el propio mínimo de la marca),
ya se capturan **1.296 píxeles ajenos a la marca** en el resto de la imagen
— de hecho, esta única imagen tiene **55 componentes brillantes aisladas**
distintas a intensidad ≥250 (la mayoría, trazos de las letras del texto
grabado: "1", "2", "3H", "MAMA ESQ RETROAREOLAR", "D 15.0MM 7.3MM"). Un
umbral de intensidad no distingue "la marca que quiero quitar" de
"cualquier otro trazo igual de blanco en la imagen". Y según se baja el
umbral para intentar capturar marcas menos nítidas (antialiasing, bordes),
se empieza a destruir señal real de la lesión: al bajar a 150, ya se ve
afectado el 1,3% de los píxeles del tumor.

Comprobación visual —
[intensity_threshold_tradeoff/bus_0752-s_threshold_tradeoff.png](intensity_threshold_tradeoff/bus_0752-s_threshold_tradeoff.png)
(rojo = se recortaría fuera de la lesión, cian = se recortaría dentro de la
lesión, verde = contorno real): a umbral ≥200 ya aparece speckle de tejido
recortado por toda la imagen, no solo texto; a umbral ≥150 se pierde la
mayor parte del contraste diagnóstico de la imagen completa.

**Conclusión**: ningún umbral de intensidad global (percentil o fijo)
puede suprimir selectivamente las marcas sin dañar señal real, porque
marca y tejido brillante comparten el mismo rango de intensidad y solo se
distinguen por **forma y contexto espacial** (una cruz pequeña y aislada,
trazos de texto con geometría de letra), no por su valor de píxel. Esto
descarta cualquier variante de "ajustar mejor los percentiles" como
solución y refuerza que la única vía con sentido es una detección
**espacial** dirigida (forma/tamaño/aislamiento, como ya hace
`marker_mask_correlation.py`) seguida de una corrección localizada
(inpainting) o de un tratamiento específico en el pipeline de
entrenamiento — no un ajuste global de contraste.

### ¿El detector distingue cruces de calibre de texto/logo? (2026-10-14)

Pregunta directa del usuario: ¿las tasas de proximidad (25% ≤5px, 6,7%
dentro de la máscara) son de cruces de calibre verificadas, o siguen
mezclando texto y logo bajo "marca candidata"? Respuesta corta: **no, no
se distingue** — confirmado releyendo `marker_mask_correlation.py`:
`detect_bright_blobs` es umbral de brillo (≥250) + filtro de área de
componente conexa (5-400px), **sin ningún filtro de forma/geometría**. No
hay manera de que el heurístico sepa si una componente conexa brillante es
una cruz, una letra o un logo; todos los módulos derivados (tarea 1, 2 y 3
de la sección anterior) heredan esta misma limitación porque reutilizan el
mismo detector o su CSV de salida.

Para cuantificar el impacto real sobre las tasas de proximidad concretas
(no solo razonarlo), se generó una auditoría visual dirigida
(`src/data/marker_identity_spotcheck.py`): 20 detecciones (10 con
distancia=0 "dentro de la máscara", 10 con distancia 1-5px "cerca"),
recortadas con zoom alrededor del blob detectado y con el contorno de la
máscara superpuesto, revisadas una a una por el agente
(`marker_identity_spotcheck/sample.csv`, columna `clasificacion_manual`):

| Estrato | Cruz de calibre clara en la posición marcada | Cruz visible pero en OTRA posición del recorte | Sin forma reconocible (posible artefacto de tejido) |
|---|---|---|---|
| Dentro de la máscara (n=10) | 2 claras + 4 trazos pequeños plausibles | — | 4 |
| Cerca, 1-5px (n=10) | 1 | **6** | 2 (+1 ambiguo) |

El resultado más importante está en el estrato "cerca": en 6 de 10 casos
había una cruz de calibre claramente visible dentro del recorte, **pero en
una posición distinta** a la que el algoritmo marcó como "blob más
cercano a la máscara". Es decir, el detector no solo confunde tipos de
marca entre sí — en el margen más ajustado (1-5px), a menudo elige como
"más cercano" un punto brillante de tejido (probable reflector especular)
en lugar de la cruz real, que sigue estando cerca pero pierde la
comparación por un margen de pocos píxeles. 9 de esas 10 detecciones en
este estrato proceden de GE Logiq 5, el aparato que ya sabíamos que tiene
~53 componentes brillantes candidatas por imagen (sección anterior) — con
tantos candidatos por imagen, es plausible que alguno gane la comparación
de "más cercano" por azar, aunque no esta cuantificado el mecanismo exacto.

**Implicación para la confianza en las tasas**: el 25% (≤5px) y el 6,7%
(dentro) deben leerse como **cotas superiores** de la prevalencia real de
cruces de calibre verdaderas cerca de la lesión, no como el porcentaje
verificado de cruces. Una parte de esas detecciones son probablemente
reflectores de tejido brillante, no marcas puestas por el sonografista.
Esto no invalida el riesgo de atajo de aprendizaje documentado en la
sección anterior: un reflector de tejido brillante cerca de la lesión
sigue siendo una señal de píxel que una CNN podría explotar igual que una
cruz real, aunque previsiblemente de forma más ruidosa/menos sistemática
(un reflector no está colocado a propósito por el operador para marcar la
lesión, una cruz sí). Tampoco invalida los resultados de las tareas 2 y 3:
se calcularon sobre la misma salida del detector, así que ya incorporan
este ruido — de hecho, que el modelo B de la tarea 2 encuentre señal
significativa (AUC 0,55) **a pesar de** este ruido de etiquetado sugiere
que la señal real podría ser más fuerte de lo medido con un detector que
sí distinguiera forma.

**Siguiente paso posible, no implementado todavía**: un detector que
exija además una geometría compatible con cruz/calibre (p. ej. relación de
aspecto, extensión, patrón de brazos perpendiculares) permitiría repetir
las tres tareas con una señal más limpia. Pendiente de decisión del
usuario si se prioriza frente a otras líneas de trabajo, dado que la
propia revisión visual de esta auditoría muestra que distinguir cruz de
reflector no es trivial ni siquiera para un ojo humano en varias de las
20 muestras.

### Auditoría de elegibilidad para una subcohorte sin calipers visibles (2026-10-14) — EN CURSO

Alternativa al inpainting propuesta por el usuario: en vez de corregir las
marcas, estudiar si se puede construir una subcohorte de BUS-BRA sin
calipers visibles y usarla como posible conjunto **principal** (no solo de
sensibilidad) para Q1/Q2. Protocolo acordado en 5 partes antes de
implementar nada (propuesto por el agente, aprobado parcialmente por el
usuario el mismo día):

1. **Etiquetado manual ciego** presente/ausente/ambiguo, muestra
   estratificada por Device × Pathology × resultado del detector actual
   (`has_blob`). Aprobado por el usuario. **Implementado**:
   `src/data/caliper_blind_labeling.py` genera 219 imágenes (copias
   anónimas `blind_NNN.png`, sin nombre original, sin Device/Pathology/
   BIRADS visibles, orden aleatorio) en `caliper_blind_labeling/images/`,
   una plantilla `labeling_template.csv` para rellenar, y una clave
   `key_NO_ABRIR_hasta_etiquetar.csv` que **no debe consultarse** hasta
   terminar de etiquetar (para no sesgar el juicio humano). Reparto por
   celda (mayor peso en Toshiba y GE Logiq 7 "ausente", las celdas más
   críticas para la subcohorte candidata): ver `CELL_TARGETS` en el
   script. Los casos `ambiguo` los revisará y clasificará el propio
   usuario manualmente (no se aplica una regla por defecto).
   **Progreso (2026-10-14): 100/219 revisadas por el usuario.**
2. Evaluar sensibilidad/especificidad/VPP/VPN del detector actual frente a
   esas etiquetas, y decidir si compensa un filtro geométrico — **hecho
   con los 100 primeros casos, resultado concluyente** (ver más abajo):
   **NO compensa un filtro geométrico, el problema real es el umbral de
   intensidad absoluto**, y la VPN es demasiado baja para sostener la
   subcohorte tal como estaba planteada.
3. Construir la subcohorte sin usar la máscara para seleccionar (solo
   para describir después) — **en pausa**: no tiene sentido construirla
   con el detector actual dado el resultado de la parte 2; requiere antes
   corregir el detector o replantear el alcance.
4. Análisis de representatividad (Device/Pathology/BIRADS/histología/
   características de lesión) — **pendiente**, bloqueado por la parte 3.
5. Estimación de tamaño disponible y de errores/falsos negativos
   esperados para Q2 — el cálculo preliminar de 839 imágenes/448
   pacientes (hecho con el detector sin calibrar) **queda invalidado**
   por el hallazgo de la parte 2: se basaba en confiar en los "ausente"
   del detector, y acabamos de medir que la mayoría de esos "ausente"
   son en realidad falsos negativos.

#### Resultado de la parte 2 (2026-10-14, con 100/219 etiquetas): el detector NO sirve como filtro negativo

Matriz de confusión (etiqueta humana × resultado del detector), sobre las
100 imágenes revisadas hasta ahora:

| | Detector dice "ausente" (n=67) | Detector dice "presente" (n=33) |
|---|---|---|
| Humano: ausente | 24 | 6 |
| Humano: ambiguo | 6 | 1 |
| Humano: presente | **37** | 26 |

**VPN (fiabilidad de un "ausente" del detector) = 35,8%** (banda
conservadora, ambiguo→presente; IC95% 25,4%-47,8%) — muy por debajo del
95% que haría falta para construir una subcohorte fiándose del detector.
Sensibilidad global 38,6%, especificidad 80%, VPP 81,8%: el detector casi
nunca se equivoca cuando dice "presente", pero falla **la mayoría de las
veces** que dice "ausente".

Por aparato (VPN de los "ausente", banda conservadora):

| Device | n revisadas | VPN | IC95% |
|---|---|---|---|
| GE Logiq 7 | 24 | 29,2% | 14,9%-49,2% |
| Toshiba Aplio 300 | 30 | 23,3% | 11,8%-40,9% |
| U-Systems | 10 | 100,0% | 72,2%-100% |
| GE Logiq 5 | 3 | 0,0% | — (n casi nulo, apenas aporta a la subcohorte) |

**Esto corrige un hallazgo previo**: habíamos reportado que Toshiba Aplio
300 tenía "0% de marcas" porque el detector nunca disparaba en sus 139
imágenes. Con etiquetado humano ciego, el 57% de la muestra Toshiba
revisada tiene de hecho un caliper claramente visible. **No es que
Toshiba no tenga marcas — es que el detector es ciego en ese aparato.**

**Diagnóstico de la causa** (inspeccionado directamente en píxeles):
en varios casos de GE Logiq 7 marcados "presente" por el humano pero
"ausente" por el detector, la intensidad **máxima de toda la imagen**
(no solo del caliper) es 232, 213, 217 — por debajo del umbral fijo de
250 que usa el detector. **No es un problema de forma** (cruz vs texto vs
reflector, que era la otra hipótesis del protocolo); es que el **umbral
absoluto de brillo es demasiado alto para el rango dinámico de estos
aparatos/imágenes concretas**. Un filtro geométrico no arregla esto —
haría falta un umbral relativo/adaptativo por imagen (p. ej. percentil
alto de esa imagen en vez de un valor fijo de 250), combinado con el
filtro de forma para no heredar el problema de GE Logiq 5 (donde ya
vimos que un umbral relativo sobre-detecta texto).

**¿Son suficientes 100 revisiones?** Sí, para esta conclusión concreta:
el intervalo de confianza ya descarta con holgura cualquier escenario de
VPN aceptable (el límite superior del IC95% global es 47,8%, muy lejos
del 95% necesario) y la causa está diagnosticada directamente en los
píxeles, no es una cuestión de más muestra. Revisar las 119 restantes
afinaría las cifras exactas por aparato pero no cambiaría la conclusión
cualitativa. Decisión pendiente del usuario: ¿terminar las 119 igualmente
(para tener cifras finales limpias y documentadas), o pasar directamente
a rediseñar el detector (umbral adaptativo + forma) antes de retomar la
construcción de la subcohorte?

#### Intento de rediseño del detector (2026-10-14): resultado negativo, pero informativo

El usuario pidió rediseñarlo y validarlo contra las 100 etiquetas reales
ya disponibles, con pistas útiles: casi siempre son cruces en zonas
delimitantes de la lesión, a veces blancas y brillantes, otras más
oscuras, y aparecen en grupos de 1, 2 o 4. Se probaron 4 diseños
distintos (exploratorios, no forman parte del repo):

1. Top-hat morfológico + umbral absoluto bajo + filtro de forma: dispara
   en el 100% de las imágenes (especificidad 0%).
2. Top-hat + umbral Otsu adaptativo por imagen + relación de relleno:
   especificidad solo 6,7%. Diagnóstico clave: el umbral de Otsu y el
   valor máximo del top-hat son **estadísticamente idénticos** entre
   imágenes con y sin calibre (medianas ~27,5 vs 32, y ~195 vs 198) — el
   speckle natural del ultrasonido genera manchas localmente brillantes
   constantemente, haya o no marca. El contraste local no es la señal.
3. Template matching (correlación normalizada con plantillas de cruz,
   4 escalas): el mejor-ajuste por imagen muestra algo de separación
   (media 0,73 sin marca vs 0,76 con marca) pero con solape tan grande
   que no existe un umbral limpio.
4. Agrupación de candidatos en conjuntos de 1/2/4 (la pista más directa
   del usuario): inviable con este generador de candidatos, porque cada
   imagen produce ~150-180 "candidatos" de speckle independientemente de
   la clase real — el ruido ahoga la señal de grupo pequeño.

**Conclusión**: ninguno de estos 4 enfoques clásicos logra separar cruces
reales de speckle natural a nivel de componente conexa; ambos producen
manchas pequeñas y de forma parecida. El detector original (umbral fijo
≥250) funciona razonablemente en especificidad/VPP (80%/82%)
precisamente porque exigir intensidad casi máxima es, con herramientas
simples, la única forma de excluir el speckle — pero eso es justo lo que
falla con calibres oscuros. Vías no probadas: un clasificador aprendido
(parche/CNN, requiere aprobación aparte por ser "entrenar un modelo"), o
un censo manual casi completo de los aparatos problemáticos (Toshiba,
139 imágenes, es factible; GE Logiq 7, 902, mucho más costoso) en lugar
de perfeccionar un detector automático.

**Pregunta abierta, a confirmar cuando termine esta auditoría**: ¿cuántas
imágenes "limpias" tenemos en BUS-BRA frente a BrEaST? Lectura
preliminar, sin verificar: BrEaST declara en su propio paper (Pawłowska
et al., 2024) haber eliminado calibres/pictogramas/texto de las 256
imágenes antes de publicar — si esa afirmación es cierta, BrEaST aportaría
~100% de imágenes limpias (256/256) frente al ~44,8% pre-auditoría de
BUS-BRA (839/1875), aunque en términos absolutos BUS-BRA seguiría
aportando más imágenes limpias (839 vs 256). Esta cifra de BrEaST es una
afirmación de los autores **sin verificar por nosotros** — dado que ya
hemos refutado una afirmación de preprocesado similar (Diptho et al.), no
debería darse por buena sin al menos una comprobación visual ligera,
pendiente de hacer después de cerrar esta auditoría (BrEaST sigue
congelado mientras tanto).

### Evaluación completa del riesgo de atajo de aprendizaje (2026-10-14)

El usuario encargó tres tareas concretas para decidir si el riesgo de las
marcas es manejable o exige replantear el dataset. Las tres están
implementadas, ejecutadas y versionadas (`src/data/marker_characterization.py`,
`marker_predictive_power.py`, `marker_sensitivity_probe.py`). Solo lectura:
ninguna imagen ni etiqueta original se modifica; las intervenciones de la
tarea 3 se hacen sobre copias en memoria, nunca sobre `data/raw/`.

#### Tarea 1 — Caracterización

Sobre las 1.875 imágenes reales (test de independencia chi-cuadrado y
Kruskal-Wallis, scipy):

| Variable | Resultado |
|---|---|
| % imágenes con ≥1 marca candidata | 54,5% (1022/1875) |
| % con marca a ≤5px de la máscara | 25,0% (468/1875) |
| % con marca literalmente dentro de la máscara | 6,7% (126/1875) |
| Marcas individuales detectadas en total | 44.386 (de ellas, 0,5% caen dentro de alguna máscara) |

Asociación con **Pathology**: presencia general no significativa
(chi2=2,32, p=0,128); pero "marca dentro de la máscara" sí (chi2=10,85,
p=0,001) — coherente con el hallazgo ya documentado (9,6% maligno vs 5,4%
benigno).

Asociación con **Device**: **enorme** (chi2 para presencia = 1190,3,
p<0,0001; Kruskal-Wallis para nº de marcas, H=1475,3, p<0,0001). GE Logiq 5
tiene marca en el 99,5% de sus imágenes con una media de **53 marcas por
imagen**; GE Logiq 7 solo el 23,1% (media 1,8); Toshiba Aplio 300 el
**0%** (ninguna de sus 139 imágenes tiene marca detectada); U-Systems el
36% (media 0,6). Comprobado visualmente (`marker_mask_review/bus_0358-l_*`,
`bus_0359-r_*`): en GE Logiq 5 la inmensa mayoría de esas ~53 marcas por
imagen son **trazos de texto** (cuadrante de mama, logo "GE", valores
numéricos), no cruces de calibre — el heurístico de blobs brillantes sigue
sin distinguir ambos tipos, así que esta cifra caracteriza "marcas
candidatas" en sentido amplio, no calibres verificados uno a uno. El
Device también correlaciona con Pathology (chi2=21,19, p<0,0001; Toshiba
tiene más proporción de malignos, 48,9%, que los dos GE, ~31%) — un
**confusor real** que la tarea 2 controla explícitamente.

Asociación con **BIRADS**: también significativa (presencia chi2=121,5,
p<0,0001; "dentro de la máscara" chi2=16,19, p=0,001). La categoría 5
("altamente sugestiva de malignidad") tiene la tasa más alta de marca
dentro de la máscara (14,0%), frente a 5,0-6,8% en las categorías 2-4 — un
patrón dosis-respuesta coherente con el hallazgo por Pathology.

#### Tarea 2 — Capacidad predictiva

Tres modelos de regresión logística, validación cruzada agrupada por
paciente (GroupKFold, 5 folds) + test de permutación a nivel de
**paciente** (barajar qué Case recibe qué Pathology, 200 repeticiones,
para no romper que ambas imágenes de un caso comparten clase):

| Modelo | Variables | AUC observado | AUC nulo (media) | p-valor |
|---|---|---|---|---|
| A | solo Device (one-hot) | 0,497 | 0,501 | 0,577 (n.s.) |
| B | solo rasgos de marca (presencia, nº, área, distancia, posición, separación) | 0,547 | 0,501 | 0,015 |
| C | marca + Device | 0,575 | 0,500 | 0,005 |

El Device por sí solo **no** predice la clase de forma generalizable
(AUC≈0,50 fuera de muestra, pese a la asociación marginal de la tarea 1 —
un efecto demasiado pequeño y ruidoso para explotarlo). Los rasgos de
marca **sí** superan el azar, aunque con un efecto modesto (AUC 0,55).
Combinando marca+Device sube a 0,575. Los coeficientes más influyentes del
modelo B: `has_blob` (negativo: los malignos tienen algo menos de
presencia general de marca), `min_dist_norm` (negativo: cuanto más cerca
está la marca de la máscara, más probable es maligno) y
`max_pairwise_separation_norm` (positivo). Conclusión: hay una vía de
atajo de **clasificación** real pero débil, concentrada en la señal de
cercanía/colocalización, no en la mera presencia o cantidad de marcas.

#### Tarea 3 — Evaluación de sensibilidad

Se entrenó un clasificador de sondeo (bosque aleatorio sobre rasgos
clásicos de textura GLCM, intensidad y forma/contraste de la lesión;
**no** es el modelo final de Q1/Q2, que sigue pendiente de protocolo) con
partición por paciente (70/30, 744/320 pacientes). AUC en test: **0,899**
— cifra que hay que leer con cautela: las variables de forma (área,
aspect ratio, compacidad) se calculan directamente sobre la **máscara
ground-truth**, igual que el propio baseline de clasificación de
Gómez-Flores et al. que ya criticamos por dar localización gratis; este
sondeo asume que el modelo YA sabe dónde está la lesión, así que no dice
nada sobre si un modelo que tiene que encontrarla por sí mismo (como un
detector/segmentador real) usaría las marcas para localizarla.

Sobre las 314 imágenes de test con alguna marca candidata (313 con hueco
válido para el parche placebo), se comparó la predicción original frente
a dos intervenciones — inpainting restringido a la máscara exacta de cada
marca, y un placebo del mismo área en fondo lejos de lesión y marca real
(para aislar el efecto específico de la marca del efecto genérico de
"editar píxeles cualquiera"):

| Intervención | Delta probabilidad (media / mediana) | % predicciones que cambian de clase | Wilcoxon vs 0 |
|---|---|---|---|
| Quitar marca real | +0,0026 / +0,0018 | 0,6% (2/313) | p<0,0001 |
| Placebo | -0,0001 / +0,0000 | 0,3% (1/313) | p=0,233 (n.s.) |
| Marca vs placebo (pareado) | — | — | p<0,0001 |

Las predicciones no están saturadas (mediana 0,21; 23% de los casos en la
zona de incertidumbre 0,3-0,7), así que la falta de movimiento no es un
simple efecto techo/suelo. Lectura: el efecto de quitar la marca es
**estadísticamente distinguible de cero y del placebo** (gracias al
tamaño de muestra), pero su magnitud es **prácticamente insignificante**
(variación media de 0,26 puntos porcentuales en la probabilidad, 2 de 313
predicciones cambian de clase). Para este clasificador concreto —que ya
tiene acceso privilegiado a la máscara real— las marcas no son una
palanca de decisión relevante.

#### Decisión según el marco acordado con el usuario

De las tres situaciones que planteó el usuario, la evidencia encaja con
la **segunda**: las marcas son frecuentes (54,5%) y colocalizan con la
lesión (25% ≤5px, 6,7% dentro), pero no "codifican malignidad" de forma
decisiva (tarea 2: señal real pero débil, AUC 0,55-0,58) ni mueven de
forma relevante las predicciones de un clasificador que ya conoce la
lesión (tarea 3: efecto real pero ínfimo). No se cumple la primera
situación (las marcas no son escasas) ni la tercera con claridad (ni la
geometría predice la clase de forma decisiva, ni el modelo de sondeo
depende de ellas de forma considerable).

**Conclusión**: BUS-BRA sigue siendo defendible para Q1/Q2, pero el
riesgo de **localización** (no de clasificación) para Q1 es real y
exige mitigación obligatoria antes de entrenar cualquier modelo de
segmentación — detección espacial dirigida + corrección localizada o
enmascarado en entrenamiento, tal como ya se recomendaba. Se añaden dos
puntos de vigilancia nuevos y concretos: (1) el Device es un confusor
fuerte en la cantidad de marcas y tiene asociación propia (débil) con
Pathology — conviene estratificar/monitorizar por Device en splits y en
el análisis de errores; (2) la subpoblación "marca dentro de la máscara"
(6,7% del total, pero 14,0% en BIRADS 5 y 9,6% en malignos) es la cola de
mayor riesgo real y merece seguimiento específico de sensibilidad en
malignos al evaluar cualquier mitigación futura.

### Qué dice realmente Diptho et al. (2026) sobre las marcas (2026-10-14)

El usuario preguntó por "Cross-Dataset Evaluation of the Lightweight YOLO
Family for Breast Ultrasound Lesion Segmentation..." (DOI
10.3390/ndt4030028) creyendo que era un paper distinto. **Es exactamente el
mismo Diptho et al. (2026) ya analizado** en la sección "Experimento de
tratamiento" (mismos autores, mismo DOI, misma sección 3.5). No hay un
paper nuevo que leer; esto es una relectura dirigida de ese mismo texto
completo para responder a la pregunta: ¿tratan de verdad las marcas?

Tarea del paper: segmentación/detección de instancias con YOLO (5
arquitecturas ligeras), entrenando SOLO con BUS-BRA (split 80/10/10 por
paciente, `StratifiedGroupKFold`) y evaluando externamente en BUS-UCLM.
Cada instancia detectada lleva una etiqueta benigno/maligno tomada de los
metadatos de BUS-BRA, así que el riesgo de atajo no es solo de
localización (encontrar la lesión) sino también de **clasificación**
(acertar benigno/maligno) si la marca correlaciona con la clase.

Confirmado leyendo el texto completo (§3.5 y §5.5 Limitations):
- El único tratamiento de las marcas es el preprocesado de percentil-clip +
  CLAHE, con la misma frase ya citada y nunca demostrada: *"Percentile
  clipping suppresses extreme intensity values associated with calipers,
  annotation overlays, and transducer artifacts"*. Sin cita, sin
  experimento de verificación propio — y ya demostramos experimentalmente
  (sección anterior) que esta afirmación es falsa: el 100% de los píxeles
  de marca siguen saturados tras ese preprocesado.
- La sección 5.5 "Limitations and Future Work" (seis limitaciones
  numeradas, bastante exhaustiva en otros aspectos: varianza entre
  semillas, tamaño del test externo, umbral fijo de confianza, alcance de
  Optuna, benchmarking de CPU, ausencia de comparación con U-Net/Mask
  R-CNN) **no menciona en ningún momento** el riesgo de atajo de
  aprendizaje por marcas/calibres ni lo trata como limitación.
- El análisis de Grad-CAM++ (§5.4) es cualitativo, no cuantitativo (sin
  pointing-game ni deletion test, según ellos mismos admiten), y se limita
  a ejemplos correctamente detectados de una sola arquitectura — no está
  diseñado para detectar ni descartar este atajo.

**Conclusión**: el paper no verifica ni discute el riesgo; simplemente
asume (incorrectamente, según nuestro experimento) que su preprocesado lo
resuelve. Esto no invalida sus resultados principales (la degradación
interna→externa que reportan es consistente con otros mecanismos: cambio
de dominio/escáner, tamaño de lesión, etc.), pero sí significa que **no
hay garantía en su metodología** de que el modelo no esté usando la marca
como atajo, ni de localización ni de clasificación.

### ¿Las marcas están sesgadas hacia benigno o hacia maligno? (2026-10-14)

Pregunta del usuario: si las marcas aparecieran mayoritariamente en una
sola clase, un clasificador podría usar su mera presencia como atajo de
clasificación; si están repartidas de forma pareja, ese atajo concreto no
existe (aunque el atajo de *localización* ya cuantificado sigue siendo
independiente de esto). Cruce de `bus_bra_marker_mask_distance.csv` con la
columna `Pathology` de `bus_data.csv`, a nivel de imagen (1268 benignas,
607 malignas) — `src/data/marker_pathology_bias.py`, resultado en
`marker_pathology_bias.csv`:

| Métrica | Benigno | Maligno | χ² (1 g.l.) |
|---|---|---|---|
| % con ≥1 blob candidato | 55,8% | 51,9% | 2,47 (n.s., p≈0,12) |
| % con blob a ≤5px de la máscara | 26,0% | 22,7% | 2,37 (n.s., p≈0,12) |
| % con blob **dentro** de la máscara (dist=0) | 5,4% | **9,6%** | **11,51 (p<0,001)** |

**Lectura**: la presencia general de marcas y su cercanía moderada (≤5px)
a la lesión son parecidas entre clases — no hay indicio fuerte de que la
mera presencia de una marca sea un atajo de clasificación útil. Pero hay
una asimetría real y estadísticamente significativa en el caso más
extremo: una marca cae **literalmente dentro** del contorno de la lesión
casi el doble de veces en malignos (9,6%, 58/607) que en benignos (5,4%,
68/1268). Es plausible clínicamente (lesiones malignas, con biopsia,
posiblemente miden/marcan con más precisión el centro del nódulo), pero no
deja de ser una correlación real entre una marca grabada en píxel y la
etiqueta de clase. Es una magnitud moderada, no dominante (sigue sin marca
dentro el 90%+ de ambas clases), pero sí añade un segundo vector de atajo
de clasificación, además del ya conocido de localización, concentrado
en la cola de casos "marca justo sobre el tumor".

**Implicación para Q1/Q2**: esto refuerza (no cambia) la recomendación ya
dada — la mitigación necesaria no es ajustar contraste global (ya
descartado) sino detección espacial + corrección localizada o enmascarado
en entrenamiento, y conviene vigilar específicamente el subconjunto
"marca dentro de la máscara" al interpretar métricas por clase (sensibilidad
en malignos en particular), no solo las métricas de localización global.

### El paper original de BUS-BRA no menciona las marcas en ningún sitio (2026-10-14)

El usuario preguntó si el paper de Gómez-Flores et al. (2024, el propio
paper del dataset, no el de Diptho) discute las cruces de calibre/texto —
¿son deliberadas? ¿las imágenes marcadas se reservan para test? Releído el
PDF completo (14 páginas) buscando explícitamente "caliper", "pictogram",
"marker", "frame", "crop", "split", etc.:

- **"Caliper" y "pictogram" no aparecen ni una sola vez en todo el texto.**
  Ninguna mención en métodos, resultados, discusión ni limitaciones.
- La única limpieza de imagen que describen (§2.2.2) es "manually
  eliminating the **frame** around the ultrasound image that contained
  sensitive information and metadata" — solo el marco exterior
  identificativo, nada dentro de la región activa donde están las marcas.
- La partición train/test (§2.2.4) es aleatoria estratificada por
  Pathology a nivel de paciente (Case), **sin ningún criterio de calidad de
  imagen ni de presencia de marcas** — descarta la hipótesis de que las
  imágenes marcadas se reservaran a propósito para test/evaluación.
- Las dos únicas limitaciones que admiten (§4.1) son: no incluir BI-RADS
  categoría 1 (sin lesión), y que el BI-RADS depende de un único
  especialista (sesgo inter-observador). Nada sobre marcas o atajos de
  aprendizaje.
- **Dato nuevo relevante**: su propio baseline de clasificación
  (ResNet18/50, §2.3.1) recorta cada imagen a una ROI usando el bounding
  box de la máscara **ground-truth** antes de clasificar benigno/maligno —
  exactamente la alternativa que nosotros mismos descartamos para Q1 por
  dar localización gratis. Como las marcas colocalizan con el borde de la
  lesión, ese recorte no las elimina, las concentra más. Su baseline de
  *segmentación*, en cambio, sí usa la imagen completa sin recortar, con
  las marcas intactas y sin tratamiento alguno.

**Conclusión**: el hallazgo de marcas grabadas no es una omisión nuestra ni
algo contemplado por los autores — es un artefacto real del dataset,
ausente de su discusión. Es coherente con que sean calibres clínicos
reales (el sonografista los coloca al medir la lesión durante el examen
rutinario, y la imagen se archiva ya con ellos quemados), no un artificio
introducido por BUS-BRA; su anonimizado se limitó a proteger identidad, no
a limpiar contenido diagnóstico dentro de la imagen.

## Limitación conocida: duplicados visuales (`near_duplicates`)

El hash perceptual (average hash 8×8) usado para detectar posibles
duplicados visuales resultó **poco discriminativo para ecografía mamaria**:
el fondo y la forma del cono de ultrasonido son parecidos entre casos no
relacionados, lo que genera muchos falsos positivos al aumentar el umbral.
Con el umbral actual (distancia de Hamming ≤ 5) salen 4.996 pares candidatos,
de los cuales 4.919 son entre `Case` distintos — una cifra demasiado alta
para ser todo examinado a mano y poco fiable como está.

Dato más utilizable: con el umbral más estricto posible (distancia 0, hash
idéntico) quedan **22 pares entre `Case` distintos**, visibles filtrando
`hamming_distance == 0 and same_case == False` en
`bus_bra_near_duplicate_candidates.csv`. Esto es una pista para revisión
manual, no una prueba de duplicado real. Antes de confiar en este chequeo
habría que probar un hash más discriminativo (p. ej. difference hash o un
hash de mayor resolución) — pendiente, no resuelto.

## Confirmado con el texto completo de BUS-BRA (2026-10-13)

Con el PDF que aportó el usuario pudimos cerrar varias preguntas que antes
estaban pendientes:

- **`Case` = número de paciente**, confirmado textualmente ("Case: patient
  number"). Cada paciente es un caso; el 76% de los pacientes aporta 2
  imágenes (vistas ortogonales izquierda/derecha) y el 24% aporta 1 sola
  imagen (`single`). `Case` es la unidad correcta de partición.
- **DOI de Zenodo confirmado**: `10.5281/zenodo.8231412` — coincide
  exactamente con el que ya citaba el borrador del TFM.
- **`BBOX` confirmado** como `[xmin, ymin, width, height]`, igual que
  asumimos en `parse_bbox`.
- **Semántica de `valid_i` resuelta**, con un ejemplo del propio artículo
  idéntico en estructura a lo que vimos en los datos reales: `kFold` indica
  en qué fold el caso es *test*; para el resto de folds (donde no es test),
  `valid_i` = 1 significa que se usa para *entrenar* en el fold *i*, `valid_i`
  = 0 significa que se usa para *validar* (ajuste de hiperparámetros) dentro
  del fold *i*, y `NaN` en la columna del propio fold de test (no aplica).
  Ya no hace falta dejarla "registrada sin usar": si en el futuro se quiere
  reproducir los splits oficiales del paper, esto ya está documentado.
- **La deduplicación ya la hicieron los autores**: "The first step was to
  remove duplicated images by checking filenames and patient names." Es un
  método distinto al nuestro (nombre de archivo/paciente, no hash
  perceptual), pero da contexto de por qué nuestros 22 candidatos a
  duplicado visual (distancia 0, `Case` distinto) probablemente **no** sean
  duplicados reales, sino similitud visual genérica entre ecografías de
  pacientes distintos.
- **Detalle curioso, no bloqueante**: el cuerpo del artículo dice "725
  benign and 345 malignant cases" (suma 1.070, no cuadra con los 1.064
  pacientes), mientras que el resumen dice "722 benign and 342 malignant"
  (suma 1.064, sí cuadra, y coincide con la memoria interna/TFM). Parece una
  errata del cuerpo del artículo; usamos la cifra del resumen, consistente
  con nuestros propios recuentos agregados por `Case`.

## Qué queda pendiente de la auditoría original

- **Decidir qué hacer con las marcas/texto grabados** (ver sección de
  arriba): sigue siendo la decisión pendiente más importante, y ahora con
  más fundamento (el propio artículo de BUS-BRA confirma que solo se quitó
  el marco exterior con metadatos, no las marcas dentro de la imagen).
- `breast_external` (BrEaST) solo tiene procedencia e inventario de archivos;
  sigue congelado, sin auditoría de contenido, tal como se acordó. Su propio
  artículo (texto completo accesible, Sci Data, PMC10830496) indica que SÍ
  pasaron un algoritmo de detección de duplicados propio y que recortaron
  texto/marcas antes de publicar, lo cual reduce (pero no elimina) la
  prioridad de repetir esas dos comprobaciones nosotros mismos cuando le
  toque su turno de auditoría.

## ¿Merece la pena seguir con BUS-BRA? (2026-10-13)

Tabla de valoración acordada con el equipo, con el estado de auditoría de cada dataset candidato:

| Dataset | Tamaño aprox. | Máscaras | Etiquetas diagnósticas | Calcos/calibres auditados | Valoración |
|---|---|---|---|---|---|
| **BUS-BRA** | 1.875 imágenes; 1.064 pacientes | Sí | Sí | **Sí** (este informe: colocalización confirmada, preprocesado de Diptho no la resuelve) | En revisión |
| **BUS-UCLM** | 683 imágenes; 38 pacientes (según publicación) | Sí | Sí, para lesiones | No verificado | Mejor como externo |
| **BrEaST** | 256 exploraciones | Sí | Sí, con particularidades | No verificado (el propio artículo declara recorte de marcas) | Prioridad alta de auditoría |
| **BUSI** | 780 imágenes | Sí | Sí | No verificado (BrEaST reporta >40% de defectos en este dataset) | Candidato secundario |
| **UDIAT** | 163 imágenes | Sí | Sí | No verificado | Demasiado pequeño |

Con los datos que tenemos ahora mismo (auditoría propia de BUS-BRA completa;
el resto sin auditar), **BUS-BRA sigue siendo, con diferencia, el dataset
más grande en pacientes para entrenamiento**, y es el único de la tabla con
su problema de calcos ya cuantificado en vez de desconocido. Ningún otro
candidato es automáticamente mejor: BUS-UCLM y UDIAT son demasiado pequeños
para sostener el estudio de ablación de Q1 (4 niveles de supervisión
espacial necesitan tamaño muestral por nivel); BUSI tiene, según la propia
BrEaST, más del 40% de imágenes con defectos variados (duplicados, axila en
vez de mama, marcadores visibles) sin que nosotros lo hayamos comprobado
todavía; BrEaST es la cohorte externa congelada, no un sustituto de
desarrollo.

**Recomendación**: seguir con BUS-BRA como conjunto de desarrollo, con el
problema de calcos documentado como limitación activa a tratar (no resuelta
por el preprocesado estándar) antes de apoyar en él las métricas de
localización/explicabilidad de Q1/Q2. Antes de dar esto por cerrado, audite
el equipo BrEaST con la misma profundidad (es la "prioridad alta" de la
tabla) para no descubrir tarde un problema equivalente en la cohorte
externa. Decisión final, como siempre, del equipo y la directora.

## Etapas A y B: BUS-UCLM y BrEaST como alternativas (2026-10-14)

Auditoría de contenido de solo lectura, sin modelos ni rendimiento
diagnóstico (BrEaST sigue congelada para decisiones de desarrollo). Las cifras
de esta sección salen de un script exploratorio que reutilizaba
`marker_mask_correlation.detect_bright_blobs` y **no forma parte del repo**:
no hay código ni CSV versionados que las reproduzcan.

**Procedencia de BUS-UCLM — importante:** se usó el espejo de Hugging Face
`MedOtter/BUS-UCLM` (parquet, 683 imágenes), no el original de Mendeley (el
enlace directo del repositorio de los autores devolvió 403). El espejo
binariza las máscaras (el original las codifica en RGB: verde benigno, rojo
maligno) y trae un indicador `has_marks` propio. **Ninguno de los dos está
contrastado con el original**; pendiente antes de citar cifras en la memoria.
Falta registrar ambas descargas, con hash, en `provenance.json`.

### Resultados

| Medida | BUS-BRA (referencia) | BrEaST | BUS-UCLM |
|---|---|---|---|
| Imágenes con lesión | 1.875 | 252 (98 malignas) | 264 (90 malignas) |
| Pacientes con lesión | 1.064 | 252 | **36** (17 con maligno) |
| Imágenes por paciente | 1-2 | 1 | 1-25 (mediana 6) |
| Máscaras vacías / de tamaño distinto a la imagen | 0 / 4 dim. | 0 / 0 | 0 / — |
| Escáneres | 4 | no declarado en la ficha | 1 (Siemens S2000) |
| Tamaños de imagen distintos | varios | **52** (433-1024 px de ancho) | 1 (856×606) |
| Referencia diagnóstica | biopsia | 98 malignos por biopsia; 99 benignos por biopsia y 55 por seguimiento | biopsia (según publicación) |
| Detector de blobs brillantes, ≥1 blob | 54,5 % | 36,1 % | 84,5 % |
| Blob a ≤5 px de la máscara | 25,0 % | 7,9 % | 20,1 % |

### BrEaST: limpia de calibres y texto, con matices

- Revisión visual de 16 imágenes aleatorias (sin texto ni calibres) y de las
  16 con más blobs o con blob más cercano a la máscara: los blobs detectados
  son **interfaces de tejido brillantes** (fascia, ligamentos), no cruces.
  Recorte ampliado de las 10 imágenes con un blob *dentro* de la máscara: las
  10 son líneas de tejido. No se vio ninguna cruz, letra ni logotipo.
- Por tanto el 36,1 % es la **tasa de falsos positivos del detector en un
  dataset sin marcas** y sirve de control negativo aproximado para BUS-BRA:
  54,5 % y 25,0 % frente a 36,1 % y 7,9 %. La diferencia en "≤5 px" (25,0 vs
  7,9) es mayor que en presencia general, pero **no es una cifra limpia** (el
  mix de escáneres y la anatomía difieren) y el detector sobreestima en ambos.
- Aviso: las 252 lesiones tienen máscara y todos los malignos tienen biopsia;
  la referencia débil (seguimiento, 55 casos) es solo de benignos.
- Defectos propios que BUS-BRA no tiene: 52 tamaños distintos (hay que decidir
  remuestreo/relleno), 17,9 % con bordes negros >25 % (cono del ecógrafo o
  bandas) y 0,4 % con máscara tocando el borde. Ninguna imagen supera 0,95
  de correlación con otra (sin duplicados visuales evidentes).
- Es una inspección parcial (32 imágenes revisadas a ojo de 252); los
  porcentajes de blobs son del detector, no de calibres verificados.

### BUS-UCLM: calibres presentes pero finos y tenues; tamaño insuficiente para desarrollo

- Lesiones: 174 imágenes benignas de 24 pacientes y 90 malignas de 17.
  Con 17 pacientes malignos no hay base para los 4 niveles de máscara de Q1
  (cada nivel entrenaría con 2-4 pacientes malignos).
- Sin texto de cuadrante ni edad en la muestra; sí un **pictograma de sonda
  fijo, abajo a la derecha, en todas las imágenes** (detectado en el 33 % de
  las imágenes, recortable por posición), recuadros ROI/Doppler (13,6 %
  Doppler) y 6,1 % de máscaras con más de una componente.
- Calibres: se ven como **cruces grises finas de ~9 px** (p. ej. `ASSC_003`),
  claramente por debajo de 250 de intensidad. Los blobs que dispara el
  detector en las 16 imágenes ampliadas son, otra vez, tejido. Contrastado con
  `has_marks`: el detector acierta lo mismo en imágenes con y sin indicador
  (26/120 sin marca y 35/144 con marca tienen un blob a ≤10 px de la máscara),
  es decir, **no discrimina**; es el mismo fallo de umbral absoluto que en
  Toshiba/GE Logiq 7. La prevalencia real de calibres en BUS-UCLM no está
  medida; la cifra del indicador (54,5 %) es la del espejo, sin verificar.
- Imágenes por paciente muy desiguales (hasta 25) y el 13,3 % tiene otra
  imagen del mismo paciente con correlación >0,95: hay que dividir por
  paciente y el tamaño muestral efectivo es menor que 264.
- Los autores sugieren una partición 33/5 pacientes, pero no hay partición
  oficial en el conjunto original.

### Veredicto de las etapas A y B

- **B (BrEaST): adecuada como cohorte externa principal.** Limpia en lo
  inspeccionado, máscaras completas, referencia fuerte en malignos. No
  sirve para desarrollo (252 pacientes, congelada por diseño).
- **A (BUS-UCLM): adecuada solo como cohorte externa secundaria.** Escáner
  distinto y calibres tenues útiles como control, pero 36 pacientes impiden
  usarla para desarrollo o ablación. Requiere antes verificar el espejo
  contra el original y decidir tratamiento de pictograma y calibres tenues.
- **Ninguna reemplaza a BUS-BRA como desarrollo**: sigue siendo la única con
  tamaño suficiente para Q1. La mitigación de marcas en BUS-BRA sigue siendo
  necesaria.
- **Etapa C (BUSI): no necesaria según el criterio acordado** ("solo si A y B
  no resultan adecuadas"), porque A y B sirven para su papel externo. BUSI
  tampoco resolvería el hueco real (cohorte de desarrollo limpia): su ficha
  en la tabla anterior sigue sin auditar y la propia BrEaST reporta defectos
  en >40 % de sus imágenes (no verificado por nosotros).
- **Riesgo a controlar**: entrenar en BUS-BRA con marcas y evaluar en BrEaST
  sin marcas confunde cambio de dominio con cambio de marcas; comparar
  BUS-BRA tratada y sin tratar evaluadas en BrEaST, y estratificar BUS-UCLM
  por `has_marks`, permite separarlos.

---

## Respuesta a Pablo: alternativas A-D y tratamiento de marcas en BUS-BRA (2026-10-14)

Pablo, revisé A y B directamente con los datos, y C y D a partir de la literatura. Ninguna sustituye a BUS-BRA como cohorte de desarrollo. A y B sí pueden utilizarse como cohortes externas.


### 1. EVALUACIÓN DE LAS COHORTES



#### A. BUS-UCLM

Solo tiene 36 pacientes con lesión, 17 de ellos malignos. Q1 requiere 4 niveles de máscara, por lo que cada nivel se entrenaría con apenas 2-4 pacientes malignos.  
Presenta calibres tenues (cruces grises finas), pictogramas fijos y recuadros Doppler. Solo hay un escáner.  
Algunos pacientes tienen hasta 25 imágenes y el 13 % presenta otra imagen casi idéntica del mismo paciente.  
Conclusión: sirve como cohorte externa secundaria. La auditoría se hizo sobre el espejo de Hugging Face (máscaras binarizadas y has_marks propio), no sobre el original de Mendeley, que devuelve error 403. Falta contrastar ambos.


#### B. BrEaST

En la revisión visual de 32 imágenes no encontré problemas relevantes. Tiene máscaras para las 252 lesiones y biopsia para los 98 casos malignos (la referencia por seguimiento, 55 casos, es solo de benignos).  
Cuenta con 252 pacientes y sería la cohorte externa congelada. Si la usamos para entrenar, perdemos la validación externa independiente.  
Presenta 52 tamaños de imagen diferentes y el 18 % tiene bordes negros grandes.  
Conclusión: es la candidata a validación externa principal.


#### C. BUSI

Según la literatura, no incluye identificadores de paciente y tiene duplicados documentados. Sin patient_id, no se puede garantizar una separación por paciente. Tiene aproximadamente 780 imágenes, menos que BUS-BRA.  
Conclusión: no la priorizaría sin resolver primero los identificadores y los duplicados.


#### D. ISIC 2017

Tiene suficiente volumen, pero cambia la modalidad de imagen y el dominio clínico. La decisión de incluirla depende de la tutora.  
ISIC 2017 está incluido en ISIC 2018, y este en ISIC 2019, por lo que cualquier validación externa exige deduplicar por lesión. No hay un equivalente a BrEaST confirmado para Q2.  
Conclusión: queda como alternativa condicionada a la decisión metodológica.


### 2. CONCLUSIÓN Y PROPUESTA


El problema principal sigue siendo la falta de una cohorte de desarrollo limpia, y ninguna de las alternativas lo resuelve. Propongo mantener BUS-BRA para desarrollo, tratar explícitamente las marcas, usar BrEaST como cohorte externa principal y BUS-UCLM como externa secundaria.

### 3. QUÉ HICIERON LOS AUTORES DE BUS-BRA (Gómez-Flores et al., 2024)

Resumen según la auditoría del repo, que cita el PDF completo (sección 2.2.2). No pude releer el artículo desde PubMed (bloquea la lectura automática) ni abrir BUSBRA-Codes.zip, así que conviene confirmarlo antes de citarlo.
- Solo eliminaron a mano el marco exterior de la ecografía con información sensible y metadatos. No limpiaron nada dentro de la región activa.
- "Caliper" y "pictogram" no aparecen en el texto. Tampoco discuten las marcas como limitación.
- Eliminaron duplicados por nombre de archivo y de paciente. El split es aleatorio estratificado por patología a nivel de paciente, sin criterio de calidad ni de presencia de marcas.
- Su clasificador (ResNet) recorta por el bounding box de la máscara real, lo que da la localización gratis y concentra las marcas. Su segmentador usa la imagen completa, con las marcas intactas.
- Contraste: el artículo de BrEaST sí declara haber recortado el texto del dispositivo y excluido marcas y pictogramas. Por eso BrEaST salió limpia y BUS-BRA no.
Conclusión: lo que vemos no es un error nuestro ni algo cubierto por su anonimización. La limpieza de marcas internas nos corresponde a nosotros.


### 4. TRATAMIENTO DE LAS MARCAS EN BUS-BRA


Lo que ya se probó y no funciona: recorte por percentiles (el 100 % de los píxeles de marca sigue saturado), umbral global de intensidad y detector actual (valor predictivo negativo del 36 %: los calibres oscuros de GE Logiq 7 y Toshiba no superan el umbral fijo de 250). Cuatro rediseños clásicos tampoco lograron separar las cruces del speckle. La propuesta parte de que existen tres tipos de marca con propiedades diferentes, por lo que conviene tratarlos por separado. Ninguna de estas técnicas está probada todavía sobre BUS-BRA.


#### A. Texto, logo de GE y pictogramas (posición fija por escáner)

Técnica: construir un mapa de frecuencia por dispositivo, identificando los píxeles saturados en una proporción alta de las imágenes (por ejemplo, más del 30 %).  
Justificación: permite detectar superposiciones estáticas sin distinguir entre cruces y letras. Hay suficientes imágenes por escáner: GE Logiq 7 (902), GE Logiq 5 (809) y Toshiba (139).  
Tratamiento: inpainting con Telea o Navier-Stokes de OpenCV, restringido a la máscara estática y dilatada 1-2 píxeles.  
Riesgo: el texto varía entre pacientes (edad, cuadrante), así que solo se eliminaría la parte repetida; el resto quedaría como residuo.  
Atención al texto con la edad (p. ej. "37 ANOS"): la edad es un predictor clínico de malignidad. Si queda grabada en el píxel, es un atajo de clasificación no visual. Conviene tratarla como prioridad aunque no esté en posición fija, y medir cuánto residuo queda.


#### B. Calibres (posición variable y, en ocasiones, oscuros)

Es el caso más difícil. Propongo evaluar tres alternativas, de menor a mayor coste:
- Censo manual dirigido: empezar por Toshiba (139 imágenes), usando una herramienta de clics para marcar el centro de cada cruz y aplicar inpainting local. Para GE Logiq 7 (902), habría que priorizar.
- Detector entrenado con calibres sintéticos: superponer cruces sintéticas de distintos tamaños, intensidades y grosores, incluidas las tenues, sobre imágenes limpias de BrEaST y entrenar un segmentador de parches. No requiere etiquetas humanas, pero existe riesgo de brecha de dominio entre las cruces sintéticas y las reales. Debe validarse con las etiquetas ciegas ya realizadas (100 de 219).
- Aumento de datos con calibres sintéticos aleatorios: durante el entrenamiento, añadir cruces en posiciones aleatorias para evitar que el modelo asocie la presencia de una cruz con una lesión. No elimina las marcas reales, pero puede reducir este atajo. Es una medida complementaria, no un sustituto de la eliminación.


#### C. Precauciones al tratar las marcas

- No usar la máscara de la lesión para decidir dónde aplicar inpainting, según la regla del protocolo.
- Como los calibres pueden estar sobre el borde de la lesión, el inpainting podría alterar ligeramente el contorno. Hay que comprobar que el IoU entre la máscara y la lesión no cambie sistemáticamente.
- Evitar el recorte como solución: modifica el aspecto y la alineación con las máscaras, y recortar por bounding box concentra las marcas en lugar de eliminarlas.
- Trazabilidad: los originales de data/raw no se modifican. Las imágenes tratadas van en una carpeta aparte, con registro de qué se cambió, el método y la versión, y con una prueba automática que garantice que solo cambian los píxeles de la máscara de marca.
- Aplicar el tratamiento antes de generar los splits y de forma determinista, y definir el mismo remuestreo y la misma gestión de bordes negros para BUS-BRA, BrEaST y BUS-UCLM, para que la comparación entre cohortes sea justa.
- Según el protocolo, cualquier transformación de imágenes requiere aprobación previa del equipo y de la directora.


#### D. Cómo comprobar si el tratamiento funciona

- Residuo: repetir el etiquetado ciego en una muestra de imágenes tratadas y medir cuántas marcas siguen visibles.
- Grad-CAM: comparar la fracción de atribución sobre los píxeles de marca antes y después del tratamiento, con el mismo modelo y la misma configuración congelada.
- Prueba contrafactual: añadir una cruz sintética en una posición aleatoria y medir cuánto se desplaza el mapa de atribución y cuánto cambia la probabilidad.
- Control negativo: usar BrEaST, que no tiene marcas, para separar el efecto del dominio del efecto de las marcas.
- Análisis de sensibilidad: reportar todos los resultados de Q1 y Q2 también sobre las imágenes sin tratar.


#### E. Qué vigilar en los resultados

- El escáner es un confusor: el número de marcas varía enormemente entre dispositivos (GE Logiq 5 con unas 53 candidatas por imagen, Toshiba con 0 según el detector) y Toshiba tiene más proporción de malignos (48,9 % frente a ~31 %). Estratificar los splits y los análisis de error por escáner.
- La cola de mayor riesgo es la marca dentro de la lesión: 6,7 % del total, 9,6 % en malignos frente a 5,4 % en benignos, y 14 % en BIRADS 5. Reportar la sensibilidad sobre ese subconjunto por separado.
- Las cifras de marcas por clase salen de un detector de brillo que mezcla cruces y tejido, así que son una cota y no tasas de calibres verificados. La comparación por clase con etiquetas humanas sigue pendiente (hay 100 de 219 etiquetadas; la clave no debe abrirse hasta terminar de etiquetar).


#### F. Orden de ejecución propuesto

1. Construir el mapa de frecuencia por escáner: es barato y se puede probar inmediatamente.
2. Hacer el censo manual de calibres en Toshiba.
3. Evaluar el detector sintético y validarlo contra las etiquetas ciegas.
4. Cuando haya un modelo, verificar el efecto mediante Grad-CAM y las demás pruebas definidas.

Si el censo manual y el detector sintético no funcionan, la alternativa es entrenar con las marcas presentes y reportar explícitamente el riesgo como limitación.

Todo el detalle está en reports/data_audit/README.md.
