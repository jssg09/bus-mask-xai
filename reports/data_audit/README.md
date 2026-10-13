# Auditoría de datos — BUS-BRA / BrEaST (bus-mask-xai)

Este directorio reúne la auditoría reproducible de los datos crudos, generada
con el código de `src/data/`. Nada de lo que hay aquí modifica los archivos
originales de `data/raw/` (que no se versionan en git): todo esto son
artefactos derivados, versionados, para que el equipo pueda revisar y
reproducir los hallazgos sin tener que volver a ejecutar nada.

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
