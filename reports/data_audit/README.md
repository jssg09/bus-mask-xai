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

## Qué queda pendiente de la auditoría original

- Confirmar contra la publicación de BUS-BRA que `Case` equivale a paciente
  (se usa como tal provisionalmente).
- Confirmar la semántica de las columnas `valid_i` de los ficheros de
  validación cruzada (se registran en el manifiesto sin usarse).
- No se ha hecho una revisión sistemática de calcos/texto/marcas ajenas al
  tejido en las imágenes (requeriría inspección manual por muestreo, no
  automatizable de forma fiable con las herramientas actuales).
- `breast_external` (BrEaST) solo tiene procedencia e inventario de archivos;
  sigue congelado, sin auditoría de contenido, tal como se acordó.
