# Pilotos de tratamiento de cruces en BUS-BRA

Desarrolla el piloto de la nota de decisión del 14/10/2026 (`output/pdf/decision_metodologica_BUS_BRA.pdf`).
Reglas que se mantienen: no se modifica `data/raw/`, la máscara tumoral nunca decide dónde editar
(solo mide, estratifica y coloca el placebo), el tratamiento se elige por residuo, preservación y
detectabilidad de la edición, nunca por AUROC ni Grad-CAM, y la partición de comprobación (20
pacientes) no se abre hasta congelar parámetros.

| Piloto | Pregunta | Estado | Código |
|---|---|---|---|
| 0 | Disponibilidad y asociación de las cruces reales | hecho | `src/pilot/labels.py`, `availability.py`, `sample.py` |
| 1A | ¿Cuánto recupera cada método cuando la anatomía oculta es conocida? | hecho | `synthetic_insertion.py` |
| 1B | Residuo y firma de edición en cruces reales, T frente a placebo | hecho (desarrollo); **falta revisión ciega** | `annotation_tool.py`, `real_treatment.py`, `blind_review.py` |
| 1C | ¿Se puede detectar dónde se editó? | hecho | `edit_detectability.py` |
| 2 | ¿Aporta algo el recorte periférico (C)? | hecho | `peripheral_crop.py` |
| R | Ediciones de relleno aleatorias para descorrelacionar la firma | implementado | `cross_treatment.random_edit_mask`, `treat_with_random_edits` |
| 3 | Efecto en el modelo y en Q1/Q2 | aprobado y ejecutado | `model_probe.py` |

## Piloto 0 — disponibilidad (etiquetas visuales de las 1.875 imágenes)

Fuente: `clasificacion_cruces_bus_bra.xlsx` (revisión visual por IA calibrada por el usuario), copiada a
`cross_labels.csv` con su hash. Concordancia con las 100 etiquetas ciegas humanas: 87/92 en casos
definidos; el "No" del Excel coincide con el humano en 25/26.

- 1.640 Sí / 221 No / 14 Ambiguo. U-Systems: 0 % con cruces; GE5 96,8 %; Toshiba 93,7 %; GE7 82,0 %.
- Con etiquetas reales, las cruces son **más frecuentes en benignas** (90,0 % frente a 84,2 %), también
  dentro de cada dispositivo (OR Mantel-Haenszel 0,58; p < 0,001), y bajan con el BI-RADS (92 % en 2,
  79 % en 5). La presencia de cruces es, por tanto, un predictor débil de benignidad.
- Muestra (`pilot_sample.csv`, semilla 20261016): 60 pacientes, una imagen cada uno, 36 con cruces
  (GE5/GE7/Toshiba × clase, 6 por celda) y 24 sin cruces (4 dispositivos × clase, 3 por celda);
  40 desarrollo / 20 comprobación. Toshiba benigno sin cruces solo tiene 2 pacientes: el tercero
  viene de GE7.

## Piloto 1A — inserción sintética (anatomía conocida)

Cruces `+`/`x` de 1 px (40 % brillantes, 60 % tenues), 1-4 por imagen en los extremos del contorno,
sobre 212 imágenes sin cruces (excluida la comprobación). El tratamiento solo recibe los puntos, con
error de clic simulado (σ = 1,5 px). Máscara gráfica: ajuste paramétrico de cruz alrededor del clic
(`fit_cross_mask`), que cubre la cruz real con mediana 100 % (p10 91 %; tenues, media 96 %).

| Método | Error en la cruz (MAE) | Error del placebo | Textura (std residuo región/anillo; original 0,99) |
|---|---|---|---|
| sin tratar | 54,2 | — | — |
| biharmonic | **6,4** | 4,2 | 0,73 |
| ns | 7,7 | 5,7 | 0,64 |
| telea | 8,8 | 6,9 | 0,51 |
| telea_speckle | 11,3 | 9,7 | 1,01 |

Todos los métodos dejan intactos los píxeles fuera de la máscara (comprobado). Los métodos suaves
reducen el error pero dejan una mancha lisa; añadir ruido de speckle iguala la textura media a costa
del error píxel a píxel. Ejemplos ampliados en `synthetic_insertion/ejemplo_*.png`.

## Piloto 1C — detectabilidad de la edición

Un clasificador logístico con 5 rasgos de textura distingue un parche de 15×15 editado del mismo
parche sin editar con AUC 0,67 (telea, ns), 0,72 (biharmonic) y 0,82 (telea_speckle). Un barrido
de amplitud y correlación del ruido (4×4) no baja de 0,68. **Ningún método deja la edición
indetectable**, y las cruces están en el borde de la lesión: inpaintar solo donde hay cruces
puede sustituir un atajo (la cruz) por otro (la firma de edición en el borde). Para Q1 hace falta
descorrelacionar: aplicar ediciones placebo de igual forma en posiciones aleatorias de todas las
imágenes, con y sin cruces (se evalúa en el piloto 3).

## Piloto 2 — recorte periférico

Píxeles ≥ 250 en posición fija solo aparecen en GE Logiq 5 (logo y texto en esquinas;
`peripheral_crop/mapa_saturacion_por_dispositivo.png`). Recortar un 5 % por lado ya corta lesión
en el 7,5 % de las imágenes; un 10 %, en el 25,7 % (5,5 % pierden más del 10 % de la lesión). Como
las cruces están en el borde de la lesión, el recorte no reduce su residuo. **Se descarta C para
cruces**; como mucho, un recorte mínimo específico de GE5 para el logo, a decidir aparte.

## Piloto 1B — cruces reales (partición de desarrollo)

Puntos anotados por el usuario en `anotar_cruces.html` (`cross_points.json`): coinciden al 100 % con
la clasificación previa (36/36 con cruces, 24/24 sin). 171 puntos en total: 113 cruces y 58
dígitos/asteriscos. En desarrollo (24 imágenes con cruces), las 79 cruces están en el borde de la
lesión (53), fuera (22) o dentro (4); los símbolos, casi siempre fuera.

Los dígitos se escapaban con la máscara inicial (quedaba medio "3" en P24): ahora los símbolos usan
una caja de 13×13 alrededor del clic con mediana de fondo de 15 px y cierre entre trazos.

Medianas por imagen (`real_treatment/results_desarrollo.csv`; z = residuo máximo frente al speckle del
anillo; original 7,7):

| Método | Residuo z, T | Residuo z, P | Textura T (P) | Salto de gradiente T (P) |
|---|---|---|---|---|
| telea | **2,0** | 2,3 | 0,50 (0,54) | 0,89 (0,81) |
| ns | 2,5 | 2,7 | 0,64 (0,67) | 0,89 (0,80) |
| biharmonic | 3,0 | 2,6 | 0,85 (0,73) | 1,05 (0,88) |
| telea_speckle | 3,2 | 3,2 | 1,05 (1,04) | 1,21 (1,15) |

Con telea, el residuo tras borrar cruces reales no supera al de editar tejido sin cruces; biharmonic,
mejor con cruces sintéticas, deja más residuo en las reales. Mediana editada por imagen: 281 px, de
los que el 17 % cae dentro de la lesión y el 45 % en la banda de ±3 px del borde. **Candidato
provisional: telea**, pendiente de la revisión ciega. Paneles `real_treatment/desarrollo/Pxx_revision.png`
e imágenes tratadas: no versionados por tamaño, se regeneran con `python -m src.pilot.real_treatment`.

**Revisión ciega del residuo** (`blind_review/revisar_residuo.html`): las 40 imágenes de desarrollo
con el tratamiento desplegable completo (T+R, telea), mezcladas las que tenían cruces con las que
solo reciben R, sin original y en orden aleatorio. Por imagen: residuo de cruz, de símbolos y
artefacto visible (sí/no/dudoso).

Resultado del primer revisor (usuario, `python -m src.pilot.blind_review_analysis`):

| | Tenía cruces (n=24) | Solo relleno R (n=16) |
|---|---|---|
| Queda cruz: sí / dudoso | 7 / 3 (29 % / 42 % con dudosos) | 1 / 1 |
| Quedan dígitos | 6 (25 %) | 0 |
| Artefacto: sí / dudoso | 10 / 4 (42 % / 58 %) | **0 / 0** |

De las 78 marcas del revisor, 53 caen en sitios tratados, 2 en ediciones aleatorias y 23 fuera de
toda edición (17 en una sola imagen Toshiba con texto no anotado). **T no supera los criterios de
la nota** (≥ 95 % sin residuo). Causas vistas en los recortes: calibres con adornos que el ajuste en
`+`/`x` no cubre (círculos, ⊕/⊗, muescas, puntos), dígitos borrados a medias y cruces cortadas por
el borde de la imagen. Además, **el relleno R no camufla los sitios tratados**: el revisor no vio
ninguna edición aleatoria, pero sí la mitad de los sitios tratados, que están en el borde de la
lesión, son más grandes y tienen restos. Capturar los adornos (`CROSS_DECORATIONS`) baja el
contraste residual en los sitios marcados (mediana z 4,7 → 3,9) a costa de un 27 % más de píxeles
editados; no lo resuelve. Falta el segundo revisor.

## R — ediciones de relleno aleatorias

`random_edit_mask` coloca 3-6 plantillas en cruz (+/x, brazos de 3-6 px, misma dilatación que la
máscara gráfica) en posiciones uniformes de la imagen, sin solaparse con las marcas reales y **sin
recibir nunca la máscara tumoral**. `treat_with_random_edits` aplica T+R en una sola pasada con el
mismo método. Se aplica igual a imágenes con y sin cruces, de modo que la presencia de ediciones
deja de indicar cruces, clase o borde de lesión. Coste: más píxeles editados en tejido sano
(no altera la lesión salvo que una plantilla caiga encima por azar).

Pendiente fuera de alcance del agente: repetibilidad de contornos del experto (O frente a O) para
fijar tolerancias de preservación, como pide la nota.

## Piloto 3 — efecto en el modelo y en Q1/Q2 (propuesta)

Solo después de congelar T con los pilotos 1-2. No elige tratamiento; caracteriza el riesgo.

- Modelo: ResNet-18 con cabeza auxiliar de segmentación, CV 5 pliegues por paciente, CPU.
- Brazos: M_O (original), M_aug (inserción aleatoria de cruces sintéticas y ediciones placebo en
  todas las imágenes, sin necesidad de anotar las 1.640), y, si el tratamiento se valida, M_T.
- Pruebas contrafactuales en test, frente a placebo: (a) insertar cruces sintéticas en el borde de
  lesiones sin cruces (221 imágenes); (b) quitar las cruces reales anotadas (T) frente a P.
  Medidas: Δp(maligno), desplazamiento de la segmentación auxiliar y de la atribución hacia el sitio
  de la cruz o de la edición.
- Q1: localización (Dice de la cabeza auxiliar, pointing game) estratificada por presencia de cruces
  y por dispositivo, con los cuatro presupuestos de máscara; si M_O localiza mucho peor sin cruces,
  hay atajo de localización.
- Q2: inestabilidad de las explicaciones (X) en sitios de cruz/edición frente a tejido, para que X
  no mida la marca en vez del error.
- Requiere instalar `torch`/`torchvision` (ya en `requirements.txt`) y del orden de horas de CPU.
