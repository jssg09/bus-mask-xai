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
| 1B | Residuo y firma de edición en cruces reales, T frente a placebo | hecho; revisión ciega con un revisor (resultado negativo); falta el segundo | `annotation_tool.py`, `real_treatment.py`, `blind_review.py` |
| 1C | ¿Se puede detectar dónde se editó? | hecho | `edit_detectability.py` |
| 2 | ¿Aporta algo el recorte periférico (C)? | hecho | `peripheral_crop.py` |
| R | Ediciones de relleno aleatorias para descorrelacionar la firma | implementado | `cross_treatment.random_edit_mask`, `treat_with_random_edits` |
| 3 | Sensibilidad del modelo a las cruces (no estima el efecto de Q1) | ejecutado, 1 y 3 semillas | `model_probe.py`, `model_probe_seeds.py` |
| — | Figuras para la memoria (sin entrenar) | hecho; el MAE de la figura sintética se calcula sobre las dos cruces insertadas, no solo la ampliada | `report_figures.py` → `figures/` |
| V | Verificación manual a ciegas de las etiquetas de IA pedida por la directora: las 221 «sin cruces» y las 14 «ambiguas», mezcladas con 65 señuelos «con cruces» emparejados por dispositivo (300 imágenes, mismo criterio que la IA) | hecho (revisora: Gloria, 19/11/2026; analizado el 01/12/2026) | `label_verification.py` → `label_verification/` |

## Incidencia: reserva de pacientes en los pilotos sintéticos (detectada el 20/10/2026)

1A y 1C excluían la imagen de comprobación por `ID`, no por paciente. Las 212 imágenes de 1A
incluyen otras vistas de cuatro pacientes reservados sin cruces (casos 76, 553, 560 y 850), y el
conjunto candidato de 1C (213 imágenes) incluye además una vista del caso 287. No afectó al
entrenamiento de los clasificadores diagnósticos del piloto 3 ni a las 12 imágenes reservadas con
cruces, pero los 20 pacientes de comprobación no quedaron completamente apartados del desarrollo
técnico. Corregido en `sample.exclude_holdout_patients` (exclusión por `Case`, con prueba). Las cifras
de 1A y 1C de este informe no se han recalculado: las produjo el código del commit `935cf2c` (donde
están también sus resultados); `cross_treatment.py` cambió después, así que para reproducirlas hay
que usar ese commit.

## Piloto 0 — disponibilidad (etiquetas visuales de las 1.875 imágenes)

Fuente: `clasificacion_cruces_bus_bra.xlsx`, copiada a `cross_labels.csv` con su hash. Cómo se obtuvo:
inspección visual por un agente de IA de OpenAI en Codex con capacidad de interpretar imágenes (el
identificador y la versión exacta del modelo no quedaron registrados), en láminas de hasta 12
imágenes, una decisión por archivo. Criterio: Sí = al menos una cruz de delimitación reconocible (+, X
o asterisco), aunque sea tenue o esté cortada; No = ninguna (texto, flechas o escala no bastan);
Ambiguo = no se puede confirmar. Los 34 dudosos tuvieron una segunda inspección por la misma IA con
ampliación ×2 (columna `segunda_revision`; no es un segundo revisor humano) y quedaron 14 ambiguos.
Intervención humana documentada: el usuario confirmó el criterio sobre ejemplos antes de aplicarlo;
no revisó las 1.875 decisiones, los 34 ampliados ni las 221 "No". Comprobación posterior y separada:
concordancia con las 100 etiquetas ciegas humanas de 87/92 en casos definidos en ambas fuentes; el
"No" del Excel coincide con el humano en 25/26. No es una validación humana exhaustiva. Las 221 "No" y
las 14 ambiguas se verificaron después a mano y a ciegas: ver "V — verificación ciega" más abajo.

- 1.640 Sí / 221 No / 14 Ambiguo. U-Systems: 0 % con cruces; GE5 96,8 %; Toshiba 93,7 %; GE7 82,0 %.
- Con etiquetas reales, las cruces son **más frecuentes en benignas** (90,0 % frente a 84,2 %), también
  dentro de cada dispositivo (OR Mantel-Haenszel 0,58; p < 0,001), y bajan con el BI-RADS (92 % en 2,
  79 % en 5). La presencia de cruces es, por tanto, un predictor débil de benignidad. **Estas pruebas
  son exploratorias**: χ² y Mantel-Haenszel se calculan por imagen, aunque 811 pacientes aportan dos
  vistas, y estratificar por dispositivo no corrige esa dependencia. Pendiente: análisis por paciente
  con una definición explícita de presencia (por paciente: 928 solo con cruces, 117 sin, 17 mixtos y
  2 solo con imágenes ambiguas; total 1.064).
- Muestra (`pilot_sample.csv`, semilla 20261016): 60 pacientes, una imagen cada uno, 36 con cruces
  (GE5/GE7/Toshiba × clase, 6 por celda) y 24 sin cruces (4 dispositivos × clase, 3 por celda de
  cuota); 40 desarrollo / 20 comprobación. Toshiba benigno sin cruces solo tiene 2 pacientes: el
  déficit se cubrió con GE7 benigno sin cruces, que queda con 4.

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

La validación cruzada de esos AUC se agrupó por imagen, no por paciente: otras vistas de una misma
paciente pudieron caer en pliegues distintos. Son resultados técnicos exploratorios; el código agrupa
ahora por paciente para cualquier repetición.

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
editados; no lo resuelve. Falta el segundo revisor. **Cegamiento:** debe completar su valoración en
`revisar_residuo.html` antes de consultar `figures/fig_tratamiento_real*`, las imágenes originales
identificadas (`images_original/`, `real_treatment/`), `blind_review/resultado_*.csv`, la clave y esta
sección, que revelan ejemplos y desenlaces del primer revisor.

## R — ediciones de relleno aleatorias

`random_edit_mask` coloca 3-6 plantillas en cruz (+/x, brazos de 3-6 px, misma dilatación que la
máscara gráfica) en posiciones uniformes de la imagen, sin solaparse con las marcas reales y **sin
recibir nunca la máscara tumoral**. `treat_with_random_edits` aplica T+R en una sola pasada con el
mismo método. Se aplica igual a imágenes con y sin cruces, de modo que la presencia de ediciones
deja de indicar cruces, clase o borde de lesión. Coste: más píxeles editados en tejido sano
(no altera la lesión salvo que una plantilla caiga encima por azar).

Pendiente fuera de alcance del agente: repetibilidad de contornos del experto (O frente a O) para
fijar tolerancias de preservación, como pide la nota.

## Piloto 3 — efecto en el modelo (ejecutado 16/10/2026)

`python -m src.pilot.model_probe` y `python -m src.pilot.model_probe_analysis`. ResNet-18 ImageNet +
cabeza de clasificación + cabeza auxiliar de segmentación (supervisión espacial al 100 %, usada como
lectura de localización), 224 px, 10 épocas, mejor época por pérdida de validación. Una partición
por paciente (728 entrenamiento / 97 validación / 219 test; los 40 pacientes de desarrollo del piloto
forzados a test y los 20 de comprobación excluidos) y **una sola semilla**: es un piloto, no la
estimación de Q1. Cuatro brazos idénticos salvo el entrenamiento: O (original), E_borde (simula la
firma de T: ediciones telea en 2-4 puntos aleatorios del contorno), E_borde_R (E_borde + relleno R) y
aug_cruces (cruces sintéticas aleatorias en entrenamiento, sin máscara).

Rendimiento en test (388 imágenes): AUROC 0,89-0,89 y Dice 0,83-0,85 en los cuatro brazos; ningún
brazo empeora la clasificación ni la localización.

**Sondas lejos de la lesión (≥ 30 px, 388 imágenes):** insertar cruces brillantes o tenues, o
ediciones, no hace aparecer lesión (Δ segmentación media < 0,01; ningún sitio supera 0,5) y el cambio
medio absoluto de p(maligno) va de 0,003 a 0,024 según sonda y brazo. Una cruz aislada no es, por sí sola, una "lesión" para el
modelo, y E_borde no aprendió a tratar las ediciones como lesión.

**Retirada de las cruces reales** (24 imágenes de desarrollo; T frente a placebo a la misma distancia
del borde, media e IC95 % bootstrap por imagen):

| Brazo | Δ Dice | \|Δ p(maligno)\| |
|---|---|---|
| O | −0,040 (−0,107 a 0,004) | **0,085** (0,036 a 0,144) |
| E_borde | −0,059 (−0,116 a −0,017) | 0,061 (0,024 a 0,108) |
| E_borde_R | −0,047 (−0,103 a −0,002) | 0,050 (0,023 a 0,083) |
| aug_cruces | **−0,022** (−0,045 a −0,004) | 0,063 (0,024 a 0,112) |

La sonda produjo cambios modestos en promedio, compatibles con sensibilidad a las anotaciones o a la
edición de su entorno; su contribución específica no se aísla con este diseño (T edita tejido junto
al borde, deja residuos y trata también dígitos y símbolos). El Dice es el de la cabeza auxiliar de
segmentación, no Grad-CAM: no dice nada aún sobre las explicaciones de Q2.

**Con/sin cruces dentro del mismo dispositivo** (mínimo 5 por grupo: GE Logiq 5, 152 frente a 10, y
GE Logiq 7, 144 frente a 33): Dice en O 0,880 frente a 0,869 (GE5) y 0,825 frente a 0,761 (GE7), con
diferencias parecidas en aug_cruces. Es una comparación entre imágenes distintas, confundida por la
mezcla de lesiones: no permite afirmar ni descartar un atajo.

Limitaciones: una semilla y una partición, 24 imágenes en la sonda de retirada, T con residuo
visible (ver revisión ciega), Grad-CAM y Q2 no evaluados. Antes de usar estas cifras para decidir,
repetir con ≥ 3 semillas.

## Piloto 3 ampliado — O frente a aug_cruces, 3 semillas (regla fijada el 18/10/2026, antes de ejecutar)

`python -X utf8 -m src.pilot.model_probe_seeds` (reanudable; salidas en `model_probe_seeds/`).
Semillas 20261101-20261103; cada una cambia partición, inicialización, orden y aumentos. Los 40
pacientes de desarrollo del piloto van siempre a test; los 20 de comprobación nunca se entrenan y
solo se usan como confirmación final (12 imágenes con cruces, ya anotadas).

Criterio acordado con el usuario: Q1 y Q2 tratan de supervisión espacial, no de obtener el mejor
modelo; si las cruces aleatorias impiden que el modelo use las reales como atajo, se adoptan aunque
empeore el rendimiento (que solo se informa). Dependencia = efecto de quitar las cruces reales (T
frente al placebo P) en cada imagen.

- **Primaria (localización, Q1):** |ΔDice|. Se adopta aug_cruces si la diferencia media pareada
  aug − O es negativa en **las 3 semillas** sobre las 24 imágenes de desarrollo **y**, agrupando
  semillas, también lo es en las 12 de comprobación.
- **Secundaria (clase):** |Δp(maligno)|; se informa y se señala si aug_cruces la empeora.
- Resultado automático en `model_probe_seeds/decision.json`.

### Resultado (18/10/2026, 6 modelos sin errores)

**La regla preregistrada se cumple: se adopta aug_cruces**, pero con un efecto pequeño e incierto.

| Semilla | \|ΔDice\| O → aug (desarrollo, 24) | \|Δp\| O → aug (desarrollo) | \|ΔDice\| O → aug (comprobación, 12) | AUROC O / aug | Dice O / aug |
|---|---|---|---|---|---|
| 20261101 | 0,035 → 0,024 | 0,054 → 0,031 | 0,015 → 0,016 | 0,879 / 0,881 | 0,844 / 0,831 |
| 20261102 | 0,026 → 0,025 | 0,057 → 0,032 | 0,016 → 0,013 | 0,893 / 0,915 | 0,801 / 0,818 |
| 20261103 | 0,040 → 0,026 | 0,020 → 0,046 | 0,012 → 0,013 | 0,919 / 0,902 | 0,839 / 0,796 |

- Diferencia pareada aug − O en |ΔDice|, agrupando semillas (media por imagen de las 3 semillas e
  IC95 % bootstrap remuestreando imágenes, una por paciente; recalculado en `figures/piloto3_efectos.csv`):
  desarrollo −0,009 (−0,021 a 0,002), mejora en 15/24 imágenes; comprobación −0,0005 (−0,006 a
  0,004), mejora en 6/12. En |Δp|: −0,007 (−0,025 a 0,010) en desarrollo, no empeora de media pero
  es inconsistente (peor en la semilla 3).
- Cruces brillantes lejos de la lesión: la segmentación responde menos en aug (0,0065 → 0,0020) y
  p(maligno) cambia algo menos (0,031 → 0,024).
- Rendimiento: AUROC igual (0,897 frente a 0,899 de media); Dice algo menor en 2 de 3 semillas.

Lectura: la dependencia media del modelo original de las cruces reales es **pequeña pero heterogénea**
(medias por semilla: |ΔDice| 0,026-0,040 en desarrollo y 0,012-0,016 en comprobación; |Δp| 0,020-0,057
en desarrollo; en 8 de las 24 imágenes de desarrollo |ΔDice| > 0,05 y en 6 |Δp| > 0,10 en al menos una
semilla, máximos 0,27 y 0,60). Un cambio medio pequeño no demuestra independencia. Las cruces
aleatorias la reducen un 25 % de media en desarrollo, en la misma dirección en las tres semillas, pero
ningún intervalo excluye el cero y en la comprobación el efecto es nulo (positivo en 2 de 3 semillas). La regla solo exigía el signo, no
un tamaño mínimo, así que puede aprobar una mejora despreciable: es una limitación del criterio que
se registra aquí en lugar de cambiarlo a posteriori.

### Estatus tras la revisión metodológica (19/10/2026)

- **aug_cruces es viable, pero no está demostrado que reduzca de forma relevante la dependencia de
  las cruces reales.** Para Q1 queda como configuración principal *provisional*, elegida por una
  regla predefinida, con un **control obligatorio sin aumentación** (BUS-BRA original). Redacción
  para la memoria: "La aumentación sintética fue seleccionada mediante una regla predefinida, aunque
  su reducción de sensibilidad a las cruces reales fue pequeña e incierta, especialmente en la
  muestra de comprobación".
- **La partición de comprobación ya no es independiente.** Sus 12 imágenes con cruces se usaron para
  decidir la adopción de aug_cruces; ahora forman parte de la evidencia de selección y no pueden
  volver a presentarse como confirmación independiente de esa misma decisión.
- **Los pacientes del piloto no son una muestra representativa**: se eligieron por cuotas de
  dispositivo, clase y cruces, y los 40 de desarrollo se forzaron a test. Sus cifras no estiman el
  rendimiento general, y las particiones de Q1 se definen sin tener en cuenta esa selección.
- El piloto 3 estudia **sensibilidad a las cruces**, no el efecto de la supervisión espacial: no se
  usa como estimación de Q1. Sus semillas cambian a la vez partición, inicialización, orden y
  aumentos; en Q1 cada semilla será una repetición emparejada entre los cuatro presupuestos.
- La retirada de cruces (T frente a P) se mantiene como análisis específico de atajos, separado de
  las perturbaciones ordinarias de Q2.

## V — verificación ciega de las etiquetas de IA (revisión del 19/11/2026)

**Diseño.** Pedida por la directora. Se revisan a mano todas las imágenes que la IA clasificó "No"
(221) o "Ambiguo" (14), mezcladas con 65 "Sí" como señuelos para que la revisora no pudiera deducir
la etiqueta de la IA. Los señuelos se emparejan por dispositivo con las anteriores, salvo U-Systems,
que no tiene ninguna "Sí" (semilla 20261116). Las 300 imágenes son las originales, sin máscara ni
metadatos, con nombre anónimo y en orden aleatorio, en un HTML autónomo con el mismo criterio que se
dio a la IA. La revisora (Gloria) no conocía la clave. Las 300 respuestas están en
`verificacion_cruces_gloria.csv`, completas y sin notas, en una sesión de una hora el 19/11/2026.

**Resultado** (`resultados.json`, `tabla_por_dispositivo.csv`, `discordancias.csv`, `resultado_por_imagen.csv`):

| Etiqueta de la IA | n | Revisora: No | Sí | Ambiguo |
|---|---|---|---|---|
| No | 221 | **214** | 2 | 5 |
| Ambiguo | 14 | 5 | 4 | 5 |
| Sí (señuelos) | 65 | 2 | **55** | 8 |

- **Las "No" de la IA se confirman en 214 de 221 (96,8 %; IC 95 % de Wilson 93,6–98,5 %).** Solo 2
  (0,9 %) tienen una cruz clara para la revisora (`bus_0234-l`, GE Logiq 7; `bus_0850-l`, U-Systems);
  las otras 5 quedan ambiguas.
- Las 14 ambiguas de la IA se reparten en 5 "No", 4 "Sí" y 5 ambiguas, todas de Toshiba salvo dos de
  GE Logiq 5: siguen siendo los casos dudosos, sin una tendencia clara.
- Los señuelos "Sí" se confirman en 55 de 65 (84,6 %; IC 95 % 73,9–91,4 %); solo 2 son "No" claros
  (3,1 %). Las 8 ambiguas son **8 de los 9 señuelos de GE Logiq 5**: en ese equipo la revisora no
  reconoce con seguridad como cruz lo que la IA sí. En GE Logiq 7 coinciden 49 de 50.
- 26 discordancias en total, ninguna de ellas en la muestra de los pilotos (`pilot_sample.csv`).

**Alcance.** Las etiquetas de cruces solo se usan en los pilotos (disponibilidad, muestra y
estratificación), no en el entrenamiento ni en la evaluación de Q1 y Q2: aug_cruces inserta cruces
sintéticas al azar sin mirar estas etiquetas. Con 7 de 221 "No" discutibles, las cifras del piloto 0
(1.640/221/14 y la asociación con la patología) no cambian de forma apreciable, y se mantienen las
etiquetas de la IA sin sustituirlas. Los señuelos son una muestra pequeña y emparejada por
dispositivo de las 1.640 "Sí", no una muestra aleatoria: el 84,6 % no estima la precisión de todas
las "Sí", y el resultado de GE Logiq 5 (9 imágenes) es una señal para la limitación, no una medida.
Una sola revisora y una sola pasada: no hay concordancia entre revisores humanos.

**Redacción propuesta para la memoria.** "Las etiquetas de presencia de cruces se obtuvieron por
inspección visual con un modelo de IA. A petición de la dirección, una integrante del equipo revisó
a ciegas todas las imágenes etiquetadas sin cruces (221) o ambiguas (14), mezcladas con 65 imágenes
con cruces como señuelos. Confirmó la ausencia de cruces en 214 de las 221 (96,8 %; IC 95 %
93,6–98,5 %); solo 2 mostraban una cruz clara. Confirmó las cruces en 55 de los 65 señuelos; 8 de
los 10 restantes, casi todos del equipo GE Logiq 5, le resultaron ambiguos. Como las etiquetas solo
intervienen en los pilotos, se mantuvieron las de la IA; la revisión por una sola persona y el
modelo de IA no registrado se declaran como limitaciones."
