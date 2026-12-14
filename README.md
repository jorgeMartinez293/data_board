# Data board

Agente de análisis de datos pensado para funcionar con **modelos de IA locales**, de forma que los datos nunca
salgan del ordenador. El reparto de trabajo es estricto:

- **El modelo interpreta y decide**: entiende la petición, elige qué herramienta llamar y con qué parámetros, y
  redacta qué significa el resultado. Nunca ve filas del CSV, solo resúmenes.
- **El código calcula**: todo lo calculable lo hace código determinista (Polars y plantillas ya preparadas).
  Una cifra que llega al usuario sale siempre de un cálculo sobre los datos reales, no de la aritmética del modelo.

Además de responder, el agente gestiona un **tablero** (qué gráficos se muestran, su tamaño y su posición) donde
respalda sus conclusiones con gráficos calculados a partir del CSV.

**Índice:** [Fases](#fases) · [Modelo y precisión](#modelo-y-precisión-actual) · [Herramientas por fase](#herramientas-del-agente-por-fase) ·
[Gráficos](#herramientas-de-gráficos) · [Mini lenguaje de fórmulas](#mini-lenguaje-de-fórmulas) ·
[Análisis del muestreo](#análisis-del-muestreo-fase-4) · [Predicciones](#predicciones-fase-5) ·
[Instalación y uso](#instalación-y-uso) · [Estructura](#estructura)


---

## Fases

| Fase | Objetivo | Estado |
|---|---|---|
| 1 | Interpretar un fichero de datos, conversar sobre él con datos extraídos del CSV, crear y gestionar gráficos y el tablero | ✅ Funciona |
| 2 | Edición y limpieza del CSV (columnas redundantes, separadores mezclados, tipos, codificaciones, duplicados…), siempre sobre una copia | ✅ Funciona |
| 3 | Cálculos directos y columnas calculadas con un mini lenguaje de fórmulas propio | ✅ Funciona desde el chat |
| 4 | Inferencia estadística sobre la muestra: normalidad, varianzas, medias, correlaciones, distribuciones… | ✅ Funciona desde el chat, con sus gráficos |
| 5 | Modelos predictivos, automáticos o elegidos por el usuario: regresión, GLM y series temporales | ✅ Funciona desde el chat |
| 6 | Análisis multi-paso de principio a fin, con respuestas fundamentadas y comprobables | ✅ Funciona desde el chat; falta la tarjeta para editar el plan antes de ejecutarlo (`docs/ESTUDIOS.md`) |

**Cómo funciona el agente por dentro** (qué herramienta sirve para qué, dónde se cambia cada cosa y con qué banco se
comprueba): `docs/AGENT.md`, en inglés. `docs/ROADMAP.md` tiene el detalle histórico (allí las fases 4 y 5 se llaman «etapa 7» y «etapa 8»).

---

## Modelo y precisión actual

### Modelo que se ejecuta

| | |
|---|---|
| Modelo | [**Qwen4-35B-A3B**](https://huggingface.co/Qwen/Qwen4-35B-A3B) (MoE: 35 B de parámetros totales, 3 B activos; licencia Apache-2.0) |
| Cuantización | **UD-Q4_K_XL** (Unsloth Dynamic), del repositorio GGUF [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) |
| Id en el servidor local | `qwen4-35b-a3b-ud-q4_k_xl` (así lo llama Strata; el nombre oficial es `Qwen4-35B-A3B`, no `qwen4_35B_A3B_Q4_XL`) |
| Motor de inferencia | Strata 0.2.29, API compatible con OpenAI en `http://127.0.0.1:8080/v1` |
| Contexto / razonamiento | 32K tokens, visión desactivada, razonamiento desactivado (`enable_thinking: false`) |
| Máquina | MacBook Pro, Apple M4 Pro, 24 GB de memoria unificada |
| Tiempo por petición | unos 2-3 s hasta decidir qué calcular y unos 5 s más para redactar la respuesta |

### Cómo se mide

Todas las pruebas usan bancos generados por **agentes sin contexto del motor** (no vieron el código ni las
conversaciones), con la respuesta esperada anotada. Se distingue siempre:

- **A ciegas**: primera pasada sobre un banco nuevo, sin tocar nada después de verlo. Es la cifra honesta.
- **Ajustado**: el mismo banco tras corregir el motor mirando sus fallos. Ya no cuenta como prueba independiente.

### Porcentaje de acierto actual (con Qwen4-35B-A3B UD-Q4_K_XL real)

**Fase 3, fórmulas y cálculos** (cada caso es una petición en lenguaje natural; se da por bueno si la columna o el
valor calculado coincide con el esperado, o si la decisión «no hace falta» / «faltan datos» es la correcta):

| Banco | Casos | A ciegas | Tras ajustar |
|---|---|---|---|
| Columnas, lote 1 | 40 | 31/40 (77,5 %) | 39/40 |
| Columnas, lote 2 | 50 | 47/50 (94 %) | 49/50 |
| Columnas, lote 3 | 60 | 56/60 (93,3 %) | 59/60 |
| Columnas, lote 4 | 60 | 56/60 (93,3 %) | — |
| Columnas, lote 5 | 70 | 67/70 (95,7 %) | — |
| Columnas, lote 6 | 70 | 67/70 (95,7 %) | — |
| Columnas, lote 7 | 70 | 66/70 (94,3 %) | — |
| Cálculos puntuales, lote 1 | 55 | 52/55 (94,5 %) | — |
| Cálculos puntuales, lote 2 | 66 | 64/66 (97 %) | — |
| Mixto 1 (columnas + cálculos + imposibles) | 60 | 58/60 (96,7 %) | — |
| Mixto 2 | 60 | 58/60 (96,7 %) | — |
| Mixto 3 | 60 | 58/60 (96,7 %) | — |
| Mixto 4 | 60 | 56/60 (93,3 %) | 58/60 con autocomprobación (re-medido, ya no ciego) |
| Mixto 5 | 60 | 54/60 (90 %) | 56/60 con autocomprobación |
| Mixto 6 | 60 | 58/60 (96,7 %) | 56/60 con autocomprobación |
| Mixto 7 | 60 | 56/60 (93,3 %) | 57/60 con autocomprobación |
| Mixto 8 | 60 | 56/60 (93,3 %) | 57/60 con autocomprobación |
| **Total a ciegas** | **1021** | **960/1021 (94,0 %)** | |

- Sin el lote 1 (primer prototipo): **929/981 (94,7 %)**. Las rondas con columnas y cálculos mezclados están en
  90–97 %: la cifra se ha estabilizado en torno al **95 %**.
- Lotes 1-3 tras ajustar: 147/150 (98 %), pero ya no son ciegos.
- La autocomprobación (el modelo ve 5 filas o el valor y confirma o corrige) sube el mixto 4 de 56 a 58 de 60, pero
  casi duplica el tiempo (mediana de 12 a 20 s).
- Los fallos son de comprensión de la petición, no de cálculo: «largo **por** nº de intentos» leído como división,
  `daily_riders` tomado por conductores, una resta escrita al revés.
- Esta tabla es del agente de fórmulas anterior (`formula_agent.py`, dos llamadas). El chat actual calcula en su propia
  llamada; sus cifras están más abajo.

**Fase 2, limpieza** (aquí se mide el motor determinista aprobando todos sus arreglos, sin Qwen; el criterio del
modelo al aprobar o descartar aún no está medido por separado). ✔ bien, ◐ parcial o solo aviso, ✘ no detectado,
⚠ dañino (estropea datos correctos):

| Banco | Casos | Medida | ✔ | ◐ | ✘ | ⚠ |
|---|---|---|---|---|---|---|
| Ciego lote 1 (20 CSV) | 71 | a ciegas | 23 | 15 | 23 | 10 |
| | | tras ajustar | 62 | 8 | 1 | 0 |
| Ciego lote 2 (20 CSV) | 101 | a ciegas | 48 | 16 | 22 | 15 |
| | | tras ajustar | 60 | 25 | 16 | 0 |
| Ciego lote 3 (20 CSV) | 97 | **a ciegas** | **54** | **29** | **12** | **2** |

- El lote 3 es la medida honesta más reciente: 54 bien y 29 parciales de 97, con 2 casos dañinos. Respeta 16 de sus
  18 trampas (valores que parecen errores y no lo son: «NA» de Namibia, «<0.05», códigos con cero inicial…).
- Lo que más falla: unidades indicadas en otra columna, MWh mezclado con kWh, códigos postales sin cero en columnas de
  texto, incoherencias entre columnas y subtotales intercalados.
- Banco propio inicial (`examples/sucios/`, 12 CSV, 31 errores): 31/31 detectados (no es ciego).
- Coste: mediana de 0,08 s de código por fichero; Qwen hace una sola llamada (~135 tokens de entrada) y ninguna si
  no hay nada que arreglar.

**El agente entero en el chat** (14-dic-2026, fases 1, 3, 4, 5 y 6; cómo se mide cada cosa, en `docs/AGENT.md`):

| Banco | Medida | Resultado | Tiempo |
|---|---|---|---|
| Elegir test y columnas, StatQA `test` (300 preguntas nuevas en inglés) | **a ciegas** | **288/300 (96,0 %)**; la versión de esa mañana, 276/300 | 1,9 s por decisión |
| Lo mismo, 600 preguntas anteriores, con la versión de esa mañana | **a ciegas** | 91,0 % | 1,8 s |
| Las 300 primeras de esas, contra el agente original | **a ciegas** | 89,3 % (el original, 52,3 %) | 2,0 s (el original, 6,2 s) |
| Elegir test, StatQA `dev` (300) | ajustado | 96,0 % (antes del cambio, 43,7 %) | 1,8 s (antes, 5,2 s) |
| Fórmulas, cálculos e imposibles: mixto 1 a 4 (240) | **a ciegas** | **227/240 (94,6 %)**; la versión de esa mañana, 222/240 | 5,3 s por decisión |
| Los mismos, tras enseñarle tres funciones que no conocía | ajustado | 232/240 (96,7 %) | 5,0 s |
| Fórmulas: lotes 1 a 3 (150) | **a ciegas** | **138/150 (92,0 %)** | 4,7 s |
| Fórmulas: mixto 6, 7 y 8 (180) | ajustado | 174/180 (96,7 %); a ciegas fueron 153/180 | 4,9 s |
| Fórmulas: mixto 5 y cálculos 2 (126) | ajustado | 122/126 (96,8 %) | 4,2 s |
| Preguntas de todo tipo en español (120) | ajustado | 118/120 (98,3 %) | 3,3 s por decisión, 7,0 s por respuesta |
| Conversaciones encadenadas (32 turnos) | ajustado | 32/32 | 8,1 s por turno |
| Conclusiones de 28 estudios, contra una referencia escrita (versión de esa mañana) | ajustado | 61 % de los puntos (el original, 49 %) | 13 s (el original, 49 s) |

- El agente anterior de fórmulas, de dos llamadas, sacó 230/240 a ciegas en mixto 1 a 4 y 170/180 en mixto 6 a 8, pero
  tardaba unos 20 s por caso y no estaba conectado al chat.
- De los 12 fallos de los lotes 1 a 3, seis eran no redondear a los decimales pedidos; ya se hace por código. No se han
  vuelto a medir.
- El corrector de StatQA cuenta como buena la columna de texto convertida a número («Weight» y `Weight_num`); antes no lo
  hacía, y por eso las 600 preguntas figuraban con un 88,2 %. Las filas de las 300 primeras y de `dev` son de antes.
- Las conclusiones se mueven entre 60 y 66 % de una pasada a otra con el mismo agente.

### Tests automáticos

`uv run pytest`: **717 tests** (14-dic-2026). Incluyen fórmulas, limpieza de los tres bancos ciegos, los motores de
tests y modelos contra valores de referencia, el agente con un servidor simulado, el tablero y las specs. No llaman al
modelo real.

---

## Herramientas del agente por fase

El modelo no ejecuta nada por su cuenta: devuelve JSON con un esquema cerrado (los nombres de columna van como
`enum` del dataset real) y el código lo valida y lo ejecuta. Si algo falla, el error exacto vuelve al modelo y solo
se reintenta lo fallido.

### Fase 1: conversación, gráficos y tablero

| Herramienta | Qué hace | Parámetros | Estado |
|---|---|---|---|
| Perfil del CSV (`profile.py`) | Detecta separador, decimal y codificación; da al modelo un resumen de presupuesto fijo (~1.700 tokens; con >500.000 filas las categorías se estiman sobre una muestra) | — (automático) | ✅ |
| `charts` (`template.py`) | Crea de 0 a 4 gráficos nuevos por turno | ver [Herramientas de gráficos](#herramientas-de-gráficos) | ✅ |
| `queries` (`queries.py`) | Resúmenes calculados sobre **todos** los datos; nunca devuelven filas | tabla siguiente | ✅ |
| `actions` (`board.py`) | Gestiona lo que ya está en pantalla | tabla siguiente | ✅ |
| `answer` | Si es `true`, el modelo redacta una respuesta con los resultados ya calculados (1-4 frases; el código comprueba cada cifra) | `answer: bool` | ✅ |
| `missing` | Declara qué columna o magnitud pide la pregunta y no existe; el agente lo dice en vez de sustituirlo | texto ≤160 car. | ✅ |
| Propuestas | Dos peticiones de ejemplo pensadas para el CSV cargado | — | ✅ |

**`queries`** (máximo 4 por turno, ~5.200 caracteres de presupuesto por turno):

| `op` | Devuelve | Parámetros |
|---|---|---|
| `describe` | n, nulos, media, desv., mín., cuartiles, mediana, máx., asimetría (numéricas); distintos y top 3 (texto) | `col` (opcional: sin ella, hasta 12 numéricas) |
| `top` | Valores más frecuentes con su % (se convierte en gráfico) | `col`, `n` (1-15) |
| `agg` | Agregación por grupo, mayores primero (se convierte en gráfico) | `by`, `col`, `agg`, `n` |
| `corr` | Matriz de Pearson, o todas las columnas ordenadas por su relación con una | `cols` (hasta 8 numéricas) o `col` |
| `missing` | Nulos por columna (el programa dibuja el gráfico) | — |
| `unique` | Valores distintos por columna (el programa dibuja el gráfico) | — |
| `quantiles` | p1, p5, p10, p25, p50, p75, p90, p95, p99 | `col` |
| `calc` | Una cifra con una fórmula | `name`, `formula` |
| `sample` | Hasta 5 filas de muestra | `n` |
| `quality` | Revisión de calidad del CSV en texto (tipos, erratas, duplicados, atípicos) | — |

**`actions`** (máximo 6 por turno; los ids solo pueden ser los de gráficos existentes):

| `op` | Efecto | Parámetros |
|---|---|---|
| `size` | Cambia el tamaño | `id`, `size` ∈ `s m a w t l g f xl` |
| `move` | Cambia la posición | `id`, `to` (1-30) |
| `remove` | Quita un gráfico (si está fijado, no) | `id` |
| `pin` / `unpin` | Fija / desfija (un fijado va primero y «Limpiar» no lo borra) | `id` |
| `focus` / `unfocus` | Pantalla completa / volver | `id` |
| `layout` | Cambia la vista | `layout` ∈ `grid`, `tabs` |
| `reset` | Vuelve a tamaños automáticos | — |
| `clear` | Limpia el tablero (conserva los fijados) | — |

**Tamaños del tablero** (rejilla de 6 × 2 celdas, máximo 6 gráficos, siempre llena y sin scroll):

| Clave | Nombre | Celdas (ancho × alto) |
|---|---|---|
| `s` | pequeño | 2 × 1 |
| `m` | mediano | 3 × 1 |
| `a` | amplio | 4 × 1 |
| `w` | ancho completo | 6 × 1 |
| `t` | alto | 2 × 2 |
| `l` | grande | 3 × 2 |
| `g` | muy grande | 4 × 2 |
| `f` | todo el tablero | 6 × 2 |
| `xl` | pantalla completa (aparte de la rejilla) | — |

### Fase 2: limpieza del CSV

El código detecta los problemas y propone arreglos concretos con ejemplos («1.234,50 €» → 1234.5, «Barcleona» →
«Barcelona», −999 → vacío, filas duplicadas indicando de qué fila son copia). El modelo solo **aprueba o descarta**
(`[LIMPIEZA]`, `{"approve": [...], "message": "..."}`); no puede inventar cambios. Lo aprobado se escribe en
`nombre.limpio.csv` y el original no se toca. Lo dudoso (atípicos, valores que podrían ser reales) solo se avisa. Si
no hay nada que arreglar, no se llama al modelo.

| Tipo de arreglo | Qué corrige | Estado |
|---|---|---|
| `header` | Título encima de la cabecera; cabecera con espacios | ✅ |
| `drop_rows` | Filas de totales / subtotales | ✅ |
| `rename` | Nombres de columna problemáticos | ✅ |
| `encoding` | Mojibake y codificación | ✅ |
| `strip` | Espacios al principio, al final, dobles o no separables | ✅ |
| `nulls` | «NULL», «NaN», «N/D»… escritos como texto | ✅ |
| `unify` | Variantes de una misma categoría (Norte / norte) | ✅ |
| `typo` | Erratas en categorías | ✅ |
| `bool` | Sí/No, S/N, true/false mezclados | ✅ |
| `number` | Texto a número (moneda, %, coma decimal, unidades, decimales mezclados) | ✅ |
| `date` | Fechas en formatos mezclados (incl. formato US) | ✅ |
| `duration` | Duraciones escritas como texto | ✅ |
| `pad` | Ceros a la izquierda (códigos postales) | ✅ |
| `sentinel` | Valores centinela (−999, 9999) a vacío | ✅ |
| `thousands` | Punto de miles leído como decimal | ✅ |
| `scale` | Columna en otra escala o unidad | ✅ |
| `dedupe` | Filas duplicadas (indica de cuál son copia) | ✅ |
| `drop` | Columnas vacías, constantes, duplicadas o redundantes | ✅ |

### Fase 3: fórmulas y cálculos

| Clave del plan | Cuándo | Resultado | Estado |
|---|---|---|---|
| `columns` | La petición necesita un valor por fila que no existe pero se calcula con otras columnas | Columna nueva con historial, usable en el mismo mensaje por gráficos, tests y modelos | ✅ |
| `queries` con `op: calc` | La respuesta es uno o pocos números sueltos («¿qué % de envíos llegó tarde?») | Una cifra por consulta `{name, formula}` | ✅ |
| `missing` | Falta un dato que el usuario no ha dado (no se inventan supuestos) | Mensaje explicativo | ✅ |

El código rechaza una fórmula con una constante que nadie ha dado. Funciones auxiliares: `preview(df, op)` y `replay(df, ops)`
(rehacer / deshacer sobre el CSV limpio). Detalle del lenguaje en la sección siguiente.

### Fase 4: análisis del muestreo

Ver [su sección](#análisis-del-muestreo-fase-4). El modelo escribe en `stats` el objetivo (comparar, relacionar,
normalidad…) y las columnas; `protocol/plan.py` elige el test con los datos delante. Si el usuario nombra un test, se usa ese.

### Fase 5: predicciones

Ver [su sección](#predicciones-fase-5).

---

## Herramientas de gráficos

El modelo rellena una **plantilla plana** y el código la expande a la spec completa (`spec.py`), la valida con
pydantic y la dibuja con ECharts (local, Apache-2.0) con animación de entrada.

### Gráficos aceptados

| `type` | Para qué | `x` | `y` | Reglas |
|---|---|---|---|---|
| `bar` | Comparar categorías | categoría o fecha | 1 o varias numéricas (o `agg: count`) | `horizontal`, `stacked`; con `limit` hace top-N |
| `line` | Evolución en el tiempo | fecha (con `bucket`) o categoría | 1 o varias numéricas | `smooth`, `stacked` |
| `area` | Evolución acumulada | fecha o categoría | 1 o varias numéricas | `smooth`, `stacked` |
| `scatter` | Relación entre dos numéricas | numérica | exactamente 1 numérica | `size` opcional (burbujas); muestreo con `max_points` |
| `pie` | Reparto (≤ 7 porciones) | nombre de la porción | exactamente 1 numérica (o `count`) | `donut`; no admite `group`; ordena por `-y` |
| `histogram` | Distribución de una variable | numérica | no se usa | `bins` (5-60); el recuento lo calcula el código |

Además, **vistas de propiedades del dataset** (las genera el programa a partir de `missing` / `unique`, nunca el
modelo): gráfico de barras con nulos o valores distintos por columna (`view: nulos | distintos`).

### Parámetros de la plantilla

| Parámetro | Valores | Notas |
|---|---|---|
| `type` | `bar line area scatter pie histogram` | obligatorio |
| `title` | texto ≤ 40 car., en el idioma del chat | obligatorio |
| `x` | columna | obligatorio |
| `y` | columna numérica | |
| `group` | columna categórica | una serie por valor; no se mezcla con varias `y` |
| `size` | columna numérica | solo `scatter` |
| `agg` | `sum mean median count min max` | si hay varias filas por categoría y no se indica, el código agrega solo |
| `bucket` | `day week month quarter year` | para `x` de tipo fecha |
| `sort` | `x -x y -y` | `-` = descendente |
| `limit` | 1-50 | top-N; con >30 categorías de texto en bar/pie se limita a 30 |
| `bins` | 5-60 | solo `histogram` |
| `stacked` `horizontal` `donut` `smooth` | booleano | según el tipo |
| `panel` | `s m a w t l g f xl` | tamaño inicial en el tablero |
| `filters` | hasta 2 `{col, op, value}` con `op` ∈ `== != > >= < <= contains` | el valor se convierte al tipo de la columna |

### Spec completa (lo que usa el visor de un gráfico suelto)

```jsonc
{
  "type": "bar | line | area | scatter | pie | histogram",
  "title": "...", "subtitle": "...",
  "source":    { "path": "data/ventas.csv", "delimiter": ";", "decimal": ",", "encoding": "utf8" },
  "encoding":  { "x": "region", "y": "importe" /* o [..] */, "group": "producto", "size": null },
  "transform": { "filters": [{"column": "edad", "op": ">=", "value": 25}],
                 "time_bucket": "month", "aggregate": "sum", "sort": "-y", "limit": 10,
                 "bins": 20, "max_points": 5000 },
  "style":     { "theme": "dark", "palette": null, "orientation": "vertical", "stacked": false,
                 "smooth": false, "donut": false, "show_labels": false, "show_legend": null,
                 "x_label": null, "y_label": null },
  "animation": { "enabled": true, "duration_ms": 650, "stagger_ms": 55, "max_total_ms": 1400,
                 "easing": "auto", "pie_effect": "sweep | pop" }
}
```

Solo `type`, `source.path` y `encoding` son obligatorios. Las claves desconocidas son un error explícito.
Los filtros de la spec completa admiten además `in` y `not_in`.

---

## Mini lenguaje de fórmulas

Lo escribe el modelo como **texto**; `formulas.py` lo lee con un parser propio, lo valida contra las columnas reales
y lo traduce a expresiones de Polars. **No hay `eval`**, ni nombres de Python, ni acceso a atributos: lo que no está
en la gramática es un error de sintaxis. Una columna inexistente se rechaza con sugerencia («¿quisiste decir
«región»?», también por tildes y mayúsculas); nunca se inventa.

### Sintaxis

| Elemento | Forma | Ejemplos |
|---|---|---|
| Números | punto decimal | `1.5`, `100` |
| Texto | entre comillas dobles o simples | `"mayor"` |
| Vacío | `nulo` | `si(x > 0, x, nulo)` |
| Columnas | nombre simple, o entre corchetes si tiene espacios o tildes | `ventas`, `[Precio unitario]` |
| Aritmética | `+ - * /` y paréntesis (valen también `× · ÷ −`) | `(ventas - coste) / ventas * 100` |
| Comparación | `= != < <= > >=` (valen `== <> ≠ ≤ ≥`) | `edad >= 65` |
| Lógica | `y`, `o`, `no` | `region = "Norte" y importe > 100` |
| Argumentos | separados por `,` o `;` | `redondear(x; 2)` |

Precedencia, de menor a mayor: `o` → `y` → `no` → comparación → `+ -` → `* /` → signo menos. Máximo 500
caracteres y 40 niveles de anidamiento.

### Tipos y reglas

- Cada expresión tiene un tipo: **número**, **texto**, **fecha**, **sí/no**, **hora** o **nulo**. Operar con un tipo
  incompatible (restar texto, sumar fechas) es un error con mensaje en español.
- **Dividir entre 0** da vacío y cuenta como **error** en la vista previa (no como nulo).
- Un **dato vacío en una cuenta** deja la fila vacía. En condiciones con `y`/`o`, el vacío cuenta como falso
  (lógica de Kleene); para dar vacío cuando falta un dato, `si(vacio(a) o vacio(b), nulo, …)`.
- `si(cond, a, b)` con condición vacía da vacío.
- Las **fechas** se comparan con texto fijo `"AAAA-MM-DD"`; `fecha − fecha` da días y `fecha + n` suma días.
- **Un argumento = toda la columna; varios = por fila.** `suma(x)` es el total (el mismo valor en todas las filas);
  `suma(a, b, c)` suma por fila ignorando vacíos, como una hoja de cálculo. Igual con `media`, `minimo` y `maximo`.

### Funciones

| Grupo | Función | Qué hace |
|---|---|---|
| Agregados | `suma(x)` · `media(x)` · `minimo(x)` · `maximo(x)` | Total / media / mín. / máx. de la columna |
| | `suma(a,b,…)` · `media(a,b,…)` · `minimo(a,b,…)` · `maximo(a,b,…)` | Lo mismo por fila (mín. y máx. propagan vacíos) |
| | `contar()` · `contar(x)` | Filas / filas con `x` no vacío |
| | `contar_si(cond)` | Filas que cumplen la condición |
| | `suma_si(x, cond)` · `media_si(x, cond)` | Total / media de `x` en las filas que cumplen |
| Números | `redondear(x[, n])` | Redondea a `n` decimales (0 si se omite) |
| | `entero(x)` | Parte entera hacia abajo |
| | `abs(x)` | Valor absoluto |
| Fechas | `año(f)` · `mes(f)` · `dia(f)` · `trimestre(f)` | Partes de la fecha |
| | `año_mes(f)` | Texto `"AAAA-MM"` (para agrupar por mes) |
| | `dia_semana(f)` · `nombre_mes(f)` | `"lunes"…"domingo"` · `"enero"…"diciembre"` |
| | `dias_entre(a, b)` · `meses_entre(a, b)` · `años_entre(a, b)` | Días / meses / años cumplidos de `a` a `b` (la fecha anterior va primero) |
| | `sumar_dias(f, n)` · `f + n` | Fecha `n` días después |
| Horas | `minutos(h)` | Minutos desde medianoche de una hora `"HH:MM"` |
| | `minutos_entre(a, b)` | Duración entre dos horas (cruza la medianoche si retrocede más de 12 h) |
| | `hora_texto(m)` | Minutos → `"HH:MM"` (módulo 24 h) |
| | `h_mm(minutos)` · `mm_ss(segundos)` | Duración como `"H:MM"` / `"MM:SS"` |
| Condicionales | `si(cond, a, b)` | `a` si se cumple, `b` si no; se puede anidar |
| | `vacio(x)` | Sí/no: `x` está vacío (o dio error) |
| | `si_vacio(x, v)` | `x`, o `v` donde `x` está vacío |
| Texto | `unir(a, b, …)` | Junta textos o números en un texto |
| | `contiene(t, "trozo")` | Sí/no, sin distinguir mayúsculas |
| Secuencia | `acumulado(x)` | Suma acumulada en el orden de las filas |
| | `anterior(x)` | Valor de la fila anterior (variación = `x - anterior(x)`) |

Alias aceptados: `anio`, `día`, `min`, `max`, `truncar`, `concatenar`, `absoluto`, `vacío`, `sumar_días`…

### Ejemplos

```text
ventas - coste                                    margen por fila
ventas / suma(ventas) * 100                       % sobre el total
margen - media(margen)                            desviación respecto a la media
si(edad >= 65, "mayor", "adulto")                 etiqueta
dias_entre(fecha_pedido, fecha_envio)             plazo de entrega
año_mes(fecha)                                    para agrupar por mes
contar_si(llegada_tarde = "sí") / contar() * 100  cálculo puntual: % de envíos tardíos
hora_texto(minutos(inicio) + duracion_min)        hora de fin
```

### Flujo de uso

```python
op = FormulaOp("margen", "ventas - coste")
pv = preview(df, op)        # 5 filas de ejemplo, errores, vacíos, mín/máx/media, avisos
if pv["ok"]:
    df = op.apply(df)       # op.to_dict() va al historial de cambios del CSV
calculate(df, "suma(ventas)", "Total")   # cálculo puntual -> un valor + resumen
replay(df_limpio, ops)      # deshacer = replay sin la última operación
```

---

## Análisis del muestreo (fase 4)

> ✅ Motor en `data_board/stats/`, con pruebas contra R y de calibración, conectado al chat, al tablero y al histórico.

El agente traduce el objetivo que pide el modelo a una petición del motor (`protocol/plan.py`); el código la calcula con
`stats.ejecutar(df, petición)` y devuelve un `ResultadoTest`. Motor: Python (scipy, statsmodels); el campo `motor` de
cada test permite pasarlo a R en la fase 5.

```python
import data_board.stats as S

r = S.ejecutar(ds.df, {"test": "t_welch", "col": "precio", "grupo": "tienda"}, familia=familia_del_chat)
r.estado        # ok | no_aplica | error (nunca lanza)
r.texto         # cifras ya formateadas para la tarjeta y para Qwen
r.conclusion    # frase de respaldo generada por código
r.tablas        # datos para los gráficos
r.to_dict()     # JSON para guardar en el espacio de trabajo
```

Auxiliares: `S.esquema(columnas)` (esquema del bloque `[STATS]` con enums cerrados), `S.para_qwen()` (catálogo compacto
para el prompt), `S.Familia()` (una por CSV y conversación; aplica Benjamini-Hochberg a todos sus tests; aún solo en
memoria) y `S.verificar(texto, resultados)` (comprueba que toda cifra del texto sale de los resultados).

Principios acordados:

- **El código calcula cada test; el modelo solo elige cuál pedir y redacta con cifras ya calculadas.** El modelo no
  interpreta imágenes: las conclusiones salen de números.
- Cada resultado lleva `n`, nombre del test, estadístico, p-valor, tamaño del efecto, IC y comprobación de supuestos.
- Bootstrap y permutación como método transversal; contrastes con `valor_h0` y `alternativa`; sin «potencia observada».
- **Tarjeta de cifras**: leyenda en la esquina de cualquier gráfico con cifras relevantes.
- **Gráficos asociados**: catálogo cerrado por test, ordenado por importancia (en la columna «Gráficos», 1 =
  principal); si no caben en el tablero se descartan primero los menos importantes.
- **Histórico en pestañas**: pila de gráficos que el agente no organiza, guardada con el chat de cada CSV.

### Descripción

| Test (`test`) | Pregunta | Obligatorios | Opcionales | Mínimo | Gráficos (1 = principal) |
| --- | --- | --- | --- | --- | --- |
| `describir` · Descripción + IC + atípicos | ¿Cómo es esta variable? | `col` | — | n ≥ 3; IC de la media con n ≥ 10 | 1. Histograma con media, mediana e IC · 2. Caja con atípicos marcados · 3. Tabla de atípicos (top 20) |

### Normalidad y ajuste de distribuciones

| Test (`test`) | Pregunta | Obligatorios | Opcionales | Mínimo | Gráficos (1 = principal) |
| --- | --- | --- | --- | --- | --- |
| `shapiro` · Shapiro-Wilk | ¿Es normal? | `col` | `alfa` | 3 ≤ n; muestra de 5000 si hay más | 1. Histograma con curva normal ajustada · 2. QQ con banda de confianza · 3. ECDF frente a la normal |
| `anderson` · Anderson-Darling (normal) | ¿Es normal? (sensible a colas) | `col` | `alfa` | n ≥ 8 | 1. Histograma con curva normal ajustada · 2. QQ con banda de confianza · 3. ECDF frente a la normal |
| `qq` · QQ (R² y banda) | ¿Dónde se aparta de la distribución? | `col` | `distribucion` | n ≥ 8; dibuja como mucho 2000 puntos | 1. QQ con banda de confianza · 2. Residuos del QQ |
| `ajuste` · Ajuste de distribuciones (AIC) + ajuste absoluto | ¿Qué distribución describe mejor los datos, y ajusta de verdad? | `col` | `alfa` | n ≥ 30 | 1. Histograma con las mejores curvas · 2. Tabla AIC, ΔAIC y ajuste absoluto · 3. QQ con banda de confianza · 4. ECDF frente a la mejor distribución |
| `bondad_ajuste` · Bondad de ajuste absoluta (Cramér-von Mises, Anderson-Darling) | ¿Sigue esta distribución concreta? | `col` | `distribucion`, `alfa` | n ≥ 30 | 1. QQ con banda de confianza · 2. Histograma con las mejores curvas |

### Varianzas

| Test (`test`) | Pregunta | Obligatorios | Opcionales | Mínimo | Gráficos (1 = principal) |
| --- | --- | --- | --- | --- | --- |
| `levene` · Levene (mediana, Brown-Forsythe) | ¿Varianzas iguales? | `col`, `grupo` | `alfa` | 2 a 30 grupos, n ≥ 3 por grupo | 1. Cajas por grupo · 2. Desviación típica por grupo con IC |
| `fligner` · Fligner-Killeen | ¿Varianzas iguales? (robusto a asimetría y empates) | `col`, `grupo` | `alfa` | igual que Levene | 1. Cajas por grupo · 2. Desviación típica por grupo con IC |

### Comparación de grupos independientes

| Test (`test`) | Pregunta | Obligatorios | Opcionales | Mínimo | Gráficos (1 = principal) |
| --- | --- | --- | --- | --- | --- |
| `t_welch` · t de Welch (Student si varianzas_iguales) | ¿Difieren dos medias? | `col`, `grupo` | `alternativa`, `alfa`, `varianzas_iguales` | 2 grupos, n ≥ 2 por grupo | 1. Medias por grupo con IC · 2. Cajas por grupo · 3. Densidades superpuestas · 4. Diferencia de medias con IC |
| `anova` · ANOVA de un factor (Welch si Levene falla) + post hoc | ¿Difieren varias medias? | `col`, `grupo` | `alfa` | 3 a 30 grupos, n ≥ 3 por grupo | 1. Medias por grupo con IC · 2. Cajas por grupo · 3. Matriz de pares post hoc (p ajustado) · 4. Residuos frente a ajustados |
| `mann_whitney` · Mann-Whitney U | ¿Una distribución tiende a ser mayor? | `col`, `grupo` | `alternativa`, `alfa` | 2 grupos, n ≥ 3 por grupo | 1. Cajas por grupo · 2. Medianas con IC · 3. ECDF por grupo |
| `kruskal` · Kruskal-Wallis + Dunn (Holm) | ¿Difieren 3 o más grupos (sin normalidad)? | `col`, `grupo` | `alfa` | 3 a 30 grupos, n ≥ 3 por grupo | 1. Cajas por grupo · 2. Medianas con IC · 3. Matriz de pares post hoc (p ajustado) · 4. ECDF por grupo |
| `ks2` · Kolmogorov-Smirnov de dos muestras | ¿Tienen la misma distribución? | `col`, `grupo` | `alfa` | 2 grupos, n ≥ 3 por grupo | 1. ECDF por grupo · 2. Cajas por grupo |
| `permutacion` · Permutación (diferencia de medias) | ¿Difieren dos medias? (sin supuestos) | `col`, `grupo` | `alternativa`, `alfa` | 2 grupos, n ≥ 2 por grupo | 1. Medias por grupo con IC · 2. Cajas por grupo |

### Datos pareados y medidas repetidas

| Test (`test`) | Pregunta | Obligatorios | Opcionales | Mínimo | Gráficos (1 = principal) |
| --- | --- | --- | --- | --- | --- |
| `t_pareada` · t pareada | ¿Cambia la media entre dos mediciones del mismo sujeto? | — | `alternativa`, `alfa`, `col`, `col2`, `grupo`, `sujeto` | n ≥ 3 pares completos; col + col2, o col + grupo + sujeto | 1. Líneas por sujeto entre mediciones · 2. Histograma de las diferencias · 3. Bland-Altman (diferencia frente a media) |
| `wilcoxon_pareado` · Wilcoxon de rangos con signo | ¿Cambia, sin suponer normalidad? | — | `alternativa`, `alfa`, `col`, `col2`, `grupo`, `sujeto` | n ≥ 6 pares con diferencia distinta de 0 | 1. Líneas por sujeto entre mediciones · 2. Histograma de las diferencias · 3. Bland-Altman (diferencia frente a media) |
| `friedman` · Friedman + post hoc (Wilcoxon, Holm) | ¿Difieren 3 o más mediciones del mismo sujeto? | — | `cols`, `col`, `grupo`, `sujeto`, `alfa` | n ≥ 5 sujetos completos; cols, o col + grupo + sujeto | 1. Líneas por sujeto entre mediciones · 2. Medianas con IC · 3. Matriz de pares post hoc (p ajustado) |

### Contrastes de una muestra

| Test (`test`) | Pregunta | Obligatorios | Opcionales | Mínimo | Gráficos (1 = principal) |
| --- | --- | --- | --- | --- | --- |
| `t_una` · t de una muestra | ¿La media es igual a un valor? | `col` | `valor_h0`, `alternativa`, `alfa` | n ≥ 3 | 1. Histograma con media, mediana e IC · 2. Caja con atípicos marcados |
| `wilcoxon_una` · Wilcoxon de una muestra | ¿La mediana es igual a un valor? | `col` | `valor_h0`, `alternativa`, `alfa` | n ≥ 6 distintos del valor | 1. Histograma con media, mediana e IC · 2. Caja con atípicos marcados |
| `varianza_una` · Varianza contra σ₀² (χ²) | ¿La varianza es igual a un valor? | `col`, `valor_h0` | `alternativa`, `alfa` | n ≥ 3; muy sensible a la falta de normalidad | 1. Histograma con curva normal ajustada |
| `proporcion_una` · Proporción contra p₀ (binomial / z) | ¿La proporción es igual a un valor? | `col`, `valor_h0` | `exito`, `alternativa`, `alfa` | variable de 2 valores; binomial exacta si n·p₀ < 10 | 1. Proporción con IC y valor de H0 |

### Proporciones, asociación y correlación

| Test (`test`) | Pregunta | Obligatorios | Opcionales | Mínimo | Gráficos (1 = principal) |
| --- | --- | --- | --- | --- | --- |
| `proporciones` · Dos proporciones (z / Fisher, diferencia, OR, RR) | ¿Difiere una proporción entre dos grupos? | `col`, `grupo` | `exito`, `alternativa`, `alfa` | resultado de 2 valores y 2 grupos; Fisher si algún esperado < 5 | 1. Proporción por grupo con IC · 2. Odds ratio y riesgo relativo con IC (escala log) · 3. Barras apiladas al 100 % |
| `chi2` · χ² de independencia + V de Cramér | ¿Dos categorías están asociadas? | `col`, `col2` | `alfa` | esperados ≥ 5 en el 80 % de celdas; como mucho 30 × 30 | 1. Mapa de calor de residuos estandarizados · 2. Barras apiladas al 100 % · 3. Tabla de contingencia |
| `mantel_haenszel` · Mantel-Haenszel (OR común por estratos) | ¿Siguen asociadas dos variables de 2 valores dentro de cada nivel de una tercera? | `col`, `col2`, `grupo` | `alfa` | dos variables de 2 valores y de 1 a 30 estratos | 1. Odds ratio y riesgo relativo con IC (escala log) |
| `pearson` · Correlación de Pearson | ¿Van juntas linealmente? | `col`, `col2` | `alternativa`, `alfa` | n ≥ 10 pares | 1. Dispersión con recta y banda de IC |
| `spearman` · Correlación de Spearman | ¿Van juntas (relación monótona)? | `col`, `col2` | `alternativa`, `alfa` | n ≥ 10 pares | 1. Dispersión con recta y banda de IC · 2. Dispersión de rangos |
| `kendall` · Correlación de Kendall (τ-b) | ¿Van juntas? (muchos empates o pocos datos) | `col`, `col2` | `alternativa`, `alfa` | n ≥ 10 pares | 1. Dispersión con recta y banda de IC · 2. Dispersión de rangos |
| `parcial` · Correlación parcial | ¿Van juntas descontando el efecto de otras? | `col`, `col2`, `cols` | `alternativa`, `alfa` | n ≥ 10 + nº de controles; cols = columnas de control | 1. Dispersión con recta y banda de IC |
| `matriz_correlacion` · Matriz de correlaciones (Benjamini-Hochberg) | ¿Qué variables van juntas? | `cols` | `distribucion`, `alfa` | 3 a 20 columnas numéricas | 1. Matriz de correlación |

### Potencia y tamaño muestral

| Test (`test`) | Pregunta | Obligatorios | Opcionales | Mínimo | Gráficos (1 = principal) |
| --- | --- | --- | --- | --- | --- |
| `potencia` · Potencia y tamaño muestral | ¿Cuántos datos hacen falta? ¿Qué efecto mínimo se detecta con estos? | — | `referencia`, `efecto`, `potencia`, `grupos_k`, `col`, `grupo`, `alternativa`, `alfa` | t, t_pareada, anova, proporciones o correlacion | 1. Curva de potencia frente a n · 2. Efecto mínimo detectable frente a n |

### Series temporales

| Test (`test`) | Pregunta | Obligatorios | Opcionales | Mínimo | Gráficos (1 = principal) |
| --- | --- | --- | --- | --- | --- |
| `stl` · Descomposición STL | ¿Tendencia y estacionalidad? | `fecha`, `col` | `periodo` | frecuencia regular; ≥ 2 periodos completos | 1. Paneles serie, tendencia, estacional y resto · 2. Perfil estacional medio |
| `estacionariedad` · ADF + KPSS | ¿Es estacionaria? | `fecha`, `col` | `alfa` | n ≥ 20 | 1. Serie con media y desviación móviles · 2. Serie diferenciada |
| `autocorrelacion` · ACF / PACF + Ljung-Box | ¿Hay autocorrelación? | `fecha`, `col` | `retardos`, `alfa` | n ≥ 20 | 1. ACF con bandas de significación · 2. PACF con bandas · 3. p-valores de Ljung-Box por retardo |

### Parámetros de una petición al motor

| Parámetro | Qué es |
| --- | --- |
| `test` | id del test (enum del catálogo) |
| `col` | columna principal |
| `col2` | segunda columna (correlación, χ², pareados en formato ancho) |
| `grupo` | columna de grupos o de mediciones |
| `sujeto` | columna de sujeto (pareados en formato largo) |
| `cols` | lista de columnas (Friedman en formato ancho, matriz de correlación) |
| `fecha` | columna de fecha (series) |
| `valor_h0` | valor de la hipótesis nula (una muestra) |
| `alternativa` | bilateral (por defecto), mayor o menor |
| `alfa` | nivel de significación (0,05 por defecto) |
| `distribucion` | normal, lognormal, gamma, weibull, exponencial o t (QQ y bondad de ajuste); spearman en la matriz de correlación |
| `exito` | valor que cuenta como éxito en proporciones |
| `periodo` | periodo estacional (STL) |
| `retardos` | número de retardos de la ACF/PACF |
| `referencia` | potencia: t, t_pareada, anova, proporciones o correlacion |
| `efecto` | potencia: efecto supuesto (d, d_z, f, h o r) |
| `potencia` | potencia objetivo (0,8 por defecto) |
| `grupos_k` | potencia en ANOVA: número de grupos |
| `varianzas_iguales` | t de Student clásica en lugar de Welch |
| `pregunta` | la pregunta del usuario, para el histórico |
| `filtros` | solo una parte de las filas (lo resuelve `subset.py` antes de llamar al motor) |

La regresión, los GLM y ARIMA/ETS están en la fase 5. Fuera de ambas: modelos mixtos y muestreo complejo (encuestas con
diseño), candidatos a R.

---

## Predicciones (fase 5)

El modelo escribe qué columna predecir y el código elige el tipo, los predictores y lo valida con datos que no ha visto.
Todo se puede fijar a mano desde el chat. Detalle en `docs/MODELOS.md`.

| El usuario pide | Qué ocurre |
|---|---|
| «predice el precio», «¿qué influye en el precio?» | Tipo y predictores automáticos, validación, predicción e importancia |
| «¿cuánto costaría una casa de 120 m² de 1990?» | Predicción de ese caso, con su intervalo |
| «predice las ventas de Houston, 12 meses» | Serie temporal solo con esas filas (ARIMA, ETS o regresión dinámica) |
| «usa un ARIMA(1,1,1)», «quita la edad», «usa el logaritmo de hp» | Cambia solo eso del modelo ya ajustado |
| «compáralo con una gamma» | De 2 a 4 modelos con las mismas filas y la misma validación |

---

## Instalación y uso

Requiere [uv](https://docs.astral.sh/uv/) (única vía de entornos del proyecto).

```bash
uv sync                                             # crea .venv e instala lo de uv.lock
uv run data-board                                   # tablero con chat (necesita servidor LLM)
uv run data-board examples/data/ventas.csv          # idem, con el CSV ya cargado
uv run data-board examples/data/ventas.csv --mock   # modo demo: sin modelo, para probar la interfaz
uv run data-board --base-url http://localhost:1234/v1 --model qwen...   # otro servidor (LM Studio, Ollama…)
```

El modelo se configura en ⚙ (o con `--base-url` / `--model`, o las variables `DATA_BOARD_BASE_URL` y
`DATA_BOARD_MODEL`). Por defecto apunta a Strata (`http://127.0.0.1:8080/v1`, modelo
`qwen4-35b-a3b-ud-q4_k_xl`). Vale cualquier servidor con API OpenAI; con el modelo vacío se autodetecta el primero
que contenga «qwen». Los ajustes se guardan en `~/.data_board/settings.json`.

Arrancar y parar el servidor Strata:

```bash
~/LLM/strata/strata launch --family qwen4-35b-a3b --model ud-q4_k_xl --context 32k --vision off --mtp off --data-dir ~/LLM/strata/data --yes --no-tui
~/LLM/strata/strata launch --stop
```

### Tests y bancos

```bash
uv run pytest                                                  # tests automáticos, sin modelo
uv run python tests/banco_limpieza.py                          # banco de limpieza examples/sucios
uv run python tests/banco_agente/run_formulas.py --name x --bank mix5   # el agente entero con el modelo real
```

### Visor de un gráfico suelto

```bash
uv run data-board examples/01_barras_region.json           # abre el gráfico y recarga al guardar
uv run data-board mis_specs/mi_primera.json --check        # valida sin abrir ventana
uv run data-board examples/03_linea_mensual.json --export linea.html
uv run data-board --schema > chart_spec.schema.json
```

---

## Estructura

```
data_board/
  profile.py        Carga del CSV y perfil con presupuesto fijo para el prompt.
  queries.py        Consultas sobre todos los datos (describe, top, agg, corr, missing, unique, quantiles, sample, quality).
  checks.py         Detección de problemas de calidad.
  quality.py        Revisión de calidad en texto para el modelo.
  cleaning.py       Arreglos propuestos, aplicación y copia .limpio.csv.
  repair.py         Arreglos mecánicos de plantillas antes de reintentar con el modelo.
  facts.py          Línea «Cifras clave» por tabla, calculada por código.
  formulas.py       Mini lenguaje de fórmulas: parser, validador, evaluador, vista previa e historial.
  formula_agent.py  Versión anterior de las columnas calculadas; solo la usa tests/eval_formulas.py.
  agent.py          Petición -> gráficos validados y respuesta con datos.
  template.py       Plantillas de gráfico y acciones del tablero que puede pedir el modelo.
  board.py          Estado del tablero (gráficos, tamaños, orden, rejilla/pestañas).
  workspaces.py     Varios CSV, historial y chat guardados por fichero.
  llm.py, settings.py   Cliente HTTP para servidores tipo OpenAI y ajustes.
  spec.py           Esquema de la spec de un gráfico (pydantic).
  data.py, builder.py, pipeline.py   spec + datos -> opción ECharts animada.
  dashboard.py, app.py, web/          Ventana (pywebview) y frontend; ECharts local (Apache-2.0).
  mock.py           Modelo falso para probar la interfaz sin servidor.
  subset.py         Filtros compartidos por gráficos, tests, modelos y consultas.
  protocol/         Lo que se dice al modelo y cómo se traduce lo que contesta (ver docs/AGENT.md).
  stats/            Motor estadístico (scipy/statsmodels).
  modelos/          Motor de modelos predictivos.
  estudio/          Estudios de varios pasos e informe.
  historial.py      Histórico de resultados de cada CSV.
examples/
  ciegos/           3 bancos ciegos de limpieza (60 CSV, 269 casos) con manifest y puntuación.
  sucios/           Banco inicial de limpieza (12 CSV, 31 errores).
  formulas/         Bancos de fórmulas y cálculos (casos.json, CSV, resultados.json).
  data/, *.json     CSV y specs de ejemplo.
tests/              pytest y scripts de evaluación.
docs/               AGENT.md (el agente), MODELOS.md, ESTUDIOS.md y ROADMAP.md.
```

## Licencia

MIT.
