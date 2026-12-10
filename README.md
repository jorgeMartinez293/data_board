# Data board · Fase 1: visor de gráficos animados

Le das un JSON (la "spec") y abre una ventana con el gráfico animado.
Sin agentes ni LLM: núcleo determinista que más adelante rellenará Qwen.

## Instalación (con uv)

```bash
cd ~/proyectos/"data board"
uv sync          # crea .venv con Python 3.12 (.python-version) e instala lo de uv.lock
```

## Uso

```bash
uv run data-board                                   # tablero con chat (necesita servidor LLM)
uv run data-board examples/data/ventas.csv          # idem, con el CSV ya cargado
uv run data-board examples/data/ventas.csv --mock   # modo demo: sin modelo, para probar la interfaz
uv run data-board --base-url http://localhost:1234/v1 --model qwen...   # LM Studio, por ejemplo

uv run data-board examples/01_barras_region.json    # visor de UN gráfico (fase 1), recarga al guardar
uv run data-board mis_specs/mi_primera.json --check # valida sin abrir ventana
uv run data-board examples/03_linea_mensual.json --export linea.html
uv run data-board --schema > chart_spec.schema.json
uv run pytest
uv add <paquete>                                    # nuevas dependencias
```

## Tablero con chat (fase 2)

Abres un CSV, hablas con el modelo y sus gráficos van apareciendo en el tablero
(en cola, uno tras otro). Rejilla = varios a la vez; Pestañas = uno cada vez.
En cada tarjeta: ↻ repetir animación, ⤢ ampliar (Esc para volver), ✕ quitar.

El modelo se configura en ⚙ (o con `--base-url`/`--model`, o las variables
`DATA_BOARD_BASE_URL` y `DATA_BOARD_MODEL`). Por defecto apunta a Strata
(`http://127.0.0.1:8080/v1`, modelo `qwen4-35b-a3b-ud-q4_k_xl`, el de `~/LLM`).
Vale cualquier servidor con API OpenAI (Ollama `:11434/v1`, LM Studio `:1234/v1`).
Con el modelo vacío se autodetecta el primero que contenga «qwen».

Arrancar el servidor (lo mismo que hace `~/LLM/run.sh`) y pararlo:

```bash
~/LLM/strata/strata launch --family qwen4-35b-a3b --model ud-q4_k_xl --context 32k --vision off --mtp off --data-dir ~/LLM/strata/data --yes --no-tui
~/LLM/strata/strata launch --stop
``` Los ajustes se guardan en `~/.data_board/settings.json`.

Cada respuesta muestra el tiempo total, el del modelo, el de construir los
gráficos, los tokens y los tokens/s.

En la ventana: **R** repite la animación. Si editas el JSON o el CSV y guardas,
el gráfico se redibuja solo. Si el JSON es inválido verás el error en la ventana.

## Estructura

```
data_board/
  spec.py       Esquema del JSON (pydantic). El contrato.
  settings.py   Ajustes del servidor LLM (~/.data_board/settings.json).
  profile.py    Carga el CSV (autodetecta separador/decimal) y genera su perfil para el prompt.
  llm.py        Cliente HTTP para servidores tipo OpenAI, con salida estructurada y fallbacks.
  agent.py      Frase -> gráficos validados, con reintentos usando el error de validación.
  board.py      Estado del tablero (gráficos, orden, rejilla/pestañas).
  dashboard.py  Ventana del tablero: API Python <-> JS.
  mock.py       "Modelo" falso para probar la interfaz sin servidor.
  data.py       Carga (Polars) + filtros, agrupación por fecha, agregación, orden, top-N.
  builder.py    spec + tabla -> payload (opción ECharts + parámetros de animación).
  pipeline.py   Une las piezas; nunca lanza, devuelve {"error": ...}. Exporta HTML.
  app.py        Ventana pywebview + recarga en caliente.
  __main__.py   CLI.
  web/          index.html + dashboard.html/css/js, chart.js (capa fina), echarts.min.js (local, Apache-2.0).
examples/       8 specs de ejemplo + 1 con errores a propósito, y sus CSV.
tests/          pytest.
```

## La spec (resumen)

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

Solo `type`, `source.path` y `encoding` son obligatorios. El resto tiene valores por defecto.


## Control del tablero y CSV grandes (etapa 6)

El modelo puede gestionar lo que ya hay en pantalla con acciones: «agranda el de regiones», «quita el último»,
«fija este», «ponlo a pantalla completa», «pasa a pestañas». El tablero es una rejilla fija de 3 columnas × 2 filas (máximo 6 gráficos, sin scroll). Tamaños: `s` pequeño, `m` mitad,
`w` fila completa, `l` grande, `xl` pantalla completa; lo que no cabe se reduce solo. También puedes hacerlo a mano: ⇲ cambia el tamaño, ⚲ fija (va el primero y «Limpiar» no
lo borra), ⤢ pantalla completa.

Para ficheros enormes el modelo nunca ve filas. El perfil que viaja en el prompt tiene presupuesto fijo (~1.700 tokens
tenga 20 o 2.000 columnas; con >500.000 filas las categorías se estiman sobre una muestra) y el resto lo pide con
consultas que Polars calcula sobre todos los datos: `describe`, `top`, `agg`, `corr`, `missing`, `quantiles`, `sample`.
Ver `docs/ROADMAP.md` para las siguientes etapas.
