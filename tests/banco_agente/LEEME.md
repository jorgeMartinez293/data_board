# Banco de pruebas del agente (datos reales, etiquetas por código)

Objetivo: medir y pulir el agente (Qwen vía Strata) con casos reales etiquetados de antemano, y comparar modelos,
niveles de esfuerzo/razonamiento, descripciones del catálogo o fine-tuning. Ninguna etiqueta sale de Qwen.

## 1. StatQA (principal): ¿elige el cálculo correcto?
StatQA (NeurIPS 2024, GPL-3.0) trae ~24 000 preguntas sobre 78 datasets reales (Kaggle y Rdatasets). Cada una lleva
las columnas relevantes y los métodos estadísticamente **aplicables** (calculados con sus supuestos).
`statqa_importar.py` lo traduce a nuestro catálogo (`tests_ok`, `tests_ok_laxo`, `familia`, `cobertura`) y reparte
**por dataset**: train (42 de Rdatasets), dev (12 de Kaggle), test (24 de Kaggle, sellado).
`correr_statqa.py` lanza solo [PLAN] y puntúa tarea, test y columnas; reanuda si se corta; informe comparable.
Qué falta en el catálogo se ve en la columna `cobertura` (p. ej. comparar la varianza de DOS columnas, correlación
parcial, Mantel-Haenszel, Kendall, Fisher).

## 2. Casos propios sobre 66 datasets reales (`descargar.py`, `generar.py`, `limpieza.py`)
`casos/casos.jsonl`: 268 casos (test, modelo, serie, consulta, gráfico, objetivo de estudio, limpieza con verdad = CSV
original). Las cifras esperadas se calculan con scipy/statsmodels/polars y se contrastan con el motor; si no
coinciden, el caso se descarta (`casos/descartados.json`). Aún sin runner propio (pendiente).

## 3. Conclusiones de referencia (`rutas.py`, `evidencia.py`)
28 preguntas de análisis sobre datos reales: la ruta de herramientas que usé yo, la evidencia que ve Qwen en el
[ANALISIS] (`conclusiones/evidencia/`), mi conclusión de referencia y una rúbrica con pesos (`conclusiones/referencias.json`;
107 puntos, la mitad con regex automática y el resto «a juzgar»). `correr_conclusiones.py` tiene dos modos para separar
el origen del fallo: `completo` (Qwen elige herramientas y redacta) y `evidencia` (recibe mi evidencia y solo redacta).
`--hoja <nombre>` genera la hoja de juicio con referencia, respuesta de Qwen y puntos pendientes. Siete casos son
trampas de la herramienta o del dato (selección AIC que quita `sex`, Diet 1-4 numérica, ozono como recuento, medidas
repetidas, error en Davis…).

Todos los runners guardan la **traza** de cada llamada (`traza.py`): prompt exacto, respuesta en bruto, reintentos,
tokens y tiempos; el system prompt de cada dataset se guarda una vez en `salidas/<nombre>/prompts/`.

Nada de `datos/`, `statqa/` ni `salidas/` se commitea (se regeneran: `descargar.py`, `statqa_importar.py`).
