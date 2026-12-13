# Data board: etapas

Rumbo (2026-12-09): análisis de datos a partir de ficheros. Todo lo calculable lo calcula código determinista
(Polars / estadística); el modelo decide QUÉ pedir y redacta QUÉ significa. Nunca ve filas, ve resúmenes.

## Hecho: etapa 6 (esta)
- El modelo gestiona el tablero con acciones estructuradas (`actions` en el [PLAN]): tamaño (s/m/w/l/xl), mover,
  quitar, fijar/desfijar, pantalla completa, rejilla/pestañas, tamaños automáticos, limpiar. Los ids son estables
  y el esquema JSON solo admite ids que existen (`board.py`, `template.actions_schema`).
- Ingesta por niveles: (1) perfil con presupuesto fijo en el prompt (`profile.py`), (2) consultas bajo demanda
  sobre TODOS los datos (`queries.py`: describe, top, agg, corr, missing, quantiles, sample), (3) gráficos ya agregados.

## Etapa 7 (propuesta): análisis estadístico profundo
Herramientas deterministas (`stats.py`) que el modelo invoca como `queries`, con resultado en texto corto:
- Descriptiva: media, mediana, desviación, asimetría, curtosis, CV, IQR, outliers (IQR / z robusto).
- Normalidad: Shapiro-Wilk (n ≤ 5000, si no muestra), Jarque-Bera, D'Agostino, QQ-plot; histograma + curva normal.
- Distribución: ajuste a normal / lognormal / exponencial / gamma con AIC y KS.
- Comparaciones: t / Welch / Mann-Whitney, ANOVA / Kruskal, χ², Levene (varianzas), correlación Pearson/Spearman con IC.
- Ruido y series: descomposición clásica y STL, esquema aditivo vs multiplicativo (desviación anual vs media, como en
  tu control), ACF/PACF, Ljung-Box (¿ruido blanco?), ADF/KPSS (estacionariedad), tendencia (lm lineal vs cuadrática).
- Nuevos gráficos: ACF/PACF (barras con banda), QQ, boxplot, descomposición en paneles, residuos.
- Cada resultado lleva `n`, el nombre del test y la conclusión a nivel α; el modelo interpreta, no calcula.

## Etapa 8: modelos y predicción (hecha: regresión/GLM M1-M3 y series S1-S2, ver docs/MODELOS.md)
- Partición entrenamiento/test temporal (como tu P3/P5), RMSE/MAE/MAPE, AIC/AICc/BIC, comparación de modelos.
- Modelos: tendencia + estacionalidad con dummies o Fourier (tslm), Holt-Winters/ETS, ARIMA/SARIMA, regresión
  dinámica con variables exógenas (auto.arima con xreg: temperatura, festivos, dummies de día), regresión lineal.
- Predicciones con intervalos de confianza (80/95 %), gráfico real/ajustado/predicho con banda, diagnóstico de residuos
  (checkresiduals: ACF + Ljung-Box + histograma).
- Motor decidido: Python por defecto (statsmodels, statsforecast) con puerta a R (`"motor": "r"`, Rscript +
  `forecast`); R hace de oráculo en los tests. El banco de 33 series no justificó pasar ningún modelo a R.
- Más adelante (ideas de tus prácticas de Markov): matrices de transición estimadas desde una columna de estados,
  clases, tiempos de absorción.

## Etapa 9: estudios guiados (en curso, ver docs/ESTUDIOS.md)
- Objetivo amplio -> plan de pasos (código) -> redacción (Qwen) -> aprobación (usuario) -> ejecución con stats/modelos.
- Hecho: E1 (motor sin Qwen), E0 (prueba real) y E2 (Qwen en el estudio: objetivo, plan, edición, redacción verificada, arranque desde el [PLAN]). Falta: E3 interfaz, E4 banco real, E5 informe.

## Después
Búsqueda web y fuentes fiables (INE…), CSV propios generados por experimentos, servidor MCP.
