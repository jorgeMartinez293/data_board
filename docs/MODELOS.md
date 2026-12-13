# Modelos predictivos (etapa 8: regresión, GLM y series)

Paquete `data_board/modelos/`: regresión lineal y GLM. Las series temporales llegan en la fase S1.

## Uso

```python
from data_board.modelos import Almacen, ejecutar_modelo
from data_board.stats import Familia

alm, fam = Almacen(), Familia()
# Modo automático (por defecto): el código elige la familia y los predictores
r = ejecutar_modelo(df, {"respuesta": "incidencias"}, almacen=alm, familia=fam)
# Cambio pedido por el usuario: Qwen define el modelo a mano partiendo del automático
r2 = ejecutar_modelo(df, {"modo": "manual", "base": r.id, "modelo": "poisson"}, almacen=alm)
# Predicción con un modelo ya ajustado
p = ejecutar_modelo(df, {"accion": "predecir", "base": r.id,
                         "prediccion": {"filas": [{"temperatura": 30, "zona": "Sur"}]}}, almacen=alm)
# Comparar candidatos con las mismas filas y los mismos folds
c = ejecutar_modelo(df, {"accion": "comparar", "base": r.id,
                         "candidatos": [{"modelo": "poisson"}, {"modelo": "binomial_negativa"}]}, almacen=alm)
```

`ejecutar_modelo` nunca lanza: devuelve `estado = "ok" | "no_aplica" | "error"` con `motivo`.

## Modo automático

| Respuesta | Modelo |
| --- | --- |
| Dos valores (sí/no, 0/1) | `logistica` |
| Recuentos (enteros ≥ 0, mediana ≤ 100) | `poisson`; `binomial_negativa` si la dispersión > 1,5 o el test de sobredispersión da p < 0,05 |
| Resto numérico | `lineal` |

Sin `predictores`, se toman las columnas útiles (sin identificadores, fechas ni pesos) ordenadas por su
relación con la respuesta, como mucho min(10, n/10). La selección por AIC hacia atrás está activada.

## Catálogo

`lineal`, `lineal_robusta` (HC3), `logistica`, `poisson`, `binomial_negativa`, `gamma` (enlace log).
Transformaciones de predictores: `log`, `sqrt`, `cuadratica`, `estandarizar`. Hasta 10 predictores y 2
interacciones. `exposicion` = offset log (Poisson y binomial negativa).

## Validación

5-fold por defecto (estratificado en respuestas binarias), `holdout` o `ninguna`. Niveles, estandarización y
selección por AIC se aprenden dentro de cada fold. Métricas por tipo de respuesta: RMSE, MAE, R² fuera de
muestra; AUC, Brier, log-loss, exactitud; devianza de Poisson media en recuentos. Aviso de sobreajuste si la
métrica principal fuera de muestra es más de un 25 % peor que dentro. Con menos de 30 filas no hay validación.

## Resultado

`ResultadoModelo` (subclase de `ResultadoTest`): `coeficientes` (con IC y, en GLM, odds ratio / IRR /
efecto multiplicativo), `ajuste`, `estadistico` + `p` (contraste global, entra en la familia BH-FDR),
`supuestos` (semáforo), `validacion`, `prediccion` (puntos con IC de la media e intervalo de predicción),
`texto` (frases ya formateadas para Qwen y el verificador de cifras) y `tablas` (datos de los gráficos).

## Tests

- `tests/test_modelos_verdad.py`: verdad conocida, modos, validación, spec inválida.
- `tests/test_modelos_contra_r.py`: mismas cifras que R 4.3.3 (`lm`, `glm`, `MASS::glm.nb`, `sandwich`,
  `lmtest`, `car::vif`, `step`). Referencias en `tests/referencia_r/modelos/` (no hace falta R para pasarlos).
- `tests/test_modelos_graficos.py`: gráficos de cada modelo, vista completa y comparación, payload del tablero.

## Gráficos (fase M2)

- `modelos/graficos.py`: un constructor por id del catálogo (`MODELOS[m].graficos`): predicción con bandas
  (IC de la media e IP 95 %, zona de extrapolación sombreada), coeficientes (eje log en odds ratio/IRR),
  validación y error por fold, residuos-ajustados con lowess, QQ, escala-localización, residuos-leverage con
  contornos de Cook, efectos parciales por predictor, ROC (Youden), calibración, matriz de confusión,
  residuos agrupados, observado-predicho, residuos de devianza y rootograma.
- `vista_modelo` devuelve TODOS los gráficos del modelo (sin descarte) para la vista del histórico;
  `vista_comparacion` pone la tabla de comparación y las predicciones superpuestas arriba y cada modelo en una
  columna (máx. 4).
- `modelos/extras.py` calcula los datos que esos gráficos necesitan (se guardan en `r.tablas`), y
  `r.extra["peticion"]` guarda la petición reproducible para reconstruir sin el almacén.
- Tablero: `ChartSpec(type="modelo", modelo={peticion, grafico})`; `modelos/enlace.py` ejecuta con caché,
  da el payload, el digest para [ANALISIS] y los dos gráficos por defecto (predicción + diagnóstico principal).
- Histórico: `historial.agregar_modelo(resultado, fichero, huella)`; la pestaña dibuja la vista completa.
- Tarjeta de cifras: `modelos/tarjeta.py` (R², AIC, validación, semáforo de supuestos).
- Galería: `uv run python -m data_board.modelos.galeria --abrir` (5 modelos con datos sintéticos + comparación).

## Qwen y modelos (fase M3)

- El [PLAN] tiene un bloque opcional `modelo` (esquema `template.modelo_schema`: columnas reales como enum; `base`
  solo admite modelos ya ajustados en la conversación y no aparece si no hay ninguno).
- Por defecto Qwen pide solo `{"accion":"ajustar","respuesta":col}` y el programa decide el resto (modo auto). El
  modo manual con `base` es para cuando el usuario pide cambiar un modelo; «vuelve al automático» = ajustar sin modo.
  `predecir`/`explicar` sin `base` usan el último modelo. En `comparar`, un candidato que solo da la familia sigue
  siendo automático en lo demás.
- La petición de cada [PLAN] lleva la línea `MODELOS:` con los últimos 6 ajustados (id, tipo, fórmula, modo).
- `agent._run_modelo`: ejecuta con la familia BH y el almacén de la conversación, manda el digest al [ANALISIS]
  (el verificador de cifras también cubre los modelos), pone en el tablero la predicción y el diagnóstico principal
  (del mejor candidato en una comparación) y deja el resultado para la vista del histórico. `explicar` no reajusta
  ni añade gráficos.
- El almacén se guarda con el chat (`modelos.json`), se archiva con «Nueva conversación» y al cargarlo los ids
  nuevos siguen tras los guardados.
- Tests: `tests/test_agent_modelos.py` (Qwen simulado y la app en modo demo: «predice las unidades»).

## Series temporales (fase S1)

- `modelos/series.py`: tslm, ETS (fijo o automático), ARIMA con órdenes fijos, auto.arima y regresión con
  errores ARIMA. Motor Python = statsforecast (porta los algoritmos de `forecast`) y statsmodels para tslm;
  motor R = `modelos/r/series.R` (Rscript + `forecast`, JSON de entrada y salida). Box-Cox / log con `lambda`.
- `modelos/motor_series.py`: la misma petición [MODELO] con `fecha`. La serie se prepara con
  `stats.t_series.serie` (rejilla regular; `agregacion` media|suma para varias filas por periodo), el periodo
  estacional sale de la frecuencia (o `periodo`). Por defecto auto.arima (regresión dinámica si hay
  `predictores`). La spec guardada es lo que se ajustó: un auto.arima queda como `arima` con sus órdenes, para
  que un cambio manual («quita la estacionalidad» = `estacional: [0,0,0]`) parta de ese modelo.
- Validación: rolling origin con ventana creciente, 12 orígenes y horizonte h (un ciclo, como mucho 24; 6 sin
  estacionalidad). En cada origen se reajusta TODO, también la selección automática. MASE (base naive
  estacional), RMSE, MAE y MAPE (sin ceros), en total y por horizonte. Si cada ajuste es lento se usan menos
  orígenes (presupuesto de unos 60 s) y se avisa.
- Predicción con bandas al 80 y al 95 %, con las fechas futuras. Regresores futuros: filas del CSV con fecha
  posterior y la respuesta vacía; si faltan, `prediccion.fijar` o el último valor (con aviso).
- Tablas para los gráficos de S2: serie y ajustados, residuos, ACF de residuos y de la serie diferenciada,
  predicción, coeficientes y error por horizonte.
- Banco Python frente a R: `tests/referencia_r/series/banco.py` (resultados en `resumen.md` de esa carpeta).
- Tests: `tests/test_modelos_series.py` (contra R con `referencia_series.json`, rolling, motor).

### Puerta a R: resultado del banco (2026-12-13)

33 series (25 clásicas de R y 8 sintéticas con m = 1, 4, 7, 12, 24, 48 y 52), rolling origin con 12 orígenes:

| modelo | MASE Python / R | media geométrica por serie | fallos Python | fallos R | tiempo Python | tiempo R |
|---|---|---|---|---|---|---|
| auto_arima | 1,002 | 0,998 | 0 / 396 | 12 / 396 (taylor, m = 48: más de 10 min) | 346 s | 1 559 s |
| ets | 1,021 | 0,985 | 0 / 396 | 0 / 396 | 56 s | 179 s |

Con la regla del plan (más de un 5 % peor o más de un 2 % de fallos) ningún modelo pasa a R: el motor por
defecto es Python y la ruta Rscript queda lista (`"motor": "r"` en la petición). Serie a serie hay diferencias
en los dos sentidos (ETS: AirPassengers 1,50 y una serie con deriva 1,67 peor en Python; semanal m = 52 3,7 veces
mejor, porque `ets` de R no admite periodos mayores de 24). statsmodels como alternativa a statsforecast se
probó y fue más lento y no mejor.

## Gráficos y Qwen para series (fase S2)

- Juego completo de un modelo de series (todos en la vista del histórico, sin descarte):
  `prediccion_serie` (serie, ajuste discontinuo y predicción con bandas IP 80/95 % desde la última observación;
  zoom en series largas), `candidatos_aic` (solo auto.arima: el orden elegido y sus vecinos ±1 en p, q, P, Q con
  ΔAICc; la línea en 2 marca «empate»), `acf_pacf_diferenciada` (con las d y D del modelo), `residuos_tiempo`,
  `acf_residuos` (Ljung-Box en la tarjeta), `histograma_residuos` (con la normal), `error_horizonte` (MASE fuera
  de muestra por pasos, con la referencia 1 = naive estacional siempre a la vista) y `componentes` (solo ETS:
  nivel, pendiente y estación).
- Tablero por defecto: `prediccion_serie` + `acf_residuos`. Comparación: tabla de métricas (MASE manda, mismos
  orígenes), predicciones superpuestas y una fila por gráfico (celda vacía si el candidato no lo tiene).
- Tarjeta: MASE de rolling (orígenes y pasos), AICc y σ², y la línea propia de cada gráfico.
- Qwen: el bloque `modelo` del [PLAN] ofrece los campos de series solo si el CSV tiene columnas de fecha (`fecha`
  es un enum con ellas). Por defecto `{"accion":"ajustar","respuesta":col,"fecha":col}` = auto.arima; los cambios
  a mano (`modelo` ets|arima|tslm, `orden`, `estacional`, `ets`, `amortiguada`, `lambda`) van con `base`.
  `prediccion.horizonte` y `agregacion` solo si el usuario los pide. El mock responde «predice … próximos meses».
- Galería: `uv run python -m data_board.modelos.galeria --series --abrir` (o con un CSV y `--fecha`).
- Tests: `tests/test_modelos_series_s2.py`.

### Revisión tras la primera prueba real (2026-12-13)

- La predicción de un modelo nuevo pasa a ser el gráfico principal del tablero (arriba y a todo lo ancho en series);
  lo grande que hubiera vuelve al reparto automático.
- `checkresiduals` sustituye a residuos en el tiempo + ACF de residuos + histograma: los tres paneles de
  `forecast::checkresiduals()` y su test, con las mismas cifras que R (Ljung-Box con df = retardos − parámetros
  ARMA y retardos = máx(df + 3, mín(2m o 10, n/5)); Breusch-Godfrey para tslm, como `lmtest::bgtest`). En la
  regresión dinámica, además, `checkresiduals_regresion`: el de la regresión lineal sin ARIMA, que enseña si hacen
  falta los errores ARIMA. Va al tablero junto a la predicción.
- `train_test`: la última partición de la validación (entrenar hasta el origen, predecir los h siguientes sin
  verlos) junto a lo que pasó de verdad. El rolling origin repite esa partición en varios orígenes.
- Automático en series sin predictores nombrados (decisión de jorge, 2026-12-13): además de auto.arima se ajusta la
  regresión dinámica con las columnas que se conocen de antemano (filas futuras del CSV, funciones del calendario
  como dummies de día de la semana, hora o mes, e indicadores de festivo, que se suponen 0 en el futuro con aviso);
  las dos se validan en los mismos orígenes y se queda la de menor MASE. La temperatura y similares nunca entran
  solas. Los valores futuros de columnas de calendario se deducen de la fecha también en modo manual.
- Errores estándar de regresores, media y deriva: statsforecast los da casi nulos; se recalculan por MCG con los
  errores ARIMA estimados (coinciden con forecast::Arima a menos de un 5 %).
