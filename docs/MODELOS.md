# Modelos predictivos (etapa 8, fase M1)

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
