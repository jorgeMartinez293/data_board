"""Catálogo cerrado de modelos (etapa 8).

Qwen solo puede pedir modelos de esta tabla. Cada entrada dice qué respuesta admite (el código rechaza las
combinaciones imposibles antes de ajustar), cómo se da la estimación como valor (coeficiente, odds ratio,
razón de tasas...), qué gráficos tiene (ordenados por importancia) y qué motor lo calcula.

El campo `motor` es la «puerta a R»: hoy todo es "python"; un modelo puede pasar a "r" sin que cambie nada
más, porque el motor devuelve siempre el mismo `ResultadoModelo`.
"""

from __future__ import annotations

from dataclasses import dataclass

# Tipos de respuesta que detecta `diseno.tipo_respuesta`
CONTINUA, BINARIA, RECUENTO, POSITIVA = "continua", "binaria", "recuento", "positiva"


@dataclass(frozen=True)
class Modelo:
    id: str
    nombre: str
    fase: str  # "M" (regresión y GLM) | "S" (series)
    respuestas: tuple[str, ...]  # tipos de respuesta admitidos
    efecto: str  # cómo se lee un coeficiente: coef | odds_ratio | razon_tasas | multiplicativo
    graficos: tuple[str, ...]
    motor: str = "python"
    disponible: bool = True
    descripcion: str = ""


_COMUNES = ("prediccion", "coeficientes", "validacion", "error_folds")
_SERIES = ("prediccion_serie", "train_test", "checkresiduals", "acf_pacf_diferenciada", "error_horizonte")

MODELOS: dict[str, Modelo] = {m.id: m for m in [
    Modelo("lineal", "Regresión lineal (MCO)", "M", (CONTINUA, POSITIVA, RECUENTO, BINARIA), "coef",
           _COMUNES + ("residuos_ajustados", "qq_residuos", "escala_localizacion", "residuos_leverage",
                       "efectos_parciales"),
           descripcion="Respuesta numérica continua; efecto aditivo de cada predictor."),
    Modelo("lineal_robusta", "Regresión lineal con errores robustos (HC3)", "M", (CONTINUA, POSITIVA, RECUENTO),
           "coef", _COMUNES + ("residuos_ajustados", "qq_residuos", "escala_localizacion", "residuos_leverage",
                               "efectos_parciales"),
           descripcion="Como la lineal, pero los IC y p-valores no suponen varianza constante."),
    Modelo("logistica", "Regresión logística", "M", (BINARIA,), "odds_ratio",
           _COMUNES + ("roc", "calibracion", "probabilidad_predictor", "matriz_confusion", "residuos_agrupados"),
           descripcion="Respuesta sí/no; efectos como odds ratio."),
    Modelo("poisson", "Regresión de Poisson", "M", (RECUENTO,), "razon_tasas",
           _COMUNES + ("observado_predicho", "residuos_devianza", "rootograma", "efectos_parciales"),
           descripcion="Recuentos; efectos como razón de tasas (IRR)."),
    Modelo("binomial_negativa", "Regresión binomial negativa", "M", (RECUENTO,), "razon_tasas",
           _COMUNES + ("observado_predicho", "residuos_devianza", "rootograma", "efectos_parciales"),
           descripcion="Recuentos con sobredispersión; efectos como razón de tasas (IRR)."),
    Modelo("gamma", "GLM Gamma (enlace log)", "M", (POSITIVA,), "multiplicativo",
           _COMUNES + ("observado_predicho", "residuos_devianza", "efectos_parciales"),
           descripcion="Respuesta positiva y asimétrica (importes, tiempos); efectos multiplicativos."),
    # Fase S (series): motor en motor_series.py / series.py. Gráficos (los construye la fase S2), por importancia.
    Modelo("tslm", "Tendencia + estacionalidad (tslm)", "S", (CONTINUA, POSITIVA, RECUENTO), "coef", _SERIES,
           descripcion="Tendencia lineal y un efecto fijo por estación (regresión sobre el tiempo)."),
    Modelo("ets", "Suavizado exponencial (ETS / Holt-Winters)", "S", (CONTINUA, POSITIVA, RECUENTO), "coef",
           _SERIES + ("componentes",), descripcion="Nivel, tendencia y estación que se actualizan con cada dato."),
    Modelo("arima", "ARIMA con órdenes fijos", "S", (CONTINUA, POSITIVA, RECUENTO), "coef", _SERIES,
           descripcion="ARIMA(p,d,q)(P,D,Q)[m] con los órdenes indicados."),
    Modelo("auto_arima", "ARIMA automático (auto.arima)", "S", (CONTINUA, POSITIVA, RECUENTO), "coef",
           _SERIES[:3] + ("candidatos_aic",) + _SERIES[3:],
           descripcion="El código elige diferencias y órdenes (algoritmo de Hyndman-Khandakar). Por defecto."),
    Modelo("regresion_dinamica", "Regresión con errores ARIMA", "S", (CONTINUA, POSITIVA, RECUENTO), "coef",
           _SERIES[:3] + ("checkresiduals_regresion",) + _SERIES[3:],
           descripcion="Efecto de regresores con errores ARIMA elegidos automáticamente."),
]}

TRANSFORMACIONES = ("ninguna", "log", "sqrt", "cuadratica", "estandarizar")
ACCIONES = ("ajustar", "comparar", "predecir", "explicar")
VALIDACIONES = ("holdout", "kfold", "rolling", "ninguna")
SELECCIONES = ("ninguna", "aic_atras")

MAX_PREDICTORES = 10
MAX_INTERACCIONES = 2
MAX_COMPARAR = 4
MIN_FILAS_CV = 30
PUNTOS_PREDICCION = 60
UMBRAL_SOBREAJUSTE = 0.25  # error fuera de muestra > 25 % peor que dentro
UMBRAL_DISPERSION = 1.5


def disponibles(fase: str | None = None) -> list[Modelo]:
    return [m for m in MODELOS.values() if m.disponible and (fase is None or m.fase == fase)]
