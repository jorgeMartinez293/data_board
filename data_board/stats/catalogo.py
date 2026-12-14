"""Catálogo cerrado de tests: qué hace cada uno, qué parámetros acepta, qué gráficos tiene (ordenados por
importancia: el primero es el principal y nunca se descarta) y qué motor lo calcula.

El campo `motor` es la «puerta a R»: hoy todo es "python"; en la etapa 8 un test puede pasar a "r" sin que
cambie nada más, porque el motor devuelve siempre el mismo `ResultadoTest`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from . import t_association, t_descriptivo, t_grupos, t_normalidad, t_pareados, t_potencia, t_relaciones, t_series

FAMILIAS = {
    "descripcion": "Descripción",
    "normalidad": "Normalidad y ajuste de distribuciones",
    "varianzas": "Varianzas",
    "grupos": "Comparación de grupos independientes",
    "pareados": "Datos pareados y medidas repetidas",
    "una_muestra": "Contrastes de una muestra",
    "asociacion": "Proporciones, asociación y correlación",
    "planificacion": "Potencia y tamaño muestral",
    "series": "Series temporales",
}


@dataclass(frozen=True)
class Test:
    id: str
    nombre: str
    familia: str
    pregunta: str
    funcion: Callable
    requeridos: tuple[str, ...]  # campos de la petición obligatorios
    opcionales: tuple[str, ...] = ()
    graficos: tuple[str, ...] = ()  # ids de gráfico, el primero es el principal
    motor: str = "python"
    alternativa_unilateral: bool = False  # admite `alternativa` mayor/menor
    minimo: str = ""


_ALT = ("alternativa", "alfa")
_T = Test
TESTS: dict[str, Test] = {t.id: t for t in [
    _T("describir", "Descripción + IC + atípicos", "descripcion", "¿Cómo es esta variable?", t_descriptivo.describir,
       ("col",), (), ("histograma", "caja", "tabla_atipicos"), minimo="n ≥ 3; IC de la media con n ≥ 10"),
    _T("shapiro", "Shapiro-Wilk", "normalidad", "¿Es normal?", t_normalidad.shapiro, ("col",), ("alfa",),
       ("histograma_normal", "qq", "ecdf_normal"), minimo="3 ≤ n; muestra de 5000 si hay más"),
    _T("anderson", "Anderson-Darling (normal)", "normalidad", "¿Es normal? (sensible a colas)",
       t_normalidad.anderson, ("col",), ("alfa",), ("histograma_normal", "qq", "ecdf_normal"), minimo="n ≥ 8"),
    _T("qq", "QQ (R² y banda)", "normalidad", "¿Dónde se aparta de la distribución?", t_normalidad.qq, ("col",),
       ("distribucion",), ("qq", "residuos_qq"), minimo="n ≥ 8; dibuja como mucho 2000 puntos"),
    _T("ajuste", "Ajuste de distribuciones (AIC) + ajuste absoluto", "normalidad",
       "¿Qué distribución describe mejor los datos, y ajusta de verdad?", t_normalidad.ajuste, ("col",), ("alfa",),
       ("histograma_curvas", "tabla_aic", "qq", "ecdf_ajuste"), minimo="n ≥ 30"),
    _T("bondad_ajuste", "Bondad de ajuste absoluta (Cramér-von Mises, Anderson-Darling)", "normalidad",
       "¿Sigue esta distribución concreta?", t_normalidad.bondad_ajuste, ("col",), ("distribucion", "alfa"),
       ("qq", "histograma_curvas"), minimo="n ≥ 30"),
    _T("levene", "Levene (mediana, Brown-Forsythe)", "varianzas", "¿Varianzas iguales?", t_grupos.levene,
       ("col", "grupo"), ("alfa",), ("cajas", "de_grupos"), minimo="2 a 30 grupos, n ≥ 3 por grupo"),
    _T("fligner", "Fligner-Killeen", "varianzas", "¿Varianzas iguales? (robusto a asimetría y empates)",
       t_grupos.fligner, ("col", "grupo"), ("alfa",), ("cajas", "de_grupos"), minimo="igual que Levene"),
    _T("t_welch", "t de Welch (Student si varianzas_iguales)", "grupos", "¿Difieren dos medias?", t_grupos.t_welch,
       ("col", "grupo"), _ALT + ("varianzas_iguales",), ("medias_ic", "cajas", "densidades", "diferencia"),
       alternativa_unilateral=True, minimo="2 grupos, n ≥ 2 por grupo"),
    _T("anova", "ANOVA de un factor (Welch si Levene falla) + post hoc", "grupos", "¿Difieren varias medias?",
       t_grupos.anova, ("col", "grupo"), ("alfa",), ("medias_ic", "cajas", "post_hoc", "residuos"),
       minimo="3 a 30 grupos, n ≥ 3 por grupo"),
    _T("mann_whitney", "Mann-Whitney U", "grupos", "¿Una distribución tiende a ser mayor?", t_grupos.mann_whitney,
       ("col", "grupo"), _ALT, ("cajas", "medianas_ic", "ecdf"), alternativa_unilateral=True,
       minimo="2 grupos, n ≥ 3 por grupo"),
    _T("kruskal", "Kruskal-Wallis + Dunn (Holm)", "grupos", "¿Difieren 3 o más grupos (sin normalidad)?",
       t_grupos.kruskal, ("col", "grupo"), ("alfa",), ("cajas", "medianas_ic", "post_hoc", "ecdf"),
       minimo="3 a 30 grupos, n ≥ 3 por grupo"),
    _T("permutacion", "Permutación (diferencia de medias)", "grupos", "¿Difieren dos medias? (sin supuestos)",
       t_grupos.permutacion, ("col", "grupo"), _ALT, ("medias_ic", "cajas"), alternativa_unilateral=True,
       minimo="2 grupos, n ≥ 2 por grupo"),
    _T("t_pareada", "t pareada", "pareados", "¿Cambia la media entre dos mediciones del mismo sujeto?",
       t_pareados.t_pareada, (), _ALT + ("col", "col2", "grupo", "sujeto"),
       ("lineas_sujeto", "diferencias", "bland_altman"), alternativa_unilateral=True,
       minimo="n ≥ 3 pares completos; col + col2, o col + grupo + sujeto"),
    _T("wilcoxon_pareado", "Wilcoxon de rangos con signo", "pareados", "¿Cambia, sin suponer normalidad?",
       t_pareados.wilcoxon_pareado, (), _ALT + ("col", "col2", "grupo", "sujeto"),
       ("lineas_sujeto", "diferencias", "bland_altman"), alternativa_unilateral=True,
       minimo="n ≥ 6 pares con diferencia distinta de 0"),
    _T("friedman", "Friedman + post hoc (Wilcoxon, Holm)", "pareados",
       "¿Difieren 3 o más mediciones del mismo sujeto?", t_pareados.friedman, (), ("cols", "col", "grupo", "sujeto",
                                                                                     "alfa"),
       ("lineas_sujeto", "medianas_ic", "post_hoc"), minimo="n ≥ 5 sujetos completos; cols, o col + grupo + sujeto"),
    _T("t_una", "t de una muestra", "una_muestra", "¿La media es igual a un valor?", t_pareados.t_una,
       ("col",), ("valor_h0",) + _ALT, ("histograma", "caja"), alternativa_unilateral=True, minimo="n ≥ 3"),
    _T("wilcoxon_una", "Wilcoxon de una muestra", "una_muestra", "¿La mediana es igual a un valor?",
       t_pareados.wilcoxon_una, ("col",), ("valor_h0",) + _ALT, ("histograma", "caja"), alternativa_unilateral=True,
       minimo="n ≥ 6 distintos del valor"),
    _T("varianza_una", "Varianza contra σ₀² (χ²)", "una_muestra", "¿La varianza es igual a un valor?",
       t_pareados.varianza_una, ("col", "valor_h0"), _ALT, ("histograma_normal",), alternativa_unilateral=True,
       minimo="n ≥ 3; muy sensible a la falta de normalidad"),
    _T("proporcion_una", "Proporción contra p₀ (binomial / z)", "una_muestra", "¿La proporción es igual a un valor?",
       t_relaciones.proporcion_una, ("col", "valor_h0"), ("exito",) + _ALT, ("proporcion_ic",),
       alternativa_unilateral=True, minimo="variable de 2 valores; binomial exacta si n·p₀ < 10"),
    _T("proporciones", "Dos proporciones (z / Fisher, diferencia, OR, RR)", "asociacion",
       "¿Difiere una proporción entre dos grupos?", t_relaciones.proporciones, ("col", "grupo"), ("exito",) + _ALT,
       ("proporciones_ic", "or_rr", "barras_100"), alternativa_unilateral=True,
       minimo="resultado de 2 valores y 2 grupos; Fisher si algún esperado < 5"),
    _T("chi2", "χ² de independencia + V de Cramér", "asociacion", "¿Dos categorías están asociadas?",
       t_relaciones.chi2, ("col", "col2"), ("alfa",), ("residuos_calor", "barras_100", "contingencia"),
       minimo="esperados ≥ 5 en el 80 % de celdas; como mucho 30 × 30"),
    _T("pearson", "Correlación de Pearson", "asociacion", "¿Van juntas linealmente?", t_relaciones.pearson,
       ("col", "col2"), _ALT, ("dispersion_recta",), alternativa_unilateral=True, minimo="n ≥ 10 pares"),
    _T("spearman", "Correlación de Spearman", "asociacion", "¿Van juntas (relación monótona)?",
       t_relaciones.spearman, ("col", "col2"), _ALT, ("dispersion_recta", "dispersion_rangos"),
       alternativa_unilateral=True, minimo="n ≥ 10 pares"),
    _T("kendall", "Correlación de Kendall (τ-b)", "asociacion", "¿Van juntas? (muchos empates o pocos datos)",
       t_association.kendall, ("col", "col2"), _ALT, ("dispersion_recta", "dispersion_rangos"),
       alternativa_unilateral=True, minimo="n ≥ 10 pares"),
    _T("parcial", "Correlación parcial", "asociacion", "¿Van juntas descontando el efecto de otras?",
       t_association.partial, ("col", "col2", "cols"), _ALT, ("dispersion_recta",), alternativa_unilateral=True,
       minimo="n ≥ 10 + nº de controles; cols = columnas de control"),
    _T("mantel_haenszel", "Mantel-Haenszel (OR común por estratos)", "asociacion",
       "¿Siguen asociadas dos variables de 2 valores dentro de cada nivel de una tercera?",
       t_association.mantel_haenszel, ("col", "col2", "grupo"), ("alfa",), ("or_rr",),
       minimo="dos variables de 2 valores y de 1 a 30 estratos"),
    _T("ks2", "Kolmogorov-Smirnov de dos muestras", "grupos", "¿Tienen la misma distribución?",
       t_association.ks_two_samples, ("col", "grupo"), ("alfa",), ("ecdf", "cajas"), minimo="2 grupos, n ≥ 3 por grupo"),
    _T("matriz_correlacion", "Matriz de correlaciones (Benjamini-Hochberg)", "asociacion",
       "¿Qué variables van juntas?", t_relaciones.matriz_correlacion, ("cols",), ("distribucion", "alfa"),
       ("matriz_correlacion",), minimo="3 a 20 columnas numéricas"),
    _T("potencia", "Potencia y tamaño muestral", "planificacion",
       "¿Cuántos datos hacen falta? ¿Qué efecto mínimo se detecta con estos?", t_potencia.potencia, (),
       ("referencia", "efecto", "potencia", "grupos_k", "col", "grupo", "alternativa", "alfa"),
       ("curva_potencia", "efecto_minimo"), alternativa_unilateral=True,
       minimo="t, t_pareada, anova, proporciones o correlacion"),
    _T("stl", "Descomposición STL", "series", "¿Tendencia y estacionalidad?", t_series.stl, ("fecha", "col"),
       ("periodo",), ("paneles_stl", "perfil_estacional"), minimo="frecuencia regular; ≥ 2 periodos completos"),
    _T("estacionariedad", "ADF + KPSS", "series", "¿Es estacionaria?", t_series.estacionariedad, ("fecha", "col"),
       ("alfa",), ("serie_movil", "serie_diferenciada"), minimo="n ≥ 20"),
    _T("autocorrelacion", "ACF / PACF + Ljung-Box", "series", "¿Hay autocorrelación?", t_series.autocorrelacion,
       ("fecha", "col"), ("retardos", "alfa"), ("acf", "pacf", "ljung_box"), minimo="n ≥ 20"),
]}

GRAFICOS = {
    "histograma": "Histograma con media, mediana e IC",
    "caja": "Caja con atípicos marcados",
    "tabla_atipicos": "Tabla de atípicos (top 20)",
    "histograma_normal": "Histograma con curva normal ajustada",
    "qq": "QQ con banda de confianza",
    "residuos_qq": "Residuos del QQ",
    "ecdf_normal": "ECDF frente a la normal",
    "histograma_curvas": "Histograma con las mejores curvas",
    "tabla_aic": "Tabla AIC, ΔAIC y ajuste absoluto",
    "ecdf_ajuste": "ECDF frente a la mejor distribución",
    "cajas": "Cajas por grupo",
    "de_grupos": "Desviación típica por grupo con IC",
    "medias_ic": "Medias por grupo con IC",
    "densidades": "Densidades superpuestas",
    "diferencia": "Diferencia de medias con IC",
    "post_hoc": "Matriz de pares post hoc (p ajustado)",
    "residuos": "Residuos frente a ajustados",
    "medianas_ic": "Medianas con IC",
    "ecdf": "ECDF por grupo",
    "lineas_sujeto": "Líneas por sujeto entre mediciones",
    "diferencias": "Histograma de las diferencias",
    "bland_altman": "Bland-Altman (diferencia frente a media)",
    "proporcion_ic": "Proporción con IC y valor de H0",
    "proporciones_ic": "Proporción por grupo con IC",
    "or_rr": "Odds ratio y riesgo relativo con IC (escala log)",
    "barras_100": "Barras apiladas al 100 %",
    "residuos_calor": "Mapa de calor de residuos estandarizados",
    "contingencia": "Tabla de contingencia",
    "dispersion_recta": "Dispersión con recta y banda de IC",
    "dispersion_rangos": "Dispersión de rangos",
    "matriz_correlacion": "Matriz de correlación",
    "curva_potencia": "Curva de potencia frente a n",
    "efecto_minimo": "Efecto mínimo detectable frente a n",
    "paneles_stl": "Paneles serie, tendencia, estacional y resto",
    "perfil_estacional": "Perfil estacional medio",
    "serie_movil": "Serie con media y desviación móviles",
    "serie_diferenciada": "Serie diferenciada",
    "acf": "ACF con bandas de significación",
    "pacf": "PACF con bandas",
    "ljung_box": "p-valores de Ljung-Box por retardo",
}

# Parámetros que acepta el bloque [STATS], con su descripción (para el README y el prompt de Qwen)
PARAMETROS = {
    "test": "id del test (enum del catálogo)",
    "col": "columna principal",
    "col2": "segunda columna (correlación, χ², pareados en formato ancho)",
    "grupo": "columna de grupos o de mediciones",
    "sujeto": "columna de sujeto (pareados en formato largo)",
    "cols": "lista de columnas (Friedman en formato ancho, matriz de correlación)",
    "fecha": "columna de fecha (series)",
    "valor_h0": "valor de la hipótesis nula (una muestra)",
    "alternativa": "bilateral (por defecto), mayor o menor",
    "alfa": "nivel de significación (0,05 por defecto)",
    "distribucion": "normal, lognormal, gamma, weibull, exponencial o t (QQ y bondad de ajuste); "
                    "spearman en la matriz de correlación",
    "exito": "valor que cuenta como éxito en proporciones",
    "periodo": "periodo estacional (STL)",
    "retardos": "número de retardos de la ACF/PACF",
    "referencia": "potencia: t, t_pareada, anova, proporciones o correlacion",
    "efecto": "potencia: efecto supuesto (d, d_z, f, h o r)",
    "potencia": "potencia objetivo (0,8 por defecto)",
    "grupos_k": "potencia en ANOVA: número de grupos",
    "varianzas_iguales": "t de Student clásica en lugar de Welch",
    "pregunta": "la pregunta del usuario, para el histórico",
}


def para_qwen() -> str:
    """Lista compacta del catálogo para el prompt (unos 300 tokens)."""
    return "\n".join(f"{t.id}: {t.pregunta} [{', '.join(t.requeridos) or '—'}]" for t in TESTS.values())


def esquema(columnas: list[str] | None = None) -> dict:
    """Esquema JSON del bloque [STATS] con enums cerrados (tests y, si caben, columnas)."""
    col = {"type": "string", "enum": columnas} if columnas and len(columnas) <= 150 else {"type": "string"}
    return {
        "type": "object",
        "properties": {
            "test": {"type": "string", "enum": list(TESTS)},
            "col": col, "col2": col, "grupo": col, "sujeto": col, "fecha": col,
            "cols": {"type": "array", "items": col, "maxItems": 20},
            "valor_h0": {"type": "number"},
            "alternativa": {"type": "string", "enum": ["bilateral", "mayor", "menor"]},
            "alfa": {"type": "number", "minimum": 0.001, "maximum": 0.2},
            "distribucion": {"type": "string", "enum": ["normal", "lognormal", "gamma", "weibull", "exponencial",
                                                        "t", "uniforme", "spearman"]},
            "exito": {"type": "string"},
            "periodo": {"type": "integer", "minimum": 2},
            "retardos": {"type": "integer", "minimum": 1, "maximum": 200},
            "referencia": {"type": "string", "enum": ["t", "t_pareada", "anova", "proporciones", "correlacion"]},
            "efecto": {"type": "number"},
            "potencia": {"type": "number", "minimum": 0.5, "maximum": 0.99},
            "grupos_k": {"type": "integer", "minimum": 2, "maximum": 30},
            "varianzas_iguales": {"type": "boolean"},
            "pregunta": {"type": "string"},
        },
        "required": ["test"],
        "additionalProperties": False,
    }
