"""English words of the protocol <-> identifiers used by the engines. Engine identifiers are accepted as they are."""

from __future__ import annotations

# What the user wants to know -> one line for the prompt. plan.py picks the exact test from the data.
GOALS = {
    "normality": "is a column normally distributed? cols:[a] (one or more)",
    "fits": "does a column follow a given distribution? cols:[a], dist",
    "best_distribution": "which distribution describes a column? cols:[a]",
    "same_distribution": "do the (cumulative) distributions of two columns, or of one column in two groups, match? cols:[a,b] | cols:[a], by",
    "equal_variance": "is the spread, variation, variability or variance similar or different? cols:[a,b] | cols:[a], by",
    "compare": "do means/levels differ? cols:[a], by | cols:[a,b] measured on the same rows. Only for a one-sided test: "
               "\"higher\":the group or column expected to be higher",
    "association": "are columns related, correlated, independent? cols:[a,b,...], any type; control:[c] when the question "
                   "holds for, adjusts for or splits by a third column (\"controlling for c\", \"across levels of c\")",
    "one_value": "is the mean, variance or proportion equal to a number? cols:[a], value, of:mean|variance|proportion",
    "sample_size": "how many rows are needed, what can be detected? cols:[a], by, effect",
    "seasonality": "trend and seasonal pattern of a series. cols:[a], date",
    "stationarity": "is a series stationary? cols:[a], date",
    "autocorrelation": "does a series depend on its past? cols:[a], date",
}

TESTS = {  # English id -> engine id
    "describe": "describir", "shapiro": "shapiro", "anderson": "anderson", "qq": "qq", "best_fit": "ajuste",
    "goodness_of_fit": "bondad_ajuste", "levene": "levene", "fligner": "fligner", "t_test": "t_welch",
    "anova": "anova", "mann_whitney": "mann_whitney", "kruskal": "kruskal", "permutation": "permutacion",
    "ks_two_sample": "ks2", "paired_t": "t_pareada", "wilcoxon_paired": "wilcoxon_pareado", "friedman": "friedman",
    "one_sample_t": "t_una", "one_sample_wilcoxon": "wilcoxon_una", "one_variance": "varianza_una",
    "one_proportion": "proporcion_una", "two_proportions": "proporciones", "chi2": "chi2", "pearson": "pearson",
    "spearman": "spearman", "kendall": "kendall", "partial_correlation": "parcial",
    "mantel_haenszel": "mantel_haenszel", "correlation_matrix": "matriz_correlacion", "power": "potencia",
    "stl": "stl", "adf_kpss": "estacionariedad", "acf": "autocorrelacion",
}
TEST_NAMES = {  # engine id -> name written in the digest
    "describir": "Summary of", "shapiro": "Shapiro-Wilk normality test", "anderson": "Anderson-Darling normality test",
    "qq": "QQ plot", "ajuste": "Best-fitting distribution (AIC)", "bondad_ajuste": "Goodness-of-fit test",
    "levene": "Levene test of equal variances", "fligner": "Fligner-Killeen test of equal variances",
    "t_welch": "Welch t-test", "anova": "One-way ANOVA", "mann_whitney": "Mann-Whitney U test",
    "kruskal": "Kruskal-Wallis test", "permutacion": "Permutation test of two means",
    "ks2": "Two-sample Kolmogorov-Smirnov test", "t_pareada": "Paired t-test",
    "wilcoxon_pareado": "Wilcoxon signed-rank test (paired)", "friedman": "Friedman test",
    "t_una": "One-sample t-test", "wilcoxon_una": "One-sample Wilcoxon test", "varianza_una": "Variance test (chi-square)",
    "proporcion_una": "One-proportion test", "proporciones": "Two-proportion test", "chi2": "Chi-square independence test",
    "pearson": "Pearson correlation", "spearman": "Spearman correlation", "kendall": "Kendall tau-b correlation",
    "parcial": "Partial correlation", "mantel_haenszel": "Mantel-Haenszel test (stratified)",
    "matriz_correlacion": "Correlation matrix", "potencia": "Power and sample size", "stl": "STL decomposition",
    "estacionariedad": "ADF + KPSS stationarity tests", "autocorrelacion": "Autocorrelation (Ljung-Box)",
}

MODELS = {  # English id -> engine id
    "linear": "lineal", "robust_linear": "lineal_robusta", "logistic": "logistica", "poisson": "poisson",
    "negative_binomial": "binomial_negativa", "gamma": "gamma", "auto_arima": "auto_arima", "arima": "arima",
    "ets": "ets", "dynamic_regression": "regresion_dinamica", "time_regression": "tslm",
}
MODEL_NAMES = {
    "lineal": "Linear regression (OLS)", "lineal_robusta": "Linear regression (robust errors)",
    "logistica": "Logistic regression", "poisson": "Poisson regression",
    "binomial_negativa": "Negative binomial regression", "gamma": "Gamma regression (log link)",
    "auto_arima": "Automatic ARIMA", "arima": "ARIMA", "ets": "Exponential smoothing (ETS)",
    "regresion_dinamica": "Dynamic regression (ARIMA errors)", "tslm": "Trend + season regression",
}
MODEL_KEYS = {  # English key -> engine key
    "action": "accion", "type": "modelo", "target": "respuesta", "predictors": "predictores", "event": "exito",
    "interactions": "interacciones", "exposure": "exposicion", "selection": "seleccion", "validation": "validacion",
    "predict": "prediccion", "level": "nivel", "base": "base", "candidates": "candidatos", "date": "fecha",
    "order": "orden", "seasonal": "estacional", "constant": "constante", "ets": "ets", "damped": "amortiguada",
    "lambda": "lambda", "period": "periodo", "aggregate": "agregacion", "filters": "filtros",
}
PREDICTOR_KEYS = {"col": "col", "as": "tipo", "transform": "transformacion", "reference": "referencia"}
PREDICT_KEYS = {"vary": "variar", "from": "desde", "to": "hasta", "at": "filas", "rows": "filas", "fix": "fijar", "horizon": "horizonte", "unit": "unidad"}
VALUES = {
    "fit": "ajustar", "compare": "comparar", "predict": "predecir", "explain": "explicar",
    "numeric": "numerica", "categorical": "categorica", "none": "ninguna", "quadratic": "cuadratica",
    "standardize": "estandarizar", "backward": "aic_atras", "mean": "media", "sum": "suma",
}
TRANSFORMS = ("log", "sqrt", "quadratic", "standardize")

DISTRIBUTIONS = {"normal": "normal", "lognormal": "lognormal", "gamma": "gamma", "weibull": "weibull",
                 "exponential": "exponencial", "t": "t", "uniform": "uniforme"}
ALTERNATIVES = {"two-sided": "bilateral", "greater": "mayor", "less": "menor"}
MAGNITUDES = {"despreciable": "negligible", "pequeño": "small", "mediano": "medium", "grande": "large"}

STUDY_KEYS = {  # JSON of the guided study
    "kind": "tipo", "target": "respuesta", "by": "grupo", "other": "otra", "factors": "factores", "horizon": "horizonte",
    "title": "titulo", "steps": "pasos", "why": "por_que", "suggestions": "sugerencias", "step": "paso", "to": "a",
    "type": "tipo", "column": "columna", "columns": "columnas",
}
STUDY_KINDS = {"describe": "describir", "explain": "explicar", "compare": "comparar", "relate": "relacionar",
               "predict": "predecir"}
STUDY_OPS = {"remove": "quitar", "restore": "recuperar", "move": "mover", "add": "anadir",
             "change_target": "cambiar_respuesta", "change_factors": "cambiar_factores", "change_by": "cambiar_grupo"}


def inverse(d: dict[str, str]) -> dict[str, str]:
    return {v: k for k, v in d.items()}
