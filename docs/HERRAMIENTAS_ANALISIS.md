# Herramientas de análisis estadístico (etapa 7)

Qwen pide un test con el bloque `[STATS]` (JSON, esquema cerrado en `stats.esquema()`); el código lo calcula con `stats.ejecutar(df, petición)` y devuelve un `ResultadoTest`. Motor: Python (scipy 1.18, statsmodels 0.15); el campo «motor» de cada test permite pasarlo a R en la etapa 8.

## Descripción

| Test (`test`) | Pregunta | Obligatorios | Opcionales | Mínimo | Gráficos (1 = principal) |
| --- | --- | --- | --- | --- | --- |
| `describir` · Descripción + IC + atípicos | ¿Cómo es esta variable? | `col` | — | n ≥ 3; IC de la media con n ≥ 10 | 1. Histograma con media, mediana e IC · 2. Caja con atípicos marcados · 3. Tabla de atípicos (top 20) |

## Normalidad y ajuste de distribuciones

| Test (`test`) | Pregunta | Obligatorios | Opcionales | Mínimo | Gráficos (1 = principal) |
| --- | --- | --- | --- | --- | --- |
| `shapiro` · Shapiro-Wilk | ¿Es normal? | `col` | `alfa` | 3 ≤ n; muestra de 5000 si hay más | 1. Histograma con curva normal ajustada · 2. QQ con banda de confianza · 3. ECDF frente a la normal |
| `anderson` · Anderson-Darling (normal) | ¿Es normal? (sensible a colas) | `col` | `alfa` | n ≥ 8 | 1. Histograma con curva normal ajustada · 2. QQ con banda de confianza · 3. ECDF frente a la normal |
| `qq` · QQ (R² y banda) | ¿Dónde se aparta de la distribución? | `col` | `distribucion` | n ≥ 8; dibuja como mucho 2000 puntos | 1. QQ con banda de confianza · 2. Residuos del QQ |
| `ajuste` · Ajuste de distribuciones (AIC) + ajuste absoluto | ¿Qué distribución describe mejor los datos, y ajusta de verdad? | `col` | `alfa` | n ≥ 30 | 1. Histograma con las mejores curvas · 2. Tabla AIC, ΔAIC y ajuste absoluto · 3. QQ con banda de confianza · 4. ECDF frente a la mejor distribución |
| `bondad_ajuste` · Bondad de ajuste absoluta (Cramér-von Mises, Anderson-Darling) | ¿Sigue esta distribución concreta? | `col` | `distribucion`, `alfa` | n ≥ 30 | 1. QQ con banda de confianza · 2. Histograma con las mejores curvas |

## Varianzas

| Test (`test`) | Pregunta | Obligatorios | Opcionales | Mínimo | Gráficos (1 = principal) |
| --- | --- | --- | --- | --- | --- |
| `levene` · Levene (mediana, Brown-Forsythe) | ¿Varianzas iguales? | `col`, `grupo` | `alfa` | 2 a 30 grupos, n ≥ 3 por grupo | 1. Cajas por grupo · 2. Desviación típica por grupo con IC |
| `fligner` · Fligner-Killeen | ¿Varianzas iguales? (robusto a asimetría y empates) | `col`, `grupo` | `alfa` | igual que Levene | 1. Cajas por grupo · 2. Desviación típica por grupo con IC |

## Comparación de grupos independientes

| Test (`test`) | Pregunta | Obligatorios | Opcionales | Mínimo | Gráficos (1 = principal) |
| --- | --- | --- | --- | --- | --- |
| `t_welch` · t de Welch (Student si varianzas_iguales) | ¿Difieren dos medias? | `col`, `grupo` | `alternativa`, `alfa`, `varianzas_iguales` | 2 grupos, n ≥ 2 por grupo | 1. Medias por grupo con IC · 2. Cajas por grupo · 3. Densidades superpuestas · 4. Diferencia de medias con IC |
| `anova` · ANOVA de un factor (Welch si Levene falla) + post hoc | ¿Difieren varias medias? | `col`, `grupo` | `alfa` | 3 a 30 grupos, n ≥ 3 por grupo | 1. Medias por grupo con IC · 2. Cajas por grupo · 3. Matriz de pares post hoc (p ajustado) · 4. Residuos frente a ajustados |
| `mann_whitney` · Mann-Whitney U | ¿Una distribución tiende a ser mayor? | `col`, `grupo` | `alternativa`, `alfa` | 2 grupos, n ≥ 3 por grupo | 1. Cajas por grupo · 2. Medianas con IC · 3. ECDF por grupo |
| `kruskal` · Kruskal-Wallis + Dunn (Holm) | ¿Difieren 3 o más grupos (sin normalidad)? | `col`, `grupo` | `alfa` | 3 a 30 grupos, n ≥ 3 por grupo | 1. Cajas por grupo · 2. Medianas con IC · 3. Matriz de pares post hoc (p ajustado) · 4. ECDF por grupo |
| `permutacion` · Permutación (diferencia de medias) | ¿Difieren dos medias? (sin supuestos) | `col`, `grupo` | `alternativa`, `alfa` | 2 grupos, n ≥ 2 por grupo | 1. Medias por grupo con IC · 2. Cajas por grupo |

## Datos pareados y medidas repetidas

| Test (`test`) | Pregunta | Obligatorios | Opcionales | Mínimo | Gráficos (1 = principal) |
| --- | --- | --- | --- | --- | --- |
| `t_pareada` · t pareada | ¿Cambia la media entre dos mediciones del mismo sujeto? | — | `alternativa`, `alfa`, `col`, `col2`, `grupo`, `sujeto` | n ≥ 3 pares completos; col + col2, o col + grupo + sujeto | 1. Líneas por sujeto entre mediciones · 2. Histograma de las diferencias · 3. Bland-Altman (diferencia frente a media) |
| `wilcoxon_pareado` · Wilcoxon de rangos con signo | ¿Cambia, sin suponer normalidad? | — | `alternativa`, `alfa`, `col`, `col2`, `grupo`, `sujeto` | n ≥ 6 pares con diferencia distinta de 0 | 1. Líneas por sujeto entre mediciones · 2. Histograma de las diferencias · 3. Bland-Altman (diferencia frente a media) |
| `friedman` · Friedman + post hoc (Wilcoxon, Holm) | ¿Difieren 3 o más mediciones del mismo sujeto? | — | `cols`, `col`, `grupo`, `sujeto`, `alfa` | n ≥ 5 sujetos completos; cols, o col + grupo + sujeto | 1. Líneas por sujeto entre mediciones · 2. Medianas con IC · 3. Matriz de pares post hoc (p ajustado) |

## Contrastes de una muestra

| Test (`test`) | Pregunta | Obligatorios | Opcionales | Mínimo | Gráficos (1 = principal) |
| --- | --- | --- | --- | --- | --- |
| `t_una` · t de una muestra | ¿La media es igual a un valor? | `col` | `valor_h0`, `alternativa`, `alfa` | n ≥ 3 | 1. Histograma con media, mediana e IC · 2. Caja con atípicos marcados |
| `wilcoxon_una` · Wilcoxon de una muestra | ¿La mediana es igual a un valor? | `col` | `valor_h0`, `alternativa`, `alfa` | n ≥ 6 distintos del valor | 1. Histograma con media, mediana e IC · 2. Caja con atípicos marcados |
| `varianza_una` · Varianza contra σ₀² (χ²) | ¿La varianza es igual a un valor? | `col`, `valor_h0` | `alternativa`, `alfa` | n ≥ 3; muy sensible a la falta de normalidad | 1. Histograma con curva normal ajustada |
| `proporcion_una` · Proporción contra p₀ (binomial / z) | ¿La proporción es igual a un valor? | `col`, `valor_h0` | `exito`, `alternativa`, `alfa` | variable de 2 valores; binomial exacta si n·p₀ < 10 | 1. Proporción con IC y valor de H0 |

## Proporciones, asociación y correlación

| Test (`test`) | Pregunta | Obligatorios | Opcionales | Mínimo | Gráficos (1 = principal) |
| --- | --- | --- | --- | --- | --- |
| `proporciones` · Dos proporciones (z / Fisher, diferencia, OR, RR) | ¿Difiere una proporción entre dos grupos? | `col`, `grupo` | `exito`, `alternativa`, `alfa` | resultado de 2 valores y 2 grupos; Fisher si algún esperado < 5 | 1. Proporción por grupo con IC · 2. Odds ratio y riesgo relativo con IC (escala log) · 3. Barras apiladas al 100 % |
| `chi2` · χ² de independencia + V de Cramér | ¿Dos categorías están asociadas? | `col`, `col2` | `alfa` | esperados ≥ 5 en el 80 % de celdas; como mucho 30 × 30 | 1. Mapa de calor de residuos estandarizados · 2. Barras apiladas al 100 % · 3. Tabla de contingencia |
| `pearson` · Correlación de Pearson | ¿Van juntas linealmente? | `col`, `col2` | `alternativa`, `alfa` | n ≥ 10 pares | 1. Dispersión con recta y banda de IC |
| `spearman` · Correlación de Spearman | ¿Van juntas (relación monótona)? | `col`, `col2` | `alternativa`, `alfa` | n ≥ 10 pares | 1. Dispersión con recta y banda de IC · 2. Dispersión de rangos |
| `matriz_correlacion` · Matriz de correlaciones (Benjamini-Hochberg) | ¿Qué variables van juntas? | `cols` | `distribucion`, `alfa` | 3 a 20 columnas numéricas | 1. Matriz de correlación |

## Potencia y tamaño muestral

| Test (`test`) | Pregunta | Obligatorios | Opcionales | Mínimo | Gráficos (1 = principal) |
| --- | --- | --- | --- | --- | --- |
| `potencia` · Potencia y tamaño muestral | ¿Cuántos datos hacen falta? ¿Qué efecto mínimo se detecta con estos? | — | `referencia`, `efecto`, `potencia`, `grupos_k`, `col`, `grupo`, `alternativa`, `alfa` | t, t_pareada, anova, proporciones o correlacion | 1. Curva de potencia frente a n · 2. Efecto mínimo detectable frente a n |

## Series temporales

| Test (`test`) | Pregunta | Obligatorios | Opcionales | Mínimo | Gráficos (1 = principal) |
| --- | --- | --- | --- | --- | --- |
| `stl` · Descomposición STL | ¿Tendencia y estacionalidad? | `fecha`, `col` | `periodo` | frecuencia regular; ≥ 2 periodos completos | 1. Paneles serie, tendencia, estacional y resto · 2. Perfil estacional medio |
| `estacionariedad` · ADF + KPSS | ¿Es estacionaria? | `fecha`, `col` | `alfa` | n ≥ 20 | 1. Serie con media y desviación móviles · 2. Serie diferenciada |
| `autocorrelacion` · ACF / PACF + Ljung-Box | ¿Hay autocorrelación? | `fecha`, `col` | `retardos`, `alfa` | n ≥ 20 | 1. ACF con bandas de significación · 2. PACF con bandas · 3. p-valores de Ljung-Box por retardo |

## Parámetros del bloque `[STATS]`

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
