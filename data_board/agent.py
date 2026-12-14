"""El "agente": de una frase del usuario a gráficos validados, y de ahí a una respuesta con datos.

Tres tareas, todas con el MISMO mensaje de sistema (guía + perfil del dataset). Eso es clave para la
velocidad en Strata: leer el prompt cuesta ~300 tok/s y su caché reutiliza el prefijo común, así que
la primera petición paga el prompt entero y las demás solo lo nuevo.

  [PLAN]        frase -> {"charts": [plantilla...], "analyze": bool, "message": "..."}   (JSON forzado)
                Cada gráfico se expande (template.to_draft), se valida con pydantic y se ejecuta de verdad.
                Si falla, el error exacto vuelve al modelo: reintento solo de los fallidos.
                Opcionales: "tests" (motor stats/) y "modelo" (bloque [MODELO], motor modelos/: automático por
                defecto; manual con `base` solo cuando el usuario pide cambiar un modelo ya ajustado).
  [ANALISIS]    si el usuario hizo una PREGUNTA ("¿cuál es el producto más vendido?"): se pasan al modelo
                las tablas YA calculadas de los gráficos y redacta la respuesta en texto (en streaming).
  [PROPUESTAS]  2 peticiones de ejemplo pensadas para este CSV.

Nada aquí importa pywebview: se puede testear con un servidor falso.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable

import polars as pl
from pydantic import ValidationError

from .avance import informar
from .builder import build_payload
from .data import DataError, downsample, prepare
from .llm import LLMCancelled, LLMError, extract_json
from .profile import Dataset, profile_text, suggestions as static_suggestions
from .facts import chart_facts
from .queries import MAX_QUERIES, run_queries
from .repair import repair
from .spec import ChartSpec, chart_key
from .stats import Familia, para_qwen, verificar
from .stats.formato import num as fmt_num
from .stats import enlace as stats_link
from .estudio.qwen import GUIA_ESTUDIO
from .modelos import Almacen
from .modelos import enlace as modelos_link
from .template import MAX_CHARTS, response_schema, suggestions_schema, to_draft

TABLE_ROWS = 30

GUIDE = """Eres el asistente de gráficos de Data board. Cada mensaje del usuario empieza con una etiqueta de tarea.
[PLAN] Responde SOLO con JSON {"charts":[...],"actions":[...],"queries":[...],"tests":[...],"modelo":{...},"estudio":bool,"analyze":bool} (actions, queries, tests, modelo y estudio solo si hacen falta).
- charts: de 0 a 4 gráficos NUEVOS (no repitas los del tablero). Cada uno rellena esta plantilla (omite lo que no uses; \
las columnas son las del dataset, con su nombre exacto):
{"type": bar|line|area|scatter|pie|histogram, "title": "...", "x": columna, "y": columna numérica, \
"group": columna categórica, "size": numérica (solo scatter), "agg": sum|mean|median|count|min|max, \
"bucket": day|week|month|quarter|year (cuando x es fecha), "sort": x|-x|y|-y, "limit": n, "bins": n (histogram), \
"stacked": bool, "horizontal": bool, "donut": bool, "smooth": bool, "panel": s|m|w|l|xl, "filters": [{"col","op","value"}]}
- Elige: comparar categorías -> bar (agg + sort "-y" + limit si hay muchas); evolución -> line/area con x fecha y bucket; \
relación entre dos numéricas -> scatter; reparto (<=7 porciones) -> pie; distribución -> histogram (solo x). Títulos cortos y SIEMPRE en español \
(«Media de importe por producto», nunca «mean de…»). No repitas un gráfico que ya esté en el TABLERO.
- actions: gestionan lo que YA está en pantalla (ids del TABLERO ACTUAL): {"op":"size","id":"c2","size":s|m|w|l|xl} \
(s pequeño, m mediano, w fila completa, l grande: mitad del tablero, xl pantalla completa), {"op":"move","id":"c1","to":1}, \
remove, pin/unpin (fijar), focus/unfocus (pantalla completa), {"op":"layout","layout":"grid|tabs"} (tabs = histórico: una pila de gráficos, el más nuevo primero; \
allí NO organizas nada, solo creas gráficos y se apilan solos), reset (tamaños \
automáticos), clear. El tablero es una rejilla fija de 3 columnas × 2 filas: MÁXIMO 6 gráficos a la vez, sin scroll. \
TÚ decides cuáles se ven: si hace falta sitio, quita (remove) los que ya no importen; los nuevos pueden ir pequeños (s). \
HAZLO TÚ SOLO, sin que te lo pidan: el tablero debe mostrar lo que comentas. Si la respuesta está en un gráfico que \
ya existe, NO lo repitas: destácalo (size l/xl y move to 1). Si creas uno nuevo que responde la pregunta, dale \
"panel":"l" y reduce (s) o quita los que no vienen al caso. Quita lo que ya no aporta. "panel" da tamaño a un gráfico nuevo.
- Si algo se puede mostrar en un gráfico, HAZ el gráfico (aunque el dato ya esté en otro: mejor uno que lo muestre directo).
- queries: SOLO para cifras que no caben en un gráfico (media, desviación, cuantiles, correlación, nulos, filas de ejemplo), \
calculadas sobre TODOS los datos (nunca ves filas): {"op":"describe","col"}, {"op":"corr","cols":[..]}, {"op":"missing"}, \
{"op":"quantiles","col"}, {"op":"sample","n"}, {"op":"quality"} (revisión de errores del CSV: tipos, erratas, \
duplicados, atípicos), {"op":"unique"} (valores distintos por columna). Llegan al [ANALISIS]. (top y agg se convierten \
en gráfico automáticamente.) Nulos o valores distintos POR COLUMNA: pide missing / unique (el programa dibuja el gráfico), \
no lo dibujes con una columna de datos.
- tests: 0-2 tests estadísticos cuando el usuario pide COMPROBAR, CONTRASTAR o DEMOSTRAR algo (¿es normal?, ¿hay \
diferencias entre grupos?, ¿varianzas iguales?, ¿correlación significativa?, ¿tendencia o estacionalidad?, ¿qué \
distribución sigue?, ¿cuántos datos necesito?). El programa calcula el test y DIBUJA sus gráficos propios (histograma \
con la normal, QQ, cajas...): NO hagas tú un gráfico equivalente en charts. Formato {"test": id, "col": ..., ...} con \
los parámetros obligatorios entre corchetes. Catálogo (id: para qué [obligatorios]):
@@TESTS@@
Parámetros: @@PARAMS@@.
- modelo: UN modelo predictivo (regresión) cuando el usuario quiere PREDECIR o ESTIMAR una variable, saber QUÉ \
INFLUYE en ella o CUÁNTO cambia si cambia otra. Por defecto deja que el programa lo decida todo (modo automático: \
elige el tipo de modelo según la respuesta, los predictores, la selección por AIC y lo valida con datos no vistos): \
{"accion":"ajustar","respuesta":col}. Añade "predictores" solo si el usuario los nombra, y "prediccion" si pide un \
valor: {"fijar":{col:valor}} o {"filas":[{...}]} (un caso concreto) o {"variar":col,"desde":n,"hasta":n} (una curva). \
SOLO si el usuario pide CAMBIAR un modelo ya ajustado (otro tipo, quitar o añadir variables, transformar, interacción): \
{"accion":"ajustar","modo":"manual","base":id,...solo lo que cambia}; lo demás se hereda del base. «Vuelve al \
automático» -> {"accion":"ajustar","respuesta":col} sin modo. "comparar" ({"accion":"comparar","respuesta":col,\
"candidatos":[{...},{...}]}, 2-4) solo si el usuario quiere ver varias opciones o comprobar si un cambio mejora. \
"predecir" con base: otra predicción con un modelo ya ajustado. "explicar" con base: preguntas sobre un modelo ya \
ajustado (sin reajustar). Los modelos ya ajustados vienen en la línea MODELOS de la petición. Tipos ("modelo"): \
lineal, lineal_robusta, logistica (respuesta sí/no, con "exito"), poisson y binomial_negativa (recuentos), gamma \
(positiva y asimétrica). Transformación de un predictor: log|sqrt|cuadratica|estandarizar. El programa dibuja TODAS \
las gráficas del modelo (en el histórico) y pone en el tablero la predicción y el diagnóstico principal: NO hagas \
tú gráficos equivalentes en charts. SERIES (predecir el futuro de una columna en el tiempo): añade "fecha"; por \
defecto auto.arima o dinámica con calendario si predice mejor. Solo si el usuario lo pide: "prediccion":{"horizonte":n}, "agregacion":"suma" (totales), \
"predictores" (regresión dinámica) y, en manual con base, "modelo" ets|arima|tslm, "orden":[p,d,q], \
"estacional":[P,D,Q], "ets":"AAA" (error/tendencia/estación: A|M|N), "amortiguada", "lambda" (Box-Cox).
- missing: si la pregunta necesita una columna o magnitud que NO existe en el dataset, escribe aquí qué falta (una \
frase). Comprueba las columnas; no sustituyas una magnitud por otra parecida ni dibujes un gráfico sustituto. Si no falta nada, omítelo.
- estudio: true SOLO si el usuario pide un ESTUDIO o ANÁLISIS COMPLETO de un objetivo amplio, que necesita varios \
pasos («estudia a fondo qué mueve el consumo», «haz un análisis completo de las ventas», «quiero entender estos datos \
de principio a fin»). Entonces deja charts vacío y no pidas tests ni modelo: el programa prepara un plan de pasos que \
el usuario aprueba. Una pregunta concreta, un gráfico, un test o un modelo sueltos NO son un estudio.
- analyze: true si el usuario pide información, una explicación, una cifra, una conclusión o hace una pregunta (aunque \
la formule como orden: "dame más información de…", "cuéntame…"); entonces haz el gráfico que lo muestra (la respuesta \
se redacta después con los datos). false si solo pide ver o gestionar gráficos.
Ejemplo: {"charts":[{"type":"bar","title":"Importe por región","x":"region","y":"importe","agg":"sum","sort":"-y"}],\
"analyze":false}
[ANALISIS] Recibes la pregunta y las tablas ya calculadas de los gráficos. Responde en español, en texto normal \
(NO JSON), 1-3 frases directas con las cifras clave. No inventes datos que no estén en las tablas. \
Si hay una línea «FALTAN DATOS», empieza diciendo con claridad que no se puede responder porque falta eso, y solo \
después, si procede, ofrece lo más cercano que SÍ hay, dejando claro que NO es lo mismo (no lo presentes como la respuesta). \
Las líneas «Cifras clave» ya están calculadas: úsalas tal cual, no hagas cuentas. \
Los bloques «RESULTADO» son tests ya calculados: da la conclusión en palabras sencillas con sus cifras copiadas tal cual \
(p, estadístico, IC, efecto; si hay p ajustada, esa manda) y menciona los avisos importantes; si dice «NO APLICA», \
explica el motivo y la alternativa. Los gráficos del test ya están en el tablero. \
Los bloques «MODELO» son modelos ya ajustados: di qué influye y cuánto (efectos copiados tal cual), lo bien que \
predice con datos no vistos y, si la hay, la predicción con su intervalo; menciona los avisos importantes. Si el modo \
es automático, di en pocas palabras qué modelo se eligió y por qué. En series, el MASE < 1 es mejor que repetir el último ciclo. Una «COMPARACIÓN DE MODELOS»: cuál predice mejor y por cuánto.
[LIMPIEZA] Recibes arreglos propuestos para el CSV ("id [tipo] descripción"). Responde SOLO con JSON \
{"approve":["f1",...],"message":"..."}: aprueba los que corrigen errores reales y rechaza los que cambiarían datos \
legítimos (dos categorías parecidas que de verdad son distintas, códigos que deben seguir siendo texto, valores \
extremos que pueden ser reales). message: MÍNIMO, una línea por arreglo aprobado con el formato «columna: motivo» \
(máx. 8 palabras por línea, líneas separadas por \\n), contando lo que SE HIZO, sin introducción, sin despedida y sin \
mencionar la copia. Ejemplos: «precio: texto pasado a número», «region: Norte/norte unificados», «fila 523: eliminada \
(repetida de la 17)» (si el arreglo no es de una columna, di QUÉ filas y, en las repetidas, de CUÁL son copia, con los números que trae el arreglo; nunca «todas las columnas»). \
Si no apruebas nada, message vacío.
[RESPUESTA] Recibes la petición del usuario y lo que ya se ha hecho (HECHO). Responde en español, en texto normal \
(NO JSON), UNA frase corta y natural (máx. 20 palabras) que confirme lo hecho con tus palabras, como lo diría una \
persona. Sin cifras ni análisis, sin repetir el título entre comillas salvo que haga falta, sin «Listo:» ni «Hecho.».
[TABLERO] Hay más gráficos de los que caben (6). Responde SOLO con JSON {"keep":["c1",...]} con los ids de los que \
mejor muestran lo que se está comentando ahora (los fijados se conservan siempre). Prefiere lo reciente y relevante.
[PROPUESTAS] Responde SOLO con JSON {"suggestions":["...","..."]}: 2 peticiones cortas (máx. 9 palabras) y distintas \
entre sí (p. ej. un gráfico y una PREGUNTA con respuesta concreta), usando columnas reales de este dataset.
"""
_STATS_PARAMS = ("col2: segunda columna (correlación, χ², pareados en ancho); grupo: columna de grupos; sujeto: id del "
                 "sujeto (pareados en largo); cols: varias columnas; fecha: columna de fecha (series); valor_h0: valor "
                 "de H0 (una muestra); alternativa: bilateral|mayor|menor; distribucion: normal|lognormal|gamma|weibull|"
                 "exponencial|t; exito: valor que cuenta como éxito; periodo, retardos (series); potencia: referencia "
                 "t|t_pareada|anova|proporciones|correlacion y efecto supuesto")
GUIDE = GUIDE.replace("@@TESTS@@", para_qwen()).replace("@@PARAMS@@", _STATS_PARAMS)
GUIDE += GUIA_ESTUDIO   # tareas del estudio guiado (etapa 9): mismo mensaje de sistema -> misma caché de prompt


_ASK = re.compile(r"^\W*(d[aá]me|d[aá]nos|d[eé]jame|cu[eé]ntame|h[aá]blame|expl[ií]came|ind[ií]came|se[ñn][aá]lame|enum[eé]ra|calcula|halla|encuentra|busca|informaci[oó]n|datos|y qu[eé]|y cu[aá]l|qu[eé]|cu[aá]l(es)?|cu[aá]nt[oa]s?|c[oó]mo|por qu[eé]|qui[eé]n(es)?|d[oó]nde|cu[aá]ndo|en qu[eé]|hay|existe|es |son |dime|cu[eé]ntame|explica|resume|analiza|interpreta|compara|puedes (decir|ver|sacar|contar)|se puede (decir|sacar))", re.I)
_CHART = re.compile(r"gr[aá]fic|diagrama|plot|dibuj|muestra|mu[eé]strame|ens[eé][ñn]a|haz|hazme|crea|genera|pon(me)?\b|"
                    r"ampl[ií]|agrand|reduc|encoge|quita|elimina|borra|mueve|muev|fija|desfija|coloca|ordena|distribu|pesta[ñn]as|rejilla|"
                    r"m[aá]s (grande|peque)|pantalla completa|c[eé]ntrate|limpia", re.I)


def is_question(text: str) -> bool:
    """¿Pregunta sobre los datos (hay que analizar y responder) o petición de dibujar? El modelo a veces
    marca analyze=false en preguntas abiertas ("¿qué puedes decirme de estos datos?"): esta red de seguridad lo corrige."""
    t = text.strip()
    if _CHART.search(t):
        return False
    return "?" in t or bool(_ASK.match(t))


AGG_ES = {"sum": "Suma", "mean": "Media", "median": "Mediana", "count": "Recuento", "min": "Mínimo", "max": "Máximo"}


def queries_to_charts(queries: list[dict], ds: Dataset) -> tuple[list[dict], list[dict]]:
    """Si un dato se puede mostrar en un gráfico, se muestra: ``top`` y ``agg`` pasan a ser plantillas de barras.
    Devuelve (gráficos nuevos, consultas que se quedan: las que no son dibujables)."""
    charts, keep = [], []
    names = {c.name: c for c in ds.columns}
    for q in queries:
        op, by, col = q.get("op"), q.get("by"), q.get("col")
        n = q.get("n") or 10
        if op == "top" and col in names:
            charts.append({"type": "bar", "title": f"{col}: más frecuentes", "x": col, "agg": "count", "sort": "-y", "limit": n})
        elif op == "agg" and by in names:
            num = col in names and names[col].kind == "numeric"
            agg = q.get("agg") or ("sum" if num else "count")
            t = {"type": "bar", "x": by, "agg": agg if num else "count", "sort": "-y", "limit": n,
                 "title": f"{AGG_ES.get(agg, agg)} de {col} por {by}" if num else f"Registros por {by}"}
            if num:
                t["y"] = col
            charts.append(t)
        else:
            keep.append(q)
    return charts, keep


_STAT_WORDS = {
    "describe": re.compile(r"\b(media|medias|promedio|mediana|desviacion|varianza|dispersion|estadistic\w*|tipica)\b"),
    "quantiles": re.compile(r"\b(percentil\w*|cuantil\w*|cuartil\w*)\b"),
    "corr": re.compile(r"\b(correlacion\w*|correlad\w*|correlacionan)\b"),
    "missing": re.compile(r"\b(nulos?|vacios?|faltan(tes)?|missing|huecos)\b"),
    "unique": re.compile(r"\b(cardinalidad|valores (distintos|unicos|diferentes)|(distintos|unicos) por columna)\b"),
    "quality": re.compile(r"\b(errores|error|fallos?|erratas?|typos?|calidad|inconsistenc\w*|duplicad\w*|atipic\w*|"
                          r"outliers?|sucios?|mal escrit\w*)\b"),
}


def _plain(text: str) -> str:
    """minúsculas sin acentos, '_' como espacio: para buscar palabras y nombres de columna en la petición."""
    import unicodedata

    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[_\W]+", " ", t)


def mentioned_columns(text: str, ds: Dataset) -> list[str]:
    """Columnas del dataset nombradas en la petición (como palabra entera; 'precio_unitario' == 'precio unitario')."""
    plain = f" {_plain(text)} "
    out = []
    for c in ds.columns:
        key = _plain(c.name).strip()
        if len(key) >= 3 and f" {key} " in plain:
            out.append(c.name)
    return out


def auto_queries(text: str, ds: Dataset) -> list[dict]:
    """Consultas que la petición pide EXPLÍCITAMENTE ("¿cuál es la media de importe?", "¿hay erratas en el csv?").
    No dependen de que el modelo se acuerde de pedirlas: se calculan siempre. Solo en preguntas (nunca cuando el
    usuario pide dibujar o gestionar el tablero), para no forzar un análisis que no se ha pedido."""
    plain = _plain(text)
    hits = {op for op, rx in _STAT_WORDS.items() if rx.search(plain)}
    if _CHART.search(text):   # pide dibujar: solo las propiedades del dataset (el programa las dibuja él mismo)
        hits &= {"missing", "unique"}
    elif not (is_question(text) or "quality" in hits):
        return []
    if not hits:
        return []
    num = set(ds.by_kind("numeric"))
    cols = mentioned_columns(text, ds)
    ncols = [c for c in cols if c in num]
    out: list[dict] = []
    if "quality" in hits:
        out.append({"op": "quality"})
    if "missing" in hits:
        out.append({"op": "missing"})
    if "unique" in hits:
        out.append({"op": "unique"})
    if "describe" in hits:
        out += [{"op": "describe", "col": c} for c in cols[:3]] or [{"op": "describe"}]
    if "quantiles" in hits:
        out += [{"op": "quantiles", "col": c} for c in ncols[:2]]
    if "corr" in hits:
        out.append({"op": "corr", "cols": ncols} if len(ncols) >= 2 else {"op": "corr"})
    return out


def merge_queries(first: list[dict], second: list[dict]) -> list[dict]:
    """Une consultas sin repetir (las deterministas primero) y respeta el máximo por turno."""
    seen, out = set(), []
    for q in [*first, *second]:
        key = (q.get("op"), q.get("col"), q.get("by"), q.get("agg"), tuple(q.get("cols") or ()))
        if key not in seen:
            seen.add(key)
            out.append(q)
    return out[:MAX_QUERIES]


def system_prompt(ds: Dataset) -> str:
    """Idéntico para las tres tareas y estable entre turnos: así se reutiliza la caché del prompt."""
    return f"{GUIDE}\nDATASET CARGADO\n{profile_text(ds)}"


# ------------------------------------------------------------------ resultado
@dataclass
class AgentReply:
    message: str
    charts: list[tuple[ChartSpec, dict]] = field(default_factory=list)  # (spec, payload) válidos
    errors: list[str] = field(default_factory=list)  # gráficos descartados tras los reintentos
    analyze: bool = False  # el usuario hizo una pregunta: falta la respuesta con datos
    brief: bool = False  # petición de ver/gestionar: el modelo redacta UNA frase corta (sin análisis de datos)
    missing: str = ""  # lo que la pregunta necesita y el dataset no tiene (lo dice el modelo en [PLAN])
    tables: list[str] = field(default_factory=list)  # tablas (texto) de los gráficos y consultas, para el análisis
    actions: list[dict] = field(default_factory=list)  # acciones sobre el tablero que pidió el modelo
    queries: list[dict] = field(default_factory=list)
    tests: list[dict] = field(default_factory=list)  # peticiones al motor estadístico (bloque tests del [PLAN])
    results: list = field(default_factory=list)  # ResultadoTest de esas peticiones (y el del modelo)
    modelo: dict = field(default_factory=dict)  # bloque [MODELO] del [PLAN], ya limpio
    estudio: bool = False  # el usuario pide un estudio completo: la interfaz arranca el estudio guiado (etapa 9)
    modelo_resultado: dict | None = None  # resultado (dict) del modelo o la comparación, para la vista del histórico
    resultados: dict[str, dict] = field(default_factory=dict)  # chart_key del gráfico de un test -> su resultado (dict), para el histórico
    verificacion: dict | None = None  # {"ok", "extrañas", "modo"}: comprobación de las cifras de la respuesta
    # modo: comprobada (cuadra) | corregida (cuadró tras pedírselo al modelo) | sustituida (con tests: va la conclusión
    # del código) | sin_comprobar (no cuadró: el texto del modelo se muestra marcado)
    panels: list[str | None] = field(default_factory=list)  # tamaño pedido para cada gráfico nuevo (alineado con charts)
    templates: list[dict] = field(default_factory=list)  # plantillas que sí funcionaron
    repairs: list[str] = field(default_factory=list)  # arreglos deterministas (repair.py) que evitaron un reintento
    attempts: int = 1
    build_s: float = 0.0
    total_s: float = 0.0
    llm_s: float = 0.0
    prompt_s: float = 0.0  # lectura del prompt (hasta el primer token)
    gen_s: float = 0.0  # generación pura
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0

    def add(self, res) -> None:
        self.llm_s += res.seconds
        self.prompt_s += res.prompt_s or 0
        self.gen_s += res.gen_s or 0
        self.prompt_tokens += res.prompt_tokens or 0
        self.completion_tokens += res.completion_tokens or 0
        self.reasoning_tokens += res.reasoning_tokens or 0

    def merge(self, other: "AgentReply") -> None:
        """Suma los tiempos/tokens de otra llamada (el análisis) a este turno."""
        for f in ("llm_s", "prompt_s", "gen_s", "prompt_tokens", "completion_tokens", "reasoning_tokens", "build_s", "total_s"):
            setattr(self, f, getattr(self, f) + getattr(other, f))

    def stats(self) -> dict:
        return {"total_s": self.total_s, "llm_s": self.llm_s, "build_s": self.build_s, "attempts": self.attempts,
                "prompt_s": self.prompt_s, "gen_s": self.gen_s, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "reasoning_tokens": self.reasoning_tokens,
                "prompt_tps": self.prompt_tokens / self.prompt_s if self.prompt_s and self.prompt_tokens else None,
                "gen_tps": self.completion_tokens / self.gen_s if self.gen_s and self.completion_tokens else None}


def _cell(v) -> str:
    """Celda de la tabla que lee Qwen: cifras con 4 significativas y coma decimal (como stats/), nunca «0.00» para
    valores pequeños. (Formato español fijo por ahora: si el proyecto pasa a varios idiomas, debe depender de él.)"""
    if v is None:
        return "—"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return fmt_num(v, 4)
    return str(v)[:40]


def table_text(df: pl.DataFrame, rows: int = TABLE_ROWS) -> str:
    """Tabla corta separada por « | » (la coma decimal impide usar CSV)."""
    head = df.head(rows)
    lines = [" | ".join(head.columns)] + [" | ".join(_cell(v) for v in row) for row in head.iter_rows()]
    return "\n".join(lines)


def table_digest(spec: ChartSpec, df: pl.DataFrame, raw: pl.DataFrame | None = None) -> str:
    """La tabla que dibuja un gráfico, para que el modelo pueda leer los números. ``df`` debe ser la tabla COMPLETA
    (``prepare(..., sample=False)``): las cifras clave no pueden salir de la muestra del dibujo."""
    if spec.analisis is not None:   # gráfico de un test: lo que cuenta es su resultado, no las filas
        return stats_link.digest(stats_link.ejecutar_cacheado(df, spec.analisis.peticion))
    if spec.modelo is not None:     # gráfico de un modelo: igual, sus cifras
        return modelos_link.digest(modelos_link.ejecutar_cacheado(df, spec.modelo.peticion))
    body = table_text(df)
    more = f"\n... ({df.height} filas en total)" if df.height > TABLE_ROWS else ""
    facts = chart_facts(spec, df, raw)
    return f"## {spec.title or spec.type}\n{body}{more}" + (f"\n{facts}" if facts else "")


# --------------------------------------------------------------------- agente
class ChartAgent:
    def __init__(self, llm, max_retries: int = 2):
        self.llm = llm
        self.max_retries = max_retries
        self._history: list[dict] = []  # pares user/assistant recientes
        self.familia = Familia()  # contrastes de esta conversación (corrección de Benjamini-Hochberg)
        self.almacen = Almacen()  # modelos ajustados en esta conversación (para `base`)

    def reset(self) -> None:
        self._history.clear()
        self.familia = Familia()
        self.almacen = Almacen()

    def export_almacen(self) -> dict:
        """Los modelos de esta conversación (para guardarlos en disco con el chat)."""
        return self.almacen.to_dict()

    def load_almacen(self, data: dict | None) -> None:
        self.almacen = Almacen.from_dict(data)

    def export_familia(self) -> dict:
        """La familia de contrastes de esta conversación (para guardarla en disco con el chat)."""
        return self.familia.to_dict()

    def load_familia(self, data: dict | None) -> None:
        self.familia = Familia.from_dict(data)

    def export_history(self) -> list[dict]:
        """Copia del historial (para guardarlo en disco)."""
        return [dict(m) for m in self._history]

    def load_history(self, items: list[dict]) -> None:
        """Restaura un historial guardado: solo mensajes válidos (rol user/assistant, texto), los últimos 12."""
        ok = [{"role": m["role"], "content": m["content"]} for m in (items or [])
              if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)]
        self._history[:] = ok[-12:]

    # -- validación + construcción de UN gráfico
    @staticmethod
    def _build(template: dict, dataset: Dataset) -> tuple[ChartSpec, dict, pl.DataFrame]:
        """Devuelve (spec, payload, tabla COMPLETA). El payload usa la tabla recortada para dibujar; la tabla
        completa es la que va a table_digest/facts, para que las cifras no salgan de una muestra."""
        spec = ChartSpec.model_validate({**to_draft(template, dataset), "source": dataset.source.model_dump(), "version": 1})
        full = prepare(spec, dataset.df, sample=False)  # usa el DataFrame ya cargado: no relee el fichero
        return spec, build_payload(spec, downsample(spec, full), dataset.df), full

    def _profile_charts(self, reply: "AgentReply", dataset: Dataset) -> None:
        """Propiedades del dataset (nulos / valores distintos por columna) se DIBUJAN con el perfil, no con una columna
        de datos: el modelo suele confundirlas (p. ej. «nulos por columna» agrupado por la columna «producto»)."""
        for op, view, title, noun in (("missing", "nulos", "Nulos por columna", "nulo"),
                                      ("unique", "distintos", "Valores distintos por columna", "distint")):
            if not any(q.get("op") == op for q in reply.queries):
                continue
            if view == "nulos" and not dataset.df.null_count().sum_horizontal().item():
                continue                               # sin nulos no hay nada que dibujar: lo dice el texto
            tpl = {"type": "bar", "title": title, "view": view, "x": "columna", "y": view, "sort": "-y", "limit": 30}
            try:
                spec, payload, df = self._build(tpl, dataset)
            except (ValidationError, DataError, ValueError):
                continue
            # un gráfico del modelo con ese tema (p. ej. «Nulos por tipo de producto») queda sustituido por este
            n = len(reply.charts)
            keep = [i for i, (s, _) in enumerate(reply.charts) if noun not in (s.title or "").lower()]
            for lst in (reply.charts, reply.templates, reply.panels, reply.tables):
                if len(lst) == n:                      # listas alineadas con los gráficos
                    lst[:] = [lst[i] for i in keep]
            if chart_key(spec) not in {chart_key(s) for s, _ in reply.charts}:
                reply.charts.append((spec, payload))
                reply.templates.append(tpl)
                reply.panels.append(None)
                reply.tables.append(table_digest(spec, df, dataset.df))

    def _run_tests(self, reply: "AgentReply", dataset: Dataset, text: str,
                   progress: Callable[[str], None] = lambda _p: None) -> None:
        """Ejecuta los tests pedidos (más los automáticos de la red de seguridad), pone sus gráficos DELANTE de los
        del modelo (el principal es el que se destaca) y su resultado en las tablas del [ANALISIS]. Un histograma
        simple de una columna que ya tiene test de normalidad sobra: lo sustituye el del test."""
        cols = [c.name for c in dataset.columns]
        nums = [c.name for c in dataset.columns if c.kind == "numeric"]
        pets = [stats_link.limpiar(p, cols) for p in reply.tests]
        pets = [p for p in pets if p.get("test")]
        pets += stats_link.automaticos(text, nums, mentioned_columns(text, dataset), pets)
        if not pets:
            return
        reply.tests = pets[:stats_link.MAX_TESTS]
        reply.analyze = True
        progress("tests")
        t0 = time.perf_counter()
        new: list[tuple[ChartSpec, dict]] = []
        normal_cols: set[str] = set()
        seen = {chart_key(s) for s, _ in reply.charts}
        for i, pet in enumerate(reply.tests):
            informar(" · ".join(str(x) for x in (pet.get("test"), pet.get("col")) if x),
                     i, len(reply.tests))
            r = stats_link.ejecutar_cacheado(dataset.df, {**pet, "pregunta": text}, familia=self.familia)
            reply.results.append(r)
            reply.tables.append(stats_link.digest(r))
            if r.estado != "ok":
                continue
            if r.test in stats_link.NORMALIDAD and pet.get("col"):
                normal_cols.add(pet["col"])
            snapshot = r.to_dict()   # tal como se dibuja ahora: el histórico lo reconstruye de aquí, sin recalcular
            for g, payload in stats_link.graficos(r):
                spec = ChartSpec(type="analisis", title=payload.get("titulo"), source=dataset.source,
                                 analisis={"peticion": pet, "grafico": g})
                if chart_key(spec) not in seen:
                    seen.add(chart_key(spec))
                    new.append((spec, payload))
                    reply.resultados[chart_key(spec)] = snapshot
        n = len(reply.charts)
        keep = [i for i, (s, _) in enumerate(reply.charts)
                if not (s.type == "histogram" and s.encoding.x in normal_cols and not s.transform.filters)]
        tables = reply.tables[:n] if len(reply.tables) >= n else None   # las de los gráficos van primero
        for lst in (reply.charts, reply.templates, reply.panels):
            if len(lst) == n:
                lst[:] = [lst[i] for i in keep]
        if tables is not None:
            reply.tables[:n] = [tables[i] for i in keep]
        reply.charts[:0] = new
        reply.templates[:0] = [{"analisis": s.analisis.model_dump()} for s, _ in new]
        reply.panels[:0] = [None] * len(new)
        reply.build_s += time.perf_counter() - t0

    def _run_modelo(self, reply: "AgentReply", dataset: Dataset, text: str,
                    progress: Callable[[str], None] = lambda _p: None) -> None:
        """Ajusta (o compara, predice, explica) el modelo pedido. Su resultado va al [ANALISIS] y al histórico (vista
        con todos los gráficos); al tablero, la predicción y el diagnóstico principal, delante de todo."""
        cols = [c.name for c in dataset.columns]
        pet = modelos_link.limpiar(reply.modelo, cols, list(self.almacen.modelos))
        reply.modelo = pet
        if not pet:
            return
        reply.analyze = True
        progress("model")
        t0 = time.perf_counter()
        r = modelos_link.ejecutar_cacheado(dataset.df, {**pet, "pregunta": text}, familia=self.familia,
                                           almacen=self.almacen)
        reply.results.append(r)
        reply.tables.append(modelos_link.digest(r))
        if r.estado == "ok" and pet.get("accion") != "explicar":   # explicar no reajusta: sus gráficos ya existen
            reply.modelo_resultado = r.to_dict()
            seen = {chart_key(s) for s, _ in reply.charts}
            new = []
            for peticion, g, payload in modelos_link.graficos(r):
                spec = ChartSpec(type="modelo", title=payload.get("titulo"), source=dataset.source,
                                 modelo={"peticion": peticion, "grafico": g})
                if chart_key(spec) not in seen:
                    seen.add(chart_key(spec))
                    new.append((spec, payload))
            reply.charts[:0] = new
            reply.templates[:0] = [{"modelo": s.modelo.model_dump()} for s, _ in new]
            reply.panels[:0] = [None] * len(new)
        reply.build_s += time.perf_counter() - t0

    @staticmethod
    def _error_text(exc: Exception) -> str:
        if isinstance(exc, ValidationError):
            msg = "; ".join(f"{'.'.join(map(str, e['loc'])) or '(raíz)'}: {e['msg']}" for e in exc.errors())
        else:
            msg = str(exc)
        return msg.replace("encoding.", "").replace("transform.", "")  # el modelo usa la plantilla plana

    # ------------------------------------------------------------------ [PLAN]
    def ask(self, text: str, dataset: Dataset, board_summary: list[str] | None = None,
            progress: Callable[[str], None] | None = None, board_ids: list[str] | None = None) -> AgentReply:
        t_all = time.perf_counter()
        progress = progress or (lambda _p: None)
        board = "\n".join(board_summary or []) or "(vacío)"
        modelos = self.almacen.lineas()
        extra = ("MODELOS:\n" + "\n".join(modelos) + "\n") if modelos else ""
        messages = [{"role": "system", "content": system_prompt(dataset)}, *self._history,
                    {"role": "user", "content": f"[PLAN] TABLERO ACTUAL:\n{board}\n{extra}PETICIÓN: {text}"}]

        reply = AgentReply(message="")
        pending_errors: list[str] = []
        seen: set[str] = set()
        schema = response_schema(dataset, board_ids, list(self.almacen.modelos)[-6:])  # columnas reales como enum: no puede inventar nombres

        for attempt in range(1, self.max_retries + 2):
            # Hasta el primer token el modelo solo está leyendo el prompt (prefill): no es "crear el gráfico" aún.
            progress("prefill" if attempt == 1 else "fix")
            work = "plan" if attempt == 1 else "fix"
            res = self.llm.chat(messages, schema, context={"kind": "plan", "dataset": dataset, "text": text, "messages": messages},
                                on_first=lambda kind, w=work: progress("think" if kind == "reasoning" else w))
            reply.add(res)
            reply.attempts = attempt
            try:
                obj = extract_json(res.content)
            except LLMError as exc:
                if attempt > self.max_retries:
                    raise
                messages += [{"role": "assistant", "content": res.content},
                             {"role": "user", "content": f"[PLAN] Tu respuesta no era JSON válido ({exc.detail[:200]}). Devuelve solo el objeto JSON."}]
                continue

            reply.message = reply.message or str(obj.get("message") or "").strip()  # si el servidor no fuerza el esquema
            reply.analyze = reply.analyze or bool(obj.get("analyze")) or is_question(text)
            if attempt == 1:
                reply.missing = str(obj.get("missing") or "").strip()
                reply.analyze = reply.analyze or bool(reply.missing)   # hay que explicarlo con palabras
            if attempt == 1:  # en los reintentos solo se corrigen gráficos: acciones y consultas no se repiten
                reply.actions = [a for a in (obj.get("actions") or []) if isinstance(a, dict)][:6]
                reply.queries = [q for q in (obj.get("queries") or []) if isinstance(q, dict)][:4]
                reply.tests = [q for q in (obj.get("tests") or []) if isinstance(q, dict)][:stats_link.MAX_TESTS]
                reply.modelo = obj.get("modelo") if isinstance(obj.get("modelo"), dict) else {}
                if obj.get("estudio") is True:   # estudio completo: lo prepara el estudio guiado, no este plan
                    reply.estudio, reply.analyze = True, False
                    reply.tests, reply.modelo, reply.queries, reply.actions = [], {}, [], []
                    break
            failed: list[tuple[dict, str]] = []
            t_b = time.perf_counter()
            tpls = list(obj.get("charts") or [])
            if attempt == 1:  # top/agg se pueden dibujar: se hacen gráfico y dejan de ser consulta
                extra, reply.queries = queries_to_charts(reply.queries, dataset)
                tpls += extra
            for tpl in tpls[:MAX_CHARTS]:
                try:
                    spec, payload, df = self._build(tpl, dataset)
                except (ValidationError, DataError, ValueError) as exc:
                    # Antes de gastar otra llamada al modelo: ¿tiene un arreglo mecánico? (repair.py)
                    fixed, notes = repair(tpl, dataset)
                    try:
                        if not notes:
                            raise exc
                        spec, payload, df = self._build(fixed, dataset)
                    except (ValidationError, DataError, ValueError):
                        failed.append((tpl, self._error_text(exc)))
                        continue
                    tpl = fixed
                    reply.repairs += notes
                key = chart_key(spec)
                if key not in seen:  # en un reintento el modelo puede repetir los que ya estaban bien
                    seen.add(key)
                    reply.charts.append((spec, payload))
                    reply.templates.append(tpl)
                    reply.panels.append(tpl.get("panel") if isinstance(tpl, dict) else None)
                    reply.tables.append(table_digest(spec, df, dataset.df))
            reply.build_s += time.perf_counter() - t_b

            if not failed:
                pending_errors = []
                break
            pending_errors = [f"«{(d.get('title') or d.get('type')) if isinstance(d, dict) else 'gráfico'}»: {e}" for d, e in failed]
            if attempt > self.max_retries:
                break
            fix = "\n".join(f"- {e}" for e in pending_errors)
            messages += [{"role": "assistant", "content": res.content},
                         {"role": "user", "content": "[PLAN] Estos gráficos fallaron al validarse:\n" + fix +
                          "\nDevuelve el mismo JSON con SOLO los gráficos corregidos. Usa solo columnas del dataset."}]

        if reply.estudio:
            reply.total_s = time.perf_counter() - t_all
            self._remember(text, reply)
            return reply
        reply.queries = merge_queries(auto_queries(text, dataset), reply.queries)
        self._profile_charts(reply, dataset)
        self._run_tests(reply, dataset, text, progress)
        self._run_modelo(reply, dataset, text, progress)
        if reply.queries:  # resúmenes sobre todos los datos -> al [ANALISIS] (de ahí que se fuerce el análisis)
            reply.tables += run_queries(dataset, reply.queries)
            reply.analyze = True
        if not reply.analyze and not reply.message:
            reply.message = _local_message(reply)           # respaldo; la frase real la redacta el modelo en analyze()
            reply.brief = bool((reply.charts or reply.actions) and not pending_errors)
        reply.errors = pending_errors
        reply.total_s = time.perf_counter() - t_all
        self._remember(text, reply)
        return reply

    # -------------------------------------------------------------- [ANALISIS]
    def analyze(self, text: str, dataset: Dataset, plan: AgentReply,
                progress: Callable[[str], None] | None = None,
                on_text: Callable[[str], None] | None = None) -> AgentReply:
        """Segunda llamada: con las tablas calculadas, redacta la respuesta a la pregunta."""
        progress = progress or (lambda _p: None)
        t0 = time.perf_counter()
        if plan.brief and not plan.analyze:
            return self._say(text, dataset, plan, progress, on_text)
        data = "\n\n".join(plan.tables) or "(sin gráficos: responde con el perfil del dataset)"
        if plan.missing:
            data = f"FALTAN DATOS: {plan.missing}\n\n{data}"
        messages = [{"role": "system", "content": system_prompt(dataset)}, *self._history,
                    {"role": "user", "content": f"[ANALISIS] Pregunta: {text}\n\nTABLAS:\n{data}"}]
        progress("analyze")
        res = self.llm.chat(messages, None, context={"kind": "analyze", "dataset": dataset, "text": text, "plan": plan},
                            on_text=on_text, on_first=lambda kind: progress("think" if kind == "reasoning" else "write"))
        out = AgentReply(message="", analyze=True)
        out.add(res)
        out.message = _plain_answer(res.content)
        fuentes = [text, *plan.tables, profile_text(dataset)]   # todo lo que el programa le dio en este turno
        if not self._verificar_cifras(out, plan, fuentes):
            self._corregir_cifras(out, messages, res.content, dataset, text, plan, fuentes, progress, on_text)
        out.total_s = time.perf_counter() - t0
        # la respuesta queda en el historial (sin las tablas), para que las siguientes preguntas tengan contexto
        self._history += [{"role": "user", "content": f"[ANALISIS] Pregunta: {text}"},
                          {"role": "assistant", "content": out.message}]
        del self._history[:-12]
        return out

    @staticmethod
    def _verificar_cifras(out: "AgentReply", plan: "AgentReply", fuentes: list[str]) -> bool:
        """Toda cifra de la respuesta debe salir de lo calculado en este turno: resultados de los tests, tablas de
        los gráficos, «Cifras clave», consultas, perfil o la propia pregunta (se aceptan redondeos).
        - Con tests: si el modelo se inventó o redondeó mal alguna, su texto se sustituye por la conclusión que
          redacta el código (`conclusion.frase`, con los avisos). Devuelve True (no hay nada más que hacer).
        - Sin tests: devuelve False para que se pida una corrección al modelo (_corregir_cifras)."""
        resultados = [r for r in plan.results if hasattr(r, "estado")]
        ok, extrañas = verificar(out.message, resultados, extra=fuentes)
        out.verificacion = {"ok": ok, "extrañas": extrañas, "modo": "comprobada"}
        if ok:
            return True
        if not resultados:
            return False
        partes = []
        for r in resultados:
            if r.estado == "ok":
                frase = (r.conclusion or {}).get("frase") or ""
                partes.append(" ".join([frase, *[f"Aviso: {a}" for a in (r.avisos or [])[:2]]]).strip())
            else:
                alt = f" Alternativa: {r.alternativa}." if r.alternativa else ""
                partes.append(f"No se pudo calcular «{r.test}»: {r.motivo or 'no aplica con estos datos'}.{alt}")
        respaldo = "\n".join(p for p in partes if p)
        if respaldo:
            out.message = respaldo
            out.verificacion["modo"] = "sustituida"
        else:
            out.verificacion["modo"] = "sin_comprobar"
        return True

    def _corregir_cifras(self, out: "AgentReply", messages: list[dict], first: str, dataset: Dataset, text: str,
                         plan: "AgentReply", fuentes: list[str], progress: Callable[[str], None],
                         on_text: Callable[[str], None] | None) -> None:
        """Sin tests no hay frase del código que poner: se le dice al modelo qué cifras no aparecen en lo calculado
        y reescribe UNA vez. Si sigue sin cuadrar (o la llamada falla), se queda su texto con la marca «cifras sin
        comprobar» (out.verificacion["modo"] = "sin_comprobar"). Nunca se escribe texto del código en su lugar."""
        malas = ", ".join(out.verificacion["extrañas"][:8])
        retry = [*messages, {"role": "assistant", "content": first},
                 {"role": "user", "content": f"[ANALISIS] Estas cifras de tu respuesta no aparecen en las tablas: {malas}. "
                                             "Reescribe la respuesta usando solo cifras que estén en las tablas o en "
                                             "«Cifras clave», copiadas tal cual. No hagas cuentas."}]
        progress("write")
        try:
            res = self.llm.chat(retry, None, context={"kind": "analyze", "retry": True, "dataset": dataset, "text": text,
                                                      "plan": plan}, on_text=on_text)
        except LLMCancelled:
            raise
        except LLMError:
            out.verificacion["modo"] = "sin_comprobar"
            return
        out.add(res)
        second = _plain_answer(res.content).strip()
        if not second:
            out.verificacion["modo"] = "sin_comprobar"
            return
        ok, extrañas = verificar(second, [], extra=fuentes)
        out.message = second
        out.verificacion = {"ok": ok, "extrañas": extrañas, "modo": "corregida" if ok else "sin_comprobar"}

    def _say(self, text: str, dataset: Dataset, plan: AgentReply, progress: Callable[[str], None],
             on_text: Callable[[str], None] | None) -> AgentReply:
        """[RESPUESTA]: una frase corta y natural que confirma lo que se ha hecho. Si el modelo falla, el aviso local."""
        t0 = time.perf_counter()
        done = []
        if plan.charts:
            done.append("gráficos creados: " + ", ".join(f"«{s.title or s.type}»" for s, _ in plan.charts))
        if plan.actions:
            done.append("cambios en el tablero: " + ", ".join(str(a.get("op")) for a in plan.actions))
        messages = [{"role": "system", "content": system_prompt(dataset)}, *self._history,
                    {"role": "user", "content": f"[RESPUESTA] Petición: {text}\nHECHO: " + "; ".join(done)}]
        progress("write")
        out = AgentReply(message=plan.message, analyze=True)
        try:
            res = self.llm.chat(messages, None, context={"kind": "say", "dataset": dataset, "text": text, "plan": plan},
                                on_text=on_text)
            out.add(res)
            said = _plain_answer(res.content).strip()
            if said:
                out.message = said
                self._history += [{"role": "user", "content": f"[RESPUESTA] Petición: {text}"},
                                  {"role": "assistant", "content": said}]
                del self._history[:-12]
        except LLMError:
            pass                                             # se queda el aviso local: no vale la pena un error
        out.total_s = time.perf_counter() - t0
        return out

    # ---------------------------------------------------------------- [TABLERO]
    def pick_main(self, dataset: Dataset, text: str, lines: list[str], ids: list[str], pinned: list[str], keep_n: int,
                  progress: Callable[[str], None] | None = None) -> list[str]:
        """Hay más gráficos que huecos: el MODELO elige cuáles se quedan (los fijados siempre). Si falla, se queda
        con los más recientes. Devuelve los ids a conservar, como mucho ``keep_n``."""
        progress = progress or (lambda _p: None)
        progress("prune")
        schema = {"type": "object", "properties": {"keep": {"type": "array", "minItems": 1, "maxItems": keep_n,
                                                            "items": {"type": "string", "enum": ids}}},
                  "required": ["keep"], "additionalProperties": False}
        messages = [{"role": "system", "content": system_prompt(dataset)}, *self._history,
                    {"role": "user", "content": f"[TABLERO] Caben {keep_n}. PETICIÓN: {text}\nGRÁFICOS:\n" + "\n".join(lines)}]
        try:
            res = self.llm.chat(messages, schema, context={"kind": "prune", "dataset": dataset, "ids": ids})
            chosen = [i for i in extract_json(res.content).get("keep", []) if i in ids]
        except LLMError:
            chosen = []
        keep = [i for i in ids if i in pinned]                       # fijados primero, siempre
        keep += [i for i in chosen if i not in keep]
        keep += [i for i in reversed(ids) if i not in keep]          # si el modelo eligió pocos: los más recientes
        return keep[:max(keep_n, len(pinned))] if len(pinned) >= keep_n else keep[:keep_n]

    # ------------------------------------------------------------ [PROPUESTAS]
    def suggest(self, dataset: Dataset, progress: Callable[[str], None] | None = None,
                followup: bool = False) -> tuple[list[str], AgentReply]:
        """2 peticiones de ejemplo hechas por el modelo para ESTE csv. Si falla, las deterministas."""
        progress = progress or (lambda _p: None)
        # Al abrir el CSV, hasta el primer token solo está leyendo el prompt: orbe de lectura. Tras cada turno el
        # prompt ya está en caché: directamente "preparando propuestas".
        progress("suggest" if followup else "read")
        t0 = time.perf_counter()
        if followup:  # tras cada turno: la siguiente pregunta razonable según lo que ya se ha hablado
            messages = [{"role": "system", "content": system_prompt(dataset)}, *self._history,
                        {"role": "user", "content": "[PROPUESTAS] Propón lo siguiente que tendría sentido preguntar tras esta conversación "
                                                    "(profundizar, comparar, buscar la causa o mirar otra dimensión), sin repetir lo ya preguntado."}]
        else:
            messages = [{"role": "system", "content": system_prompt(dataset)}, {"role": "user", "content": "[PROPUESTAS]"}]
        stats = AgentReply(message="")
        try:
            res = self.llm.chat(messages, suggestions_schema(), context={"kind": "suggest", "dataset": dataset},
                                on_first=lambda _k: progress("suggest"))
            stats.add(res)
            items = [str(s).strip() for s in extract_json(res.content).get("suggestions", []) if str(s).strip()]
        except LLMError:
            items = []
        stats.total_s = time.perf_counter() - t0
        return (items[:2] or static_suggestions(dataset)), stats

    # -------------------------------------------------------------- [LIMPIEZA]
    def review_fixes(self, dataset: Dataset, fixes: list, progress: Callable[[str], None] | None = None
                     ) -> tuple[list[str], str, AgentReply]:
        """El modelo aprueba (o no) los arreglos que propone cleaning.py. Si algo falla, no se aprueba nada:
        sin el visto bueno del modelo el CSV se queda como está."""
        progress = progress or (lambda _p: None)
        progress("clean")
        t0 = time.perf_counter()
        ids = [f.id for f in fixes]
        listing = "\n".join(f.line() for f in fixes)
        messages = [{"role": "system", "content": system_prompt(dataset)},
                    {"role": "user", "content": f"[LIMPIEZA] Arreglos propuestos:\n{listing}"}]
        schema = {"type": "object", "properties": {
            "approve": {"type": "array", "items": {"type": "string", "enum": ids}},
            "message": {"type": "string", "maxLength": 240}},
            "required": ["approve", "message"], "additionalProperties": False}
        stats = AgentReply(message="")
        try:
            res = self.llm.chat(messages, schema, context={"kind": "clean", "dataset": dataset, "fixes": fixes})
            stats.add(res)
            obj = extract_json(res.content)
        except LLMError:
            return [], "", stats
        approved = [i for i in (obj.get("approve") or []) if i in ids]
        message = str(obj.get("message") or "").strip() if approved else ""
        stats.total_s = time.perf_counter() - t0
        return approved, message, stats

    def _remember(self, text: str, reply: AgentReply) -> None:
        # Historial compacto: la petición y las plantillas que funcionaron (cortas).
        obj: dict = {"charts": [t for t in reply.templates
                                if not (isinstance(t, dict) and ("analisis" in t or "modelo" in t))],
                     "analyze": reply.analyze}
        if reply.tests:
            obj["tests"] = reply.tests
        if reply.modelo:
            obj["modelo"] = reply.modelo
        if reply.actions:
            obj["actions"] = reply.actions
        if reply.estudio:
            obj["estudio"] = True
        if reply.queries:
            obj["queries"] = reply.queries
        asst = json.dumps(obj, ensure_ascii=False)
        self._history += [{"role": "user", "content": f"[PLAN] PETICIÓN: {text}"}, {"role": "assistant", "content": asst}]
        del self._history[:-12]


def _local_message(reply: AgentReply) -> str:
    """Aviso corto que compone el programa (el modelo no lo genera: ahorra segundos de generación)."""
    if not reply.charts:
        if reply.actions or reply.queries:
            return "Hecho."
        return "No he podido generar ese gráfico." if reply.errors or reply.templates == [] else "Hecho."
    titles = [f"«{s.title or s.type}»" for s, _ in reply.charts]
    listed = titles[0] if len(titles) == 1 else ", ".join(titles[:-1]) + " y " + titles[-1]
    return f"Listo: {listed}."


def _plain_answer(content: str) -> str:
    """La respuesta de análisis debe ser texto; si el modelo devolvió igualmente un JSON con "message", lo desenvolvemos."""
    text = content.strip()
    if text.startswith("{"):
        try:
            obj = extract_json(text)
            if isinstance(obj.get("message"), str) and obj["message"].strip():
                return obj["message"].strip()
        except LLMError:
            pass
    return text
