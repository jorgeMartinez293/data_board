"""The agent: from a sentence of the user to validated charts, tests and models, and from there to an answer.

    ask()      [PLAN]    request -> JSON plan (what to compute) -> the program resolves it, computes it and draws it
    analyze()  [ANSWER]  question + computed results -> the answer, in the language of the chat, with checked figures
    suggest / pick_main / review_fixes: [SUGGEST], [BOARD], [CLEAN]

The model works in English with the vocabulary of `protocol/`; the chat language only matters when the request is read
(protocol/language.py) and when the answer is shown. Every call has the SAME system message (guide + dataset profile),
so the server reads it once per dataset and the rest of the calls start in about half a second.

Nothing here imports pywebview: it can be tested with a fake server.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable

import polars as pl
from pydantic import ValidationError

from .avance import informar
from .builder import build_payload
from .data import DataError, downsample, prepare
from .llm import LLMCancelled, LLMError, extract_json
from .profile import Dataset, profile_text, suggestions as static_suggestions
from .facts import chart_facts, shown_of_all
from .queries import MAX_QUERIES, run_queries
from .repair import repair
from .spec import ChartSpec, chart_key
from .estudio import chat as study_chat
from . import subset
from .protocol import computed
from .protocol.complete import complete, event_problems
from .protocol.digest import fitted_models, result_digest, stand_outs
from .protocol.guide import system_prompt
from .protocol.language import (DEFAULT, LANGUAGES, Language, detect, drop_invented_units, english_values, is_question, localize, other_language, promise,
                                plain as _plain)
from .protocol.numbers import num as fmt_num
from .protocol.plan import (columns_of, complete_comparison, default_title, distinct_titles, one_chart, joint_model, keep_the_rest, normalize, periods_ahead, ranking_instead, repeated_rows, resolve_model, resolve_stats,
                            peaks, unexplained)
from .stats import Familia, verificar
from .stats import enlace as stats_link
from .modelos import Almacen
from .modelos import enlace as modelos_link
from .modelos.moments import moment_problems, names as predictor_names
from .template import MAX_CHARTS, response_schema, suggestions_schema, to_draft

TABLE_ROWS = 30
SERIES_POINTS = 12
# Said again at the very end because the same rule in the guide, thousands of tokens earlier, was not followed.
ANSWER_LENGTH = "Write 2-4 short sentences, 70 words at most, unless the question asks for detail."

def queries_to_charts(queries: list[dict], ds: Dataset, lang: Language = DEFAULT) -> tuple[list[dict], list[dict]]:
    """Si un dato se puede mostrar en un gráfico, se muestra: ``top`` y ``agg`` pasan a ser plantillas de barras.
    Devuelve (gráficos nuevos, consultas que se quedan: las que no son dibujables)."""
    charts, keep = [], []
    names = {c.name: c for c in ds.columns}
    t = lang.texts
    for q in queries:
        op, by, col, group = q.get("op"), q.get("by"), q.get("col"), None
        if isinstance(by, list):                          # "by sex and activity": the second one is the colour of the bars
            by, group = (*by, None, None)[:2]
            q = {**q, "by": by}
        n = q.get("n") or 10
        had = len(charts)
        if op == "top" and col in names:
            charts.append({"type": "bar", "title": t["top_chart"].format(col=col), "x": col, "agg": "count", "sort": "-y", "limit": n})
        elif op == "agg" and by in names:
            num = col in names and names[col].kind == "numeric"
            agg = q.get("agg") or ("sum" if num else "count")
            few = names[by].n_unique <= 30                # all of them: "how much did it grow from 1949?" needs every year
            years = names[by].kind == "date" or names[by].kind == "numeric" and few
            tpl = {"type": "bar", "x": by, "agg": agg if num else "count", "sort": "x" if years else "-y",
                   **({} if few and not q.get("n") else {"limit": n}),
                   "title": t["agg_chart"].format(agg=t.get(agg, agg), col=col, by=by) if num else t["count_chart"].format(by=by)}
            if num:
                tpl["y"] = col
            if group in names:
                tpl["group"] = group
            charts.append(tpl)
        else:
            keep.append(q)
        if len(charts) > had and q.get("filters"):
            charts[-1]["filters"] = q["filters"]
    return charts, keep


_LEFT_OUT = re.compile(r"\b(aparte|adem[aá]s|salvo|excepto|menos|sin|besides|apart|other than|except|without)\b", re.I)


def mentioned_columns(text: str, ds: Dataset) -> list[str]:
    """Columnas del dataset nombradas en la petición (como palabra entera; 'precio_unitario' == 'precio unitario')."""
    plain = f" {_plain(text)} "
    out = []
    for c in ds.columns:
        key = _plain(c.name).strip()
        if len(key) >= 3 and f" {key} " in plain:
            out.append(c.name)
    return out


def auto_queries(text: str, ds: Dataset, lang: Language | None = None) -> list[dict]:
    """Consultas que la petición pide EXPLÍCITAMENTE ("¿cuál es la media de importe?", "¿hay erratas en el csv?").
    No dependen de que el modelo se acuerde de pedirlas: se calculan siempre. Solo en preguntas (nunca cuando el
    usuario pide dibujar o gestionar el tablero), para no forzar un análisis que no se ha pedido."""
    lang = lang or detect(text)
    plain = _plain(text)
    for c in mentioned_columns(text, ds):      # a column called "error rate" does not ask for a quality review
        plain = plain.replace(_plain(c).strip(), " ")
    hits = {op for op, rx in lang.topics.items() if rx.search(plain)}
    if lang.draws.search(plain):   # pide dibujar: solo las propiedades del dataset (el programa las dibuja él mismo)
        hits &= {"missing", "unique"}
    elif not (is_question(text, lang) or "quality" in hits):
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
    if any(q.get("op") == "describe" and q.get("col") for q in second):   # the model knew which column: no need for all
        narrowed = {q.get("col") for q in second if q.get("filters")}
        first = [q for q in first if q != {"op": "describe"} and not (q.get("op") == "describe" and q.get("col") in narrowed)]
    for q in [*first, *second]:
        key = (q.get("op"), q.get("col"), q.get("by"), q.get("agg"), q.get("formula"), tuple(q.get("cols") or ()), str(q.get("filters") or ""))
        if key not in seen:
            seen.add(key)
            out.append(q)
    return out[:MAX_QUERIES]


HISTORY_CHARS = 36_000   # ~11,000 tokens: with the system message and a turn's results it fits a 32K context

_CHART_ERRORS = (ValidationError, DataError, ValueError, pl.exceptions.PolarsError)  # a chart that cannot be built


# ------------------------------------------------------------------ resultado
@dataclass
class AgentReply:
    message: str
    charts: list[tuple[ChartSpec, dict]] = field(default_factory=list)  # (spec, payload) válidos
    errors: list[str] = field(default_factory=list)  # gráficos descartados tras los reintentos
    analyze: bool = False  # el usuario hizo una pregunta: falta la respuesta con datos
    brief: bool = False  # petición de ver/gestionar: el modelo redacta UNA frase corta (sin análisis de datos)
    direct: bool = False  # contestó con palabras sobre algo ya calculado en el chat: no hay nada más que hacer
    missing: str = ""  # lo que la pregunta necesita y el dataset no tiene (lo dice el modelo en [PLAN])
    tables: list[str] = field(default_factory=list)  # tablas (texto) de los gráficos y consultas, para el análisis
    actions: list[dict] = field(default_factory=list)  # acciones sobre el tablero que pidió el modelo
    queries: list[dict] = field(default_factory=list)
    columns: list[dict] = field(default_factory=list)  # columnas calculadas nuevas (FormulaOp.to_dict)
    dataset: Dataset | None = None  # el dataset con esas columnas, si hubo alguna
    lang: Language = DEFAULT  # idioma en que escribió el usuario
    tests: list[dict] = field(default_factory=list)  # peticiones al motor estadístico (bloque stats del [PLAN], ya resuelto)
    reasons: list[str] = field(default_factory=list)  # por qué se eligió cada test (alineado con tests)
    results: list = field(default_factory=list)  # ResultadoTest de esas peticiones (y el del modelo)
    modelo: dict = field(default_factory=dict)  # bloque model del [PLAN], ya traducido y limpio
    estudio: bool = False  # el usuario pide un estudio completo
    study: "study_chat.ChatStudy | None" = None  # ese estudio, ya calculado; analyze() redacta sus conclusiones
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
    """Celda de la tabla que lee el modelo: 4 cifras significativas, nunca «0.00» para valores pequeños."""
    if v is None:
        return "-"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return fmt_num(v, 4)
    return str(v)[:40]


def table_text(df: pl.DataFrame, rows: int = TABLE_ROWS) -> str:
    """Tabla corta separada por « | »."""
    head = df.head(rows)
    lines = [" | ".join(head.columns)] + [" | ".join(_cell(v) for v in row) for row in head.iter_rows()]
    return "\n".join(lines)


def table_digest(spec: ChartSpec, df: pl.DataFrame, raw: pl.DataFrame | None = None) -> str:
    """La tabla que dibuja un gráfico, para que el modelo pueda leer los números. ``df`` debe ser la tabla COMPLETA
    (``prepare(..., sample=False)``): las cifras clave no pueden salir de la muestra del dibujo."""
    if spec.analisis is not None:   # gráfico de un test: lo que cuenta es su resultado, no las filas
        return result_digest(stats_link.ejecutar_cacheado(df, spec.analisis.peticion))
    if spec.modelo is not None:     # gráfico de un modelo: igual, sus cifras
        return result_digest(modelos_link.ejecutar_cacheado(df, spec.modelo.peticion))
    facts = chart_facts(spec, df, raw)
    body = more = ""
    if spec.type in ("line", "area") and df.height > TABLE_ROWS:      # a long series: points spread along it, not its start
        step = (df.height - 1) / (SERIES_POINTS - 1)
        body = table_text(df[[round(i * step) for i in range(SERIES_POINTS)]])
        more = f"\n({SERIES_POINTS} evenly spaced points of {df.height})"
    elif spec.type != "scatter" or not facts:                         # raw rows of the file say nothing to the model
        body = table_text(df)
        more = f"\n... ({df.height} rows in total)" if df.height > TABLE_ROWS else ""
    return "\n".join(x for x in (f"## CHART {spec.title or spec.type}", body + more, facts) if x)


MAX_ALL = 300   # «Ver todas»: como mucho tantas categorías (con más, barras de menos de 1 px)


def _all_categories(spec: ChartSpec, dataset: Dataset, cut: tuple[int, int], t: dict) -> dict:
    """A chart that leaves values of x out says so ("recorte", also for the reply) and, for bars, carries the rest:
    chart.js draws them all in the same space when asked (thin bars, names only in the tooltip)."""
    shown, every = cut
    key = {"-y": "cut_top", "y": "cut_low"}.get(spec.transform.sort or "", "cut_some")
    out: dict[str, Any] = {"recorte": t[key].format(shown=shown, every=every, x=spec.encoding.x)}
    if spec.type != "bar":
        return out
    whole = spec.model_copy(deep=True)
    whole.transform.limit = MAX_ALL
    opt = build_payload(whole, prepare(whole, dataset.df, sample=False))["option"]
    axis = opt["yAxis"] if spec.style.orientation == "horizontal" else opt["xAxis"]
    n = len(axis["data"])
    out["todas"] = {"cats": axis["data"], "series": [s["data"] for s in opt["series"]],
                    "mas": t["cut_more" if n >= every else "cut_more_cap"].format(shown=shown, every=every, all=n),
                    "menos": t["cut_less"].format(shown=shown, every=every, all=n)}
    return out


# --------------------------------------------------------------------- agente
class ChartAgent:
    def __init__(self, llm, max_retries: int = 2, language: str = "auto"):
        """``language``: idioma del chat ("es", "en"...) o "auto": el de cada mensaje del usuario."""
        self.llm = llm
        self.language = language
        self._last_lang = DEFAULT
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
        """Restaura un historial guardado: solo mensajes válidos (rol user/assistant, texto), hasta HISTORY_CHARS."""
        ok = [{"role": m["role"], "content": m["content"]} for m in (items or [])
              if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)]
        self._history[:] = ok
        self._trim_history()

    def _remember(self, *messages: dict) -> None:
        """Adds messages EXACTLY as they were sent or received: the server recognises the conversation and only reads
        what is new (a rewritten message makes it read everything after it again)."""
        self._history += messages
        self._trim_history()

    def _trim_history(self) -> None:
        """Over budget, half of the conversation goes at once: trimming a little every turn would break the cache
        every turn. Cuts at the start of a request, never between a question and its answer."""
        sizes = [len(m["content"]) for m in self._history]
        if sum(sizes) <= HISTORY_CHARS:
            return
        starts = [i for i, m in enumerate(self._history) if m["role"] == "user" and m["content"].startswith("[PLAN]")]
        keep = next((i for i in starts if sum(sizes[i:]) <= HISTORY_CHARS // 2), starts[-1] if starts else len(sizes))
        del self._history[:keep]

    def _lang(self, text: str | None = None) -> Language:
        if self.language in LANGUAGES:
            return LANGUAGES[self.language]
        if text:
            self._last_lang = detect(text, self._last_lang)
        return self._last_lang

    # -- validación + construcción de UN gráfico
    @staticmethod
    def _build(template: dict, dataset: Dataset, texts: dict | None = None) -> tuple[ChartSpec, dict, pl.DataFrame]:
        """Devuelve (spec, payload, tabla COMPLETA). El payload usa la tabla recortada para dibujar; la tabla
        completa es la que va a table_digest/facts, para que las cifras no salgan de una muestra."""
        spec = ChartSpec.model_validate({**to_draft(template, dataset), "source": dataset.source.model_dump(), "version": 1})
        full = prepare(spec, dataset.df, sample=False)  # usa el DataFrame ya cargado: no relee el fichero
        payload = build_payload(spec, downsample(spec, full), dataset.df)
        if cut := shown_of_all(spec, full, dataset.df):      # never leave values out silently
            payload.update(_all_categories(spec, dataset, cut, texts or DEFAULT.texts))
        return spec, payload, full

    def _profile_charts(self, reply: "AgentReply", dataset: Dataset) -> None:
        """Propiedades del dataset (nulos / valores distintos por columna) se DIBUJAN con el perfil, no con una columna
        de datos: el modelo suele confundirlas (p. ej. «nulos por columna» agrupado por la columna «producto»)."""
        for op, view, title, noun in (("missing", "nulos", reply.lang.texts["nulls_chart"], ("nulo", "null", "missing")),
                                      ("unique", "distintos", reply.lang.texts["unique_chart"], ("distint", "unique"))):
            if not any(q.get("op") == op for q in reply.queries):
                continue
            if view == "nulos" and not dataset.df.null_count().sum_horizontal().item():
                continue                               # sin nulos no hay nada que dibujar: lo dice el texto
            tpl = {"type": "bar", "title": title, "view": view, "x": "columna", "y": view, "sort": "-y", "limit": 30}
            try:
                spec, payload, df = self._build(tpl, dataset, reply.lang.texts)
            except _CHART_ERRORS:
                continue
            # un gráfico del modelo con ese tema (p. ej. «Nulos por tipo de producto») queda sustituido por este
            n = len(reply.charts)
            keep = [i for i, (s, _) in enumerate(reply.charts) if not any(w in (s.title or "").lower() for w in noun)]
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
        chosen = [(stats_link.limpiar(p, cols), why) for p, why in resolve_stats(reply.tests, dataset, text)]
        pets = [p for p, _ in chosen if p.get("test")]
        reasons = [why for p, why in chosen if p.get("test")]
        auto = stats_link.automaticos(text, nums, mentioned_columns(text, dataset), pets) if not pets else []
        reply.tests = (pets + auto)[:stats_link.MAX_TESTS]
        reply.reasons = (reasons + ["normality was asked"] * len(auto))[:len(reply.tests)]
        if not reply.tests:
            return
        reply.analyze = True
        progress("tests")
        t0 = time.perf_counter()
        new: list[tuple[ChartSpec, dict]] = []
        normal_cols: set[str] = set()
        seen = {chart_key(s) for s, _ in reply.charts}
        for i, (pet, why) in enumerate(zip(reply.tests, reply.reasons)):
            informar(" · ".join(str(x) for x in (pet.get("test"), pet.get("col")) if x),
                     i, len(reply.tests))
            r = stats_link.ejecutar_cacheado(dataset.df, {**pet, "pregunta": text}, familia=self.familia)
            reply.results.append(r)
            reply.tables.append(result_digest(r, why))
            if r.estado != "ok":
                continue
            if r.test in stats_link.NORMALIDAD and pet.get("col"):
                normal_cols.add(pet["col"])
            snapshot = r.to_dict()   # tal como se dibuja ahora: el histórico lo reconstruye de aquí, sin recalcular
            alone = len(reply.tests) == 1 and not reply.modelo       # several results: one chart each, or they do not fit
            for g, payload in stats_link.graficos(r, stats_link.GRAFICOS_POR_TEST if alone else 1):
                spec = ChartSpec(type="analisis", title=subset.titled(payload.get("titulo"), pet), source=dataset.source,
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

    def _run_study(self, reply: "AgentReply", dataset: Dataset, text: str, progress: Callable[[str], None]) -> None:
        """A complete study: every step is computed here and the conclusions are written in analyze()."""
        t0 = time.perf_counter()
        try:
            reply.study = study = study_chat.run(self.llm, dataset, text, reply.lang, self.almacen, progress)
        except study_chat.ObjetivoInvalido as exc:
            reply.tables.append(f"The study could not start: {exc.motivo}"
                                + (f" Columns that can be studied: {', '.join(exc.candidatos)}" if exc.candidatos else ""))
            reply.analyze = True
            return
        reply.analyze, reply.results, reply.modelo_resultado = True, study.results, study.model
        reply.tables = [f"## COMPLETE STUDY {study.study.titulo}", *study.findings]
        reply.charts = study.charts
        reply.templates = [{}] * len(study.charts)
        reply.panels = [None] * len(study.charts)
        for call in study.writer.llamadas:
            reply.prompt_tokens += call["prompt_tokens"] or 0
            reply.completion_tokens += call["gen_tokens"] or 0
        reply.build_s += time.perf_counter() - t0

    def _run_modelo(self, reply: "AgentReply", dataset: Dataset, text: str,
                    progress: Callable[[str], None] = lambda _p: None) -> None:
        """Ajusta (o compara, predice, explica) el modelo pedido. Su resultado va al [ANALISIS] y al histórico (vista
        con todos los gráficos); al tablero, la predicción y el diagnóstico principal, delante de todo."""
        cols = [c.name for c in dataset.columns]
        specs = {i: m["spec"] for i, m in self.almacen.modelos.items()}
        cols += [n for s in specs.values() for n in predictor_names(s.get("predictores")) if n not in cols]   # "hora" of a study
        pet = modelos_link.limpiar(resolve_model(reply.modelo, text), cols, list(specs))
        pet = complete_comparison(keep_the_rest(pet, specs), specs)
        if pet.get("filtros"):
            pet["filtros"] = subset.resolve(dataset, pet["filtros"])
            fixed = {f["column"] for f in pet["filtros"] if f["op"] == "=="}      # one value left: it explains nothing
            for part in (pet, *(pet.get("candidatos") or [])):
                if part.get("predictores"):
                    part["predictores"] = [p for p in part["predictores"] if (p.get("col") if isinstance(p, dict) else p) not in fixed]
        if (pet.get("prediccion") or {}).get("unidad"):
            pet = periods_ahead(pet, subset.keep(dataset.df, pet.get("filtros") or []))
        reply.modelo = pet
        if not pet:
            return
        reply.analyze = True
        progress("model")
        t0 = time.perf_counter()
        r = modelos_link.ejecutar_cacheado(dataset.df, {**pet, "pregunta": text}, familia=self.familia,
                                           almacen=self.almacen)
        reply.results.append(r)
        rows = stand_outs(r, subset.keep(dataset.df, pet.get("filtros") or [])) if r.estado == "ok" else ""
        reply.tables.append(result_digest(r) + (f"\n{rows}" if rows else ""))
        if r.estado == "ok" and pet.get("accion") != "explicar":   # explicar no reajusta: sus gráficos ya existen
            reply.modelo_resultado = r.to_dict()
            seen = {chart_key(s) for s, _ in reply.charts}
            new = []
            for peticion, g, payload in modelos_link.graficos(r):
                spec = ChartSpec(type="modelo", title=subset.titled(payload.get("titulo"), peticion), source=dataset.source,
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
            msg = "; ".join(f"{'.'.join(map(str, e['loc'])) or '(root)'}: {e['msg']}" for e in exc.errors())
        else:
            msg = str(exc)
        return msg.replace("encoding.", "").replace("transform.", "")  # el modelo usa la plantilla plana

    # ------------------------------------------------------------------ [PLAN]
    def ask(self, text: str, dataset: Dataset, board_summary: list[str] | None = None,
            progress: Callable[[str], None] | None = None, board_ids: list[str] | None = None) -> AgentReply:
        t_all = time.perf_counter()
        progress = progress or (lambda _p: None)
        lang = self._lang(text)
        board = "\n" + "\n".join(board_summary) if board_summary else " empty"
        if board_ids and not lang.adds.search(_plain(text)):
            # next to the request: from the guide alone the model forgets it as the conversation grows
            board += "\n(These charts are from earlier requests: if this plan brings its own, remove them, also those on the same column.)"
        modelos = fitted_models(self.almacen, dataset.df)
        extra = ("MODELS:\n" + "\n".join(modelos) + "\n") if modelos else ""
        if dataset.formulas:
            extra += "CALCULATED COLUMNS:\n" + "\n".join(computed.describe(dataset)) + "\n"
        messages = [{"role": "system", "content": system_prompt(dataset)}, *self._history,
                    {"role": "user", "content": f"[PLAN] BOARD:{board}\n{extra}REQUEST: {text}"}]
        asked = len(messages) - 1

        said = [text, *(m["content"].rsplit("REQUEST: ", 1)[1] for m in self._history if m["role"] == "user" and "REQUEST: " in m["content"])]
        reply = AgentReply(message="", lang=lang)
        given = dataset
        first = True   # still no valid plan: everything in the JSON counts; afterwards, only corrected charts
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
                raw = extract_json(res.content)
            except LLMError as exc:
                if first and self._direct_answer(reply, res.content, text, dataset):
                    break                      # it explained something already computed in this conversation
                if attempt > self.max_retries:
                    raise
                messages += [{"role": "assistant", "content": res.content},
                             {"role": "user", "content": f"[PLAN] That was not valid JSON ({exc.detail[:200]}). Reply only with the JSON object."}]
                continue

            raw = complete(raw, dataset, text)
            subset.share(raw, text)
            if first:
                if raw.get("columns"):
                    progress("columns")
                computed.unsigned_gaps(dataset, raw.get("columns"), text)
                dataset, ops, problems = computed.add_columns(dataset, raw.get("columns"), said, lang.code == "es")
                made = [str(c.get("name") or "").strip() for c in raw.get("columns") or [] if isinstance(c, dict)]
                computed.use_derived(dataset, raw, [m for m in made if any(f["column"] == m for f in dataset.formulas)])
                problems += computed.derived_problems(dataset, raw, text)
                problems += computed.calc_problems(dataset, raw.get("queries"), said) + subset.problems(dataset, raw)
                problems += event_problems(raw, dataset) + computed.undefined(dataset, raw)
                problems += moment_problems(dataset.df, raw.get("model"), {i: m["spec"] for i, m in self.almacen.modelos.items()})
                reply.columns += ops
                if ops:
                    reply.dataset = dataset
                if problems and attempt <= self.max_retries:
                    messages += [{"role": "assistant", "content": res.content},
                                 {"role": "user", "content": "[PLAN] This is not valid:\n" + "\n".join(f"- {p}" for p in problems)
                                  + "\nReturn the same JSON, complete, with that corrected."}]
                    continue
                pending_errors = problems
                for key in ("stats", "queries"):
                    raw[key] = [q for q in raw.get(key) or [] if not subset.problems(dataset, {key: [q]})]
                if subset.problems(dataset, {"model": raw.get("model")}):
                    raw["model"] = {}
            obj = normalize(raw, [c.name for c in dataset.columns])
            if first:
                obj["charts"], joined = one_chart(obj.get("charts") or [], bool(lang.together.search(_plain(text))))
                if joined:     # its sentence speaks of the charts it wrote ("three separate charts"), not of the one drawn
                    obj["message"] = ""
            reply.message = reply.message or str(obj.get("message") or "").strip()  # si el servidor no fuerza el esquema
            reply.analyze = reply.analyze or bool(obj.get("answer")) or is_question(text, lang)
            if first:
                reply.missing = str(obj.get("missing") or "").strip()
                reply.analyze = reply.analyze or bool(reply.missing)   # hay que explicarlo con palabras
            if first:  # en los reintentos solo se corrigen gráficos: acciones y consultas no se repiten
                reply.actions = [a for a in (obj.get("actions") or []) if isinstance(a, dict)][:6]
                reply.queries = [q for q in (obj.get("queries") or []) if isinstance(q, dict)][:4]
                reply.tests = [q for q in (obj.get("stats") or []) if isinstance(q, dict)][:stats_link.MAX_TESTS]
                reply.modelo = obj.get("model") if isinstance(obj.get("model"), dict) else {}
                if obj.get("study") is True:   # estudio completo: lo prepara el estudio guiado, no este plan
                    reply.estudio, reply.analyze = True, False
                    reply.tests, reply.modelo, reply.queries, reply.actions = [], {}, [], []
                    break
                if not reply.missing and not reply.tests and not reply.modelo:
                    reply.missing = self._second_look(reply, messages, res.content, text, dataset, raw)
                    if reply.missing:                      # what it computed answers another question
                        dataset, reply.dataset, reply.analyze = given, None, True
                        reply.columns, reply.queries, obj["charts"] = [], [], []
            failed: list[tuple[dict, str]] = []
            t_b = time.perf_counter()
            tpls = list(obj.get("charts") or [])
            bad_formulas, pending_errors = pending_errors if first else [], []
            if first:  # top/agg se pueden dibujar: se hacen gráfico y dejan de ser consulta
                extra, reply.queries = queries_to_charts(reply.queries, dataset, lang)
                tpls += extra
            for tpl in tpls:
                if isinstance(tpl, dict) and not tpl.get("title"):
                    tpl["title"] = default_title(tpl, lang.texts)
            distinct_titles(tpls, lang.texts)
            if tpls:
                progress("build")   # only when there are charts to draw: a data edit or a plain answer has none
            for tpl in tpls[:MAX_CHARTS]:
                try:
                    spec, payload, df = self._build(tpl, dataset, lang.texts)
                except _CHART_ERRORS as exc:
                    # Antes de gastar otra llamada al modelo: ¿tiene un arreglo mecánico? (repair.py)
                    fixed, notes = repair(tpl, dataset)
                    try:
                        if not notes:
                            raise exc
                        spec, payload, df = self._build(fixed, dataset, lang.texts)
                    except _CHART_ERRORS:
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

            first = False
            if not failed:
                pending_errors = bad_formulas
                break
            pending_errors = [f"«{(d.get('title') or d.get('type')) if isinstance(d, dict) else 'chart'}»: {e}" for d, e in failed]
            if attempt > self.max_retries or reply.tests or reply.modelo:
                break          # a test or a model already answers: an extra chart is not worth another call
            fix = "\n".join(f"- {e}" for e in pending_errors)
            messages += [{"role": "assistant", "content": res.content},
                         {"role": "user", "content": "[PLAN] These charts are not valid:\n" + fix +
                          "\nReturn the same JSON with ONLY the corrected charts. Use only columns of the dataset."}]

        if reply.estudio:
            self._run_study(reply, dataset, text, progress)
        if reply.estudio or reply.direct:
            reply.total_s = time.perf_counter() - t_all
            self._remember(*messages[asked:], {"role": "assistant", "content": res.content})
            return reply
        reply.queries = merge_queries(auto_queries(text, dataset, lang), reply.queries)
        self._profile_charts(reply, dataset)
        reply.tests, ranking = ranking_instead(reply.tests, mentioned_columns(text, dataset), dataset)
        reply.queries += ranking
        joint = joint_model(reply.tests, dataset)
        named = [c for c in mentioned_columns(text, dataset) if c != (reply.modelo or {}).get("target")]
        if reply.modelo and not joint and len(named) > 1 and not _LEFT_OUT.search(text):     # "how do age and income affect y?"
            joint = {"target": reply.modelo.get("target"), "predictors": named, "selection": "none"}
        if not reply.modelo or joint and joint["target"] == reply.modelo.get("target") and set(reply.modelo) <= {"target", "filters"}:
            reply.modelo = {**(reply.modelo or {}), **joint}   # the question names its factors: an automatic selection could leave them out
        self._run_tests(reply, dataset, text, progress)
        self._run_modelo(reply, dataset, text, progress)
        asked_of = [*reply.tests, reply.modelo or {}]
        used, only = columns_of(asked_of), next((p["filtros"] for p in asked_of if p.get("filtros")), [])
        rows = replace(dataset, df=subset.keep(dataset.df, only)) if only else dataset
        note = repeated_rows(rows, used) if reply.results else ""
        if note and not any(p.get("sujeto") or p.get("fecha") for p in asked_of):
            reply.tables.append(note)
        if reply.results:
            reply.tables += [x for x in (peaks(rows, reply.tests), unexplained(dataset, used, text)) if x]
        if reply.queries:  # resúmenes sobre todos los datos -> al [ANALISIS] (de ahí que se fuerce el análisis)
            reply.tables += run_queries(dataset, reply.queries)
            reply.analyze = True
        if reply.columns:
            reply.tables.insert(0, "## NEW COLUMNS\n" + "\n".join(computed.describe(dataset, reply.columns)))
        plan = json.dumps(raw, ensure_ascii=False)
        older = [f for f in dataset.formulas if f not in reply.columns and f'"{f["column"]}"' in plan]
        if warned := [x for x in computed.describe(dataset, older) if "WARNING" in x]:
            reply.tables.append("\n".join(warned))
        if not reply.analyze and not reply.message:
            reply.message = _local_message(reply)           # respaldo; la frase real la redacta el modelo en analyze()
            reply.brief = bool((reply.charts or reply.actions or reply.columns) and not pending_errors)
        if not reply.analyze:   # its sentence was written before the chart: «de cada provincia» when some are left out
            cut = [lang.texts["cut_message"].format(title=sp.title or sp.type, cut=pl["recorte"])
                   for (sp, pl), tpl in zip(reply.charts, reply.templates)
                   if pl.get("recorte") and isinstance(tpl, dict) and not tpl.get("limit") and not tpl.get("view")]
            reply.message = " ".join([reply.message, *cut]).strip()
        reply.errors = pending_errors
        reply.total_s = time.perf_counter() - t_all
        self._remember(*messages[asked:], {"role": "assistant", "content": res.content})
        return reply

    def _second_look(self, reply: AgentReply, messages: list[dict], plan: str, text: str, dataset: Dataset, raw: dict) -> str:
        """"How much does each teacher earn?" over a table of pupils: the plan takes the nearest column without a word. The model
        does see it when asked about its own plan. Returns what the data lack, or "". It is not kept in the conversation."""
        if not (what := computed.to_check(dataset, raw, mentioned_columns(text, dataset))):
            return ""
        try:
            res = self.llm.chat([*messages, {"role": "assistant", "content": plan},
                                 {"role": "user", "content": f"[CHECK] The plan computes: {what}"}], None,
                                context={"kind": "check", "dataset": dataset, "text": text, "messages": messages})
            reply.add(res)
            verdict = extract_json(res.content)
            return str(verdict.get("not_in_data") or "").strip() if verdict.get("data_hold_it") is False else ""
        except LLMCancelled:
            raise
        except LLMError:
            return ""                                      # the plan stands: this is only a second opinion

    def _sources(self, text: str, dataset: Dataset, tables: list[str] = ()) -> list[str]:
        """Everything the program has given the model: this turn, the profile and what was computed earlier in the chat."""
        return [text, *tables, profile_text(dataset), *(m["content"] for m in self._history if m["role"] == "user")]

    def _direct_answer(self, reply: AgentReply, content: str, text: str, dataset: Dataset) -> bool:
        """The model answered the [PLAN] with words. Valid only if there is a previous result to talk about and every
        figure comes from it: that saves two calls. Otherwise it has to ask for the computation."""
        said = _plain_answer(content).strip()
        if "{" in said or len(said) < 20 or not any(m["content"].startswith("[ANSWER]") for m in self._history):
            return False
        sources = self._sources(text, dataset)
        if not verificar(said, [], extra=sources)[0]:
            return False
        reply.message = localize(drop_invented_units(said, sources), reply.lang, english_values(sources))
        reply.direct = True
        return True

    # -------------------------------------------------------------- [ANALISIS]
    def analyze(self, text: str, dataset: Dataset, plan: AgentReply,
                progress: Callable[[str], None] | None = None,
                on_text: Callable[[str], None] | None = None) -> AgentReply:
        """Segunda llamada: con las tablas calculadas, redacta la respuesta a la pregunta."""
        progress = progress or (lambda _p: None)
        t0 = time.perf_counter()
        if plan.brief and not plan.analyze:
            return self._say(text, dataset, plan, progress, on_text)
        if plan.study:
            return self._report(text, plan, progress, on_text)
        data = "\n\n".join(plan.tables) or "(nothing was computed: answer from the dataset profile)"
        if plan.missing:
            data = f"MISSING: {plan.missing}\n\n{data}"
        messages = [{"role": "system", "content": system_prompt(dataset)}, *self._history,
                    {"role": "user", "content": f"[ANSWER] LANGUAGE: {plan.lang.name}\nQUESTION: {text}\n\nRESULTS:\n{data}"
                                             f"\n\n{ANSWER_LENGTH}"}]
        fuentes = self._sources(text, dataset, plan.tables)
        shown = self._shown(plan.lang, fuentes, on_text)
        progress("analyze")
        res = self.llm.chat(messages, None, context={"kind": "analyze", "dataset": dataset, "text": text, "plan": plan},
                            on_text=shown, on_first=lambda kind: progress("think" if kind == "reasoning" else "write"))
        out = AgentReply(message="", analyze=True)
        out.add(res)
        out.message = _plain_answer(res.content)
        if out.message.startswith(("{", "```")):        # rare: a plan instead of an answer. Asked once more
            res = self.llm.chat([*messages, {"role": "assistant", "content": res.content},
                                 {"role": "user", "content": f"[ANSWER] LANGUAGE: {plan.lang.name}\nThat is JSON. Answer the "
                                                             "question in plain text from the RESULTS."}],
                                None, context={"kind": "analyze", "dataset": dataset, "text": text, "plan": plan}, on_text=shown)
            out.add(res)
            out.message = _plain_answer(res.content)
            if out.message.startswith(("{", "```")):
                out.message = self._respaldo(plan) or _local_message(plan)
        if not self._verificar_cifras(out, plan, fuentes):
            self._corregir_cifras(out, messages, res.content, dataset, text, plan, fuentes, progress, shown)
        self._remember(messages[-1], {"role": "assistant", "content": out.message})   # before localising: as the model wrote it
        if out.verificacion["ok"]:
            out.message = localize(drop_invented_units(out.message, fuentes), plan.lang, english_values(fuentes))
        out.total_s = time.perf_counter() - t0
        return out

    def _report(self, text: str, plan: AgentReply, progress: Callable[[str], None],
                on_text: Callable[[str], None] | None) -> AgentReply:
        """The conclusions of a study, with the checks of the study: figures, direction and which factors matter."""
        progress("analyze")
        t0, before = time.perf_counter(), len(plan.study.writer.llamadas)
        out = AgentReply(message="", analyze=True)
        out.message, check = plan.study.report()
        out.message = drop_invented_units(out.message, [text, *plan.tables])
        out.verificacion = {"ok": bool(check.get("ok")), "extrañas": check.get("extrañas") or [],
                            "modo": check.get("modo") or ("corregida" if check.get("intentos", 1) > 1 else "comprobada")}
        for call in plan.study.writer.llamadas[before:]:
            out.prompt_tokens += call["prompt_tokens"] or 0
            out.completion_tokens += call["gen_tokens"] or 0
        if on_text:
            on_text(out.message)
        self._remember({"role": "user", "content": f"[ANSWER] LANGUAGE: {plan.lang.name}\nQUESTION: {text}\n\nRESULTS:\n"
                                                   + "\n".join(plan.tables)}, {"role": "assistant", "content": out.message})
        out.total_s = time.perf_counter() - t0
        return out

    @staticmethod
    def _shown(lang: Language, sources: list[str], on_text: Callable[[str], None] | None) -> Callable[[str], None] | None:
        """El texto en streaming, con las cifras ya en el formato del idioma del chat."""
        if on_text is None:
            return None
        known = english_values(sources)
        return lambda partial: on_text(localize(drop_invented_units(partial, sources), lang, known))

    @staticmethod
    def _verificar_cifras(out: "AgentReply", plan: "AgentReply", fuentes: list[str]) -> bool:
        """Toda cifra de la respuesta debe salir de lo calculado en este turno: resultados de los tests, tablas de
        los gráficos, cifras clave, consultas, perfil o la propia pregunta (se aceptan redondeos)."""
        ok, extrañas = verificar(out.message, [r for r in plan.results if hasattr(r, "estado")], extra=fuentes)
        if told := [x for x in (other_language(out.message, plan.lang), promise(out.message)) if x]:
            ok, extrañas = False, [*extrañas, *told]
        out.verificacion = {"ok": ok, "extrañas": extrañas, "modo": "comprobada"}
        return ok

    def _corregir_cifras(self, out: "AgentReply", messages: list[dict], first: str, dataset: Dataset, text: str,
                         plan: "AgentReply", fuentes: list[str], progress: Callable[[str], None],
                         on_text: Callable[[str], None] | None) -> None:
        """Se le dice al modelo qué cifras no aparecen en lo calculado y reescribe UNA vez. Si sigue sin cuadrar (o la
        llamada falla): con tests o modelos, va la conclusión que redacta el código ("sustituida"); sin ellos, se queda
        su texto con la marca «cifras sin comprobar» ("sin_comprobar")."""
        malas = ", ".join(out.verificacion["extrañas"][:8])
        retry = [*messages, {"role": "assistant", "content": first},
                 {"role": "user", "content": f"[ANSWER] LANGUAGE: {plan.lang.name}\nThese figures or claims of your answer are not "
                                             f"in the RESULTS: {malas}. Write the answer again using only figures copied from the "
                                             "RESULTS. Do not compute, and call nothing significant unless a test in them says so."}]
        progress("write")
        second = ""
        try:
            res = self.llm.chat(retry, None, context={"kind": "analyze", "retry": True, "dataset": dataset, "text": text,
                                                      "plan": plan}, on_text=on_text)
            out.add(res)
            second = _plain_answer(res.content).strip()
        except LLMCancelled:
            raise
        except LLMError:
            pass
        if second:
            ok, extrañas = verificar(second, [r for r in plan.results if hasattr(r, "estado")], extra=fuentes)
            if ok and not other_language(second, plan.lang) and not promise(second):
                out.message, out.verificacion = second, {"ok": True, "extrañas": [], "modo": "corregida"}
                return
            out.verificacion["extrañas"] = extrañas
        respaldo = self._respaldo(plan)
        if respaldo:
            out.message, out.verificacion["modo"] = respaldo, "sustituida"
        else:
            out.message, out.verificacion["modo"] = second or out.message, "sin_comprobar"

    @staticmethod
    def _respaldo(plan: "AgentReply") -> str:
        """Las conclusiones de los tests y modelos del turno, redactadas por el código."""
        resultados = [r for r in plan.results if hasattr(r, "estado")]
        if plan.lang.code != "es":        # los textos del motor están en español: en otro idioma, las líneas del digest
            return "\n".join(localize("\n".join(result_digest(r).splitlines()[1:4]), plan.lang) for r in resultados)
        partes = []
        for r in resultados:
            if r.estado == "ok":
                frase = (r.conclusion or {}).get("frase") or ""
                partes.append(" ".join([frase, *[f"Aviso: {a}" for a in (r.avisos or [])[:2]]]).strip())
            else:
                alt = f" Alternativa: {r.alternativa}." if r.alternativa else ""
                partes.append(f"No se pudo calcular «{r.test}»: {r.motivo or 'no aplica con estos datos'}.{alt}")
        return "\n".join(p for p in partes if p)

    def _say(self, text: str, dataset: Dataset, plan: AgentReply, progress: Callable[[str], None],
             on_text: Callable[[str], None] | None) -> AgentReply:
        """[RESPUESTA]: una frase corta y natural que confirma lo que se ha hecho. Si el modelo falla, el aviso local."""
        t0 = time.perf_counter()
        done = []
        if plan.charts:
            done.append("charts created: " + ", ".join(f"«{s.title or s.type}»" for s, _ in plan.charts))
        done += [f'new column "{c["column"]}" = {c["formula"]}' for c in plan.columns]
        if plan.actions:
            done.append("board changes: " + ", ".join(str(a.get("op")) for a in plan.actions))
        messages = [{"role": "system", "content": system_prompt(dataset)}, *self._history,
                    {"role": "user", "content": f"[SAY] LANGUAGE: {plan.lang.name}\nREQUEST: {text}\nDONE: " + "; ".join(done)}]
        progress("write")
        out = AgentReply(message=plan.message, analyze=True)
        try:
            res = self.llm.chat(messages, None, context={"kind": "say", "dataset": dataset, "text": text, "plan": plan},
                                on_text=on_text)
            out.add(res)
            said = _plain_answer(res.content).strip()
            if said and not said.isupper():
                out.message = said
                self._remember(messages[-1], {"role": "assistant", "content": said})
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
                    {"role": "user", "content": f"[BOARD] {keep_n} fit. REQUEST: {text}\nCHARTS:\n" + "\n".join(lines)}]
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
                        {"role": "user", "content": f"[SUGGEST] LANGUAGE: {self._lang().name}\nWhat would make sense to ask next after this "
                                                    "conversation (go deeper, compare, look for the cause, another angle), without repeating."}]
        else:
            messages = [{"role": "system", "content": system_prompt(dataset)}, {"role": "user", "content": f"[SUGGEST] LANGUAGE: {self._lang().name}"}]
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
                    {"role": "user", "content": f"[CLEAN] LANGUAGE: {self._lang().name}\nPROPOSED FIXES:\n{listing}"}]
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


def _local_message(reply: AgentReply) -> str:
    """Aviso corto que compone el programa (el modelo no lo genera: ahorra segundos de generación)."""
    t = reply.lang.texts
    if not reply.charts:
        if reply.actions or reply.queries:
            return t["done"]
        return t["failed"] if reply.errors or reply.templates == [] else t["done"]
    titles = [t["quote"].format(s.title or s.type) for s, _ in reply.charts]
    listed = titles[0] if len(titles) == 1 else ", ".join(titles[:-1]) + t["and"] + titles[-1]
    return t["ready"].format(items=listed)


def _plain_answer(content: str) -> str:
    """La respuesta de análisis debe ser texto; si el modelo devolvió igualmente un JSON con "message", lo desenvolvemos."""
    text = re.sub(r"^\[?(?:SAY|ANSWER)\]?:?\s+", "", content.strip())      # the label of the request, copied
    if text.startswith("{"):
        try:
            obj = extract_json(text)
            if isinstance(obj.get("message"), str) and obj["message"].strip():
                return obj["message"].strip()
        except LLMError:
            pass
    words = re.split(r'\n\s*(?:```\w*\s*)?\{"(?:charts|stats|model|queries|columns|answer)"', text)[0].strip()
    return words or text                       # it sometimes adds a new plan after the answer: not for the user
