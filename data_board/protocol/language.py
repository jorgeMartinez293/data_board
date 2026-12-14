"""Chat languages. The agent works in English; a `Language` only says how to talk to the user.

To add one: create the `Language` below and add it to LANGUAGES. It needs its name in English (for the prompt), its
number format, a few everyday words to recognise it, the patterns that classify a request, and the program's own
sentences. Nothing else in the agent depends on the language.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field


def plain(text: str) -> str:
    """Lower case, no accents, '_' and punctuation as spaces: to look for words and column names in a request."""
    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[_\W]+", " ", t)


def _rx(words: str) -> re.Pattern:
    return re.compile(rf"\b({words})\b")


@dataclass(frozen=True)
class Language:
    code: str
    name: str                                # in English, for the prompt
    decimal: str
    thousands: str
    common: frozenset[str]                   # everyday words that give the language away
    asks: re.Pattern                         # starts of a question or request for information (plain text)
    draws: re.Pattern                        # words of "draw it" or "arrange the board" (plain text)
    topics: dict[str, re.Pattern] = field(default_factory=dict)  # query op -> words that request it explicitly
    normality: re.Pattern = re.compile(r"(?!)")
    texts: dict[str, str] = field(default_factory=dict)
    adds: re.Pattern = re.compile(r"(?!)")   # words of "add it to what is on screen" (plain text)
    together: re.Pattern = re.compile(r"(?!)")   # words of "all of it in one chart" (plain text)
    gap: re.Pattern = re.compile(r"(?!)")        # "difference between two columns" (plain text)
    derived: re.Pattern = re.compile(r"(?!)")    # one quantity made of several columns: gap, ratio, % change, total
    signed: re.Pattern = re.compile(r"(?!)")     # the request says which side is larger: the sign matters


SPANISH = Language(
    "es", "Spanish", ",", ".",
    frozenset("el la los las de del que y en un una por para con como cual cuales cuanto cuantos hay es son se al "
              "mas entre segun muestra dame haz grafico media a este esta estos estas lo su sin sobre".split()),
    re.compile(r"^ ?(dame|danos|dejame|cuentame|hablame|explica(me)?|indica(me)?|senala(me)?|enumera|calcula|halla|encuentra|"
               r"busca|informacion|datos|y que|y cual|que|cual(es)?|cuant[oa]s?|como|por que|quien(es)?|donde|cuando|"
               r"en que|l[oa]s \d+|hay|existen?|es|son|dime|resume|analiza|interpreta|compara|predice|estima|comprueba|"
               r"puedes (decir|ver|sacar|contar)|se puede (decir|sacar))\b"),
    re.compile(r"\b(grafic\w*|diagrama\w*|plot|dibuj\w*|muestra(me|nos)?|ensena(me|nos)?|haz(me)?|crea(me)?|genera(me)?|"
               r"pon(er|me)?|ampli\w*|agrand\w*|reduc\w*|encog\w*|quita\w*|elimina\w*|borra\w*|muev\w*|mover|fija\w*|desfija\w*|coloca\w*|ordena\w*|"
               r"distribuye|distribuir|pestanas|rejilla|mas (grande|peque\w*)|pantalla completa|centrate|limpia\w*)\b"),
    {"describe": _rx(r"medias?|promedio|mediana|moda|rango|desviacion|varianza|dispersion|estadistic\w*|tipica|asimetria|curtosis"),
     "quantiles": _rx(r"percentil\w*|cuantil\w*|cuartil\w*"),
     "corr": _rx(r"matriz de correlaci\w*|todas las correlaci\w*"),
     "missing": _rx(r"nulos?|vacios?|faltan(tes)?|missing|huecos"),
     "unique": _rx(r"cardinalidad|valores (distintos|unicos|diferentes)|(distintos|unicos) por columna"),
     "quality": _rx(r"errores|error|fallos?|erratas?|typos?|calidad|inconsistenc\w*|duplicad\w*|atipic\w*|outliers?|"
                    r"sucios?|mal escrit\w*")},
    _rx(r"normal(es|idad)?|gaussian\w*|campana de gauss"),
    {"done": "Hecho.", "failed": "No he podido generar ese gráfico.", "ready": "Listo: {items}.", "and": " y ",
     "quote": "«{}»", "nulls_chart": "Nulos por columna", "unique_chart": "Valores distintos por columna",
     "top_chart": "{col}: más frecuentes", "agg_chart": "{agg} de {col} por {by}", "count_chart": "Registros por {by}",
     "cut_top": "{shown} de {every} valores de {x}: los de mayor valor", "cut_low": "{shown} de {every} valores de {x}: los de menor valor",
     "cut_some": "{shown} de {every} valores de {x}",
     "cut_message": "En «{title}» se ven {cut}; el botón del gráfico muestra el resto.",
     "cut_more": "{shown} de {every} · Ver todas", "cut_more_cap": "{shown} de {every} · Ver las {all} mayores",
     "cut_less": "{all} de {every} · Ver solo {shown}",
     "by_chart": "{cols} por {x}", "dist_chart": "Distribución de {col}", "vs_chart": "{y} frente a {x}",
     "sum": "Suma", "mean": "Media", "median": "Mediana", "count": "Recuento", "min": "Mínimo", "max": "Máximo"},
    adds=_rx(r"anad\w*|agreg(a|ar|ame|anos|alo|ala)|incorpora\w*|tambien|ademas|junto (a|al|con)|al lado|y otr[oa]s?"),
    together=_rx(r"(un|una) (solo|sola|unico|unica|mism[oa]) (grafic[oa]|figura|lienzo)|(el|la) mism[oa] (grafic[oa]|figura)|"
                 r"grafic[oa] (unic[oa]|conjunt[oa]|combinad[oa])|juntas|juntos|superpuest\w*|a la vez"),
    gap=_rx(r"diferencias?|brechas?|distancias?|desfases?"),
    derived=_rx(r"diferencias?|brechas?|distancias?|desfases?|ratios?|cocientes?|razon entre|proporcion entre|variacion\w*|"
                r"respecto (a|al|de|del)|en relacion (a|al|con)|por cada|sumando|suma de|sumad[oa]s|total conjunto|"
                r"juntando|en conjunto|combinad[oa]s"),
    signed=_rx(r"cuanto mas|cuanto menos|mas \w+ que|menos \w+ que|supera\w*|por encima|por debajo|con signo|net[oa]|saldo|"
               r"resta\w*"),
)

ENGLISH = Language(
    "en", "English", ".", ",",
    frozenset("the of and in to is are a an for with what which how does do there between by show me chart on from "
              "this that be can it".split()),
    re.compile(r"^ ?(give|tell|explain|calculate|compute|find|information|data|and what|what|which|how|why|who|where|when|"
               r"is|are|was|were|does|do|did|can|could|would|will|should|has|have|summari[sz]e|analy[sz]e|interpret|compare|"
               r"predict|forecast|estimate|test|check|describe|(the )?top \d+|the \d+)\b"),
    re.compile(r"\b(charts?|graphs?|plots?|draw|show|create|make|generate|put|enlarge|bigger|smaller|shrink|remove|delete|"
               r"move|pin|unpin|arrange|sort|tabs|grid|full screen|focus on|clear|histogram|pie|scatter ?plot)\b"),
    {"describe": _rx(r"means?|averages?|median|mode|range|deviation|variance|dispersion|statistics|skewness|kurtosis"),
     "quantiles": _rx(r"percentiles?|quantiles?|quartiles?"),
     "corr": _rx(r"correlation matrix|all correlations"),
     "missing": _rx(r"nulls?|empty values?|missing( values?)?|gaps"),
     "unique": _rx(r"cardinality|(distinct|unique|different) values"),
     "quality": _rx(r"errors?|mistakes?|typos?|data quality|inconsisten\w*|duplicates?|duplicated|outliers?|dirty|misspel\w*")},
    _rx(r"normal(ity|ly)?( distribut\w*)?|gaussian|bell curve"),
    {"done": "Done.", "failed": "I could not make that chart.", "ready": "Ready: {items}.", "and": " and ", "quote": "“{}”",
     "nulls_chart": "Nulls per column", "unique_chart": "Distinct values per column", "top_chart": "{col}: most frequent",
     "agg_chart": "{agg} of {col} by {by}", "count_chart": "Rows by {by}",
     "cut_top": "{shown} of {every} values of {x}: the highest", "cut_low": "{shown} of {every} values of {x}: the lowest",
     "cut_some": "{shown} of {every} values of {x}",
     "cut_message": "“{title}” shows {cut}; the button on the chart shows the rest.",
     "cut_more": "{shown} of {every} · Show all", "cut_more_cap": "{shown} of {every} · Show the top {all}",
     "cut_less": "{all} of {every} · Show only {shown}",
     "by_chart": "{cols} by {x}", "dist_chart": "Distribution of {col}", "vs_chart": "{y} vs {x}", "sum": "Sum", "mean": "Mean", "median": "Median",
     "count": "Count", "min": "Minimum", "max": "Maximum"},
    adds=_rx(r"add|also|too|as well|alongside|besides|in addition|next to"),
    together=_rx(r"(one|a single|single|the same) (chart|graph|plot|figure)|together|overlaid|overlay|combined (chart|graph|plot)|same axes"),
    gap=_rx(r"differences?|gaps?|spread|distance between"),
    derived=_rx(r"differences?|gaps?|spread|distance between|ratios?|relative to|per each|percent(age)? change|change between|"
                r"summing|added together|combined|in total"),
    signed=_rx(r"how much (more|less)|more than|less than|\w+er than|exceeds?|exceeding|above|below|signed|net|minus|subtract\w*"),
)

LANGUAGES = {x.code: x for x in (SPANISH, ENGLISH)}
DEFAULT = SPANISH   # the interface is in Spanish


def detect(text: str, fallback: Language = DEFAULT) -> Language:
    """The chat language of a request, by its everyday words. Ties and unknown languages keep `fallback`."""
    if re.search(r"[¿¡ñ]", text):
        return SPANISH
    words = plain(text).split()
    score = {x.code: sum(w in x.common for w in words) for x in LANGUAGES.values()}
    best = max(score, key=score.get)
    return LANGUAGES[best] if score[best] > score[fallback.code] else fallback


def other_language(answer: str, lang: Language) -> str:
    """What to say to the model when a whole answer is not in the language of the chat; "" when it is."""
    words = plain(answer).split()
    score = {x.code: sum(w in x.common for w in words) for x in LANGUAGES.values()}
    best = max(score, key=score.get)
    return f"the whole text (write it in {lang.name})" if best != lang.code and score[best] > 3 + 2 * score[lang.code] else ""


_PROMISE = re.compile(r"(?:perm[ií]teme|d[eé]jame|voy a|necesito|let me|I(?:'ll| will| need to)) (?:\w+ ){0,2}?(?:re(?:hac|constru|calcul|intent|do|build|run|try)\w*)"
                      r"|\breintentar[eé]\b|\bI'll retry\b", re.I)


def promise(answer: str) -> str:
    """There is no second turn by itself: "let me redo this" leaves the user waiting. "" when it promises nothing."""
    return f"\"{m[0]}\" (nothing else will run: say what the RESULTS do show)" if (m := _PROMISE.search(answer)) else ""


def is_question(text: str, lang: Language | None = None) -> bool:
    """Does the user want an answer (not only a chart)? Safety net for when the model says answer=false."""
    lang = lang or detect(text)
    t = plain(text)
    if lang.draws.search(t):
        return False
    return "?" in text or bool(lang.asks.match(t))


_UNIT = re.compile(r"(?<=\d)\s?(ppb|ppm|[µμ]g/m[³3]|mg/dL|g/dL|lbs?|kg)(?!\w)", re.I)
_MONEY = re.compile(r"\s?[€£¥$](?!\d)|[€£¥$](?=\d)")


def drop_invented_units(text: str, sources: list[str]) -> str:
    """The model likes to write "302 €" for a column called "amount", or "19 ppb" for one called "Ozone". What the data
    and the user never mention goes."""
    said = " ".join(sources)
    text = text if _MONEY.search(said) else _MONEY.sub("", text)
    return _UNIT.sub(lambda m: m[0] if re.search(rf"(?<![^\W\d_]){re.escape(m[1])}(?![^\W\d_])", said, re.I) else "", text)


_NUMBER = re.compile(r"(?<![\w.,])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d{5,})(?![\w]|[.,]\d)")


def english_values(texts: list[str]) -> set[float]:
    """Figures of the results, which are always written the English way: "8.255" is never eight thousand."""
    return {float(t.replace(",", "")) for x in texts for t in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", x)}


def localize(text: str, lang: Language, known: set[float] | None = None) -> str:
    """Figures copied from the (English) results -> the number format of the chat language. `known` are the values
    given to the model: they settle whether "1,234" means 1234 or 1.234 when it already wrote it its own way."""
    if lang.decimal == ".":
        return text
    known = known or set()

    def one(m: re.Match) -> str:
        t = m.group(1)
        whole, _, frac = t.replace(",", "").partition(".")
        if "," in t and "." not in t and t.count(",") == 1:
            # results never end in a decimal zero, so "8,200" is 8200 even if an 8.2 is known
            if t.startswith("0") or (float(t.replace(",", ".")) in known and float(whole) not in known and t[-1] != "0"):
                return t                                             # already a decimal comma
        if "," not in t and len(frac) == 3 and whole != "0" and float(t) not in known and float(whole + frac) in known:
            whole, frac = whole + frac, ""                           # it wrote 1.234 for 1234
        if len(whole) > 4:
            whole = re.sub(r"(?<=\d)(?=(\d{3})+$)", lang.thousands, whole)
        return whole + (lang.decimal + frac if frac else "")

    return _NUMBER.sub(one, text)
