"""Revisión DETERMINISTA de un CSV: una sola pasada que encuentra los problemas y, cuando hay un arreglo seguro,
lo describe. La usan dos sitios:

  quality.py   el texto de la consulta "quality" (lo que el modelo lee para explicar los fallos)
  cleaning.py  los arreglos que el modelo aprueba y que se aplican sobre una COPIA del fichero

Cada ``Finding`` es un problema con su mensaje (en español, con ejemplos) y, opcionalmente, un arreglo
(``fix``: tipo + parámetros). Sin arreglo = solo aviso (p. ej. atípicos: pueden ser reales).

Las reglas son GENERALES (formatos, vocabularios estándar, relaciones entre columnas), no casos concretos: se
validan con dos bancos de CSV sucios, uno hecho a mano (examples/sucios) y otro generado a ciegas
(examples/sucios_ciegos), para no ajustarse a unos pocos ejemplos.

Problemas que se buscan
  fichero    título/notas encima de la cabecera, pies de página, filas con campos de más, cabecera repetida,
             filas vacías (los de lectura los resuelve profile.load_dataset y aquí solo se informan)
  números    como texto con adornos: "1.234,50 €", "EUR 62500", "12%", "(0.06)", "5.6M", "45 cm", "2.312 (p)",
             OCR ("1O5"); decimales con punto y coma mezclados; unidades mezcladas de la misma familia (g/kg,
             m/cm) -> a la mayoritaria; monedas mezcladas (solo aviso); mezcla de escalas (m y cm, notas 0-10/0-100)
  vacíos     NULL, NaN, n/d, "..", ":", "-"... escritos como texto; centinelas (-9999, 999, -1)
  fechas     como texto, formatos mezclados, meses en español ("3-ene-2024", "ene-24"), números de serie de Excel
  texto      espacios (también NBSP y dobles), la misma categoría con distinta escritura, sinónimos estándar
             (sí/no, sexo, países), erratas, mojibake, formatos de código inconsistentes ("PT-019" vs "pt 019"),
             duraciones con formatos mezclados
  códigos    ceros a la izquierda perdidos (CP de 4 cifras), códigos largos guardados como número
  columnas   vacías, constantes, duplicadas, misma medida en otra escala, par código↔nombre, concatenación de
             otras dos, nombres con espacios o repetidos
  filas      repetidas, totales, incoherencias (mín > máx, fechas en orden imposible, total ≠ cantidad × precio)
  valores    atípicos extremos (3×IQR), negativos en columnas casi siempre positivas
Nada lanza excepciones: una comprobación que falla se salta.
"""

from __future__ import annotations

import difflib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import polars as pl

from .profile import BIG_ROWS, STAT_SAMPLE, Dataset
import unicodedata


def norm(s) -> str:
    """Clave de categoría: sin mayúsculas, tildes, espacios ni signos; otras letras (µ, ß...) se conservan para no
    juntar «µg/dL» con «g/dL»."""
    t = unicodedata.normalize("NFKD", str(s))
    return "".join(ch for ch in t if not unicodedata.combining(ch) and ch.isalnum()).lower()

TEXT_SAMPLE = 3000        # valores distintos que se miran para decidir el tipo de una columna de texto
TYPO_MAX_UNIQUE = 400     # por encima, son identificadores: no se buscan erratas
PAIR_MAX_COLS = 40        # columnas que se comparan por pares (redundancias)
SENTINELS = {-9999, -999, -99, 999, 9999, 99999, 999999}
NULL_TOKENS = {"null", "nan", "none", "na", "n/a", "n.a.", "n/d", "nd", "s/d", "-", "--", "---", "?", "..", "...", ":",
               "sin dato", "sin datos", "missing", "#n/a", "#n/d", "#¡valor!", "#value!", "#div/0!", "nil", "(null)"}
TOTAL_WORDS = re.compile(r"(?i)^(total(es)?|suma|sum|grand total|totals?)\b")
_MOJIBAKE = re.compile(r"Ã[\u0080-¿]|Â[ -¿]|â€")
CODE_NAME = re.compile(r"(?i)(^|[_\s-])(id|cp|zip|postal|codigo[_\s-]?postal|tel|telefono|teléfono|phone|movil|móvil|"
                       r"dni|nif|cif|nie|ean|barcode|gtin|isbn|iban|cuenta|account|sku|ref|referencia)([_\s-]|$)")

# --- números con adornos
_CURRENCY_SYM = {"€": "EUR", "$": "USD", "£": "GBP", "¥": "JPY"}
_CURRENCY_CODE = re.compile(r"(?i)^(EUR|USD|GBP|JPY|CHF|MXN|ARS|COP|CLP|BRL)\s*|\s*(EUR|USD|GBP|JPY|CHF|MXN|ARS|COP|CLP|BRL)$")
_FLAG = re.compile(r"\s*(\([a-zA-Z]{1,2}\)|\*+|†)$")
_MULT = {"k": 1e3, "K": 1e3, "mil": 1e3, "M": 1e6, "MM": 1e6, "mill": 1e6, "millones": 1e6, "B": 1e9, "bn": 1e9}
UNIT_FAMILIES = {
    "masa": {"mg": 0.001, "g": 1.0, "gr": 1.0, "kg": 1000.0, "lb": 453.592, "lbs": 453.592},
    "longitud": {"mm": 0.001, "cm": 0.01, "m": 1.0, "km": 1000.0},
    "volumen": {"ml": 0.001, "cl": 0.01, "l": 1.0},
    "tiempo": {"s": 1.0, "seg": 1.0, "min": 60.0, "h": 3600.0},
    "energia": {"wh": 1.0, "kwh": 1e3, "mwh": 1e6, "gwh": 1e9},
}
_UNIT_OF = {u: fam for fam, us in UNIT_FAMILIES.items() for u in us}
_OTHER_UNITS = {"ud", "uds", "u", "pcs", "pts", "km/h", "m2", "m²", "m3", "m³", "w", "kw", "°c", "ºc", "ºf", "°f",
                "años", "anos", "dias", "días", "x"}
_NUM_CORE = re.compile(r"^[-+]?\d[\d.,]*$|^[-+]?[.,]\d+$")
_OCR = re.compile(r"^[\dOolI|]+$")

# --- fechas
_ES_MONTHS = {"ene": "Jan", "feb": "Feb", "mar": "Mar", "abr": "Apr", "may": "May", "jun": "Jun", "jul": "Jul",
              "ago": "Aug", "sep": "Sep", "set": "Sep", "oct": "Oct", "nov": "Nov", "dic": "Dec"}
_EN_MONTHS = {m.lower(): m for m in ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]}
_MONTH_WORD = re.compile(r"(?i)\b(ene|feb|mar|abr|may|jun|jul|ago|sept?|set|oct|nov|dic|jan|apr|aug|dec)[a-zé]*\.?")
_DATE_FMTS = ["%Y-%m-%d", "%Y/%m/%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y", "%m-%d-%Y", "%d.%m.%Y", "%d/%m/%y",
              "%m/%d/%y", "%Y%m%d", "%d-%b-%Y", "%d %b %Y", "%d-%b-%y", "%b-%y", "%b %Y", "%b-%Y", "%Y-%m",
              "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%d/%m/%Y %H:%M"]

# --- vocabularios estándar (sinónimos que significan lo mismo)
BOOL_TRUE = {"true", "t", "yes", "y", "si", "sí", "s", "1", "verdadero", "v", "x"}
BOOL_FALSE = {"false", "f", "no", "n", "0", "falso"}
SEX = [{"hombre", "h", "varon", "varón", "masculino", "male", "man", "hombres"},
       {"mujer", "f", "femenino", "female", "woman", "mujeres"}]
COUNTRIES = [
    {"españa", "espana", "spain", "es", "esp"}, {"portugal", "pt", "prt", "por"}, {"francia", "france", "fr", "fra"},
    {"italia", "italy", "it", "ita"}, {"alemania", "germany", "de", "deu", "ger"},
    {"reino unido", "united kingdom", "uk", "gb", "gbr"}, {"estados unidos", "united states", "usa", "us", "eeuu", "ee.uu."},
    {"kenia", "kenya", "ke", "ken"}, {"etiopia", "etiopía", "ethiopia", "et", "eth"}, {"mexico", "méxico", "mx", "mex"},
    {"marruecos", "morocco", "ma", "mar"}, {"paises bajos", "países bajos", "netherlands", "holanda", "nl", "ned", "nld"},
    {"belgica", "bélgica", "belgium", "be", "bel"}, {"argentina", "ar", "arg"}, {"colombia", "co", "col"},
    {"chile", "cl", "chi", "chl"}, {"brasil", "brazil", "br", "bra"}, {"china", "cn", "chn"},
    {"japon", "japón", "japan", "jp", "jpn"}, {"suiza", "switzerland", "ch", "sui", "che"},
    {"irlanda", "ireland", "ie", "irl"}, {"suecia", "sweden", "se", "swe"}, {"noruega", "norway", "no", "nor"},
    {"andorra", "ad", "and"}, {"peru", "perú", "pe", "per"}, {"venezuela", "ve", "ven"}, {"ecuador", "ec", "ecu"},
    {"uganda", "ug", "uga"}, {"tanzania", "tz", "tza", "tan"}, {"eritrea", "er", "eri"},
    {"polonia", "poland", "pl", "pol"}, {"rumania", "rumanía", "romania", "ro", "rou"},
]


@dataclass
class Finding:
    kind: str                 # tipo de problema (= tipo de arreglo si lo hay)
    column: str | None
    message: str
    fix: dict | None = None   # {"kind": ..., ...parámetros}; None = solo aviso
    extra: dict = field(default_factory=dict)


def q(v) -> str:
    return "«" + str(v)[:30] + "»"


def _listed(vals, n=3) -> str:
    return ", ".join(q(v) for v in list(vals)[:n])


def clean_ws(v: str | None) -> str | None:
    if v is None:
        return None
    return re.sub(r"[ \t   ]+", " ", v).strip()


def is_null_token(v: str) -> bool:
    return v.strip().lower() in NULL_TOKENS


def is_code_name(name: str) -> bool:
    return bool(CODE_NAME.search(name))


# ================================================================== números
@dataclass
class Num:
    unit: str | None = None
    currency: str | None = None
    ocr: bool = False
    flag: bool = False


def split_number(v: str) -> tuple[str, Num] | None:
    """Quita los adornos de un número escrito como texto. Devuelve (núcleo numérico, metadatos) o None."""
    s = clean_ws(v)
    meta = Num()
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg, s = True, s[1:-1].strip()
    if re.search(r"\d", s) and _FLAG.search(s):
        meta.flag, s = True, _FLAG.sub("", s).strip()
    m = _CURRENCY_CODE.search(s)
    if m:
        meta.currency, s = (m.group(1) or m.group(2)).upper(), _CURRENCY_CODE.sub("", s).strip()
    for sym, code in _CURRENCY_SYM.items():
        if sym in s:
            meta.currency, s = code, s.replace(sym, "").strip()
    if s.endswith("%"):
        meta.unit, s = "%", s[:-1].strip()
    if s.startswith("(") and s.endswith(")"):
        neg, s = True, s[1:-1].strip()
    mu = re.match(r"^(.*?\d)\s*(°?[^\W\d_]+[23]?(?:/[^\W\d_]+[23]?)?\.?)$", s)
    if mu and mu.group(2) and meta.unit is None and not _OCR.match(s.replace(" ", "")):
        core, unit = mu.group(1), mu.group(2).rstrip(".")
        known = unit_info(unit) is not None or unit.lower() in _OTHER_UNITS
        if unit in _MULT or known:
            meta.unit, s = unit, core.strip()
        else:
            return None
    t = s.replace(" ", "")
    if not _NUM_CORE.match(t):
        if _OCR.match(t) and re.search(r"\d", t) and re.search(r"[OolI|]", t) and len(re.findall(r"\d", t)) >= 2:
            meta.ocr, t = True, t.translate(str.maketrans("OolI|", "00111"))
        else:
            return None
    if neg:
        t = "-" + t.lstrip("-+")
    return t, meta


def _canon_unit(u: str) -> str:
    """Misma unidad escrita distinto: m2/m², ºC/°C, MG/mg."""
    u = u.replace("º", "°")
    u = re.sub(r"(?<=[^\W\d_])2$", "²", re.sub(r"(?<=[^\W\d_])3$", "³", u))
    return u if len(u) == 1 else (u.lower() if unit_info(u) or u.lower() in _OTHER_UNITS else u)


def unit_info(u: str) -> tuple[str, float] | None:
    """Familia y factor de una unidad: 'kg' -> ('masa', 1000); 't/ha' -> ('masa/ha', 1e6). Las de una letra
    distinguen mayúsculas ('M' es millones, 'T' suele ser trimestre); en compuestas, 't' es tonelada."""
    if "/" in u:
        num, den = u.split("/", 1)
        base = {"t": ("masa", 1e6)}.get(num.lower()) or unit_info(num)
        return (f"{base[0]}/{den.lower()}", base[1]) if base and den else None
    fam = _UNIT_OF.get(u) or (_UNIT_OF.get(u.lower()) if len(u) > 1 else None)
    return (fam, UNIT_FAMILIES[fam][u.lower()]) if fam else None


def _core_to_float(t: str, style: str) -> float | None:
    sign = -1.0 if t.startswith("-") else 1.0
    t = t.lstrip("+-")
    dots, commas = t.count("."), t.count(",")
    if dots and commas:
        t = t.replace(".", "").replace(",", ".") if t.rfind(",") > t.rfind(".") else t.replace(",", "")
    elif commas:
        thousands = re.fullmatch(r"\d{1,3}(,\d{3})+", t) and (commas > 1 or style == "us")
        t = t.replace(",", "") if thousands else t.replace(",", ".")
    elif dots:
        thousands = re.fullmatch(r"\d{1,3}(\.\d{3})+", t) and (dots > 1 or style == "eu")
        t = t.replace(".", "") if thousands else t
    try:
        return sign * float(t)
    except ValueError:
        return None


def number_style(cores: list[str]) -> str:
    """'eu' (1.234,5) o 'us' (1,234.5) para los valores ambiguos de una columna: decide la mayoría de los que no lo son."""
    eu = us = 0
    for t in cores:
        t = t.lstrip("+-")
        if "," in t and "." in t:
            eu += t.rfind(",") > t.rfind(".")
            us += t.rfind(".") > t.rfind(",")
        elif "," in t and not re.fullmatch(r"\d{1,3}(,\d{3})+", t):
            eu += 1
        elif "." in t and not re.fullmatch(r"\d{1,3}(\.\d{3})+", t):
            us += 1
    return "eu" if eu > us else "us"


def parse_number(v: str | None, style: str, factors: dict | None = None) -> float | None:
    """Texto -> número con todas las reglas (moneda, %, paréntesis, K/M, unidades, OCR, notas, separadores)."""
    if v is None or is_null_token(v):
        return None
    sp = split_number(v)
    if sp is None:
        return None
    core, meta = sp
    x = _core_to_float(core, style)
    if x is None:
        return None
    if meta.unit in _MULT:
        x *= _MULT[meta.unit]
    elif factors and meta.unit and meta.unit.lower() in factors:
        x *= factors[meta.unit.lower()]
    return x


_HOURS_MIN = re.compile(r"^(\d{1,3})\s*h(?:\s*(\d{1,2})\s*(?:m|min)?)?$", re.I)


_MIN_SEC = re.compile(r"^(\d{1,3})\s*(?:m|min|')\s*([0-5]?\d)\s*(?:s|seg|\"|'')$", re.I)
_TWO_PARTS = re.compile(r"^(\d{1,3}):([0-5]\d)$")


def figures(values: list[str]) -> dict[str, float | None]:
    """Distinct texts of one column -> their number, or None ("NP", "Exempt"). Durations ("3:51:51", "1h 49m") in minutes.
    With several units of one kind (kWh and MWh) all go to the most frequent; of different kinds (€ and $), none is read."""
    split = {v: sp for v in values if (sp := split_number(v))}
    style = number_style([core for core, _ in split.values()])
    units = Counter(m.unit.lower() for _, m in split.values() if m.unit and m.unit not in _MULT)
    kinds, factors = {unit_info(u) for u in units}, {}
    if len(units) > 1 and None not in kinds and len({k for k, _ in kinds}) == 1 and kinds != {("tiempo", 60.0)}:
        kind, main = unit_info(units.most_common(1)[0][0])
        main = 60.0 if kind == "tiempo" else main                        # like the durations, in minutes
        factors = {u: unit_info(u)[1] / main for u in units}
    mixed = len({m.currency for _, m in split.values() if m.currency}) > 1 or (
        len({_canon_unit(u) for u in units}) > 1 and not factors)
    long = [parse_duration(v) for v in values if parse_duration(v)]
    two = [m for v in values if (m := _TWO_PARTS.match(clean_ws(v)))]
    minutes_first = any(int(m[1]) > 23 for m in two) or bool(long) and sum(x.startswith("0:") for x in long) > len(long) / 2
    timed = len(long) + len(two) + sum(bool(_HOURS_MIN.match(clean_ws(v)) or _MIN_SEC.match(clean_ws(v))) for v in values) > len(values) / 4
    out: dict[str, float | None] = {}
    for v in values:
        if (m := _MIN_SEC.match(clean_ws(v))) or timed and minutes_first and (m := _TWO_PARTS.match(clean_ws(v))):
            out[v] = round(int(m[1]) + int(m[2]) / 60, 4)
            continue
        if timed and (m := _TWO_PARTS.match(clean_ws(v))):
            out[v] = int(m[1]) * 60.0 + int(m[2])
            continue
        if mixed or timed and minutes_first and clean_ws(v).isdigit():      # among "0:11:57" and "13:09", what is 1002?
            out[v] = None
            continue
        if hms := parse_duration(v):
            h, m, s = map(int, hms.split(":"))
            out[v] = round(h * 60 + m + s / 60, 4)
        elif hm := _HOURS_MIN.match(clean_ws(v)):
            out[v] = int(hm[1]) * 60.0 + int(hm[2] or 0)
        else:
            out[v] = parse_number(v, style, factors)
    return out


# ================================================================== fechas
def _date_text(v: str) -> str:
    s = clean_ws(v)
    return _MONTH_WORD.sub(lambda m: _ES_MONTHS.get(m.group(1).lower()[:3],
                                                    _EN_MONTHS.get(m.group(1).lower()[:3], m.group(0))), s)


def _try_date(s: str, fmt: str):
    try:
        d = datetime.strptime(s, fmt)
    except ValueError:
        return None
    if not (1900 <= d.year <= 2100):
        return None
    return d if "%H" in fmt else d.date()


def _excel_serial(s: str) -> date | None:
    if re.fullmatch(r"\d{5}(\.0+)?", s):
        n = int(float(s))
        if 20000 <= n <= 60000:
            return date(1899, 12, 30) + timedelta(days=n)
    return None


def date_plan(values: list[str]) -> tuple[float, list[str], bool]:
    """Formatos (en orden de preferencia) que leen la mayoría de los valores. Decide día/mes vs mes/día por los
    valores que no son ambiguos. Devuelve (fracción leída, formatos, admite números de serie de Excel)."""
    vals = [_date_text(v) for v in values if v and v.strip()]
    if not vals:
        return 0.0, [], False
    hits = Counter()
    for s in vals:
        for fmt in _DATE_FMTS:
            if _try_date(s, fmt):
                hits[fmt] += 1
    dayfirst = sum(1 for s in vals if re.match(r"^(1[3-9]|2\d|3[01])[/.-](0?[1-9]|1[0-2])[/.-]", s))
    monthfirst = sum(1 for s in vals if re.match(r"^(0?[1-9]|1[0-2])[/.-](1[3-9]|2\d|3[01])[/.-]", s))
    loser = ("%d/", "%d-", "%d.") if monthfirst > dayfirst else ("%m/", "%m-")
    order = sorted((f for f in _DATE_FMTS if hits[f]), key=lambda f: (f.startswith(loser), -hits[f]))
    parsed = sum(1 for s in vals if any(_try_date(s, f) for f in order))
    excel = sum(1 for s in vals if _excel_serial(s))
    use_excel = bool(excel) and parsed >= 0.5 * len(vals)
    if use_excel:
        parsed += excel
    return parsed / len(vals), order, use_excel


def parse_date(v: str | None, formats: list[str], excel: bool = False):
    if v is None or not str(v).strip() or is_null_token(str(v)):
        return None
    s = _date_text(str(v))
    for fmt in formats:
        d = _try_date(s, fmt)
        if d:
            return d.date() if isinstance(d, datetime) else d
    return _excel_serial(s) if excel else None


# ================================================================ duraciones
_DUR = [re.compile(r"^(\d{1,3}):([0-5]?\d):([0-5]\d)$"), re.compile(r"^(\d{1,3})\.([0-5]\d)\.([0-5]\d)$"),
        re.compile(r"^(\d{1,3})\s*h\s*([0-5]?\d)\s*(?:m|min|'|′)\s*([0-5]?\d)\s*(?:s|seg|\"|″|'')?$", re.I)]


def parse_duration(v: str | None) -> str | None:
    if v is None:
        return None
    s = clean_ws(str(v))
    for rx in _DUR:
        m = rx.match(s)
        if m:
            h, mi, se = (int(x) for x in m.groups())
            return f"{h}:{mi:02d}:{se:02d}"
    return None


# ================================================================== texto
def is_typo_pair(a: str, b: str) -> bool:
    """¿'a' parece una errata de 'b'? No cuando solo cambian números o una palabra corta ("Tienda 1"/"Tienda 2",
    "Categoría A"/"Categoría B"), ni cuando una contiene a la otra con algo añadido ("Insatisfecho"/"Satisfecho",
    "Lácteos sin lactosa"/"Lácteos"): eso son valores distintos, no erratas."""
    if re.sub(r"\d", "", a) == re.sub(r"\d", "", b):
        return False
    ta, tb = a.split(), b.split()
    if len(ta) == len(tb) and len(ta) > 1:
        diff = [(x, y) for x, y in zip(ta, tb) if x != y]
        if all(len(x) <= 2 or len(y) <= 2 for x, y in diff):
            return False
    k1, k2 = norm(a), norm(b)
    ops = [op for op in difflib.SequenceMatcher(None, k1, k2).get_opcodes() if op[0] != "equal"]
    if len(ops) == 1 and ops[0][0] in ("insert", "delete") and max(ops[0][2] - ops[0][1], ops[0][4] - ops[0][3]) >= 2:
        return False  # se añade/quita un trozo entero ("in-satisfecho", "sin lactosa"): son valores distintos
    return len(k1) >= 4 and len(k2) >= 4 and difflib.SequenceMatcher(None, k1, k2).ratio() >= 0.85


def fix_mojibake(v: str | None) -> str | None:
    if v is None or not _MOJIBAKE.search(v):
        return v
    for enc in ("cp1252", "latin-1"):
        try:
            return v.encode(enc).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return v


def _shape(v: str) -> str:
    return re.sub(r"[A-Za-zÁÉÍÓÚÑáéíóúñ]", "A", re.sub(r"\d", "9", v))


def _fit_shape(v: str, template: str, sample: str) -> str | None:
    """Reescribe 'v' con la forma 'template' (p. ej. 'pt_019' con 'AA-999' -> 'PT-019'), si encaja."""
    alnum = re.sub(r"[^A-Za-z0-9]", "", v)
    slots = [c for c in template if c in "A9"]
    if len(alnum) != len(slots):
        return None
    upper = not any(ch.islower() for ch in sample)
    out, i = [], 0
    for c in template:
        if c in "A9":
            ch = alnum[i]
            if (c == "9") != ch.isdigit():
                return None
            out.append(ch.upper() if upper else ch)
            i += 1
        else:
            out.append(c)
    return "".join(out)


def _vocab_map(values: list[str], groups: list[set[str]], min_share: float) -> dict[str, str]:
    """Sinónimos de un vocabulario estándar -> la forma más frecuente de cada grupo en la columna."""
    low = {v: clean_ws(v).lower() for v in values}
    known = [v for v in values if any(low[v] in g for g in groups)]
    if not values or len(known) / len(values) < min_share:
        return {}
    mapping = {}
    for g in groups:
        members = [v for v in values if low[v] in g]  # values va ordenado por frecuencia
        for v in members[1:]:
            mapping[v] = members[0]
    return mapping


# ============================================================ por columna
def _number_finding(name: str, real: list[str], nulls: list[str]) -> Finding | None:
    parsed = {v: split_number(v) for v in real}
    good = [v for v in real if parsed[v] is not None]
    bad = [v for v in real if parsed[v] is None and v.strip().lower() != name.strip().lower()]
    if not good:
        return None
    share = len(good) / len(real)
    if share < 0.6:
        if share >= 0.2 and len(good) >= 2:
            return Finding("mixed", name, f'"{name}": mezcla números y texto ({len(good)} valores numéricos distintos, '
                           f"{len(bad)} de texto, ej. {_listed(bad)}): revisa si es la misma variable")
        return None
    cores = [parsed[v][0] for v in good]
    if all(re.fullmatch(r"\d+", c) for c in cores) and any(c.startswith("0") and len(c) > 1 for c in cores):
        return None  # códigos con ceros a la izquierda
    style = number_style(cores)
    metas = [parsed[v][1] for v in good]
    units = Counter(_canon_unit(m.unit) for m in metas if m.unit and m.unit != "%" and m.unit not in _MULT)
    mults = Counter(m.unit for m in metas if m.unit in _MULT)
    pct = sum(1 for m in metas if m.unit == "%")
    currencies = Counter(m.currency for m in metas if m.currency)
    ocr = [v for v, m in zip(good, metas) if m.ocr]
    flags = [v for v, m in zip(good, metas) if m.flag]
    parts, factors, can_fix = [], None, True
    if len(currencies) > 1:
        parts.append(f"¡mezcla monedas ({', '.join(currencies)})! no son comparables sin convertir: no se toca")
        can_fix = False
    elif currencies:
        parts.append(f"moneda {next(iter(currencies))}")
    if units:
        infos = {u: unit_info(u) for u in units}
        fams = {i[0] if i else None for i in infos.values()}
        if len(units) > 1 and len(fams) == 1 and None not in fams:
            target = units.most_common(1)[0][0]
            factors = {u.lower(): infos[u][1] / infos[target][1] for u in units}
            parts.append(f"unidades mezcladas ({', '.join(units)}): todo pasa a {target}")
        elif len(units) > 1:
            parts.append(f"¡unidades mezcladas que no se pueden convertir ({', '.join(units)})!: no se toca")
            can_fix = False
        else:
            parts.append(f"unidad {next(iter(units))}")
    if pct and pct < len(good):
        plain = [v for v, m in zip(good, metas) if m.unit != "%"]
        pv = [x for x in (parse_number(v, style) for v in plain) if x is not None]
        tiny = [x for x in pv if 0 < abs(x) < 1]
        big = [x for x in (parse_number(v, style) for v in good) if x is not None and abs(x) >= 1]
        # «21 %» junto a «0.21»: alguien escribió la fracción; no se adivina cuál es la escala buena
        if pv and (all(abs(x) <= 1 for x in pv) or (tiny and len(big) >= 0.5 * len(good))):
            parts.append(f"¡mezcla porcentajes ({pct} con %) y fracciones ({len(plain)} como 0.05)!: revisa la escala")
            can_fix = False
    if mults:
        parts.append(f"sufijos {', '.join(mults)} (miles/millones) se multiplican")
    if ocr:
        parts.append(f"letras en lugar de cifras (OCR): {_listed(ocr)}")
    if flags:
        parts.append(f"se quitan las notas pegadas a los números: {_listed(flags)}")
    if nulls:
        parts.append(f"{_listed(nulls)} son vacíos escritos como texto")
    if bad:  # «<1.0», «Bajo», «NP», «25-34»... son información: no se convierte para no perderlos
        parts.append(f"¡{len(bad)} valores no son números ({_listed(bad)})!: no se convierte para no perderlos, revísalos")
        can_fix = False
    conv = [(v, parse_number(v, style, factors)) for v in good[:3]]
    head = f'"{name}": números guardados como texto (ej. ' + ", ".join(f"{q(a)} → {b:g}" for a, b in conv if b is not None) + ")"
    fix = {"kind": "number", "style": style, "factors": factors or {}} if can_fix else None
    return Finding("number", name, "; ".join([head, *parts]), fix, {"style": style, "factors": factors or {}})


def _text_findings(name: str, s: pl.Series) -> list[Finding]:
    out: list[Finding] = []
    vals = s.drop_nulls()
    if vals.is_empty():
        return out

    moji = vals.filter(vals.str.contains(_MOJIBAKE.pattern))
    if moji.len():
        ex = moji.unique().head(3).to_list()
        out.append(Finding("encoding", name, f'"{name}": {moji.len()} textos con codificación rota (mojibake): '
                           + ", ".join(f"{q(v)} → {q(fix_mojibake(v))}" for v in ex), {"kind": "encoding"}))
        vals = vals.map_elements(fix_mojibake, return_dtype=pl.Utf8)

    cleaned = vals.map_elements(clean_ws, return_dtype=pl.Utf8)
    messy = vals.filter(vals != cleaned)
    if messy.len():
        out.append(Finding("strip", name, f'"{name}": {messy.len()} valores con espacios sobrantes (al principio/final, '
                           f"dobles o no separables; ej. {q(repr(messy[0]))})", {"kind": "strip"}))
    cleaned = cleaned.filter(cleaned != "")
    if cleaned.is_empty():
        return out
    vc = cleaned.value_counts(sort=True)
    uniq_all = vc[name].to_list()
    uniq = uniq_all[:TEXT_SAMPLE]
    nulls = sorted({v for v in uniq if is_null_token(v)})
    if nulls:  # «NA» entre códigos de 2 letras es Namibia, no un vacío
        others = Counter(_shape(v) for v in uniq if not is_null_token(v))
        top = others.most_common(1)[0] if others else None
        if top and top[1] >= 0.8 * sum(others.values()) and re.search(r"[A-Za-z]", top[0]):
            nulls = [v for v in nulls if _shape(v) != top[0]]
    real = [v for v in uniq if v not in nulls]
    if not real:
        if nulls:
            out.append(Finding("nulls", name, f'"{name}": {_listed(nulls)} son vacíos escritos como texto',
                               {"kind": "nulls", "values": nulls}))
        return out
    code = is_code_name(name)

    # ¿sí/no escrito de varias formas?
    low = {v.lower() for v in real}
    if low <= (BOOL_TRUE | BOOL_FALSE) and low & BOOL_TRUE and low & BOOL_FALSE and len(real) > 2 and not code:
        out.append(Finding("bool", name, f'"{name}": sí/no escrito de {len(real)} formas ({_listed(real, 6)}): '
                           "pasa a verdadero/falso", {"kind": "bool"}))
        return out

    mixed = None
    if not code:  # teléfonos, CP, DNI... son texto aunque tengan cifras
        f = _number_finding(name, real, nulls)
        if f and f.kind == "number":
            out.append(f)
            if not f.fix and nulls:
                out.append(Finding("nulls", name, f'"{name}": {_listed(nulls)} son vacíos escritos como texto',
                                   {"kind": "nulls", "values": nulls}))
            return out
        mixed = f
        dshare, fmts, excel = date_plan(real[:500])
        if dshare >= 0.85 and fmts:
            many = len(fmts) > 1 or excel
            desc = (f"formatos mezclados: {', '.join(fmts[:4])}" + (" y números de serie de Excel" if excel else "")
                    if many else fmts[0])
            bad = [v for v in real if parse_date(v, fmts, excel) is None and v.strip().lower() != name.strip().lower()]
            tail = (f"; ¡{len(bad)} valores no se entienden como fecha ({_listed(bad)})!: no se convierte para no "
                    "perderlos, revísalos") if bad else ""
            out.append(Finding("date", name, f'"{name}": fechas guardadas como texto ({desc}), ej. {_listed(real, 2)}{tail}',
                               None if bad else {"kind": "date", "formats": fmts, "excel": excel}))
            return out
        durs = [v for v in real if parse_duration(v)]
        if len(durs) >= 0.7 * len(real):
            odd = [v for v in durs if parse_duration(v) != v]
            if odd:
                rest = [v for v in real if not parse_duration(v)]
                out.append(Finding("duration", name, f'"{name}": duraciones escritas de formas distintas (ej. '
                                   + ", ".join(f"{q(v)} → {q(parse_duration(v))}" for v in odd[:3]) + ")"
                                   + (f"; {len(rest)} valores no son tiempos ({_listed(rest)}) y se dejan igual" if rest else ""),
                                   {"kind": "duration"}))
            return out
        if mixed:
            out.append(mixed)

    if nulls:
        out.append(Finding("nulls", name, f'"{name}": {_listed(nulls)} son vacíos escritos como texto',
                           {"kind": "nulls", "values": nulls}))

    # formato de código inconsistente ("PT-019" / "pt 019" / "PT019")
    shapes = Counter(_shape(v) for v in real)
    top_shape, top_n = shapes.most_common(1)[0]
    if len(shapes) > 1 and top_n >= 0.6 * len(real) and len(top_shape) <= 20 and "9" in top_shape and "A" in top_shape \
            and " " not in top_shape.strip():
        sample = next(v for v in real if _shape(v) == top_shape)
        odd = [v for v in real if _shape(v) != top_shape]
        fmap = {v: fitted for v in odd if (fitted := _fit_shape(v, top_shape, sample)) and fitted != v}
        if fmap and len(fmap) >= 0.5 * len(odd):
            out.append(Finding("format", name, f'"{name}": {len(odd)} valores con formato distinto al habitual {q(sample)}: '
                               + ", ".join(f"{q(a)} → {q(b)}" for a, b in list(fmap.items())[:4]),
                               {"kind": "unify", "mapping": fmap}))
        elif len(odd) <= 0.4 * len(real) and all(re.search(r"\d", v) for v in odd):
            out.append(Finding("format", name, f'"{name}": {len(odd)} valores con formato distinto al habitual '
                               f"({q(sample)}): {_listed(odd)}"))
    elif code and re.search(r"(?i)tel|phone|movil|móvil", name) and len(shapes) > 1:
        sample = next(v for v in real if _shape(v) == top_shape)
        out.append(Finding("format", name, f'"{name}": teléfonos escritos con {len(shapes)} formatos distintos '
                           f"(ej. {_listed([next(v for v in real if _shape(v) == sh) for sh in list(shapes)[:3]])})"))

    if len(uniq_all) > TYPO_MAX_UNIQUE:
        return out
    real_vc = vc.filter(~pl.col(name).is_in(nulls))
    values, freqs = real_vc[name].to_list(), real_vc["count"].to_list()
    freq = dict(zip(values, freqs))

    syn = _vocab_map(values, SEX, 0.9) or _vocab_map(values, COUNTRIES, 0.6)
    if syn:
        out.append(Finding("synonym", name, f'"{name}": la misma categoría con nombres distintos: '
                           + ", ".join(f"{q(a)} → {q(b)}" for a, b in list(syn.items())[:5]),
                           {"kind": "unify", "mapping": syn}))
        values = [v for v in values if v not in syn]

    groups: dict[str, list[str]] = defaultdict(list)
    for v in values:
        groups[norm(v)].append(v)  # ordenado por frecuencia: la primera forma es la más usada
    unify = {v: g[0] for k, g in groups.items() if len(g) > 1 and k for v in g[1:]}
    if unify:
        out.append(Finding("unify", name, f'"{name}": la misma categoría escrita de varias formas: '
                           + ", ".join(f"{q(a)} → {q(b)}" for a, b in list(unify.items())[:4]),
                           {"kind": "unify", "mapping": unify}))
    if code:
        return out
    canon = {k: g[0] for k, g in groups.items()}
    tot = {k: sum(freq[v] for v in g) for k, g in groups.items()}
    typo = {}
    for k, rare in canon.items():
        cands = [c for c in canon if c != k and tot[c] >= max(3, 3 * tot[k])]
        best = [b for b in difflib.get_close_matches(k, cands, n=3, cutoff=0.85) if is_typo_pair(rare, canon[b])]
        if best:
            for v in groups[k]:
                typo[v] = canon[best[0]]
    if typo:
        out.append(Finding("typo", name, f'"{name}": posibles erratas: '
                           + ", ".join(f"{q(a)} ({freq.get(a, 0)} filas) → {q(b)} ({freq.get(b, 0)} filas)"
                                       for a, b in list(typo.items())[:4]),
                           {"kind": "typo", "mapping": typo}))
    return out


def _fences(vals: pl.Series, k: float) -> tuple[float, float] | None:
    q1, q3 = vals.quantile(0.25), vals.quantile(0.75)
    if q1 is None or q3 is None or q3 <= q1:
        return None
    return q1 - k * (q3 - q1), q3 + k * (q3 - q1)


def _explained_by_category(df: pl.DataFrame | None, mask: pl.Series) -> str | None:
    """¿Las filas marcadas son exactamente las de unas categorías (otro producto, otra línea, otro ticker)?
    Entonces la diferencia es legítima, no un error de unidades."""
    if df is None or df.height != mask.len():
        return None
    for c in df.columns:
        # una columna casi única (nombre, id) "explica" cualquier cosa: solo valen categorías con grupos de verdad
        if df[c].dtype != pl.Utf8 or not (2 <= df[c].n_unique() <= min(100, df.height // 4)):
            continue
        g = pl.DataFrame({"k": df[c], "m": mask}).group_by("k").agg(pl.col("m").mean().alias("p"))
        if ((g["p"] <= 0.05) | (g["p"] >= 0.95)).all():
            return c
    return None


def _numeric_findings(name: str, s: pl.Series, df: pl.DataFrame | None = None) -> list[Finding]:
    out: list[Finding] = []
    vals = s.drop_nulls()
    if vals.len() < 5:
        return out

    # códigos largos guardados como número (EAN, cuentas...): Excel los pasa a notación científica
    if s.dtype.is_float() and vals.min() >= 1e10 and (vals == vals.round(0)).all():
        out.append(Finding("codes", name, f'"{name}": códigos largos guardados como número decimal (ej. {vals[0]:.0f}); '
                           "si pasaron por Excel en notación científica (8.49E+12) pueden haber perdido cifras: revisa el original"))
        return out
    # ceros a la izquierda perdidos (CP de 4 cifras entre CP de 5)
    if s.dtype.is_integer() and is_code_name(name) and vals.min() >= 0:
        lens = vals.cast(pl.Utf8).str.len_chars()
        L = lens.max()
        short = int((lens < L).sum())
        if L >= 4 and short and int((lens == L - 1).sum()) == short:
            ex = vals.filter(lens < L)[0]
            out.append(Finding("pad", name, f'"{name}": {short} códigos han perdido el cero inicial (ej. {ex} → '
                               f"{str(ex).zfill(L)}): pasan a texto de {L} cifras", {"kind": "pad", "width": int(L)}))
            return out

    # centinelas de "sin dato"
    found = []
    for sv in sorted(SENTINELS):
        k = int((vals == sv).sum())
        if not k:
            continue
        others = vals.filter(vals != sv)
        fences = _fences(others, 10) if others.len() >= 5 else None
        far = fences is not None and not (fences[0] <= sv <= fences[1])
        if (k >= 2 and sv in (vals.min(), vals.max())) or far:
            found.append(sv)
    pos = vals.filter(vals != -1)
    if s.dtype.is_integer() and (vals == -1).any() and pos.len() >= 5 and pos.min() >= 0 and \
            (vals == -1).sum() <= max(3, 0.05 * vals.len()):
        found.append(-1)
    rest = vals
    if found:
        found_s = pl.Series(found).cast(vals.dtype)
        k = int(vals.is_in(found_s.to_list()).sum())
        out.append(Finding("sentinel", name, f'"{name}": {", ".join(map(str, found))} parece un código de "sin dato" '
                           f"({k} valores): pasaría a vacío", {"kind": "sentinel", "values": found}))
        rest = vals.filter(~vals.is_in(found_s.to_list()))
    if rest.len() < 5:
        return out

    # separador de miles leído como decimal: enteros y algunos «74.123» (siempre 3 decimales) en la misma columna
    if s.dtype.is_float():
        frac = rest.filter(rest != rest.round(0))
        ints = rest.filter(rest == rest.round(0))
        if frac.len() >= 3 and ints.len() >= 0.3 * rest.len() and ((frac * 1000 - (frac * 1000).round(0)).abs() < 1e-6).all():
            conv = frac * 1000
            if ((conv >= ints.min()) & (conv <= ints.max() * 1.5)).mean() >= 0.8 and (frac.abs() < 1000).all():
                out.append(Finding("thousands", name, f'"{name}": {frac.len()} valores con punto de miles leído como decimal '
                                   f"(ej. {frac[0]:.3f} → {frac[0] * 1000:.0f}, entre valores enteros como {ints[0]:g}): "
                                   "se quita el punto", {"kind": "thousands"}))
                return out

    # mezcla de escalas (m y cm, notas 0-10 y 0-100...): dos grupos separados por un factor 10/100/1000
    posv = rest.filter(rest > 0).cast(pl.Float64)
    if posv.len() >= 10 and posv.len() >= 0.9 * rest.len():
        med = posv.median()
        for f in (1000, 100):
            cut_lo, cut_hi = med / f ** 0.5, med * f ** 0.5
            for up in (True, False):
                minority = posv.filter(posv < cut_lo) if up else posv.filter(posv > cut_hi)
                majority = posv.filter(posv >= cut_lo) if up else posv.filter(posv <= cut_hi)
                share = minority.len() / posv.len()
                if not (0.03 <= share <= 0.4) or minority.len() < 3 or majority.len() < 5:
                    continue
                ratio = majority.median() / minority.median() if up else minority.median() / majority.median()
                gap = minority.max() * 1.5 < majority.min() if up else majority.max() * 1.5 < minority.min()
                mask = ((s < cut_lo) if up else (s > cut_hi)).fill_null(False) & (s > 0).fill_null(False)
                # convertidos deben caer dentro del rango de la mayoría (1.72 m → 172 cm sí; edad 1 → 100 años no)
                conv = minority * f if up else minority / f
                inside = ((conv >= majority.min()) & (conv <= majority.max())).mean() >= 0.8
                if f / 2 <= ratio <= f * 2 and gap and inside and not _explained_by_category(df, mask):
                    op = f"× {f}" if up else f"÷ {f}"
                    out.append(Finding("scale", name, f'"{name}": {minority.len()} valores parecen estar en otra escala '
                                       f"(ej. {minority[0]:g} frente a valores habituales como {majority[0]:g}): ¿unidades "
                                       f"distintas? se pasarían a la escala mayoritaria ({op})",
                                       {"kind": "scale", "factor": f if up else 1 / f,
                                        "below": cut_lo if up else None, "above": None if up else cut_hi}))
                    return out

    neg = rest.filter(rest < 0)
    if 0 < neg.len() <= max(3, 0.05 * rest.len()) and (rest > 0).mean() >= 0.9:
        out.append(Finding("negative", name, f'"{name}": {neg.len()} valores negativos en una columna casi siempre '
                           f"positiva (ej. {neg.min():g}): ¿signo erróneo?"))
    fences = _fences(rest, 3)
    if rest.len() >= 20 and fences:
        low, high = fences
        outl = rest.filter((rest < low) | (rest > high))
        if outl.len():
            ext = outl.max() if abs(outl.max() - high) >= abs(low - outl.min()) else outl.min()
            out.append(Finding("outlier", name, f'"{name}": {outl.len()} valores atípicos extremos (fuera de '
                               f"[{low:.4g}, {high:.4g}], ej. {ext:.6g}): revisa si son reales"))
    return out


# ========================================================= entre columnas
def _signature(s: pl.Series):
    try:
        return (str(s.dtype), s.null_count(), int(s.hash(seed=0).sum()))
    except Exception:  # noqa: BLE001
        return None


def _stem(name: str) -> str:
    return re.sub(r"(?i)(min|max)(imo|imum|ímo)?", "#", name)


def _column_findings(df: pl.DataFrame) -> list[Finding]:
    out: list[Finding] = []
    dropped: set[str] = set()
    for c in df.columns:
        s = df[c]
        if df.height and s.null_count() == df.height:
            out.append(Finding("drop", c, f'"{c}": columna vacía (todo nulos): se puede quitar', {"kind": "drop"}))
            dropped.add(c)
        elif df.height > 1 and s.null_count() == 0 and s.n_unique() == 1:
            out.append(Finding("constant", c, f'"{c}": columna constante (siempre {q(s[0])}): no aporta a la comparación '
                               "(se deja: puede ser un dato del fichero, como el año o el país)"))
            dropped.add(c)
    cols = [c for c in df.columns if c not in dropped][:PAIR_MAX_COLS]
    sigs: dict = defaultdict(list)
    for c in cols:
        sig = _signature(df[c])
        if sig:
            sigs[sig].append(c)
    for group in sigs.values():
        keep = group[0]
        for c in group[1:]:
            if df[c].equals(df[keep]):
                out.append(Finding("drop", c, f'"{c}": columna duplicada, idéntica a "{keep}" (redundante): se puede quitar',
                                   {"kind": "drop"}))
                dropped.add(c)
    num = [c for c in cols if c not in dropped and df[c].dtype.is_numeric()]
    for i, a in enumerate(num):
        for b in num[i + 1:]:
            if b in dropped:
                continue
            d = df.select(pl.col(a).cast(pl.Float64), pl.col(b).cast(pl.Float64)).drop_nulls().filter(pl.col(a) != 0)
            if d.height < 5:
                continue
            r = d[b] / d[a]
            mean = r.mean()
            if mean and (r.max() - r.min()) / abs(mean) < 0.01 and abs(mean - 1) > 1e-9:
                out.append(Finding("drop", b, f'"{b}" es "{a}" × {mean:.4g}: la misma medida en otra escala (redundante), '
                                   "se puede quitar", {"kind": "drop"}))
                dropped.add(b)
    txt = [c for c in cols if c not in dropped and df[c].dtype == pl.Utf8]
    nun = {c: df[c].n_unique() for c in txt}
    for i, a in enumerate(txt):
        for b in txt[i + 1:]:
            if 2 <= nun[a] == nun[b] <= min(50, df.height / 2) and df.select(a, b).unique().height == nun[a]:
                out.append(Finding("pair", b, f'"{b}" y "{a}" van siempre juntos (relación 1 a 1, p. ej. '
                                   f'{q(df[b][0])} = {q(df[a][0])}): una de las dos puede ser redundante'))
    for c in txt[:15]:
        for i, a in enumerate(txt[:15]):
            for b in txt[i + 1:15]:
                if c in (a, b):
                    continue
                j = df.select((pl.col(a).str.strip_chars() + " " + pl.col(b).str.strip_chars()).alias("_j"),
                              pl.col(c).str.strip_chars().alias("_c")).drop_nulls()
                if j.height >= 5 and (j["_j"] == j["_c"]).mean() >= 0.95:
                    out.append(Finding("pair", c, f'"{c}" es "{a}" + "{b}" juntos (redundante)'))
    return out


def _consistency_findings(df: pl.DataFrame) -> list[Finding]:
    """Relaciones que se cumplen en casi todas las filas y se rompen en unas pocas."""
    out: list[Finding] = []

    def rows(mask: pl.Series) -> str:
        r = [str(i + 1) for i, v in enumerate(mask.to_list()) if v]
        return ", ".join(r[:8]) + (" …" if len(r) > 8 else "")

    num = [c for c in df.columns if df[c].dtype.is_numeric()]
    for i, a in enumerate(num):
        for b in num[i + 1:]:
            if _stem(a) == _stem(b) and "#" in _stem(a) and re.search(r"(?i)min", a + b) and re.search(r"(?i)max", a + b):
                lo, hi = (a, b) if re.search(r"(?i)min", a) else (b, a)
                bad = (df[lo] > df[hi]).fill_null(False)
                if bad.any():
                    out.append(Finding("order", lo, f'"{lo}" es mayor que "{hi}" en {int(bad.sum())} filas '
                                       f"(fila {rows(bad)}): ¿columnas intercambiadas?"))
    dates = [c for c in df.columns if df[c].dtype.is_temporal()]
    for i, a in enumerate(dates):
        for b in dates[i + 1:]:
            d = df.select(a, b).drop_nulls()
            if d.height < 10:
                continue
            lt, gt = (d[a] < d[b]).mean(), (d[a] > d[b]).mean()
            for first, second, share in ((a, b, lt), (b, a, gt)):
                if 0.9 <= share < 1:
                    bad = (df[first] > df[second]).fill_null(False)
                    if bad.any():
                        out.append(Finding("order", first, f'"{first}" es posterior a "{second}" en {int(bad.sum())} filas '
                                           f"(fila {rows(bad)}), cuando en el resto es anterior: ¿fechas imposibles?"))

    def pick(rx):
        return next((c for c in num if re.search(rx, c, re.I)), None)
    tot, qty, price = pick(r"total|importe|amount"), pick(r"cantidad|unidades|qty|quantity|uds|units"), \
        pick(r"precio|price|pvp")
    if tot and qty and price and len({tot, qty, price}) == 3:
        exp = df[qty].cast(pl.Float64) * df[price].cast(pl.Float64)
        bad = ((df[tot].cast(pl.Float64) - exp).abs() > 0.01 * exp.abs() + 0.011).fill_null(False)
        if 0 < bad.sum() <= 0.3 * df.height:
            out.append(Finding("order", tot, f'"{tot}" no es "{qty}" × "{price}" en {int(bad.sum())} filas (fila {rows(bad)})'))
    return out


def _header_findings(df: pl.DataFrame) -> list[Finding]:
    out: list[Finding] = []
    ren = {}
    for c in df.columns:
        new = re.sub(r"\s+", " ", fix_mojibake(c.replace("﻿", "")) or c).strip()
        m = re.match(r"^(.*)_duplicated_(\d+)$", new)
        if m:
            base = m.group(1)
            new = f"{base}_{int(m.group(2)) + 2}"
            out.append(Finding("rename", c, f'la columna "{base}" aparece dos veces en la cabecera: la segunda pasaría a '
                               f'llamarse "{new}"', {"kind": "rename", "mapping": {c: new}}))
            continue
        if new != c and new and new not in df.columns:
            ren[c] = new
    if ren:
        out.append(Finding("rename", None, "nombres de columna con espacios sobrantes o mal codificados: "
                           + ", ".join(f"{q(a)} → {q(b)}" for a, b in ren.items()), {"kind": "rename", "mapping": ren}))
    unnamed = [c for c in df.columns if not c.strip() or re.fullmatch(r"column_\d+", c)]
    unnamed = [c for c in unnamed if df[c].null_count() < df.height]  # las vacías ya se proponen quitar
    if unnamed:
        out.append(Finding("rename", None, f"{len(unnamed)} columnas con datos pero sin nombre en la cabecera"))
    return out


def _row_findings(df: pl.DataFrame, big: bool, broken: list[int] | None = None) -> list[Finding]:
    out: list[Finding] = []
    if big:
        return out
    broken = [r - 1 for r in (broken or [])]
    if broken:
        out.append(Finding("broken_rows", None, f"{len(broken)} filas con un número de campos imposible de reparar (fila "
                           f"{', '.join(str(i + 1) for i in broken[:10])}): se quitan para no desalinear columnas",
                           {"kind": "drop_rows", "rows": [i + 1 for i in broken]}))
    txt = [c for c in df.columns if df[c].dtype == pl.Utf8]
    num = [c for c in df.columns if df[c].dtype.is_numeric()]
    idx = df.with_row_index("_i")
    empty = [i for i in idx.filter(pl.all_horizontal([pl.col(c).is_null() | (pl.col(c).cast(pl.Utf8).str.strip_chars() == "")
                                                      for c in df.columns]))["_i"].to_list() if i not in broken]
    if empty:
        out.append(Finding("empty_rows", None, f"{len(empty)} filas vacías (fila {', '.join(str(i + 1) for i in empty[:10])})"
                           ": se quitan", {"kind": "drop_rows", "rows": [i + 1 for i in empty]}))
    if txt:
        names = list({c.strip().lower() for c in df.columns})
        rep = idx.filter(pl.sum_horizontal([pl.col(c).str.strip_chars().str.to_lowercase().is_in(names).fill_null(False)
                                            .cast(pl.Int32) for c in txt]) >= max(2, len(txt) // 2))["_i"].to_list()
        if rep:
            out.append(Finding("header_rows", None, f"la cabecera aparece repetida como dato en {len(rep)} filas (fila "
                               f"{', '.join(str(i + 1) for i in rep[:10])}): se quitan",
                               {"kind": "drop_rows", "rows": [i + 1 for i in rep]}))
    if df.height >= 8 and df.width >= 3:
        filled = df.select(pl.sum_horizontal([pl.col(c).is_not_null().cast(pl.Int32) for c in df.columns])).to_series()
        typical = filled.head(df.height - 5).median()
        foot = []
        for i in range(df.height - 1, df.height - 6, -1):
            if i in empty or i in broken:
                continue
            if filled[i] <= max(1, df.width // 3) and typical >= 0.7 * df.width:
                foot.append(i)
            else:
                break
        if foot:
            first = str(next((v for v in df.row(min(foot)) if v is not None), ""))
            out.append(Finding("footer", None, f"{len(foot)} líneas de pie de página al final (ej. {q(first)}): no son "
                               "datos, se quitan", {"kind": "drop_rows", "rows": [i + 1 for i in sorted(foot)]}))
    if txt and num:
        hit = idx.filter(pl.any_horizontal([pl.col(c).str.strip_chars().str.contains(TOTAL_WORDS.pattern).fill_null(False)
                                            for c in txt]))
        rows = []
        for r in hit.iter_rows(named=True):
            rest = idx.filter(pl.col("_i") != r["_i"])
            for c in num:
                v, tot = r[c], rest[c].sum()
                if v is not None and tot and abs(v - tot) <= 0.005 * abs(tot):
                    rows.append(r["_i"] + 1)
                    break
        if rows:
            out.append(Finding("total", None, f"fila de totales (fila {', '.join(map(str, rows))}): suma las demás y "
                               "falsea medias y gráficos, se puede quitar", {"kind": "drop_rows", "rows": rows}))
    try:
        first = df.select(pl.struct(pl.all()).is_first_distinct()).to_series()
        skip_rows = set(empty) | set(broken)
        if not first.all():
            seen: dict = {}
            pairs = []  # (fila repetida, fila de la que es copia), numeradas desde 1 sin contar la cabecera
            for i, row in enumerate(df.iter_rows()):
                if i in skip_rows:
                    continue
                if row in seen:
                    pairs.append((i + 1, seen[row]))
                else:
                    seen[row] = i + 1
            if pairs:
                listed = ", ".join(f"fila {a} (copia de la {b})" for a, b in pairs[:10])
                listed += f" y {len(pairs) - 10} más" if len(pairs) > 10 else ""
                out.append(Finding("dedupe", None, f"{len(pairs)} filas repetidas exactamente: {listed}: se quitan las "
                                   "copias y se deja la primera", {"kind": "dedupe", "rows": [a for a, _ in pairs],
                                                                   "pairs": [list(p) for p in pairs]}))
    except Exception:  # noqa: BLE001
        pass
    return out


# ================================================================== entrada
def inspect(ds: Dataset) -> list[Finding]:
    """Todos los problemas del dataset, con su arreglo cuando lo hay."""
    df = ds.df
    big = df.height > BIG_ROWS
    work = df.sample(STAT_SAMPLE, seed=0) if big else df
    out: list[Finding] = []
    if getattr(ds, "preamble_rows", 0):
        out.append(Finding("header", None, f"había {ds.preamble_rows} líneas de título/notas encima de la cabecera "
                           f"(ej. {q(getattr(ds, 'preamble_text', ''))}): se han saltado al leer", {"kind": "header"}))
    for note in getattr(ds, "load_issues", []):
        out.append(Finding("load", None, note, {"kind": "header"}))
    for name, note in getattr(ds, "load_notes", {}).items():
        out.append(Finding("codes", name, note))
    rows_out: list[Finding] = []
    try:
        rows_out = _row_findings(df, big, getattr(ds, "broken_rows", []))
    except Exception:  # noqa: BLE001
        pass
    gone = {r - 1 for f in rows_out if f.fix and f.fix["kind"] == "drop_rows" for r in f.fix["rows"]}
    if gone and not big:  # las comprobaciones de columna no deben ver pies, cabeceras repetidas ni filas rotas
        work = df.with_row_index("_i").filter(~pl.col("_i").is_in(list(gone))).drop("_i")
    for fn, arg in ((_header_findings, df), (_column_findings, work), (_consistency_findings, df)):
        try:
            out += fn(arg)
        except Exception:  # noqa: BLE001
            pass
    skip = {f.column for f in out if f.fix and f.fix.get("kind") == "drop"}
    for c in df.columns:
        if c in skip:
            continue
        try:
            if df[c].dtype == pl.Utf8:
                found = _text_findings(c, work[c])
                out += found
                nf = next((f for f in found if f.kind == "number"), None)
                if nf:  # tras convertir a número, las mismas comprobaciones que una columna numérica (solo avisos)
                    st, fac = (nf.fix or nf.extra)["style"], (nf.fix or nf.extra).get("factors")
                    parsed = work[c].map_elements(lambda v: parse_number(v, st, fac), return_dtype=pl.Float64)
                    out += [Finding(f.kind, f.column, f.message, f.fix if f.kind == "sentinel" else None)
                            for f in _numeric_findings(c, parsed, work)]
            elif df[c].dtype.is_numeric():
                out += _numeric_findings(c, work[c], work)
        except Exception:  # noqa: BLE001
            continue
        nulls = df[c].null_count()
        if df.height and 0.05 <= nulls / df.height < 1:
            out.append(Finding("missing", c, f'"{c}": {nulls / df.height * 100:.1f}% de nulos'))
    return out + rows_out
