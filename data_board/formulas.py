"""Columnas calculadas con un mini lenguaje de fórmulas cerrado.

El modelo (Qwen) solo ESCRIBE la fórmula como texto. Aquí se lee con un parser propio, se valida contra las
columnas reales y se traduce a expresiones de Polars. Nunca se ejecuta código del modelo: no hay eval, ni
nombres de Python, ni acceso a atributos; lo que no está en la gramática es un error de sintaxis.

Gramática (de menor a mayor precedencia)::

    formula     := o_expr
    o_expr      := y_expr ( "o" y_expr )*
    y_expr      := no_expr ( "y" no_expr )*
    no_expr     := "no" no_expr | comparacion
    comparacion := suma_expr ( ( "=" | "!=" | "<" | "<=" | ">" | ">=" ) suma_expr )?
    suma_expr   := producto ( ( "+" | "-" ) producto )*
    producto    := potencia ( ( "*" | "/" ) potencia )*
    potencia    := unario ( "^" unario )*        (como en una hoja de cálculo: -2^2 = 4, 2^3^2 = 64)
    unario      := "-" unario | atomo
    atomo       := NUMERO | "TEXTO" | nulo | columna | funcion "(" args ")" | "(" formula ")"
    columna     := nombre_simple | "[" cualquier nombre "]"

    también valen: × · ÷ − ≠ ≤ ≥ <> ==, y el separador de argumentos puede ser "," o ";"
    los números usan punto decimal (1.5); el texto va entre comillas dobles o simples

Funciones (pocas a propósito):
    suma(x)              total de la columna/expresión x (el mismo valor en todas las filas)
    suma(a, b, ...)      suma por fila de varias columnas (ignora vacíos, como una hoja de cálculo)
    minimo(x) / maximo(x)  mínimo / máximo de la columna; con varios argumentos, el menor / mayor de la fila
    numero(t)            cifra guardada como texto ("7,9", "48 min"); las duraciones, en minutos
    minutos(h)           minutos desde medianoche de una hora "HH:MM";  hora_texto(m) minutos -> "HH:MM" (mód. 24 h)
    sumar_minutos(h, n)  la hora n minutos después, "HH:MM"
    media(x)             media de la columna x (el mismo valor en todas las filas)
    media(a, b, ...)     media por fila de varias columnas (ignora vacíos)
    redondear(x[, n])    redondea a n decimales (n entero fijo, 0 si se omite)
    año(fecha) / anio()  año de una columna de fechas
    mes(fecha)           mes (1-12);  dia(fecha) día del mes;  trimestre(fecha) 1-4
    año_mes(fecha)       texto "AAAA-MM" (para agrupar por mes)
    dias_entre(a, b)     días de la fecha a a la fecha b (b − a); también vale fecha − fecha
    meses_entre(a, b)    meses cumplidos;  fecha + n / sumar_dias(f, n)  la fecha n días después
    entero(x)            parte entera hacia abajo;  abs(x) valor absoluto
    contar() / contar(x) filas / filas con x no vacío;  contar_si(cond) filas que cumplen
    suma_si(x, c) / media_si(x, c)  total / media de x en las filas que cumplen c
    unir(a, b, ...)      junta textos/números en un texto;  contiene(t, "trozo") sí/no sin mayúsculas
    h_mm(minutos)        duración "H:MM" (90 -> "1:30");  mm_ss(segundos) "MM:SS"
    acumulado(x)         suma acumulada en el orden de las filas;  anterior(x) valor de la fila anterior
    años_entre(a, b)     años cumplidos de a a b (como una edad)
                         donde va una fecha vale un texto fijo "AAAA-MM-DD"
    si(cond, a, b)       a si se cumple la condición, b si no; vacío si la condición es vacía
    vacio(x)             sí/no: x está vacío (o da error)
    si_vacio(x, v)       x, o v donde x está vacío
    dia_semana(f)        "lunes".."domingo" (weekday(f): "Monday".."Sunday");  nombre_mes(f) "enero".."diciembre"
                         (month_name(f): "January".."December")

Cada función y palabra clave tiene también su nombre en inglés (sum, mean_if, if, and...; ver _FN_ALIAS).

Errores por fila: dividir entre 0 da vacío y cuenta como ERROR (no como nulo) en la previsualización.

Uso::

    op = FormulaOp("margen", "ventas - coste")
    pv = preview(df, op)          # dict con 5 filas de ejemplo, errores, nulos y avisos
    if pv["ok"]:
        df = op.apply(df)         # y op.to_dict() va al historial de cambios del CSV
"""
from __future__ import annotations

import re

import difflib
import unicodedata
from dataclasses import dataclass, field
from datetime import date, time
from typing import Any

import polars as pl

MAX_LEN = 500
MAX_DEPTH = 40

NUM, TEXT, DATE, BOOL, NULL, TIME = "número", "texto", "fecha", "sí/no", "nulo", "hora"


class FormulaError(ValueError):
    """Fórmula inválida. ``problems`` lleva todos los mensajes (en español, pensados para el modelo)."""

    def __init__(self, problems: list[str] | str, pos: int | None = None):
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        self.pos = pos
        super().__init__("; ".join(self.problems))


# ---------------------------------------------------------------- tokens

_ALIASES = {"×": "*", "·": "*", "÷": "/", "−": "-", "≠": "!=", "<>": "!=", "==": "=", "≤": "<=", "≥": ">="}
_OPS2 = ("<=", ">=", "!=", "<>", "==")
_OPS1 = "+-*/()<>=,;×·÷−≠≤≥^"
_KEYWORDS = {"y", "o", "no", "nulo", "verdadero", "falso"}
FUNCTIONS = {"suma", "media", "redondear", "año", "mes", "dia", "trimestre", "año_mes", "dias_entre", "años_entre", "si",
             "dia_semana", "weekday", "nombre_mes", "month_name", "vacio", "si_vacio",
             "minimo", "maximo", "minutos", "hora_texto", "sumar_minutos", "meses_entre", "sumar_dias", "entero",
             "unir", "abs", "contiene", "acumulado", "anterior", "mm_ss",
             "numero", "hora", "contar", "contar_si", "suma_si", "media_si", "minutos_entre", "horas_entre", "h_mm"}
_FN_ALIAS = {"anio": "año", "día": "dia", "anio_mes": "año_mes", "añomes": "año_mes", "días_entre": "dias_entre",
             "anios_entre": "años_entre", "día_semana": "dia_semana", "diasemana": "dia_semana",
             "vacío": "vacio", "si_vacío": "si_vacio",
             "min": "minimo", "sumar_días": "sumar_dias", "truncar": "entero", "concatenar": "unir", "absoluto": "abs", "valor_absoluto": "abs", "max": "maximo", "mínimo": "minimo", "máximo": "maximo"}
# English spelling of the same language: it is the one the agent writes
_FN_ALIAS |= {"sum": "suma", "mean": "media", "avg": "media", "average": "media", "round": "redondear", "year": "año",
              "month": "mes", "hour": "hora", "day": "dia", "quarter": "trimestre", "year_month": "año_mes", 
              "days_between": "dias_entre", "months_between": "meses_entre", "years_between": "años_entre",
              "minutes_between": "minutos_entre", "hours_between": "horas_entre", "add_days": "sumar_dias",
              "minutes": "minutos", "time_text": "hora_texto", "add_minutes": "sumar_minutos", "if": "si", "is_empty": "vacio", "if_empty": "si_vacio",
              "number": "numero", "floor": "entero", "concat": "unir", "contains": "contiene", "cumsum": "acumulado", "previous": "anterior",
              "count": "contar", "count_if": "contar_si", "sum_if": "suma_si", "mean_if": "media_si"}
_KW_ALIAS = {"and": "y", "or": "o", "not": "no", "null": "nulo", "true": "verdadero", "false": "falso"}
_FN_METHOD = {"año": "anio", "año_mes": "anio_mes", "años_entre": "anios_entre"}


@dataclass
class Tok:
    kind: str  # num, str, name, col, op, kw, end
    value: Any
    pos: int


def _tokenize(src: str) -> list[Tok]:
    out: list[Tok] = []
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c.isspace():
            i += 1
        elif c.isdigit() or (c == "." and i + 1 < n and src[i + 1].isdigit()):
            j = i
            while j < n and (src[j].isdigit() or src[j] == "."):
                j += 1
            text = src[i:j]
            if text.count(".") > 1:
                raise FormulaError(f"número mal escrito «{text}» (usa punto decimal: 1.5)", i)
            if j < n and src[j] == "," and j + 1 < n and src[j + 1].isdigit() and not out_has_open_call(out):
                raise FormulaError(f"usa punto decimal, no coma: «{text}.{src[j + 1]}…»", j)
            out.append(Tok("num", float(text) if "." in text else int(text), i))
            i = j
        elif c in "\"'":
            j = src.find(c, i + 1)
            if j < 0:
                raise FormulaError("falta cerrar las comillas del texto", i)
            out.append(Tok("str", src[i + 1:j], i))
            i = j + 1
        elif c == "[":
            j = src.find("]", i + 1)
            if j < 0:
                raise FormulaError("falta cerrar el corchete del nombre de columna", i)
            out.append(Tok("col", src[i + 1:j], i))
            i = j + 1
        elif c.isalpha() or c == "_":
            j = i
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            word = src[i:j]
            word = _KW_ALIAS.get(word.lower(), word)
            kind = "kw" if word.lower() in _KEYWORDS else "name"
            out.append(Tok(kind, word.lower() if kind == "kw" else word, i))
            i = j
        elif src[i:i + 2] in _OPS2:
            out.append(Tok("op", _ALIASES.get(src[i:i + 2], src[i:i + 2]), i))
            i += 2
        elif c in _OPS1:
            op = _ALIASES.get(c, c)
            out.append(Tok("op", "," if op == ";" else op, i))
            i += 1
        else:
            raise FormulaError(f"carácter no permitido «{c}»", i)
    out.append(Tok("end", None, n))
    return out


def out_has_open_call(toks: list[Tok]) -> bool:
    """¿Estamos dentro de los paréntesis de una función? (ahí la coma separa argumentos)."""
    depth_call = []
    for k, t in enumerate(toks):
        if t.kind == "op" and t.value == "(":
            depth_call.append(k > 0 and toks[k - 1].kind == "name")
        elif t.kind == "op" and t.value == ")" and depth_call:
            depth_call.pop()
    return any(depth_call)


# ---------------------------------------------------------------- AST

@dataclass
class Node:
    kind: str                 # num, str, null, col, neg, bin, cmp, and, or, not, call
    value: Any = None         # número, texto, nombre de columna, operador o función
    args: list["Node"] = field(default_factory=list)
    pos: int = field(default=0, compare=False)


class _Parser:
    def __init__(self, src: str):
        self.toks = _tokenize(src)
        self.i = 0
        self.depth = 0

    def peek(self) -> Tok:
        return self.toks[self.i]

    def take(self) -> Tok:
        t = self.toks[self.i]
        self.i += 1
        return t

    def at_op(self, *ops: str) -> bool:
        t = self.peek()
        return t.kind == "op" and t.value in ops

    def at_kw(self, kw: str) -> bool:
        t = self.peek()
        return t.kind == "kw" and t.value == kw

    def expect_op(self, op: str) -> None:
        t = self.peek()
        if not self.at_op(op):
            raise FormulaError(f"se esperaba «{op}» y aparece {_show(t)}", t.pos)
        self.take()

    def parse(self) -> Node:
        node = self.o_expr()
        t = self.peek()
        if t.kind != "end":
            raise FormulaError(f"sobra {_show(t)} al final de la fórmula", t.pos)
        return node

    def _nest(self):
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise FormulaError("fórmula demasiado anidada", self.peek().pos)

    def o_expr(self) -> Node:
        node = self.y_expr()
        while self.at_kw("o"):
            p = self.take().pos
            node = Node("or", args=[node, self.y_expr()], pos=p)
        return node

    def y_expr(self) -> Node:
        node = self.no_expr()
        while self.at_kw("y"):
            p = self.take().pos
            node = Node("and", args=[node, self.no_expr()], pos=p)
        return node

    def no_expr(self) -> Node:
        if self.at_kw("no"):
            p = self.take().pos
            self._nest()
            node = Node("not", args=[self.no_expr()], pos=p)
            self.depth -= 1
            return node
        return self.comparacion()

    def comparacion(self) -> Node:
        node = self.suma_expr()
        if self.at_op("=", "!=", "<", "<=", ">", ">="):
            t = self.take()
            node = Node("cmp", t.value, [node, self.suma_expr()], t.pos)
            if self.at_op("=", "!=", "<", "<=", ">", ">="):
                raise FormulaError("no se pueden encadenar comparaciones (usa «y»: a < b y b < c)", self.peek().pos)
        return node

    def suma_expr(self) -> Node:
        node = self.producto()
        while self.at_op("+", "-"):
            t = self.take()
            node = Node("bin", t.value, [node, self.producto()], t.pos)
        return node

    def producto(self) -> Node:
        node = self.potencia()
        while self.at_op("*", "/"):
            t = self.take()
            node = Node("bin", t.value, [node, self.potencia()], t.pos)
        return node

    def potencia(self) -> Node:
        node = self.unario()
        while self.at_op("^"):
            t = self.take()
            node = Node("bin", t.value, [node, self.unario()], t.pos)
        return node

    def unario(self) -> Node:
        if self.at_op("-"):
            p = self.take().pos
            self._nest()
            node = Node("neg", args=[self.unario()], pos=p)
            self.depth -= 1
            return node
        if self.at_op("+"):
            self.take()
        return self.atomo()

    def atomo(self) -> Node:
        t = self.take()
        if t.kind == "num":
            return Node("num", t.value, pos=t.pos)
        if t.kind == "str":
            return Node("str", t.value, pos=t.pos)
        if t.kind == "kw" and t.value == "nulo":
            return Node("null", pos=t.pos)
        if t.kind == "kw" and t.value in ("verdadero", "falso"):
            return Node("bool", t.value == "verdadero", pos=t.pos)
        if t.kind == "kw" and t.value in ("y", "o") and self.at_op("("):
            # y(a, b, ...) / o(a, b, ...) al estilo de una hoja de cálculo = a y b y ...
            self.take()
            self._nest()
            args = [self.o_expr()]
            while self.at_op(","):
                self.take()
                args.append(self.o_expr())
            self.expect_op(")")
            self.depth -= 1
            if len(args) < 2:
                raise FormulaError(f"{t.value}( ) necesita al menos dos condiciones", t.pos)
            node = args[0]
            for x in args[1:]:
                node = Node("and" if t.value == "y" else "or", args=[node, x], pos=t.pos)
            return node
        if t.kind == "col":
            return Node("col", t.value, pos=t.pos)
        if t.kind == "name":
            if self.at_op("("):
                fn = t.value.lower()
                fn = _FN_ALIAS.get(fn, fn)
                if fn not in FUNCTIONS:
                    close = difflib.get_close_matches(fn, sorted(FUNCTIONS), n=1)
                    hint = f" (¿quisiste decir «{close[0]}»?)" if close else ""
                    raise FormulaError(f"función desconocida «{t.value}»{hint}; "
                                       f"solo hay: {', '.join(sorted(FUNCTIONS))}", t.pos)
                self.take()
                self._nest()
                args: list[Node] = []
                if not self.at_op(")"):
                    args.append(self.o_expr())
                    while self.at_op(","):
                        self.take()
                        args.append(self.o_expr())
                self.expect_op(")")
                self.depth -= 1
                return Node("call", fn, args, t.pos)
            return Node("col", t.value, pos=t.pos)
        if t.kind == "op" and t.value == "(":
            self._nest()
            node = self.o_expr()
            self.expect_op(")")
            self.depth -= 1
            return node
        raise FormulaError(f"se esperaba un valor, una columna o una función y aparece {_show(t)}", t.pos)


def _show(t: Tok) -> str:
    if t.kind == "end":
        return "el final de la fórmula"
    if t.kind == "str":
        return f"el texto «{t.value}»"
    if t.kind == "col":
        return f"«[{t.value}]»"
    return f"«{t.value}»"


def parse(src: str) -> Node:
    if not isinstance(src, str) or not src.strip():
        raise FormulaError("la fórmula está vacía")
    if len(src) > MAX_LEN:
        raise FormulaError(f"la fórmula es demasiado larga (máximo {MAX_LEN} caracteres)")
    return _Parser(src).parse()


# ---------------------------------------------------------------- texto canónico (para el chat)

_PREC = {"or": 1, "and": 2, "not": 3, "cmp": 4, "+": 5, "-": 5, "*": 6, "/": 6, "neg": 7, "^": 8}
_PRETTY = {"*": "×", "/": "÷", "-": "−", "!=": "≠", "<=": "≤", ">=": "≥"}


def _colref(name: str) -> str:
    simple = name and (name[0].isalpha() or name[0] == "_") and all(ch.isalnum() or ch == "_" for ch in name)
    if simple and name.lower() not in _KEYWORDS:
        return name
    return f"[{name}]"


def to_text(node: Node, pretty: bool = True) -> str:
    """Escribe la fórmula de forma canónica (con × ÷ − si ``pretty``); ``parse(to_text(x, False))`` == x."""
    sym = (lambda op: _PRETTY.get(op, op)) if pretty else (lambda op: op)

    def go(n: Node, parent: int) -> str:
        k = n.kind
        if k == "num":
            return repr(n.value) if isinstance(n.value, float) else str(n.value)
        if k == "str":
            q = '"' if '"' not in n.value else "'"
            return f"{q}{n.value}{q}"
        if k == "null":
            return "nulo"
        if k == "bool":
            return "verdadero" if n.value else "falso"
        if k == "col":
            return _colref(n.value)
        if k == "call":
            return f"{n.value}({', '.join(go(a, 0) for a in n.args)})"
        if k == "neg":
            s, p = f"{sym('-')}{go(n.args[0], _PREC['neg'])}", _PREC["neg"]
        elif k == "not":
            s, p = f"no {go(n.args[0], _PREC['not'])}", _PREC["not"]
        elif k in ("and", "or"):
            p = _PREC[k]
            s = f"{go(n.args[0], p)} {'y' if k == 'and' else 'o'} {go(n.args[1], p + 1)}"
        else:
            p = _PREC["cmp"] if k == "cmp" else _PREC[n.value]
            s = f"{go(n.args[0], p)} {sym(n.value)} {go(n.args[1], p + 1)}"
        return f"({s})" if p < parent else s

    return go(node, 0)


# ---------------------------------------------------------------- validación + traducción a Polars

def _kind_of(dtype: pl.DataType) -> str:
    if dtype.is_numeric():
        return NUM
    if dtype in (pl.Date, pl.Datetime) or isinstance(dtype, pl.Datetime):
        return DATE
    if dtype == pl.Boolean:
        return BOOL
    if dtype == pl.Time:
        return TIME
    if dtype == pl.Null:
        return NULL
    return TEXT


@dataclass
class _Typed:
    kind: str
    value: pl.Expr
    error: pl.Expr          # True en las filas donde la fórmula falla (p. ej. ÷ 0)
    const: Any = None       # valor si es un literal (para redondear(x, 2) y fechas en texto)
    is_literal: bool = False


_FALSE = pl.lit(False)
_DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
_WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
_MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre",
          "noviembre", "diciembre"]
_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]


def _lit(value: Any, kind: str) -> _Typed:
    return _Typed(kind, pl.lit(value), _FALSE, value, True)


class _Compiler:
    def __init__(self, schema: dict[str, pl.DataType]):
        self.schema = schema
        self.kinds = {c: _kind_of(t) for c, t in schema.items()}
        self.problems: list[str] = []
        self.used: list[str] = []

    def fail(self, msg: str) -> _Typed:
        self.problems.append(msg)
        return _Typed(NULL, pl.lit(None), _FALSE)

    def column(self, name: str) -> _Typed:
        if name not in self.schema:
            folded = {_fold(c): c for c in self.schema}
            same = folded.get(_fold(name))
            if same and len(folded) == len(self.schema):     # only case, accents or spaces differ
                return self.column(same)
            close = [same] if same else difflib.get_close_matches(name, list(self.schema), n=3, cutoff=0.6)
            hint = f" ¿Quisiste decir {', '.join(f'«{c}»' for c in close)}?" if close else ""
            return self.fail(f"la columna «{name}» no existe.{hint}")
        if name not in self.used:
            self.used.append(name)
        return _Typed(self.kinds[name], pl.col(name), _FALSE)

    def need(self, t: _Typed, kinds: tuple[str, ...], what: str) -> bool:
        if t.kind in kinds or t.kind == NULL:
            return True
        self.problems.append(f"{what} necesita {' o '.join(kinds)} y recibe {t.kind}")
        return False

    def compile(self, n: Node) -> _Typed:
        k = n.kind
        if k == "num":
            return _lit(n.value, NUM)
        if k == "str":
            return _lit(n.value, TEXT)
        if k == "null":
            return _Typed(NULL, pl.lit(None), _FALSE, None, True)
        if k == "bool":
            return _lit(bool(n.value), BOOL)
        if k == "col":
            return self.column(n.value)
        if k == "neg":
            a = self.compile(n.args[0])
            if not self.need(a, (NUM,), "el signo menos"):
                return self.fail_quiet()
            return _Typed(NUM, -a.value, a.error)
        if k == "bin":
            return self.arith(n)
        if k == "cmp":
            return self.compare(n)
        if k in ("and", "or"):
            a, b = (self.compile(x) for x in n.args)
            word = "y" if k == "and" else "o"
            ok = self.need(a, (BOOL,), f"«{word}»") & self.need(b, (BOOL,), f"«{word}»")
            if not ok:
                return self.fail_quiet()
            v = (a.value & b.value) if k == "and" else (a.value | b.value)
            return _Typed(BOOL, v, a.error | b.error)
        if k == "not":
            a = self.compile(n.args[0])
            if not self.need(a, (BOOL,), "«no»"):
                return self.fail_quiet()
            return _Typed(BOOL, ~a.value, a.error)
        if k == "call":
            return getattr(self, "fn_" + _FN_METHOD.get(n.value, n.value))(n)
        raise AssertionError(k)

    def fail_quiet(self) -> _Typed:
        return _Typed(NULL, pl.lit(None), _FALSE)

    def arith(self, n: Node) -> _Typed:
        a, b = (self.compile(x) for x in n.args)
        sym = _PRETTY.get(n.value, n.value)
        if n.value == "+" and {a.kind, b.kind} == {DATE, NUM}:
            d, k = (a, b) if a.kind == DATE else (b, a)
            return self._plus_days(d, k)
        if n.value == "-" and a.kind == DATE and b.kind == NUM:
            return self._plus_days(a, _Typed(NUM, -b.value, b.error))
        if n.value == "-" and DATE in (a.kind, b.kind):
            a, b = self._as_date(a, n.args[0]), self._as_date(b, n.args[1])
            if a.kind != DATE or b.kind != DATE:
                return self.fail("solo se puede restar una fecha de otra fecha (da los días entre ellas)")
            return _Typed(NUM, (a.value.cast(pl.Date) - b.value.cast(pl.Date)).dt.total_days(), a.error | b.error)
        ok = self.need(a, (NUM,), f"«{sym}»") & self.need(b, (NUM,), f"«{sym}»")
        if not ok:
            return self.fail_quiet()
        err = a.error | b.error
        if n.value == "+":
            v = a.value + b.value
        elif n.value == "-":
            v = a.value - b.value
        elif n.value == "*":
            v = a.value * b.value
        elif n.value == "^":
            if b.is_literal and isinstance(b.const, (int, float)) and abs(b.const) > 100:
                self.problems.append("el exponente de ^ es demasiado grande")
            raw = a.value.cast(pl.Float64).pow(b.value.cast(pl.Float64))
            bad = (raw.is_nan() | raw.is_infinite()).fill_null(False)
            v = pl.when(bad).then(None).otherwise(raw)
            err = err | bad
        else:
            if b.is_literal and b.const == 0:
                self.problems.append("dividir entre 0 siempre da error")
            zero = (b.value == 0).fill_null(False)
            v = pl.when(zero).then(None).otherwise(a.value.cast(pl.Float64) / b.value)
            err = err | zero
        return _Typed(NUM, v, err)

    def compare(self, n: Node) -> _Typed:
        a, b = (self.compile(x) for x in n.args)
        op = n.value
        if NULL in (a.kind, b.kind):
            return self.fail("no se puede comparar con «nulo»; usa vacio(x)")
        # fecha contra texto literal: el texto tiene que ser una fecha AAAA-MM-DD
        if {a.kind, b.kind} == {DATE, TEXT}:
            lit_side = a if a.kind == TEXT else b
            if not lit_side.is_literal:
                return self.fail("no se puede comparar una fecha con una columna de texto")
            try:
                d = date.fromisoformat(str(lit_side.const))
            except ValueError:
                return self.fail(f"«{lit_side.const}» no es una fecha; escríbela como \"AAAA-MM-DD\"")
            lit_side = _lit(d, DATE)
            a, b = (lit_side, b) if a.kind == TEXT else (a, lit_side)
        if {a.kind, b.kind} == {TIME, TEXT}:
            lit_side = a if a.kind == TEXT else b
            try:
                moment = _lit(time.fromisoformat(str(lit_side.const).zfill(5)), TIME) if lit_side.is_literal else None
            except ValueError:
                moment = None
            if moment is None:
                return self.fail("una hora solo se compara con otra hora, escrita \"HH:MM\"")
            a, b = (moment, b) if a.kind == TEXT else (a, moment)
        if {a.kind, b.kind} == {BOOL, NUM}:
            lit_side = a if a.kind == NUM else b
            if lit_side.is_literal and lit_side.const in (0, 1):
                lb = _lit(bool(lit_side.const), BOOL)
                a, b = (lb, b) if a.kind == NUM else (a, lb)
        if a.kind != b.kind:
            return self.fail(f"no se puede comparar {a.kind} con {b.kind}")
        if a.kind in (TEXT, BOOL) and op not in ("=", "!="):
            return self.fail(f"con {a.kind} solo se puede usar = o ≠")
        av, bv = a.value, b.value
        if a.kind == DATE:
            av, bv = av.cast(pl.Date), bv.cast(pl.Date)
        v = {"=": av == bv, "!=": av != bv, "<": av < bv, "<=": av <= bv, ">": av > bv, ">=": av >= bv}[op]
        return _Typed(BOOL, v, a.error | b.error)

    # ---- funciones

    def _nargs(self, n: Node, lo: int, hi: int | None) -> bool:
        k = len(n.args)
        if k < lo or (hi is not None and k > hi):
            want = f"{lo}" if lo == hi else (f"{lo} o más" if hi is None else f"entre {lo} y {hi}")
            self.problems.append(f"{n.value}() lleva {want} argumentos y tiene {k}")
            return False
        return True

    def _aggregate(self, n: Node, one, many, dates: bool = False) -> _Typed:
        if not self._nargs(n, 1, None):
            return self.fail_quiet()
        args = [self.compile(x) for x in n.args]
        kind = NUM
        if dates and any(a.kind == DATE for a in args):
            # minimo/maximo también con fechas: la más antigua / la más reciente (un texto "AAAA-MM-DD" vale)
            args = [self._as_date(a, x) for a, x in zip(args, n.args)]
            kind = DATE
        if not all([self.need(a, (kind,), f"{n.value}()") for a in args]):
            return self.fail_quiet()
        if len(args) == 1:
            # total de la columna: las filas con error no cuentan (son vacías), el resultado vale para todas
            a = args[0]
            clean = pl.when(a.error).then(None).otherwise(a.value)
            return _Typed(kind, one(clean), _FALSE)
        err = args[0].error
        for a in args[1:]:
            err = err | a.error
        vals = [a.value.cast(pl.Date) if kind == DATE else a.value for a in args]
        return _Typed(kind, many(vals), err)

    def fn_suma(self, n: Node) -> _Typed:
        def many(vs):
            # vacío solo si todos están vacíos
            return pl.when(pl.all_horizontal([v.is_null() for v in vs])).then(None).otherwise(pl.sum_horizontal(vs))
        return self._aggregate(n, lambda v: v.sum(), many)

    def fn_minimo(self, n: Node) -> _Typed:
        return self._aggregate(n, lambda v: v.min(), lambda vs: _null_if_any(vs, pl.min_horizontal(vs)), dates=True)

    def fn_maximo(self, n: Node) -> _Typed:
        return self._aggregate(n, lambda v: v.max(), lambda vs: _null_if_any(vs, pl.max_horizontal(vs)), dates=True)

    def fn_minutos(self, n: Node) -> _Typed:
        """Minutos desde medianoche de una hora (columna de horas, texto "HH:MM" o fecha con hora)."""
        if not self._nargs(n, 1, 1):
            return self.fail_quiet()
        x = self.compile(n.args[0])
        if x.kind == TEXT:
            t = x.value.str.strip_chars().str.to_time("%H:%M", strict=False)
            t = pl.coalesce(t, x.value.str.strip_chars().str.to_time("%H:%M:%S", strict=False))
            err = x.error | (x.value.is_not_null() & t.is_null())
        elif x.kind == DATE and not self._has_time(n.args[0]):
            return self.fail(f"minutos(): «{to_text(n.args[0])}» es una fecha sin hora; usa la columna que tiene la hora "
                             "(si la fecha y la hora están en columnas distintas: minutes_between(fecha_a, hora_a, fecha_b, hora_b))")
        elif x.kind in (TIME, DATE):
            t, err = x.value, x.error
        else:
            self.need(x, (TIME,), "minutos()")
            return self.fail_quiet()
        return _Typed(NUM, t.dt.hour().cast(pl.Int32) * 60 + t.dt.minute().cast(pl.Int32), err)

    def _has_time(self, node: Node) -> bool:
        """¿La fecha lleva también la hora? Se sabe por las columnas de las que sale."""
        if node.kind == "col":
            real = node.value if node.value in self.schema else {_fold(c): c for c in self.schema}.get(_fold(node.value))
            return isinstance(self.schema.get(real), pl.Datetime)
        return any(self._has_time(a) for a in node.args or [])

    def fn_sumar_minutos(self, n: Node) -> _Typed:
        """Hora + minutos -> "HH:MM" (21:00 + 95 -> "22:35"; pasada la medianoche vuelve a empezar)."""
        if not self._nargs(n, 2, 2):
            return self.fail_quiet()
        start = Node("call", "minutos", [n.args[0]], n.pos)
        return self.fn_hora_texto(Node("call", "hora_texto", [Node("bin", "+", [start, n.args[1]], n.pos)], n.pos))

    def fn_horas_entre(self, n: Node) -> _Typed:
        """Como minutos_entre() pero en horas (con decimales)."""
        m = self.fn_minutos_entre(n)
        if m.kind != NUM:
            return m
        return _Typed(NUM, m.value / 60, m.error)

    def fn_minutos_entre(self, n: Node) -> _Typed:
        """Minutos de la hora a a la hora b (negativo si b es antes); pasa la medianoche si retrocede más de 12 h.

        Con 4 argumentos (fecha_a, hora_a, fecha_b, hora_b) cuenta los días completos: viajes de varios días.
        """
        if len(n.args) == 4 and n.args[0] == n.args[2]:          # una sola fecha para las dos horas: no dice si pasó la medianoche
            n = Node("call", n.value, [n.args[1], n.args[3]], n.pos)
        if len(n.args) == 4:
            fa, fb = (self._as_date(self.compile(x), x) for x in (n.args[0], n.args[2]))
            if not (self.need(fa, (DATE,), f"{n.value}() (1.er argumento: fecha)")
                    & self.need(fb, (DATE,), f"{n.value}() (3.er argumento: fecha)")):
                return self.fail_quiet()
            ha, hb = (self.fn_minutos(Node("call", "minutos", [x], n.pos)) for x in (n.args[1], n.args[3]))
            if NULL in (ha.kind, hb.kind):
                return self.fail_quiet()
            days = (fb.value.cast(pl.Date) - fa.value.cast(pl.Date)).dt.total_days()
            return _Typed(NUM, days * 1440 + (hb.value - ha.value), fa.error | fb.error | ha.error | hb.error)
        if not self._nargs(n, 2, 2):
            self.problems.append(f"{n.value}(hora_a, hora_b) o {n.value}(fecha_a, hora_a, fecha_b, hora_b)")
            return self.fail_quiet()
        a, b = (self.fn_minutos(Node("call", "minutos", [x], n.pos)) for x in n.args)
        if NULL in (a.kind, b.kind):
            return self.fail_quiet()
        d = b.value - a.value
        # solo se entiende que pasa la medianoche si la "vuelta atrás" es de más de 12 h (21:00 -> 00:38);
        # 10:00 -> 09:58 son -2 minutos (llegó antes), no 1438
        return _Typed(NUM, pl.when(d < -720).then(d + 1440).otherwise(d), a.error | b.error)

    def fn_hora_texto(self, n: Node) -> _Typed:
        """Minutos desde medianoche -> "HH:MM" (pasada la medianoche vuelve a empezar: 1500 -> "01:00")."""
        if not self._nargs(n, 1, 1):
            return self.fail_quiet()
        x = self.compile(n.args[0])
        if not self.need(x, (NUM,), "hora_texto()"):
            return self.fail_quiet()
        m = x.value.round(0).cast(pl.Int64) % 1440
        txt = pl.format("{}:{}", (m // 60).cast(pl.String).str.zfill(2), (m % 60).cast(pl.String).str.zfill(2))
        return _Typed(TEXT, txt, x.error)

    def fn_contar(self, n: Node) -> _Typed:
        """contar() = número de filas; contar(x) = filas en las que x no está vacío."""
        if not self._nargs(n, 0, 1):
            return self.fail_quiet()
        if not n.args:
            return _Typed(NUM, pl.len(), _FALSE)
        x = self.compile(n.args[0])
        return _Typed(NUM, (x.value.is_not_null() & ~x.error.fill_null(False)).sum(), _FALSE)

    def fn_contar_si(self, n: Node) -> _Typed:
        if not self._nargs(n, 1, 1):
            return self.fail_quiet()
        c = self.compile(n.args[0])
        if not self.need(c, (BOOL,), "contar_si()"):
            return self.fail_quiet()
        return _Typed(NUM, (c.value.fill_null(False) & ~c.error.fill_null(False)).sum(), _FALSE)

    def _agg_if(self, n: Node, fn) -> _Typed:
        if not self._nargs(n, 2, 2):
            return self.fail_quiet()
        x, c = (self.compile(a) for a in n.args)
        ok = self.need(x, (NUM,), f"{n.value}()") & self.need(c, (BOOL,), f"la condición de {n.value}()")
        if not ok:
            return self.fail_quiet()
        keep = c.value.fill_null(False) & ~c.error.fill_null(False) & ~x.error.fill_null(False)
        return _Typed(NUM, fn(pl.when(keep).then(x.value)), _FALSE)

    def fn_suma_si(self, n: Node) -> _Typed:
        return self._agg_if(n, lambda v: v.sum())

    def fn_media_si(self, n: Node) -> _Typed:
        return self._agg_if(n, lambda v: v.mean())

    def fn_media(self, n: Node) -> _Typed:
        return self._aggregate(n, lambda v: v.mean(), lambda vs: pl.mean_horizontal(vs))

    def fn_redondear(self, n: Node) -> _Typed:
        if not self._nargs(n, 1, 2):
            return self.fail_quiet()
        x = self.compile(n.args[0])
        digits = 0
        if len(n.args) == 2:
            d = self.compile(n.args[1])
            if not (d.is_literal and isinstance(d.const, int) and 0 <= d.const <= 10):
                self.problems.append("redondear(x, n): n tiene que ser un número entero fijo entre 0 y 10")
                return self.fail_quiet()
            digits = d.const
        if not self.need(x, (NUM,), "redondear()"):
            return self.fail_quiet()
        v = x.value.cast(pl.Float64)
        v = v + v.sign() * v.abs() * 1e-12  # 1.625 guardado como 1.62499999… redondea como lo haría una persona
        return _Typed(NUM, v.round(digits, mode="half_away_from_zero"), x.error)

    def _as_date(self, x: _Typed, node: Node) -> _Typed:
        """Un texto fijo "AAAA-MM-DD" donde se espera una fecha se convierte en fecha."""
        if x.kind == TEXT and x.is_literal:
            try:
                return _lit(date.fromisoformat(str(x.const)), DATE)
            except ValueError:
                self.problems.append(f"«{x.const}» no es una fecha; escríbela como \"AAAA-MM-DD\"")
                return _Typed(NULL, pl.lit(None), _FALSE)
        return x

    def _date_arg(self, n: Node, node: Node) -> _Typed | None:
        x = self._as_date(self.compile(node), node)
        if x.kind == TEXT and node.kind == "col":
            self.problems.append(f"{n.value}() necesita una columna de fechas y «{node.value}» es texto "
                                 "(¿no se reconoció como fecha al limpiar el CSV?)")
            return None
        if not self.need(x, (DATE,), f"{n.value}()"):
            return None
        return x

    def _date_part(self, n: Node, part: str) -> _Typed:
        if not self._nargs(n, 1, 1):
            return self.fail_quiet()
        x = self._date_arg(n, n.args[0])
        if x is None:
            return self.fail_quiet()
        d = x.value.dt
        if part == "year_month":
            return _Typed(TEXT, d.strftime("%Y-%m"), x.error)
        if part == "weekday":
            return _Typed(TEXT, d.weekday().replace_strict(dict(enumerate(_DIAS, 1)), return_dtype=pl.String), x.error)
        if part == "weekday_en":
            return _Typed(TEXT, d.weekday().replace_strict(dict(enumerate(_WEEKDAYS, 1)), return_dtype=pl.String), x.error)
        if part in ("month_name", "month_name_en"):
            names = _MESES if part == "month_name" else _MONTHS
            return _Typed(TEXT, d.month().replace_strict(dict(enumerate(names, 1)), return_dtype=pl.String), x.error)
        v = {"year": d.year(), "month": d.month(), "day": d.day(), "quarter": d.quarter()}[part]
        return _Typed(NUM, v.cast(pl.Int32), x.error)

    def fn_anio(self, n: Node) -> _Typed:
        return self._date_part(n, "year")

    def fn_mes(self, n: Node) -> _Typed:
        return self._date_part(n, "month")

    def fn_hora(self, n: Node) -> _Typed:
        """Hora del día (0-23) de una hora, de un texto "HH:MM" o de una fecha con hora."""
        m = self.fn_minutos(n)
        return m if m.kind == NULL else _Typed(NUM, (m.value // 60).cast(pl.Int32), m.error)

    def fn_dia(self, n: Node) -> _Typed:
        return self._date_part(n, "day")

    def fn_trimestre(self, n: Node) -> _Typed:
        return self._date_part(n, "quarter")

    def fn_dia_semana(self, n: Node) -> _Typed:
        return self._date_part(n, "weekday")

    def fn_weekday(self, n: Node) -> _Typed:
        return self._date_part(n, "weekday_en")

    def fn_month_name(self, n: Node) -> _Typed:
        return self._date_part(n, "month_name_en")

    def fn_nombre_mes(self, n: Node) -> _Typed:
        return self._date_part(n, "month_name")

    def fn_vacio(self, n: Node) -> _Typed:
        if not self._nargs(n, 1, 1):
            return self.fail_quiet()
        x = self.compile(n.args[0])
        if x.kind == NULL:
            return self.fail("vacio(nulo) no tiene sentido")
        # una fila con error también cuenta como vacía
        return _Typed(BOOL, x.value.is_null() | x.error.fill_null(False), _FALSE)

    def fn_si_vacio(self, n: Node) -> _Typed:
        if not self._nargs(n, 2, 2):
            return self.fail_quiet()
        x, alt = (self.compile(a) for a in n.args)
        alt = self._as_date(alt, n.args[1]) if x.kind == DATE else alt
        if NULL not in (x.kind, alt.kind) and x.kind != alt.kind:
            return self.fail(f"si_vacio(): el valor y el sustituto tienen que ser del mismo tipo y son {x.kind} y {alt.kind}")
        kind = x.kind if x.kind != NULL else alt.kind
        empty = x.value.is_null() | x.error.fill_null(False)
        return _Typed(kind, pl.when(empty).then(alt.value).otherwise(x.value),
                      pl.when(empty).then(alt.error).otherwise(False))

    def fn_anio_mes(self, n: Node) -> _Typed:
        return self._date_part(n, "year_month")

    def _between(self, n: Node) -> tuple[_Typed, _Typed] | None:
        if not self._nargs(n, 2, 2):
            return None
        a, b = self._date_arg(n, n.args[0]), self._date_arg(n, n.args[1])
        if a is None or b is None:
            return None
        return a, b

    def _plus_days(self, d: _Typed, k: _Typed) -> _Typed:
        days = pl.duration(days=k.value.round(0).cast(pl.Int64))
        return _Typed(DATE, d.value.cast(pl.Date) + days, d.error | k.error)

    def fn_sumar_dias(self, n: Node) -> _Typed:
        if not self._nargs(n, 2, 2):
            return self.fail_quiet()
        d = self._date_arg(n, n.args[0])
        k = self.compile(n.args[1])
        if d is None or not self.need(k, (NUM,), "el segundo argumento de sumar_dias()"):
            return self.fail_quiet()
        return self._plus_days(d, k)

    def fn_meses_entre(self, n: Node) -> _Typed:
        """Meses cumplidos de a a b (como una edad en meses)."""
        ab = self._between(n)
        if ab is None:
            return self.fail_quiet()
        a, b = (t.value.cast(pl.Date) for t in ab)
        i32 = lambda e: e.cast(pl.Int32)  # noqa: E731 (Int8 desborda)
        months = (i32(b.dt.year()) - i32(a.dt.year())) * 12 + i32(b.dt.month()) - i32(a.dt.month())
        early = i32(b.dt.day()) < i32(a.dt.day())
        return _Typed(NUM, months - i32(early), ab[0].error | ab[1].error)

    def fn_unir(self, n: Node) -> _Typed:
        """Junta textos (y números) en uno: unir(origen, "-", destino)."""
        if not self._nargs(n, 2, None):
            return self.fail_quiet()
        args = [self.compile(a) for a in n.args]
        if not all([self.need(a, (TEXT, NUM, DATE), "unir()") for a in args]):
            return self.fail_quiet()
        parts = []
        for a in args:
            v = a.value
            if a.kind == NUM:  # 5.0 -> "5"
                v = pl.when(v.cast(pl.Float64) == v.cast(pl.Float64).round(0)).then(
                    v.cast(pl.Float64).cast(pl.Int64).cast(pl.String)).otherwise(v.cast(pl.String))
            elif a.kind == DATE:
                v = v.cast(pl.Date).cast(pl.String)
            parts.append(v.cast(pl.String))
        err = args[0].error
        for a in args[1:]:
            err = err | a.error
        return _Typed(TEXT, pl.concat_str(parts), err)

    def fn_mm_ss(self, n: Node) -> _Typed:
        """Segundos -> "MM:SS" (los minutos pueden pasar de 59: 3725 -> "62:05")."""
        if not self._nargs(n, 1, 1):
            return self.fail_quiet()
        x = self.compile(n.args[0])
        if not self.need(x, (NUM,), "mm_ss()"):
            return self.fail_quiet()
        t = x.value.round(0).cast(pl.Int64)
        txt = pl.format("{}:{}", (t // 60).cast(pl.String).str.zfill(2), (t % 60).cast(pl.String).str.zfill(2))
        return _Typed(TEXT, txt, x.error)

    def fn_h_mm(self, n: Node) -> _Typed:
        """Duración en minutos -> "H:MM" (horas sin ceros delante y sin dar la vuelta: 1505 -> "25:05")."""
        if not self._nargs(n, 1, 1):
            return self.fail_quiet()
        x = self.compile(n.args[0])
        if not self.need(x, (NUM,), "h_mm()"):
            return self.fail_quiet()
        t = x.value.round(0).cast(pl.Int64)
        txt = pl.format("{}:{}", (t // 60).cast(pl.String), (t % 60).cast(pl.String).str.zfill(2))
        return _Typed(TEXT, txt, x.error)

    def fn_abs(self, n: Node) -> _Typed:
        if not self._nargs(n, 1, 1):
            return self.fail_quiet()
        x = self.compile(n.args[0])
        if not self.need(x, (NUM,), "abs()"):
            return self.fail_quiet()
        return _Typed(NUM, x.value.abs(), x.error)

    def fn_contiene(self, n: Node) -> _Typed:
        """contiene(texto, "trozo"): sí/no, sin distinguir mayúsculas."""
        if not self._nargs(n, 2, 2):
            return self.fail_quiet()
        x, sub = (self.compile(a) for a in n.args)
        if not self.need(x, (TEXT,), "contiene()"):
            return self.fail_quiet()
        if not (sub.is_literal and sub.kind == TEXT):
            return self.fail("contiene(texto, \"trozo\"): el trozo tiene que ser un texto fijo entre comillas")
        return _Typed(BOOL, x.value.str.to_lowercase().str.contains(str(sub.const).lower(), literal=True), x.error)

    def fn_acumulado(self, n: Node) -> _Typed:
        """Suma acumulada en el orden de las filas (los vacíos no suman)."""
        if not self._nargs(n, 1, 1):
            return self.fail_quiet()
        x = self.compile(n.args[0])
        if not self.need(x, (NUM,), "acumulado()"):
            return self.fail_quiet()
        clean = pl.when(x.error).then(None).otherwise(x.value)
        return _Typed(NUM, clean.fill_null(0).cum_sum(), _FALSE)

    def fn_anterior(self, n: Node) -> _Typed:
        """Valor de la fila anterior (vacío en la primera)."""
        if not self._nargs(n, 1, 1):
            return self.fail_quiet()
        x = self.compile(n.args[0])
        if x.kind == NULL:
            return self.fail_quiet()
        return _Typed(x.kind, x.value.shift(1), x.error.shift(1).fill_null(False))

    def fn_numero(self, n: Node) -> _Typed:
        """Cifra guardada como texto ("7,9", "48 min"; las duraciones, en minutos). Lo que no es una cifra ("NP"), vacío."""
        if not self._nargs(n, 1, 1):
            return self.fail_quiet()
        x = self.compile(n.args[0])
        if x.kind == NUM:
            return x
        if not self.need(x, (TEXT,), "numero()"):
            return self.fail_quiet()

        from .checks import figures      # checks needs profile, and profile needs this module

        def convert(s: pl.Series) -> pl.Series:
            known = figures(s.drop_nulls().unique().to_list())
            return s.replace_strict(known, default=None, return_dtype=pl.Float64)

        return _Typed(NUM, x.value.map_batches(convert, return_dtype=pl.Float64), x.error)

    def fn_entero(self, n: Node) -> _Typed:
        """Parte entera hacia abajo (3.9 -> 3)."""
        if not self._nargs(n, 1, 1):
            return self.fail_quiet()
        x = self.compile(n.args[0])
        if not self.need(x, (NUM,), "entero()"):
            return self.fail_quiet()
        return _Typed(NUM, x.value.cast(pl.Float64).floor().cast(pl.Int64), x.error)

    def fn_dias_entre(self, n: Node) -> _Typed:
        ab = self._between(n)
        if ab is None:
            return self.fail_quiet()
        a, b = ab
        return _Typed(NUM, (b.value.cast(pl.Date) - a.value.cast(pl.Date)).dt.total_days(), a.error | b.error)

    def fn_anios_entre(self, n: Node) -> _Typed:
        ab = self._between(n)
        if ab is None:
            return self.fail_quiet()
        a, b = (t.value.cast(pl.Date) for t in ab)
        years = b.dt.year() - a.dt.year()
        md = lambda d: d.dt.month().cast(pl.Int32) * 100 + d.dt.day().cast(pl.Int32)  # noqa: E731 (Int8 desborda)
        early = md(b) < md(a)
        return _Typed(NUM, (years - early.cast(pl.Int32)).cast(pl.Int32), ab[0].error | ab[1].error)

    def fn_si(self, n: Node) -> _Typed:
        if not self._nargs(n, 3, 3):
            return self.fail_quiet()
        blank = [Node("null", pos=x.pos) if x.kind == "str" and not x.value.strip() else x for x in n.args[1:]]   # "" = vacío
        c, a, b = (self.compile(x) for x in (n.args[0], *blank))
        if not self.need(c, (BOOL,), "el primer argumento de si() (la condición)"):
            return self.fail_quiet()
        kinds = {a.kind, b.kind} - {NULL}
        if len(kinds) > 1:
            return self.fail(f"si(): las dos ramas tienen que ser del mismo tipo y son {a.kind} y {b.kind}")
        kind = kinds.pop() if kinds else NULL
        v = pl.when(c.value.is_null()).then(None).when(c.value).then(a.value).otherwise(b.value)
        # solo cuenta el error de la rama que se usa
        err = c.error | pl.when(c.value.fill_null(False)).then(a.error).otherwise(
            pl.when(c.value.is_null()).then(False).otherwise(b.error))
        return _Typed(kind, v, err)


def _null_if_any(vs: list[pl.Expr], v: pl.Expr) -> pl.Expr:
    """Por fila, un dato vacío deja el resultado vacío (como en + - * /)."""
    return pl.when(pl.any_horizontal([x.is_null() for x in vs])).then(None).otherwise(v)


def _fold(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.strip().lower())
    return "".join(ch for ch in s if not unicodedata.combining(ch)).replace(" ", "_")


@dataclass
class Compiled:
    text: str               # la fórmula tal como llegó
    canonical: str          # escrita de forma uniforme, con × ÷ − (para mostrarla en el chat)
    kind: str               # número / texto / fecha / sí/no
    columns: list[str]      # columnas que usa, en orden de aparición
    value: pl.Expr          # valor (vacío donde hay error)
    error: pl.Expr          # True en las filas con error


_PLAIN = re.compile(r"[^\W\d]\w*\Z")


_MOMENT = re.compile(r"(?<![\w.:-])(?:\d{4}-\d{2}-\d{2}|\d{1,2}:\d{2}(?::\d{2})?)(?![\w.:-])")


def bracket_columns(formula: str, columns) -> str:
    """Pone corchetes a los nombres de columna con espacios o símbolos escritos sin ellos («Horas MO» -> [Horas MO]).

    Solo toca el texto fuera de comillas y corchetes, y solo nombres EXACTOS del CSV, del más largo al más corto.
    De paso pone comillas a las fechas y horas sueltas (2026-06-01 sería una resta) y lee como columna el nombre de
    una columna escrito entre comillas donde no cabe un texto: months_between("Alta", "Baja"), "Km" / "Horas".
    """
    columns = list(columns)
    names = sorted((c for c in columns if c.strip() and not _PLAIN.match(c)), key=len, reverse=True) or ["\0"]
    pat = re.compile("|".join(r"(?<![\w\[])" + re.escape(c) + (r"(?!\w)" if c[-1].isalnum() or c[-1] == "_" else "")
                              for c in names))
    out, i, n = [], 0, len(formula)
    while i < n:
        c = formula[i]
        if c in "\"'[":
            j = formula.find("]" if c == "[" else c, i + 1)
            j = n - 1 if j < 0 else j
            quoted_column = c != "[" and formula[i + 1:j] in columns and not _takes_text("".join(out), formula[j + 1:])
            out.append(f"[{formula[i + 1:j]}]" if quoted_column else formula[i:j + 1])
            i = j + 1
            continue
        j = i
        while j < n and formula[j] not in "\"'[":
            j += 1
        out.append(pat.sub(lambda m: f"[{m.group(0)}]", _MOMENT.sub(r'"\g<0>"', formula[i:j])))
        i = j
    return "".join(out)


_TEXT_ARGS = {"concat", "unir", "concatenar", "contains", "contiene", "if", "si", "if_empty", "si_vacio", "si_vacío"}


def _takes_text(before: str, after: str) -> bool:
    """¿Cabe un texto fijo en este punto? No, si hay una operación al lado o si es el dato de una función de cifras o fechas."""
    before, after = before.rstrip(), after.lstrip()
    if before[-1:] and before[-1] in "+-*/^<>÷×−" or before[-2:] in ("<=", ">=") or after[:1] and after[0] in "+-*/^<>÷×−":
        return False
    if before[-1:] == "=" or after[:1] in ("=", "!"):
        return True
    depth = 0
    for k in range(len(before) - 1, -1, -1):
        depth += (before[k] == ")") - (before[k] == "(")
        if depth < 0:                                       # el paréntesis que lo envuelve: ¿de qué función es?
            name = re.search(r"(\w+)\s*$", before[:k])
            return not name or name[1].lower() in _TEXT_ARGS and not (name[1].lower() in ("contains", "contiene") and k == len(before) - 1)
    return True


def compile_formula(formula: str, schema: dict[str, pl.DataType] | pl.Schema) -> Compiled:
    """Parsea y valida contra las columnas del CSV. Lanza FormulaError con TODOS los problemas encontrados."""
    formula = bracket_columns(formula, list(dict(schema)))
    tree = parse(formula)
    comp = _Compiler(dict(schema))
    t = comp.compile(tree)
    if comp.problems:
        raise FormulaError(list(dict.fromkeys(comp.problems)))
    if t.kind == NULL:
        raise FormulaError("la fórmula siempre da vacío")
    err = t.error.fill_null(False)
    value = pl.when(err).then(None).otherwise(t.value)
    return Compiled(formula, to_text(tree), t.kind, comp.used, value, err)


# ---------------------------------------------------------------- cálculo puntual (un solo valor)

def format_value(v: Any) -> str:
    """Número a la española (12.345,6), sin ceros sobrantes; fechas ISO; sí/no."""
    if v is None:
        return "vacío"
    if isinstance(v, bool):
        return "sí" if v else "no"
    if isinstance(v, (int, float)):
        if isinstance(v, float) and v != v:
            return "vacío"
        r = round(float(v), 4)
        if r == int(r) and abs(r) < 1e15:
            body = f"{int(r):,}"
        else:
            body = f"{r:,.4f}".rstrip("0").rstrip(".")
        return body.replace(",", "_").replace(".", ",").replace("_", ".")
    if isinstance(v, date):
        return v.isoformat()
    return str(v)


_AGGS = {"suma", "media", "suma_si", "media_si", "contar", "contar_si", "minimo", "maximo"}
_SPANS = {"dias_entre", "meses_entre", "años_entre", "minutos_entre", "horas_entre"}


def _calc_warnings(df: pl.DataFrame, formula: str) -> list[str]:
    """Avisos para que el modelo revise un cálculo puntual que ha salido bien sintácticamente.

    - Dos agregados (suma(a) / suma(b), media(a) - media(b)...) que cuentan filas distintas porque una parte
      tiene vacíos donde la otra tiene dato.
    - Una diferencia de fechas u horas (dias_entre...) que da negativo en algunas filas.
    """
    try:
        tree = parse(bracket_columns(formula, df.columns))
    except FormulaError:
        return []
    aggs, spans = [], []

    def walk(n: Node, inside_agg: bool, guarded: bool = False) -> None:
        if n.kind == "call" and n.value in _SPANS and not guarded:
            spans.append(n)
        if n.kind == "call" and n.value in _AGGS and n.args and not inside_agg:
            if n.value in ("suma_si", "media_si") or len(n.args) == 1:
                aggs.append(n)
                inside_agg = True
        if n.kind == "bin" and n.value == "-" and len(n.args) == 2 and not guarded:
            spans.append(n)  # fecha − fecha (se filtra abajo por tipo)
        # dentro de maximo/minimo/abs/si o de una comparación el negativo ya está tratado
        guarded = guarded or n.kind == "cmp" or (n.kind == "call" and n.value in ("maximo", "minimo", "abs", "si"))
        for a in n.args or []:
            walk(a, inside_agg, guarded)

    walk(tree, False)
    out: list[str] = []
    comp = _Compiler(dict(df.schema))
    masks = []
    for n in aggs:
        try:
            v = comp.compile(n.args[0])
            m = v.value.is_not_null() & ~v.error.fill_null(False)
            if n.value in ("suma_si", "media_si") and len(n.args) > 1:
                m = m & comp.compile(n.args[1]).value.fill_null(False)
            masks.append((to_text(n), m))
        except Exception:  # noqa: BLE001
            continue
    if len(masks) >= 2 and not comp.problems:
        res = df.select([m.alias(f"m{i}") for i, (_, m) in enumerate(masks)])
        cols = [res[f"m{i}"] for i in range(len(masks))]
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                k = int((cols[i] != cols[j]).sum())
                if k:
                    out.append(f"«{masks[i][0]}» y «{masks[j][0]}» no usan las mismas filas ({k} fila(s) cuentan en una "
                               f"parte y en la otra no, por vacíos o condiciones). Si el usuario pide ignorar las filas "
                               f"sin un dato, aplica la MISMA condición a todas las partes (suma_si(x, no vacio(col))); "
                               f"si no, déjalo así")
    for n in spans:
        try:
            t = comp.compile(n)
        except Exception:  # noqa: BLE001
            continue
        if t.kind != NUM or (n.kind == "bin" and not any(
                comp.compile(a).kind == DATE for a in n.args)):
            continue
        neg = df.select((t.value < 0).fill_null(False).sum()).item()
        if neg:
            out.append(f"«{to_text(n)}» da negativo en {neg} fila(s): revisa el orden (desde, hasta) y si esas filas "
                       f"deben contar (p. ej. solo retrasos: maximo(0, …) o una condición > 0)")
    return list(dict.fromkeys(out))


def literal_warnings(df: pl.DataFrame, formula: str) -> list[str]:
    """Comparaciones columna = "texto" en las que ese texto no aparece nunca en la columna (p. ej. "Master 40"
    cuando el CSV dice "Máster 40"): casi seguro un error de escritura; se sugiere el valor parecido."""
    try:
        tree = parse(bracket_columns(formula, df.columns))
    except FormulaError:
        return []
    pairs = []

    def walk(n: Node) -> None:
        if n.kind == "cmp" and n.value in ("=", "!=") and len(n.args) == 2:
            a, b = n.args
            if a.kind == "str" and b.kind == "col":
                a, b = b, a
            if a.kind == "col" and b.kind == "str":
                pairs.append((a.value, b.value))
        for x in n.args or []:
            walk(x)

    walk(tree)
    out = []
    for col, lit in pairs:
        name = col if col in df.columns else next((c for c in df.columns if _fold(c) == _fold(col)), None)
        if name is None or df[name].dtype != pl.String:
            continue
        vals = [v for v in df[name].drop_nulls().unique().to_list()]
        if lit in vals:
            continue
        folded = {_fold(v): v for v in vals}
        near = folded.get(_fold(lit)) or next(iter(difflib.get_close_matches(lit, vals, n=1, cutoff=0.75)), None)
        hint = f"; ¿quisiste decir «{near}»?" if near else f" (valores: {', '.join(map(str, vals[:8]))})"
        out.append(f"el texto «{lit}» no aparece nunca en «{name}»{hint}")
    return out


def _ref(c: str) -> str:
    return c if _PLAIN.match(c) else f"[{c}]"


def calculate(df: pl.DataFrame, formula: str, name: str = "") -> dict:
    """Evalúa una fórmula que da UN valor (totales, medias, contar_si...). No cambia el CSV.

    Devuelve {"ok", "problems", "value", "kind", "canonical", "columns", "summary"}; summary es la línea para
    mostrar bajo la respuesta: «Cálculo: margen medio = suma(ventas − coste) ÷ suma(ventas) × 100 → 23,4».
    """
    try:
        c = compile_formula(formula, df.schema)
    except FormulaError as e:
        return {"ok": False, "problems": e.problems, "formula": formula}
    res = df.select(c.value.alias("v"), c.error.alias("e"))
    if res.height != 1 and df.height != 1:
        return {"ok": False, "formula": formula, "problems": [
            "la fórmula da un valor por fila y aquí hace falta UN solo valor: envuelve la parte por fila en "
            "suma(), media(), minimo(), maximo(), contar_si(), suma_si() o media_si()"]}
    value, err = res["v"][0], bool(res["e"][0])
    if err:
        return {"ok": False, "formula": formula, "problems": ["el cálculo divide entre 0"]}
    label = f"{name} = " if name else ""
    return {"ok": True, "problems": [], "value": value, "kind": c.kind, "canonical": c.canonical,
            "columns": c.columns, "formula": formula, "warnings": literal_warnings(df, formula) + _calc_warnings(df, formula),
            "summary": f"Cálculo: {label}{c.canonical} → {format_value(value)}"}


# ---------------------------------------------------------------- operación (para el historial de cambios)

def _check_name(name: str, columns: list[str], replace: bool) -> list[str]:
    if not isinstance(name, str) or not name.strip():
        return ["falta el nombre de la columna nueva"]
    if name != name.strip():
        return ["el nombre de la columna no puede empezar ni acabar con espacios"]
    if len(name) > 80:
        return ["el nombre de la columna es demasiado largo (máximo 80)"]
    if name in columns and not replace:
        return [f"ya existe una columna «{name}»; elige otro nombre o pide sustituirla"]
    if name not in columns and replace:
        return [f"no hay ninguna columna «{name}» que sustituir"]
    return []


@dataclass
class FormulaOp:
    """Un cambio del CSV: añadir (o sustituir) una columna calculada.

    Es la unidad del historial: se guarda con ``to_dict`` y se rehace con ``from_dict(...).apply(df)``
    sobre el CSV limpio (deshacer = volver a aplicar el historial sin la última operación).
    """
    column: str
    formula: str
    replace: bool = False
    id: str | None = None
    op: str = field(default="formula", init=False)

    def to_dict(self) -> dict:
        d = {"op": self.op, "column": self.column, "formula": self.formula, "replace": self.replace}
        if self.id:
            d["id"] = self.id
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "FormulaOp":
        if d.get("op") != "formula":
            raise ValueError(f"no es una operación de fórmula: {d.get('op')!r}")
        return cls(d["column"], d["formula"], bool(d.get("replace", False)), d.get("id"))

    def compile(self, schema) -> Compiled:
        schema = dict(schema)
        problems = _check_name(self.column, list(schema), self.replace)
        try:
            c = compile_formula(self.formula, schema)
        except FormulaError as e:
            raise FormulaError(problems + e.problems, e.pos) from None
        if problems:
            raise FormulaError(problems)
        return c

    def apply(self, df: pl.DataFrame) -> pl.DataFrame:
        c = self.compile(df.schema)
        return df.with_columns(c.value.alias(self.column))

    def summary(self, compiled: Compiled | None = None) -> str:
        """Línea corta para mostrar bajo la respuesta del chat, junto a los cambios del tablero."""
        text = compiled.canonical if compiled else self.formula
        verb = "Columna recalculada" if self.replace else "Columna nueva"
        return f"{verb} «{self.column}» = {text}"


# ---------------------------------------------------------------- previsualización

def _jsonable(v: Any) -> Any:
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, (date,)):
        return v.isoformat()
    return v


def preview(df: pl.DataFrame, op: FormulaOp, n: int = 5) -> dict:
    """Prueba la fórmula SIN cambiar el CSV.

    Devuelve::

        {"ok": bool, "problems": [...],          # si ok es False, solo esto tiene sentido
         "summary": "Columna nueva «margen» = ventas − coste",
         "canonical": "ventas − coste", "kind": "número", "columns": ["ventas", "coste"],
         "rows": 1234, "errors": 3, "nulls": 10, "error_rows": [7, 15, 99],   # numeración desde 1
         "sample": [{"fila": 1, "ventas": 10, "coste": 4, "margen": 6}, ...],  # n filas de ejemplo
         "stats": {"min": .., "max": .., "media": ..} | {"valores": {"A": 3, ...}},
         "warnings": [...]}

    En el ejemplo entran primero filas normales y, si las hay, alguna con error y alguna vacía, para que
    el modelo (y el usuario) vean los casos raros antes de aplicar.
    """
    try:
        c = op.compile(df.schema)
    except FormulaError as e:
        return {"ok": False, "problems": e.problems, "summary": op.summary()}

    idx = "__fila__"
    res = df.select(
        pl.int_range(1, pl.len() + 1).alias(idx),
        *[pl.col(x) for x in c.columns],
        c.value.alias("__valor__"),
        c.error.alias("__error__"),
    )
    if res.height == 0:
        res = res.with_columns(pl.lit(None).alias("__valor__"))
    err = res["__error__"]
    if err.len() == 1 and res.height != 1:  # fórmula constante: se expande
        err = pl.Series([err[0]] * res.height)
    val = res["__valor__"]
    nulls_mask = val.is_null() & ~err
    errors = int(err.sum())
    nulls = int(nulls_mask.sum())

    normal = res.filter(~err & ~nulls_mask)
    picks = normal.head(max(n - (1 if errors else 0) - (1 if nulls else 0), 0))
    extra = [res.filter(err).head(1) if errors else None, res.filter(nulls_mask).head(1) if nulls else None]
    picks = pl.concat([picks] + [e for e in extra if e is not None], how="vertical_relaxed")
    if picks.height < n:  # no había bastantes filas normales: rellena con lo que haya
        seen = set(picks[idx].to_list())
        picks = pl.concat([picks, res.filter(~pl.col(idx).is_in(list(seen))).head(n - picks.height)],
                          how="vertical_relaxed")
    picks = picks.sort(idx)

    sample = []
    for row in picks.iter_rows(named=True):
        item = {"fila": row[idx]}
        for x in c.columns:
            item[x] = _jsonable(row[x])
        item[op.column] = "ERROR" if row["__error__"] else _jsonable(row["__valor__"])
        sample.append(item)

    warnings: list[str] = []
    stats: dict[str, Any] = {}
    good = val.filter(~err).drop_nulls()
    if c.kind == NUM and good.len():
        stats = {"min": _jsonable(good.min()), "max": _jsonable(good.max()), "media": _jsonable(good.mean())}
        if good.n_unique() == 1 and res.height > 1:
            warnings.append("la columna sale igual en todas las filas")
    elif c.kind in (TEXT, BOOL) and good.len():
        vc = good.value_counts(sort=True).head(5)
        stats = {"valores": {str(_jsonable(r[0])): int(r[1]) for r in vc.iter_rows()}}
    if res.height and nulls == res.height:
        warnings.append("todas las filas salen vacías")
    elif res.height and errors == res.height:
        warnings.append("todas las filas dan error")
    warnings += literal_warnings(df, op.formula)
    if op.replace and op.column not in c.columns:
        warnings.append(f"se sustituye «{op.column}» por completo (su valor actual se pierde hasta deshacer)")

    return {
        "ok": True, "problems": [], "summary": op.summary(c), "canonical": c.canonical, "kind": c.kind,
        "columns": c.columns, "rows": res.height, "errors": errors, "nulls": nulls,
        "error_rows": res.filter(err)[idx].head(20).to_list(), "sample": sample, "stats": stats,
        "warnings": warnings,
    }


# ---------------------------------------------------------------- historial

def replay(df: pl.DataFrame, ops: list[dict]) -> pl.DataFrame:
    """Rehace el historial de cambios sobre el CSV limpio (deshacer = replay sin la última)."""
    for d in ops:
        if d.get("op") == "formula":
            df = FormulaOp.from_dict(d).apply(df)
        else:
            raise ValueError(f"operación desconocida en el historial: {d.get('op')!r}")
    return df


# ---------------------------------------------------------------- texto para el prompt del modelo

def prompt_help(schema: dict[str, pl.DataType] | pl.Schema) -> str:
    """Explicación compacta del lenguaje para el system prompt de Qwen."""
    cols = ", ".join(f"{_colref(c)} ({_kind_of(t)})" for c, t in dict(schema).items())
    return (
        "LENGUAJE DE FÓRMULAS (no es Python ni Excel; solo esto):\n"
        "- columnas, números con punto decimal, \"texto\", nulo, + - * / ^ ( ) (a ^ 2 = a al cuadrado), comparaciones = != < <= > >=, y / o / no\n"
        "- cuentas dentro de la MISMA fila: + - * / y paréntesis (a * b + c). minimo(a, b) y maximo(a, b) = el "
        "menor / mayor de esos valores en la fila; media(a, b, c) = media de esos valores en la fila\n"
        "- con UNA sola columna o expresión, suma(x), media(x), minimo(x), maximo(x) dan el total / media / mínimo "
        "/ máximo de TODA la columna (el mismo valor en todas las filas): x / suma(x) * 100, x - media(x)\n"
        "- redondear(x, n): \"sin decimales\" = redondear(x, 0); entero(x) = parte entera hacia abajo (3.9 -> 3), "
        "solo si piden años/meses \"cumplidos\", unidades \"completas\" o truncar\n"
        "- fechas: año(f), mes(f), dia(f), trimestre(f), año_mes(f) -> \"AAAA-MM\", dia_semana(f) -> \"lunes\", "
        "nombre_mes(f) -> \"enero\", dias_entre(desde, hasta), "
        "años_entre(desde, hasta) = años cumplidos, meses_entre(desde, hasta) = meses cumplidos (en los *_entre "
        "va primero la fecha ANTERIOR: dias_entre(entrada, salida)), "
        "fecha + n = fecha n días después (o sumar_dias(f, n)); una fecha fija se escribe \"2026-12-31\"\n"
        "- horas del día: minutos(h) = minutos desde medianoche de una hora \"HH:MM\"; hora_texto(m) = minutos -> "
        "\"HH:MM\" (pasada la medianoche sigue en 00:00). Ej.: hora de fin = hora_texto(minutos(inicio) + duracion_min); "
        "minutos_entre(inicio, fin) = duración en minutos entre dos horas (aunque pase la medianoche); "
        "si hay fecha y hora por separado (viajes de varios días): minutos_entre(fecha_ini, hora_ini, fecha_fin, "
        "hora_fin); horas_entre(...) igual pero en horas\n"
        "- minimo(f) / maximo(f) también con fechas: la más antigua / reciente; maximo(f, \"2026-07-01\") por fila; "
        "duraciones como texto: h_mm(minutos) -> \"1:05\", mm_ss(segundos) -> \"MM:SS\"\n"
        "- si(condición, valor_si, valor_no); se pueden anidar\n"
        "- contar() = número de filas; contar_si(cond) = filas que cumplen; suma_si(x, cond) y media_si(x, cond) "
        "= total / media de x solo en las filas que cumplen cond\n"
        "- abs(x); unir(a, \" - \", b) junta textos o números en un texto; contiene(texto, \"trozo\") -> sí/no\n"
        "- en el orden de las filas: acumulado(x) = suma acumulada; anterior(x) = valor de la fila anterior "
        "(variación = x - anterior(x))\n"
        "- vacio(x) es verdadero si x está vacío; si_vacio(x, sustituto) pone el sustituto donde x está vacío\n"
        "- en cuentas, dividir entre 0 o un dato vacío deja la fila vacía (no hace falta protegerse con si); "
        "pero en condiciones con y/o un vacío NO vacía la fila: si el usuario quiere vacío cuando falta un dato, "
        "usa si(vacio(a) o vacio(b), nulo, ...)\n"
        "Nombres con espacios o tildes entre corchetes: [Precio unitario].\n"
        "Columnas del CSV (usa SOLO estas, escritas tal cual): " + cols + "\n"
        "Ejemplos: ventas - coste | ventas / suma(ventas) * 100 | margen - media(margen) | "
        "si(edad >= 65, \"mayor\", \"adulto\") | dias_entre(fecha_pedido, fecha_envio) | año_mes(fecha)"
    )
