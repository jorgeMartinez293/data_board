from datetime import date

import polars as pl
import pytest

from data_board.formulas import (FormulaError, FormulaOp, compile_formula, parse, preview, prompt_help, replay,
                                 to_text)


@pytest.fixture
def df():
    return pl.DataFrame({
        "ventas": [100.0, 250.0, None, 80.0, 40.0, 300.0, 10.0],
        "coste": [60.0, 100.0, 20.0, 0.0, 50.0, 120.0, 5.0],
        "unidades": [10, 0, 3, 4, 2, 6, 1],
        "región": ["Norte", "Sur", "Norte", "Este", "Sur", "Norte", None],
        "fecha": [date(2023, 1, 5), date(2023, 2, 10), date(2024, 3, 1), date(2024, 12, 31),
                  None, date(2025, 6, 1), date(2025, 7, 7)],
        "Precio unitario": [10.0, 25.0, 7.0, 20.0, 20.0, 50.0, 10.0],
        "t1": [5, 6, None, 8, 9, 10, 1],
        "t2": [7, None, None, 6, 5, 4, 2],
    })


def col(df, op):
    return op.apply(df)[op.column].to_list()


# ---- parser

@pytest.mark.parametrize("src", [
    "ventas - coste", "ventas × 2 ÷ 4 − 1", "(a + b) * c", "-x", "no a > 1 y b < 2 o c = \"x\"",
    "si(a > 1, \"alto\", \"bajo\")", "redondear(a / b, 2)", "[Precio unitario] * unidades",
    "suma(a; b; c)", "año(fecha) >= 2024", "a ≠ b", "a ≤ 3", "a <> b", "a == b", "si(a > 0, a, nulo)",
])
def test_parse_roundtrip(src):
    tree = parse(src)
    assert parse(to_text(tree, pretty=False)) == tree
    assert parse(to_text(tree)) == tree


def test_precedence():
    assert to_text(parse("a + b * c")) == "a + b × c"
    assert to_text(parse("(a + b) * c")) == "(a + b) × c"
    assert to_text(parse("a - (b - c)")) == "a − (b − c)"
    assert to_text(parse("a - b - c")) == "a − b − c"


@pytest.mark.parametrize("src,msg", [
    ("", "vacía"),
    ("ventas +", "se esperaba un valor"),
    ("ventas coste", "sobra"),
    ("(ventas", "se esperaba «)»"),
    ("ventas @ 2", "no permitido"),
    ("3,5 * ventas", "punto decimal"),
    ("1.2.3", "mal escrito"),
    ("\"abc", "comillas"),
    ("[Precio", "corchete"),
    ("a < b < c", "encadenar"),
    ("sumar(ventas)", "¿quisiste decir «suma»?"),
    ("__import__('os')", "función desconocida"),
    ("ventas.sum()", "no permitido"),
    ("x" * 600, "demasiado larga"),
    ("(" * 60 + "1" + ")" * 60, "anidada"),
])
def test_syntax_errors(src, msg):
    with pytest.raises(FormulaError) as e:
        parse(src)
    assert msg in str(e.value)


# ---- validación contra las columnas

def test_unknown_column_suggests(df):
    with pytest.raises(FormulaError) as e:
        compile_formula("venta - coste", df.schema)
    assert "«venta» no existe" in str(e.value) and "«ventas»" in str(e.value)


def test_unknown_column_accent_and_case(df):
    with pytest.raises(FormulaError) as e:
        compile_formula("si(region = \"Norte\", 1, 0)", df.schema)
    assert "¿Quisiste decir «región»?" in str(e.value)


def test_collects_all_problems(df):
    with pytest.raises(FormulaError) as e:
        compile_formula("foo + bar * ventas", df.schema)
    assert len(e.value.problems) == 2


@pytest.mark.parametrize("src,msg", [
    ("ventas + región", "necesita número y recibe texto"),
    ("año(región)", "es texto"),
    ("mes(ventas)", "necesita fecha"),
    ("región > \"A\"", "solo se puede usar = o ≠"),
    ("si(ventas, 1, 0)", "la condición"),
    ("si(ventas > 1, 1, \"no\")", "mismo tipo"),
    ("redondear(ventas, unidades)", "entero fijo"),
    ("redondear(ventas, 1, 2)", "entre 1 y 2"),
    ("si(ventas > 1, 2)", "lleva 3 argumentos"),
    ("ventas / 0", "dividir entre 0"),
    ("fecha > \"ayer\"", "no es una fecha"),
    ("ventas = nulo", "nulo"),
    ("nulo", "siempre da vacío"),
    ("ventas > 1 y coste", "«y» necesita sí/no"),
])
def test_type_errors(df, src, msg):
    with pytest.raises(FormulaError) as e:
        compile_formula(src, df.schema)
    assert msg in str(e.value)


# ---- evaluación

def test_arithmetic(df):
    assert col(df, FormulaOp("margen", "ventas - coste")) == [40, 150, None, 80, -10, 180, 5]


def test_bracket_column_and_unicode_ops(df):
    assert col(df, FormulaOp("importe", "[Precio unitario] × unidades"))[:3] == [100, 0, 21]


def test_division_by_zero_is_error(df):
    out = col(df, FormulaOp("precio", "ventas / unidades"))
    assert out[0] == 10 and out[1] is None and out[3] == 20


def test_share_of_total(df):
    out = col(df, FormulaOp("pct", "redondear(ventas / suma(ventas) * 100, 1)"))
    assert out[0] == round(100 / 780 * 100, 1) and out[2] is None


def test_row_wise_sum_and_mean(df):
    assert col(df, FormulaOp("s", "suma(t1, t2)")) == [12, 6, None, 14, 14, 14, 3]
    assert col(df, FormulaOp("m", "media(t1, t2)")) == [6, 6, None, 7, 7, 7, 1.5]
    assert col(df, FormulaOp("m", "media(coste)"))[0] == pytest.approx(355 / 7)


def test_dates(df):
    assert col(df, FormulaOp("a", "año(fecha)")) == [2023, 2023, 2024, 2024, None, 2025, 2025]
    assert col(df, FormulaOp("m", "mes(fecha)"))[:2] == [1, 2]
    assert col(df, FormulaOp("r", "fecha >= \"2024-06-01\""))[:4] == [False, False, False, True]


def test_conditional(df):
    out = col(df, FormulaOp("tam", "si(ventas >= 100, \"grande\", \"pequeña\")"))
    assert out == ["grande", "grande", None, "pequeña", "pequeña", "grande", "pequeña"]
    out = col(df, FormulaOp("n", "si(región = \"Norte\" y no ventas < 200, 1, 0)"))
    assert out == [0, 0, None, 0, 0, 1, 0]  # vacío y falso = falso


def test_conditional_error_only_from_taken_branch(df):
    # unidades = 0 en la fila 2, pero allí se usa la otra rama
    out = col(df, FormulaOp("p", "si(unidades > 0, ventas / unidades, 0)"))
    assert out[1] == 0 and out[0] == 10


def test_replace_existing(df):
    out = FormulaOp("coste", "coste * 1.21", replace=True).apply(df)
    assert out["coste"][0] == pytest.approx(72.6) and out.columns == df.columns


def test_name_checks(df):
    with pytest.raises(FormulaError, match="ya existe"):
        FormulaOp("ventas", "coste").apply(df)
    with pytest.raises(FormulaError, match="que sustituir"):
        FormulaOp("nueva", "coste", replace=True).apply(df)
    with pytest.raises(FormulaError, match="falta el nombre"):
        FormulaOp(" ", "coste").apply(df)


# ---- previsualización

def test_preview_counts_and_sample(df):
    pv = preview(df, FormulaOp("precio", "ventas / unidades"))
    assert pv["ok"] and pv["errors"] == 1 and pv["nulls"] == 1 and pv["error_rows"] == [2]
    assert len(pv["sample"]) == 5
    assert any(r["precio"] == "ERROR" for r in pv["sample"])
    assert any(r["precio"] is None for r in pv["sample"])
    assert set(pv["sample"][0]) == {"fila", "ventas", "unidades", "precio"}
    assert pv["summary"] == "Columna nueva «precio» = ventas ÷ unidades"
    assert pv["kind"] == "número" and pv["stats"]["max"] == 50


def test_preview_does_not_modify(df):
    before = df.clone()
    preview(df, FormulaOp("x", "ventas * 2"))
    assert df.equals(before)


def test_preview_invalid(df):
    pv = preview(df, FormulaOp("x", "ventaz * 2"))
    assert not pv["ok"] and "«ventaz» no existe" in pv["problems"][0]


def test_preview_text_stats_and_warnings(df):
    pv = preview(df, FormulaOp("t", "si(ventas > 1000, \"sí\", \"no\")"))
    assert pv["stats"]["valores"] == {"no": 6}
    pv = preview(df, FormulaOp("k", "suma(ventas)"))
    assert "igual en todas las filas" in pv["warnings"][0]


def test_preview_constant_and_empty():
    empty = pl.DataFrame({"a": pl.Series([], dtype=pl.Float64)})
    pv = preview(empty, FormulaOp("b", "a * 2"))
    assert pv["ok"] and pv["rows"] == 0 and pv["sample"] == []
    pv = preview(pl.DataFrame({"a": [1, 2]}), FormulaOp("b", "7"))
    assert pv["ok"] and [r["b"] for r in pv["sample"]] == [7, 7]


# ---- historial

def test_history_roundtrip_and_replay(df):
    ops = [FormulaOp("margen", "ventas - coste", id="e1").to_dict(),
           FormulaOp("pct", "redondear(margen / ventas * 100)", id="e2").to_dict()]
    out = replay(df, ops)
    assert out["pct"][0] == 40
    undone = replay(df, ops[:-1])
    assert "pct" not in undone.columns and "margen" in undone.columns
    assert FormulaOp.from_dict(ops[0]) == FormulaOp("margen", "ventas - coste", id="e1")


def test_prompt_help_lists_columns(df):
    txt = prompt_help(df.schema)
    assert "[Precio unitario] (número)" in txt and "fecha (fecha)" in txt and "región (texto)" in txt


# ---- funciones de fecha

def test_date_functions(df):
    assert col(df, FormulaOp("am", "año_mes(fecha)"))[:2] == ["2023-01", "2023-02"]
    assert col(df, FormulaOp("t", "trimestre(fecha)"))[:4] == [1, 1, 1, 4]
    assert col(df, FormulaOp("d", "dia(fecha)"))[:2] == [5, 10]
    assert col(df, FormulaOp("d", "dias_entre(fecha, \"2023-01-10\")"))[0] == 5
    assert col(df, FormulaOp("d", "\"2023-01-10\" - fecha"))[0] == 5
    assert col(df, FormulaOp("a", "años_entre(fecha, \"2025-01-05\")"))[:3] == [2, 1, 0]
    assert col(df, FormulaOp("a", "anios_entre(fecha, \"2025-01-04\")"))[0] == 1


def test_date_function_errors(df):
    with pytest.raises(FormulaError, match="no es una fecha"):
        compile_formula("dias_entre(fecha, \"ayer\")", df.schema)
    with pytest.raises(FormulaError, match="restar una fecha"):
        compile_formula("3 - fecha", df.schema)


def test_empty_and_names(df):
    out = col(df, FormulaOp("x", "si(vacio(t1) o vacio(t2), nulo, si(t1 >= 5 y t2 >= 5, \"apto\", \"no apto\"))"))
    assert out == [None if i in (1, 2) else v for i, v in enumerate(["apto", None, None, "apto", "apto", "no apto", "no apto"])]
    assert col(df, FormulaOp("x", "si_vacio(t2, 0)"))[1] == 0
    assert col(df, FormulaOp("x", "vacio(ventas / unidades)"))[1] is True  # el error cuenta como vacío
    assert col(df, FormulaOp("x", "dia_semana(fecha)"))[0] == "jueves"  # 2023-01-05
    assert col(df, FormulaOp("x", "nombre_mes(fecha)"))[1] == "febrero"
    with pytest.raises(FormulaError, match="mismo tipo"):
        compile_formula("si_vacio(t2, \"x\")", df.schema)


def test_existing_equal(df):
    from data_board.formula_agent import existing_equal
    assert existing_equal(df, FormulaOp("x", "coste * 1")) == "coste"
    assert existing_equal(df, FormulaOp("x", "coste * 2")) is None


def test_min_max_and_times():
    d = pl.DataFrame({"a": [1, 5, None], "b": [3, 2, 4], "h": ["17:30", "23:10", None]})
    assert col(d, FormulaOp("x", "minimo(a, b)")) == [1, 2, 4]
    assert col(d, FormulaOp("x", "maximo(a, b)")) == [3, 5, 4]
    assert col(d, FormulaOp("x", "max(b)")) == [4, 4, 4]
    assert col(d, FormulaOp("x", "hora_texto(minutos(h) + 104)")) == ["19:14", "00:54", None]
    assert col(d, FormulaOp("x", "minutos(h)"))[0] == 1050
    bad = pl.DataFrame({"h": ["17:30", "tarde"]})
    pv = preview(bad, FormulaOp("x", "minutos(h)"))
    assert pv["errors"] == 1


def test_months_days_and_floor(df):
    assert col(df, FormulaOp("x", "meses_entre(fecha, \"2023-03-05\")"))[:2] == [2, 0]
    assert col(df, FormulaOp("x", "meses_entre(fecha, \"2023-03-04\")"))[0] == 1
    assert col(df, FormulaOp("x", "fecha + 30"))[0] == date(2023, 2, 4)
    assert col(df, FormulaOp("x", "sumar_dias(fecha, unidades)"))[0] == date(2023, 1, 15)
    assert col(df, FormulaOp("x", "fecha - 5"))[0] == date(2022, 12, 31)
    assert col(df, FormulaOp("x", "entero(ventas / 30)"))[:2] == [3, 8]


def test_text_and_order_functions(df):
    assert col(df, FormulaOp("x", "unir(región, \" - \", unidades)"))[:2] == ["Norte - 10", "Sur - 0"]
    assert col(df, FormulaOp("x", "unir(región, ventas)"))[0] == "Norte100"
    assert col(df, FormulaOp("x", "abs(ventas - coste * 3)"))[0] == 80
    assert col(df, FormulaOp("x", "contiene(región, \"nor\")"))[:2] == [True, False]
    assert col(df, FormulaOp("x", "acumulado(unidades)"))[:3] == [10, 10, 13]
    assert col(df, FormulaOp("x", "unidades - anterior(unidades)"))[:3] == [None, -10, 3]


def test_mm_ss_and_action_line():
    d = pl.DataFrame({"s": [372, 3725, None]})
    assert col(d, FormulaOp("x", "mm_ss(s)")) == ["06:12", "62:05", None]
    from data_board.formula_agent import action_line
    pv = preview(pl.DataFrame({"a": [1, 0, None], "b": [2, 2, 2]}), FormulaOp("r", "b / a"))
    assert action_line(pv) == "Columna nueva «r» = b ÷ a (1 fila con error, 1 vacía)"
