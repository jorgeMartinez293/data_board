"""Lo que antes hacía (o tenía que adivinar) el modelo y ahora hace código: reparación de plantillas,
revisión de calidad del CSV, cifras clave para el análisis y consultas pedidas explícitamente."""

from pathlib import Path

import polars as pl
import pytest

from data_board.agent import ChartAgent, auto_queries, mentioned_columns, merge_queries, table_digest
from data_board.data import prepare
from data_board.facts import chart_facts
from data_board.stats.formato import num
from data_board.llm import LLMClient
from data_board.profile import load_dataset
from data_board.quality import quality_issues, quality_text
from data_board.queries import OPS, run_queries
from data_board.repair import repair
from data_board.settings import Settings
from data_board.spec import ChartSpec
from data_board.template import to_draft

from fake_llm import FakeLLM

EX = Path(__file__).parent.parent / "examples" / "data"


@pytest.fixture
def ventas():
    return load_dataset(EX / "ventas.csv")


@pytest.fixture
def fake():
    servers = []

    def make(*a, **k):
        f = FakeLLM(*a, **k)
        servers.append(f)
        return f

    yield make
    for f in servers:
        f.close()


def _client(f):
    return LLMClient(Settings(base_url=f.url, model="", timeout_s=10))


def _ds_from(tmp_path, text: str, name="d.csv"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return load_dataset(p)


# ------------------------------------------------------------------ repair
@pytest.mark.parametrize("tpl, expect", [
    ({"type": "histogram", "title": "h", "x": "importe", "y": "importe", "agg": "sum"}, {"x": "importe"}),
    ({"type": "histogram", "title": "h", "x": "region", "y": "importe"}, {"x": "importe"}),
    ({"type": "pie", "title": "p", "x": "region", "y": "importe", "agg": "sum", "group": "producto"}, {"group": None}),
    ({"type": "bar", "title": "b", "x": "region", "y": "importe", "size": "unidades"}, {"size": None}),
    ({"type": "bar", "title": "b", "x": "region", "agg": "mean"}, {"agg": "count"}),
    ({"type": "bar", "title": "b", "x": "region", "y": "importe", "agg": "sum", "bucket": "month"}, {"bucket": None}),
    ({"type": "bar", "title": "b", "x": "Región", "y": "IMPORTE", "agg": "sum"}, {"x": "region", "y": "importe"}),
])
def test_repair_fixes_mechanical_errors(ventas, tpl, expect):
    with pytest.raises(Exception):
        ChartAgent._build(tpl, ventas)  # de verdad falla tal como viene
    fixed, notes = repair(tpl, ventas)
    assert notes
    for k, v in expect.items():
        assert fixed.get(k) == v
    spec, payload, df = ChartAgent._build(fixed, ventas)  # y arreglada valida
    assert spec.type == tpl["type"]  # nunca cambia el tipo de gráfico


def test_repair_does_not_guess_typos(ventas):
    tpl = {"type": "bar", "title": "b", "x": "regionn", "y": "importe"}
    fixed, notes = repair(tpl, ventas)
    assert fixed["x"] == "regionn"  # una errata de verdad vuelve al modelo con la pista de data.py


def test_agent_repairs_without_a_second_llm_call(fake, ventas):
    hist = {"type": "histogram", "title": "Distribución", "x": "region", "y": "importe"}
    f = fake([{"charts": [hist], "analyze": False}])
    reply = ChartAgent(_client(f)).ask("distribución del importe", ventas, [])
    assert len(f.requests) == 1 and reply.attempts == 1  # sin reintento
    assert len(reply.charts) == 1 and not reply.errors and reply.repairs
    assert reply.templates[0]["x"] == "importe"  # el historial guarda la versión buena


def test_agent_still_retries_what_cannot_be_repaired(fake, ventas):
    bad = {"type": "bar", "title": "Mala", "x": "regionn", "y": "importe"}
    good = {"type": "bar", "title": "Buena", "x": "region", "y": "importe", "agg": "sum"}
    f = fake([{"charts": [bad], "analyze": False}, {"charts": [good], "analyze": False}])
    reply = ChartAgent(_client(f)).ask("x", ventas, [])
    assert len(f.requests) == 2 and len(reply.charts) == 1


# ----------------------------------------------------------------- quality
DIRTY = """ciudad,precio,cantidad,codigo,vacia,fija,fecha_txt
Madrid,"1.234,50 €",3,08001,,x,02/03/2024
madrid ,"99,00 €",4,08002,,x,02/04/2024
Barcelona,"10,00 €",5,28001,,x,02/05/2024
Barcelona,"12,00 €",5,28002,,x,02/06/2024
Barcelona,"13,00 €",6,28003,,x,02/07/2024
Barcelona,"14,00 €",-999,28004,,x,02/08/2024
Barcleona,"15,00 €",5,28005,,x,02/09/2024
Sevilla,"16,00 €",7,41001,,x,02/10/2024
Sevilla,"17,00 €",-999,41002,,x,02/11/2024
Sevilla,"18,00 €",6,41003,,x,02/12/2024
Sevilla,"18,00 €",6,41003,,x,02/12/2024
Valencia,"19,00 €",5000,46001,,x,02/13/2024
"""


def test_quality_finds_the_usual_csv_problems(tmp_path):
    ds = _ds_from(tmp_path, DIRTY)
    text = "\n".join(quality_issues(ds))
    assert '"precio": números guardados como texto' in text
    assert '"fecha_txt": fechas guardadas como texto' in text
    assert '"vacia": columna vacía' in text
    assert '"fija": columna constante' in text
    assert "misma categoría escrita" in text and "madrid" in text
    assert "posibles erratas: «Barcleona»" in text and "«Barcelona»" in text
    assert "espacios sobrantes" in text
    assert "-999" in text and "sin dato" in text
    assert "1 filas repetidas" in text
    assert "ceros a la izquierda" in text  # "08001" se lee como texto, no como 8001


def test_quality_on_clean_data_says_so(tmp_path):
    ds = _ds_from(tmp_path, "a,b\nx,1\ny,2\nz,3\nw,4\nv,5\n")
    assert "no se han encontrado problemas" in quality_text(ds)


def test_quality_is_a_query_the_model_can_ask_for(ventas):
    assert "quality" in OPS
    out = run_queries(ventas, [{"op": "quality"}])
    assert out and out[0].startswith("## consulta calidad del CSV")


def test_quality_mixed_numbers_and_text(tmp_path):
    vals = ["1", "2", "n/d", "3", "4", "-", "5", "6", "7", "8"]
    ds = _ds_from(tmp_path, "id;valor\n" + "\n".join(f"{i};{v}" for i, v in enumerate(vals)))
    text = "\n".join(quality_issues(ds))
    assert '"valor"' in text and "«n/d»" in text


# ------------------------------------------------------------------- facts
def _spec_df(tpl, ds):
    spec = ChartSpec.model_validate({**to_draft(tpl, ds), "source": ds.source.model_dump()})
    return spec, prepare(spec, ds.df)


def test_facts_for_categories_are_exact(ventas):
    spec, df = _spec_df({"type": "bar", "title": "t", "x": "region", "y": "importe", "agg": "sum", "sort": "-y"}, ventas)
    facts = chart_facts(spec, df)
    top = df.row(0, named=True)
    total = df["importe"].sum()
    assert facts.startswith("Cifras clave")
    assert f"máximo {top['region']}" in facts
    assert f"{num(top['importe'] / total * 100, 3)} %" in facts
    assert f"{df.height} categorías" in facts


def test_facts_for_time_series(ventas):
    spec, df = _spec_df({"type": "line", "title": "t", "x": "fecha", "y": "importe", "agg": "sum", "bucket": "month"}, ventas)
    facts = chart_facts(spec, df)
    assert "primero" in facts and "último" in facts and "pico" in facts and "valle" in facts
    first, last = df["importe"][0], df["importe"][-1]
    assert f"{num((last - first) / abs(first) * 100, 3)} %" in facts


def test_facts_scatter_and_histogram():
    ds = load_dataset(EX / "medidas_es.csv")
    spec, df = _spec_df({"type": "scatter", "title": "t", "x": "altura_cm", "y": "peso_kg"}, ds)
    r = ds.df.select(pl.corr("altura_cm", "peso_kg")).item()
    assert f"r={num(r, 3)}" in chart_facts(spec, df)
    spec, df = _spec_df({"type": "histogram", "title": "t", "x": "altura_cm"}, ds)
    assert "intervalo más frecuente" in chart_facts(spec, df)


def test_facts_with_group(ventas):
    spec, df = _spec_df({"type": "bar", "title": "t", "x": "region", "y": "importe", "agg": "sum", "group": "producto"}, ventas)
    assert "grupos de producto" in chart_facts(spec, df)


def test_table_digest_carries_the_facts(ventas):
    spec, df = _spec_df({"type": "pie", "title": "t", "x": "producto", "y": "importe", "agg": "sum"}, ventas)
    assert "Cifras clave" in table_digest(spec, df)


def test_facts_never_raise(ventas):
    spec, df = _spec_df({"type": "bar", "title": "t", "x": "region", "y": "importe", "agg": "sum"}, ventas)
    assert chart_facts(spec, df.clear()) == ""


# ----------------------------------------------------------- auto queries
def test_mentioned_columns(ventas):
    assert mentioned_columns("¿Cuál es la media de IMPORTE y de unidades?", ventas) == ["unidades", "importe"]
    ds = load_dataset(EX / "liga.csv")
    assert mentioned_columns("media de presupuesto m", ds) == ["presupuesto_m"]


@pytest.mark.parametrize("text, ops", [
    ("¿Cuál es la media de importe?", [("describe", "importe")]),
    ("¿hay errores o erratas en el csv?", [("quality", None)]),
    ("revisa la calidad de los datos", [("quality", None)]),
    ("¿Cuántos nulos hay?", [("missing", None)]),
    ("¿Qué percentil 90 tiene el importe?", [("quantiles", "importe")]),
    ("¿Hay correlación entre unidades e importe?", [("corr", None)]),
])
def test_auto_queries_for_explicit_asks(ventas, text, ops):
    got = [(q["op"], q.get("col")) for q in auto_queries(text, ventas)]
    assert got == ops


@pytest.mark.parametrize("text", [
    "haz un gráfico de la media de importe por región",  # pide dibujar: no forzamos análisis
    "limpia el tablero",
    "¿qué región vende más?",  # pregunta sin palabra estadística: lo decide el modelo
])
def test_auto_queries_stay_out_of_the_way(ventas, text):
    assert auto_queries(text, ventas) == []


def test_merge_queries_dedupes_and_caps():
    a = [{"op": "describe", "col": "x"}, {"op": "quality"}]
    b = [{"op": "describe", "col": "x"}, {"op": "missing"}, {"op": "sample", "n": 3}, {"op": "corr"}]
    out = merge_queries(a, b)
    assert len(out) == 4 and out[0] == a[0] and out.count({"op": "describe", "col": "x"}) == 1


def test_agent_runs_explicit_stats_even_if_the_model_forgets(fake, ventas):
    f = fake([{"charts": [], "analyze": False}])
    reply = ChartAgent(_client(f)).ask("¿Cuál es la media de importe?", ventas, [])
    assert reply.analyze
    assert any("describe" in t and "importe" in t for t in reply.tables)


# ---------------------------------------------------------------- limpieza
from data_board.cleaning import apply_fixes, copy_path, propose_fixes, write_copy  # noqa: E402
from data_board.dashboard import DashboardApi  # noqa: E402


def test_propose_fixes_lists_concrete_changes(tmp_path):
    ds = _ds_from(tmp_path, DIRTY)
    kinds = {(f.kind, f.column) for f in propose_fixes(ds)}
    assert ("number", "precio") in kinds and ("date", "fecha_txt") in kinds
    assert ("strip", "ciudad") in kinds and ("unify", "ciudad") in kinds and ("typo", "ciudad") in kinds
    assert ("sentinel", "cantidad") in kinds and ("dedupe", None) in kinds
    assert all(f.id == f"f{i}" for i, f in enumerate(propose_fixes(ds), 1))


def test_apply_fixes_cleans_the_data(tmp_path):
    ds = _ds_from(tmp_path, DIRTY)
    df = apply_fixes(ds.df, propose_fixes(ds))
    assert df["precio"].dtype == pl.Float64 and df["precio"][0] == 1234.5
    assert df["fecha_txt"].dtype == pl.Date
    assert set(df["ciudad"].to_list()) == {"Madrid", "Barcelona", "Sevilla", "Valencia"}
    assert -999 not in df["cantidad"].to_list() and df["cantidad"].null_count() == 2
    assert df.height == ds.df.height - 1


def test_only_approved_fixes_are_applied(tmp_path):
    ds = _ds_from(tmp_path, DIRTY)
    fixes = [f for f in propose_fixes(ds) if f.kind == "strip"]
    df = apply_fixes(ds.df, fixes)
    assert "madrid" in df["ciudad"].to_list() and "Barcleona" in df["ciudad"].to_list()
    assert df["precio"].dtype == pl.Utf8


def test_copy_never_overwrites_the_original(tmp_path):
    ds = _ds_from(tmp_path, DIRTY)
    original = (tmp_path / "d.csv").read_text()
    out = write_copy(ds.source.path, apply_fixes(ds.df, propose_fixes(ds)))
    assert out == copy_path(tmp_path / "d.csv") and out.name == "d.limpio.csv"
    assert (tmp_path / "d.csv").read_text() == original
    clean = load_dataset(out)
    assert clean.df["precio"].dtype.is_numeric() and propose_fixes(clean) == []


def test_clean_data_has_nothing_to_fix():
    assert propose_fixes(load_dataset(EX / "liga.csv")) == []


def test_model_review_decides_what_is_applied(fake, tmp_path):
    ds = _ds_from(tmp_path, DIRTY)
    fixes = propose_fixes(ds)
    keep = [f.id for f in fixes if f.kind in ("strip", "number")]
    f = fake([{"approve": keep + ["f99"], "message": "He quitado espacios y convertido el precio a número."}])
    approved, msg, _ = ChartAgent(_client(f)).review_fixes(ds, fixes)
    assert approved == keep and msg.startswith("He quitado")
    req = f.requests[0]
    assert "[LIMPIEZA]" in req["messages"][-1]["content"]
    assert req["response_format"]["json_schema"]["schema"]["properties"]["approve"]["items"]["enum"] == [x.id for x in fixes]


def test_model_failure_means_no_cleaning(fake, tmp_path):
    ds = _ds_from(tmp_path, DIRTY)
    f = fake(["esto no es json", "tampoco"])
    approved, msg, _ = ChartAgent(_client(f)).review_fixes(ds, propose_fixes(ds))
    assert approved == [] and msg == ""


def test_dashboard_cleans_on_a_copy_with_model_message(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text(DIRTY, encoding="utf-8")
    api = DashboardApi(mock=True, dataset_path=str(p))
    res = api.clean_dataset()
    assert res["ok"] and res["changed"] and res["copy"].endswith("d.limpio.csv")
    assert res["message"]  # lo que ve el usuario lo escribe el modelo
    assert api._dataset.source.path.endswith("d.limpio.csv") and p.read_text() == DIRTY
    assert api.clean_dataset()["changed"] is False  # la copia no se vuelve a limpiar


# ------------------------------------------------------- reglas sacadas de los bancos ciegos (generales)
def _fixes_by_kind(ds):
    return {f.kind: f for f in propose_fixes(ds)}


def test_text_that_is_not_a_number_blocks_conversion(tmp_path):
    rows = "\n".join(f"{i},{v}" for i, v in enumerate(["1.2", "3.4", "<1.0", "5.0", "2.2", "7.1", "0.9"]))
    ds = _ds_from(tmp_path, "id,resultado\n" + rows + "\n")
    assert "number" not in _fixes_by_kind(ds)  # «<1.0» es un dato (bajo el límite), no se pierde
    assert "no se convierte para no perderlos" in quality_text(ds)


def test_na_among_country_codes_is_not_a_null(tmp_path):
    vals = ["ES", "FR", "NA", "PT", "ES", "IT", "DE", "ES", "NA", "FR"]
    ds = _ds_from(tmp_path, "id,pais\n" + "\n".join(f"{i},{v}" for i, v in enumerate(vals)) + "\n")
    assert "nulls" not in _fixes_by_kind(ds)


def test_units_with_letters_n_and_compound_units(tmp_path):
    vals = ["8 años", "9 años", "7", "10", "8", "11 años", "9", "7"]
    ds = _ds_from(tmp_path, "id,edad\n" + "\n".join(f"{i},{v}" for i, v in enumerate(vals)) + "\n")
    df = apply_fixes(ds.df, propose_fixes(ds))
    assert df["edad"].to_list() == [8, 9, 7, 10, 8, 11, 9, 7]
    vals = ["4408 kg/ha", "5,54 t/ha", "3510 kg/ha", "2944 kg/ha", "4,26 t/ha", "1403 kg/ha"]
    ds = _ds_from(tmp_path, "id;rend\n" + "\n".join(f"{i};{v}" for i, v in enumerate(vals)) + "\n", "r.csv")
    df = apply_fixes(ds.df, propose_fixes(ds))
    assert df["rend"].to_list() == [4408, 5540, 3510, 2944, 4260, 1403]


def test_thousands_dot_read_as_decimal(tmp_path):
    vals = [74123, "32.678", 58, 41133, "20.512", 12000, 9050, "14.737", 30500, 22000]
    ds = _ds_from(tmp_path, "id,votos\n" + "\n".join(f"{i},{v}" for i, v in enumerate(vals)) + "\n")
    df = apply_fixes(ds.df, propose_fixes(ds))
    assert df["votos"].to_list() == [74123, 32678, 58, 41133, 20512, 12000, 9050, 14737, 30500, 22000]


def test_dedupe_says_which_row_is_copied(tmp_path):
    ds = _ds_from(tmp_path, "a,b\nx,1\ny,2\nx,1\nz,3\ny,2\n")
    f = _fixes_by_kind(ds)["dedupe"]
    assert f.params["pairs"] == [[3, 1], [5, 2]]
    assert "fila 3 (copia de la 1)" in f.description


def test_constant_column_is_only_a_warning_and_unnamed_empty_column_drops(tmp_path):
    ds = _ds_from(tmp_path, "anio,v,\n2023,1,\n2023,2,\n2023,3,\n2023,4,\n2023,5,\n")
    fx = propose_fixes(ds)
    assert not any(f.kind == "drop" and f.column == "anio" for f in fx)
    df = apply_fixes(ds.df, fx)
    assert "anio" in df.columns and "" not in df.columns


def test_units_are_not_merged_by_unify(tmp_path):
    vals = ["mg/dL"] * 6 + ["µg/dL"] * 3 + ["g/dL"] * 4
    ds = _ds_from(tmp_path, "id,unidad\n" + "\n".join(f"{i},{v}" for i, v in enumerate(vals)) + "\n")
    assert "unify" not in _fixes_by_kind(ds)
