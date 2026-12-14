"""Auditoría 2 (integridad de las cifras): F1-F5, verificación de todas las respuestas (B1), formato de cifras (B2),
filtros anclados a valores reales (B3) y periodos incompletos (B6)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl
import pytest

from data_board.agent import AgentReply, ChartAgent, table_digest
from data_board.data import prepare
from data_board.facts import chart_facts
from data_board.llm import LLMClient
from data_board.profile import load_dataset
from data_board.settings import Settings
from data_board.spec import ChartSpec
from data_board.stats.verificar import interpretaciones, verificar
from data_board.template import to_draft

from fake_llm import FakeLLM

EX = Path(__file__).parent.parent / "examples" / "data"
BAR = {"type": "bar", "title": "Importe por región", "x": "region", "y": "importe", "agg": "sum", "sort": "-y"}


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


def _spec(tpl, ds):
    return ChartSpec.model_validate({**to_draft(tpl, ds), "source": ds.source.model_dump()})


def _ds_from(tmp_path, text, name="d.csv"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return load_dataset(p)


# ------------------------------------------------------------------ F1: verificador
@pytest.mark.parametrize("texto", ["1.234,5", "1 234,5", "1 234,5", "1,234.5", "1234,5", "1234.5"])
def test_verificador_entiende_miles_y_decimales(texto):
    assert verificar(f"Suman {texto} €.", [], extra=["total | 1234.5"])[0]


def test_verificador_acepta_redondeos_y_porcentajes():
    fuentes = ["total | 12345.67 | 0.452"]
    assert verificar("Unas 12 346 unidades, casi 12 300, el 45 % del total.", [], extra=fuentes)[0]
    ok, raras = verificar("Fueron 13 500 unidades.", [], extra=fuentes)
    assert not ok and raras == ["13 500"]


def test_interpretaciones_ambiguas():
    assert {v for v, _ in interpretaciones("1.234")} == {1.234, 1234.0}
    assert interpretaciones("0,032") == [(0.032, 3)]


# ------------------------------------------------- F2 + B1: verificación en el agente
def _plan_and_analyze(fake, answers):
    f = fake([{"charts": [BAR], "analyze": True}, *answers])
    ds = load_dataset(EX / "ventas.csv")
    agent = ChartAgent(_client(f))
    plan = agent.ask("¿qué región factura más?", ds, [])
    out = agent.analyze("¿qué región factura más?", ds, plan, on_text=lambda t: None)
    return f, plan, out


def test_respuesta_correcta_se_da_por_comprobada(fake):
    f, plan, out = _plan_and_analyze(fake, ["Centro, con 507.991 € (27,6 % de lo mostrado)."])
    assert out.verificacion["ok"] and out.verificacion["modo"] == "comprobada" and len(f.requests) == 2
    assert plan.verificacion is None   # la verificación vive en la respuesta del análisis, no en el plan


def test_cifra_inventada_se_pide_corregir_una_vez(fake):
    f, _, out = _plan_and_analyze(fake, ["Centro, con 999.999 €.", "Centro, con 507.991 €."])
    assert len(f.requests) == 3 and "999.999" in f.requests[2]["messages"][-1]["content"]
    assert out.message == "Centro, con 507.991." and out.verificacion["modo"] == "corregida"


def test_si_sigue_sin_cuadrar_se_marca_y_no_se_sustituye(fake):
    f, _, out = _plan_and_analyze(fake, ["Centro, con 999.999 €.", "Centro, con 888.888 €."])
    assert out.message == "Centro, con 888.888 €."          # el texto sigue siendo del modelo
    assert out.verificacion == {"ok": False, "extrañas": ["888.888"], "modo": "sin_comprobar"}


# --------------------------------------------------------- F3: agregados no aditivos
def test_medias_no_dan_total_ni_porcentajes(ventas):
    spec = _spec({"type": "bar", "title": "t", "x": "region", "y": "importe", "agg": "mean"}, ventas)
    facts = chart_facts(spec, prepare(spec, ventas.df))
    assert "total shown" not in facts and "%" not in facts and "do not add up" in facts


def test_medias_por_grupo_no_se_suman_entre_grupos(ventas):
    spec = _spec({"type": "bar", "title": "t", "x": "region", "y": "importe", "agg": "mean", "group": "producto"}, ventas)
    df = prepare(spec, ventas.df)
    facts = chart_facts(spec, df)
    top = df.sort("importe", descending=True).row(0, named=True)
    assert f"highest {top['region']} · {top['producto']}" in facts and "of the total" not in facts


# -------------------------------------------------- F4: cifras sobre la tabla completa
def test_cifras_clave_no_salen_de_la_muestra(tmp_path):
    n = 12_000
    rows = "\n".join(f"{i},{i * 2 + (50000 if i == 7777 else 0)}" for i in range(n))
    ds = _ds_from(tmp_path, "x,y\n" + rows)
    spec = _spec({"type": "line", "title": "t", "x": "x", "y": "y"}, ds)
    assert prepare(spec, ds.df).height < n                       # el dibujo va recortado
    agent_df = ChartAgent._build({"type": "line", "title": "t", "x": "x", "y": "y"}, ds)[2]
    assert agent_df.height == n                                  # las cifras, no
    assert "peak 65554 at 7777" in table_digest(spec, agent_df)


# ---------------------------------------------------------- F5 + B2: formato de cifras
def test_tabla_no_redondea_valores_pequenos(tmp_path):
    ds = _ds_from(tmp_path, "grupo,tasa\nA,0.0034\nB,0.0012\n")
    spec = _spec({"type": "bar", "title": "t", "x": "grupo", "y": "tasa"}, ds)
    text = table_digest(spec, prepare(spec, ds.df, sample=False))
    assert "A | 0.0034" in text and "A | 0.00 " not in text


# ------------------------------------------------------------- B3: filtros anclados
def test_filtro_con_mayusculas_distintas_se_ancla(ventas):
    spec = _spec({**BAR, "filters": [{"col": "region", "op": "!=", "value": "norte"}]}, ventas)
    assert spec.transform.filters[0].value == "Norte"
    assert "Norte" not in prepare(spec, ventas.df)["region"].to_list()


def test_filtro_con_valor_inexistente_vuelve_al_modelo(ventas):
    with pytest.raises(ValueError, match="no existe.*«Norte»"):
        to_draft({**BAR, "filters": [{"col": "region", "op": "==", "value": "Nortee"}]}, ventas)


def test_filtro_de_fecha_se_convierte(ventas):
    spec = _spec({**BAR, "filters": [{"col": "fecha", "op": ">=", "value": "2025-12-01"}]}, ventas)
    assert spec.transform.filters[0].value == "2025-12-01"
    assert prepare(spec, ventas.df).height > 0


# ------------------------------------------------------------- B6: periodos incompletos
def test_aviso_de_ultimo_periodo_incompleto(ventas):
    df = ventas.df.filter(pl.col("fecha") <= dt.date(2025, 12, 3))
    ds = ventas
    tpl = {"type": "line", "title": "t", "x": "fecha", "y": "importe", "agg": "sum", "bucket": "month"}
    spec = _spec(tpl, ds)
    facts = chart_facts(spec, prepare(spec, df), df)
    assert "last month (2025-12-01) is INCOMPLETE" in facts and "first month" not in facts
    full = chart_facts(spec, prepare(spec, ventas.df), ventas.df)
    assert "INCOMPLETE" not in full


def test_reply_merge_no_pierde_nada_que_use_answer():
    a, b = AgentReply(message=""), AgentReply(message="x")
    b.verificacion = {"ok": False}
    a.merge(b)
    assert a.verificacion is None   # por eso dashboard.answer() lee out.verificacion


def test_the_model_never_reads_rows_of_the_file(tmp_path):
    ds = _ds_from(tmp_path, "x,y,name\n" + "\n".join(f"{i},{i * 3 % 17},person{i}" for i in range(80)))
    spec = _spec({"type": "scatter", "title": "t", "x": "x", "y": "y"}, ds)
    text = table_digest(spec, prepare(spec, ds.df, sample=False))
    assert "person" not in text and "Pearson" in text and "x goes from 0 to 79" in text
    spec = _spec({"type": "line", "title": "t", "x": "x", "y": "y"}, ds)
    text = table_digest(spec, prepare(spec, ds.df, sample=False))
    assert "12 evenly spaced points of 80" in text and "79 | " in text
