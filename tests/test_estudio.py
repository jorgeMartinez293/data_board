"""Etapa 9, fase E1: estudios guiados sin Qwen (estructura, plantillas, ejecución, disco, huellas)."""

from __future__ import annotations

import datetime as dt
import threading

import numpy as np
import polars as pl
import pytest

from data_board.estudio import (
    Contexto,
    EdicionInvalida,
    Estudios,
    ObjetivoInvalido,
    comprobar_huellas,
    construir,
    ejecutar_estudio,
    lineas_hallazgo,
    motor_texto,
    reconstruir,
    validar_objetivo,
)
from data_board.estudio import ejecutor as EJ
from data_board.estudio.hallazgos import MAX_LINEA
from data_board.profile import load_dataset
from data_board.stats import verificar


def _consumo(n_dias: int = 30, seed: int = 1) -> pl.DataFrame:
    """Consumo horario con verdad conocida: 2,5 por grado, curva diaria, −12 en fin de semana; ruido_a y zona no
    influyen; id_lectura es un identificador."""
    rng = np.random.default_rng(seed)
    n = 24 * n_dias
    t = [dt.datetime(2026, 1, 5) + dt.timedelta(hours=i) for i in range(n)]  # noqa: DTZ001
    hora = np.array([x.hour for x in t])
    finde = np.array([x.weekday() >= 5 for x in t]).astype(int)
    temp = 12 + 8 * np.sin(2 * np.pi * (np.arange(n) / 24 - 9 / 24)) + rng.normal(0, 2, n)
    cons = 50 + 2.5 * temp + 15 * np.sin(2 * np.pi * (hora - 6) / 24) - 12 * finde + rng.normal(0, 4, n)
    return pl.DataFrame({"fecha_hora": t, "consumo_kwh": cons.round(2), "temperatura": temp.round(1),
                         "festivo": finde, "ruido_a": rng.normal(0, 1, n).round(3),
                         "zona": rng.choice(["norte", "sur", "este"], n), "id_lectura": np.arange(n)})


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    p = tmp_path_factory.mktemp("estudio") / "consumo.csv"
    _consumo().write_csv(p)
    return load_dataset(p)


def _ctx(ds, **kw):
    return Contexto(dataset=ds, fichero="consumo.csv", datos=[1, 2], **kw)


def _explicar(ds):
    obj = validar_objetivo({"tipo": "explicar", "respuesta": "consumo_kwh", "texto": "qué mueve el consumo"}, ds.df)
    return construir(obj, ds.df)


@pytest.fixture(scope="module")
def hecho(ds):
    e = _explicar(ds)
    e.aprobar()
    ctx = _ctx(ds)
    ejecutar_estudio(e, ctx)
    return e, ctx


# ------------------------------------------------------------------------------------------ objetivo y plan
def test_objetivo_completa_fecha_y_pide_eleccion(ds):
    obj = validar_objetivo({"tipo": "explicar", "respuesta": "consumo_kwh"}, ds.df)
    assert obj.fecha == "fecha_hora"
    with pytest.raises(ObjetivoInvalido) as e:
        validar_objetivo({"tipo": "comparar", "respuesta": "consumo_kwh"}, ds.df)
    assert e.value.campo == "grupo" and "zona" in e.value.candidatos
    with pytest.raises(ObjetivoInvalido) as e:
        validar_objetivo({"tipo": "explicar", "respuesta": "no_existe"}, ds.df)
    assert "consumo_kwh" in e.value.candidatos
    with pytest.raises(ObjetivoInvalido):
        validar_objetivo({"tipo": "explicar", "respuesta": "fecha_hora"}, ds.df)
    with pytest.raises(ObjetivoInvalido):
        validar_objetivo({"tipo": "explicar"}, ds.df)


def test_plan_explicar(ds):
    e = _explicar(ds)
    assert [p.tipo for p in e.pasos] == ["calidad", "respuesta", "cribado", "serie", "modelo", "diagnostico",
                                         "conclusiones"]
    assert e.excluidas == {"id_lectura": "parece un identificador"}
    assert set(e.derivadas) == {"hora", "dia_semana"}
    crib = e.pasos[2].params["factores"]
    assert "id_lectura" not in crib and {"temperatura", "hora", "dia_semana", "festivo"} <= set(crib)
    preds = [p["col"] for p in e.pasos[4].params["peticion"]["predictores"]]
    assert "festivo" not in preds and "dia_semana" in preds          # festivo lo determina dia_semana
    assert any("festivo" in n for n in e.pasos[4].notas)
    assert "Spearman" in motor_texto(e.pasos[2]) and "Kruskal" in motor_texto(e.pasos[2])


def test_plan_determinista(ds):
    a, b = _explicar(ds).to_dict(), _explicar(ds).to_dict()
    for d in (a, b):
        d.pop("creado"), d.pop("actualizado")
    assert a == b


def test_plan_otros_tipos(ds):
    tipos = lambda e: [p.tipo for p in e.pasos]
    e = construir(validar_objetivo({"tipo": "comparar", "respuesta": "consumo_kwh", "grupo": "zona"}, ds.df), ds.df)
    assert tipos(e) == ["calidad", "respuesta", "supuestos", "contraste", "potencia", "conclusiones"]
    e = construir(validar_objetivo({"tipo": "relacionar", "respuesta": "consumo_kwh", "otra": "temperatura"}, ds.df),
                  ds.df)
    assert tipos(e) == ["calidad", "respuesta", "respuesta", "relacion", "modelo", "diagnostico", "conclusiones"]
    e = construir(validar_objetivo({"tipo": "predecir", "respuesta": "consumo_kwh", "horizonte": 24}, ds.df), ds.df,
                  limpieza_pendiente=True)
    assert tipos(e) == ["calidad", "limpieza", "respuesta", "serie", "modelo", "diagnostico", "prediccion",
                        "conclusiones"]
    assert e.pasos[4].params["peticion"]["fecha"] == "fecha_hora"
    e = construir(validar_objetivo({"tipo": "describir"}, ds.df), ds.df)
    assert tipos(e)[0] == "calidad" and "distribuciones" in tipos(e) and tipos(e)[-1] == "conclusiones"


# ------------------------------------------------------------------------------------------ edición
def test_quitar_mover_anadir(ds):
    e = _explicar(ds)
    quitados = e.quitar("p5")                     # modelo -> también el diagnóstico
    assert quitados == ["p5", "p6"] and all(e.paso(i).estado == "omitido" for i in quitados)
    with pytest.raises(EdicionInvalida):
        e.quitar("p7")                            # conclusiones
    assert e.recuperar("p6") == ["p6", "p5"]
    with pytest.raises(EdicionInvalida):
        e.mover("p6", 1)                          # el diagnóstico no puede ir antes que el modelo
    assert e.ids() == ["p1", "p2", "p3", "p4", "p5", "p6", "p7"]
    e.mover("p4", 2)
    assert e.ids()[1] == "p4"
    from data_board.estudio.plantillas import _paso

    nuevo = e.anadir(_paso("potencia", {"peticiones": []}, ["p1"]))
    assert nuevo.id == "p8" and e.ids()[-2:] == ["p8", "p7"]
    e.aprobar()
    with pytest.raises(EdicionInvalida):
        e.quitar("p2")                            # aprobado: hay que parar antes


# ------------------------------------------------------------------------------------------ ejecución
def test_explicar_encuentra_la_verdad(hecho):
    e, ctx = hecho
    assert e.estado == "terminado"
    assert [p.estado for p in e.pasos] == ["hecho"] * 7
    crib = e.paso("p3")
    assert crib.hallazgo.startswith("cribado:")
    sig, _, nosig = crib.hallazgo.partition("sin relación clara:")
    for f in ("temperatura", "hora", "dia_semana"):
        assert f in sig
    for f in ("ruido_a", "zona"):
        assert f in nosig
    mod = ctx.vivos[e.paso("p5").claves[0]]
    coef = {c["termino"]: c["estimacion"] for c in mod.coeficientes}
    assert 2.2 < coef["temperatura"] < 2.8
    assert -14 < coef["dia_semana[7 domingo]"] < -10
    assert all(len(p.hallazgo) <= MAX_LINEA for p in e.pasos)
    assert e.paso("p7").texto.startswith("# Qué mueve consumo_kwh")
    assert len(lineas_hallazgo(e)) == 6


def test_textos_del_codigo_pasan_verificar(hecho):
    """Las cifras de los textos y de las líneas de hallazgo salen todas de los resultados del paso."""
    e, ctx = hecho
    for p in e.pasos:
        res = [ctx.vivos[c] for c in p.claves]
        if not res:
            continue
        for texto in (p.texto, p.hallazgo):
            ok, raras = verificar(texto, res, extra=[p.titulo])
            assert ok, (p.id, raras, texto)


def test_familia_bh_del_estudio(hecho):
    e, ctx = hecho
    con_p = [d for d in e.resultados.values() if d.get("p") is not None and not d.get("_fuera_familia")]
    assert len(con_p) == len(ctx.familia.resultados) >= 8
    assert all(d["p_ajustado"]["familia"] == len(con_p) for d in con_p)


def test_reproducible(ds, hecho):
    e1, _ = hecho
    e2 = _explicar(ds)
    e2.aprobar()
    ejecutar_estudio(e2, _ctx(ds))
    assert [p.hallazgo for p in e1.pasos] == [p.hallazgo for p in e2.pasos]


def test_comparar_no_parametrica_con_grupos_pequenos(tmp_path):
    rng = np.random.default_rng(3)
    df = pl.DataFrame({"y": np.r_[rng.lognormal(0, 1.2, 15), rng.lognormal(0.8, 1.2, 15)].round(3),
                       "g": ["a"] * 15 + ["b"] * 15})
    p = tmp_path / "g.csv"
    df.write_csv(p)
    d = load_dataset(p)
    e = construir(validar_objetivo({"tipo": "comparar", "respuesta": "y", "grupo": "g"}, d.df), d.df)
    e.aprobar()
    ejecutar_estudio(e, _ctx(d))
    con = next(p for p in e.pasos if p.tipo == "contraste")
    assert con.params["peticiones"][0]["test"] == "mann_whitney"
    assert any("no paramétrica" in n for n in con.notas)
    assert e.estado == "terminado"


def test_paso_fallido_no_rompe_y_bloquea_dependientes(ds, monkeypatch):
    e = _explicar(ds)
    e.aprobar()

    def roto(*a, **k):
        raise RuntimeError("motor roto")

    monkeypatch.setitem(EJ._RUNNERS, "modelo", roto)
    ejecutar_estudio(e, _ctx(ds))
    assert e.paso("p5").estado == "fallido" and "motor roto" in e.paso("p5").motivo
    assert e.paso("p6").estado == "aprobado" and e.bloqueado(e.paso("p6")) == "p5"
    assert e.estado == "parado"
    monkeypatch.undo()
    e.rehacer_desde("p5")
    ejecutar_estudio(e, _ctx(ds))
    assert e.estado == "terminado"


def test_parar_y_seguir(ds):
    e = _explicar(ds)
    e.aprobar()
    parar = threading.Event()

    def al_cambiar(est, p):
        if p is not None and p.id == "p2" and p.estado == "hecho":
            parar.set()

    ctx = _ctx(ds, parar=parar, al_cambiar=al_cambiar)
    ejecutar_estudio(e, ctx)
    assert e.estado == "parado" and e.paso("p3").estado == "aprobado"
    parar.clear()
    ejecutar_estudio(e, ctx)
    assert e.estado == "terminado"


# ------------------------------------------------------------------------------------------ disco y huellas
def test_guardar_cargar_reconstruir(ds, hecho, tmp_path):
    e, ctx = hecho
    st = Estudios(tmp_path / "estudios")
    st.guardar(e)
    assert (tmp_path / "estudios" / "e1.informe.md").read_text(encoding="utf-8").startswith("# Qué mueve")
    e2 = st.activo()
    assert e2.to_dict() == e.to_dict() and e2.resultados.keys() == e.resultados.keys()
    ctx2 = reconstruir(e2, ds)
    assert len(ctx2.familia.resultados) == len(ctx.familia.resultados)
    assert st.nuevo_id() == "e2" and st.indice()["estudios"][0]["estado"] == "terminado"


def test_reabrir_un_paso_a_medias(ds, tmp_path):
    e = _explicar(ds)
    e.aprobar()
    e.estado, e.pasos[1].estado = "en_curso", "en_curso"
    st = Estudios(tmp_path)
    st.guardar(e)
    e2 = st.cargar("e1")
    assert e2.estado == "parado" and e2.pasos[1].estado == "aprobado"


def test_huellas_desactualizan(ds, hecho):
    import copy

    e = copy.deepcopy(hecho[0])
    assert comprobar_huellas(e, "consumo.csv", [1, 2]) == []
    cambiados = comprobar_huellas(e, "consumo.csv", [9, 9])
    assert set(cambiados) == {p.id for p in e.pasos}
    assert e.estado == "parado"
    e.rehacer_desde("p1")
    assert all(p.estado == "aprobado" for p in e.pasos)


def test_cli_solo_plan(ds, capsys):
    from data_board.estudio.__main__ import main

    assert main([str(ds.source.path), "--tipo", "explicar", "--respuesta", "consumo_kwh", "--solo-plan"]) == 0
    out = capsys.readouterr().out
    assert "Qué se relaciona con consumo_kwh" in out and "Tiempo estimado" in out
    assert main([str(ds.source.path), "--tipo", "comparar", "--respuesta", "consumo_kwh"]) == 2
