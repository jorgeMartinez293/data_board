"""Etapa 9, fase E2: Qwen dentro del estudio (objetivo, plan, edición, redacción de pasos e informe) y arranque
automático desde el [PLAN]. Qwen se sustituye por un guion (respuestas fijas por tarea) o por el MockLLM."""

from __future__ import annotations

import json

import pytest
from test_estudio import _consumo

from data_board.agent import ChartAgent
from data_board.estudio import (
    Contexto,
    ObjetivoInvalido,
    construir,
    ejecutar_estudio,
    validar_objetivo,
)
from data_board.estudio import qwen as Q
from data_board.llm import LLMResult
from data_board.mock import MockLLM
from data_board.profile import load_dataset
from data_board.stats import verificar

PRESUPUESTO_TOKENS = 12_000   # contexto de 32k: sistema + petición del estudio deben caber holgados


class Guion:
    """LLM falso: por cada tarea («estudio_paso»...) devuelve las respuestas de su lista en orden (la última se
    repite). Guarda los mensajes para comprobar qué se le manda."""

    def __init__(self, **respuestas):
        self.respuestas = {k: list(v) if isinstance(v, list) else [v] for k, v in respuestas.items()}
        self.mensajes: list[tuple[str, list[dict], dict | None]] = []

    def chat(self, messages, schema=None, context=None, on_text=None, on_first=None):
        kind = (context or {}).get("kind", "")
        self.mensajes.append((kind, messages, schema))
        cola = self.respuestas.get(kind) or [""]
        r = cola.pop(0) if len(cola) > 1 else cola[0]
        r = r(messages) if callable(r) else r
        return LLMResult(r if isinstance(r, str) else json.dumps(r, ensure_ascii=False), 0.1, 100, 10, 0, 0.05, 0.05)


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    p = tmp_path_factory.mktemp("estudio_qwen") / "consumo.csv"
    _consumo().write_csv(p)
    return load_dataset(p)


def _explicar(ds):
    obj = validar_objetivo({"tipo": "explicar", "respuesta": "consumo_kwh", "texto": "qué mueve el consumo"}, ds.df)
    return construir(obj, ds.df)


@pytest.fixture
def rapido(monkeypatch):
    monkeypatch.setattr(MockLLM, "_sleep", lambda self, s, partial="": None)


# ------------------------------------------------------------------------------------------ [OBJETIVO]
def test_objetivo(ds):
    r = Q.RedactorQwen(Guion(estudio_objetivo={"kind": "explain", "target": "consumo_kwh", "by": None}), ds)
    obj = r.objetivo("¿qué mueve el consumo?")
    assert (obj.tipo, obj.respuesta, obj.fecha, obj.texto) == ("explicar", "consumo_kwh", "fecha_hora",
                                                               "¿qué mueve el consumo?")
    kind, msgs, schema = r.llm.mensajes[0]
    assert kind == "estudio_objetivo" and msgs[-1]["content"].startswith("[STUDY]")
    assert "zona" in schema["properties"]["target"]["enum"]


def test_objetivo_invalido_da_candidatos(ds):
    r = Q.RedactorQwen(Guion(estudio_objetivo={"tipo": "comparar", "respuesta": "consumo_kwh"}), ds)
    with pytest.raises(ObjetivoInvalido) as exc:
        r.objetivo("compara el consumo")
    assert exc.value.campo == "grupo" and "zona" in exc.value.candidatos
    r = Q.RedactorQwen(Guion(estudio_objetivo="esto no es json"), ds)
    with pytest.raises(ObjetivoInvalido):
        r.objetivo("algo")


def test_mismo_sistema_que_el_plan(ds):
    """Todas las llamadas del estudio llevan el mensaje de sistema del [PLAN] (caché de prompt) y sin historial."""
    from data_board.agent import system_prompt

    g = Guion(estudio_objetivo={"tipo": "describir"})
    Q.RedactorQwen(g, ds).objetivo("entiende estos datos")
    msgs = g.mensajes[0][1]
    assert len(msgs) == 2 and msgs[0]["content"] == system_prompt(ds)


# ------------------------------------------------------------------------------------------ [ESTUDIO]
def test_redactar_plan(ds):
    e = _explicar(ds)
    titulo_modelo = e.pasos[4].titulo
    g = Guion(estudio_plan={"title": "Qué mueve el consumo",
                            "steps": [{"id": "p1", "title": "Revisar el CSV", "why": "Errores falsean todo."},
                                      {"id": "p99", "title": "Inventado", "why": "x"}],
                            "suggestions": ["matriz", "potencia"]})
    Q.RedactorQwen(g, ds).redactar_plan(e)
    assert e.titulo == "Qué mueve el consumo"
    assert (e.pasos[0].titulo, e.pasos[0].por_que) == ("Revisar el CSV", "Errores falsean todo.")
    assert e.pasos[4].titulo == titulo_modelo                     # lo que no toca Qwen se queda
    assert [s["tipo"] for s in e.sugerencias] == ["matriz"]       # potencia no es opcional al explicar
    schema = g.mensajes[0][2]
    assert schema["properties"]["steps"]["items"]["properties"]["id"]["enum"] == e.ids()
    assert "p1 [data quality review]" in g.mensajes[0][1][-1]["content"]


def test_redactar_plan_sin_respuesta_deja_el_plan(ds):
    e = _explicar(ds)
    antes = e.to_dict()
    Q.RedactorQwen(Guion(estudio_plan="{roto"), ds).redactar_plan(e)
    assert e.to_dict() == antes


# ------------------------------------------------------------------------------------------ [ESTUDIO-EDITAR]
def test_editar(ds):
    e = _explicar(ds)
    serie = next(p.id for p in e.pasos if p.tipo == "serie")
    g = Guion(estudio_editar={"ops": [{"op": "remove", "step": serie}, {"op": "add", "type": "matriz"},
                                      {"op": "add", "type": "potencia"}]})
    out = Q.RedactorQwen(g, ds).editar(e, "quita la evolución y añade correlaciones")
    assert e.paso(serie).quitado
    assert any(p.tipo == "matriz" and p.origen == "qwen" for p in e.pasos)
    assert out[0].startswith("Quitado") and out[1].startswith("Añadido") and out[2].startswith("No se pudo")
    e.validar()


def test_editar_cambiar_respuesta_rehace(ds):
    e = _explicar(ds)
    g = Guion(estudio_editar={"ops": [{"op": "change_target", "column": "Temperatura"}]})
    out = Q.RedactorQwen(g, ds).editar(e, "mejor estudia la temperatura")
    assert e.objetivo.respuesta == "temperatura" and out[0].startswith("Plan rehecho")
    assert "temperatura" not in e.paso(next(p.id for p in e.pasos if p.tipo == "cribado")).params["factores"]
    g = Guion(estudio_editar={"ops": []})
    assert Q.RedactorQwen(g, ds).editar(e, "ponlo en azul") == ["Ese cambio no se puede hacer en este plan."]


def test_editar_en_marcha_no_rehace(ds):
    e = _explicar(ds)
    e.aprobar()
    g = Guion(estudio_editar={"ops": [{"op": "change_target", "column": "Temperatura"}]})
    out = Q.RedactorQwen(g, ds).editar(e, "estudia la temperatura")
    assert out[0].startswith("No se pudo") and e.objetivo.respuesta == "consumo_kwh"


# ------------------------------------------------------------------------------------------ sentido y respaldo
def test_comprobar_sentido():
    sig = {"temperatura": 1, "festivo": -1}
    assert Q.comprobar_sentido("Al subir la temperatura disminuye el consumo.", {"temperatura": 1}) == []  # ambigua
    assert Q.comprobar_sentido("La temperatura reduce el consumo.", sig)
    assert Q.comprobar_sentido("En festivo el consumo aumenta.", sig)
    assert Q.comprobar_sentido("La temperatura aumenta el consumo; en festivo baja.", sig) == []


def test_comprobar_respaldo():
    assert Q.comprobar_respaldo("El ruido_a influye en el consumo.", ["ruido_a"])
    assert Q.comprobar_respaldo("El ruido_a no influye en el consumo.", ["ruido_a"]) == []
    assert Q.comprobar_respaldo("La temperatura explica el consumo.", ["ruido_a"]) == []


# ------------------------------------------------------------------------------------------ [PASO] e [INFORME]
def _ejecutado(ds, redactor):
    e = _explicar(ds)
    e.aprobar()
    ctx = Contexto(dataset=ds, fichero="consumo.csv", datos=[1, 2], redactor=redactor)
    ejecutar_estudio(e, ctx)
    return e, ctx


def _copia_digest(messages):
    """Qwen «bueno»: copia la conclusión del código que viene en la petición."""
    u = messages[-1]["content"]
    frases = [ln.split(": ", 1)[1] for ln in u.splitlines() if ln.startswith("verdict:")]
    return " ".join(frases[:2]) or "Este paso no cambia la conclusión."


def test_paso_redactado_y_verificado(ds):
    g = Guion(estudio_paso=_copia_digest, estudio_informe="El consumo depende sobre todo de la temperatura.")
    e, ctx = _ejecutado(ds, Q.RedactorQwen(g, ds))
    redactados = [p for p in e.pasos if p.texto_origen == "qwen"]
    assert redactados, [(p.id, p.verificacion) for p in e.pasos]
    for p in redactados:
        ok, raras = verificar(p.texto, [ctx.vivos[c] for c in p.claves], extra=[p.titulo, e.objetivo.texto])
        assert ok, (p.id, raras)
    # los pasos mecánicos no gastan llamada
    pasos_llamados = [m for k, m, _ in g.mensajes if k == "estudio_paso"]
    assert not any(f"({e.pasos[0].titulo})" in m[-1]["content"] for m in pasos_llamados)
    concl = e.pasos[-1]
    assert concl.tipo == "conclusiones" and concl.texto_origen == "qwen"
    assert concl.texto.startswith("# ") and "Ficha técnica" in concl.texto


def test_cifras_inventadas_se_reintentan_y_se_sustituyen(ds):
    malo = "El consumo sube 987,65 kWh por grado (p = 0,0123)."
    g = Guion(estudio_paso=[malo, _copia_digest], estudio_informe=malo)
    e, _ = _ejecutado(ds, Q.RedactorQwen(g, ds))
    primero = next(p for p in e.pasos if p.verificacion)
    assert primero.texto_origen == "qwen" and primero.verificacion["intentos"] == 2
    reintento = [m for k, m, _ in g.mensajes if k == "estudio_paso"][1][-1]["content"]
    assert "987,65" in reintento and "not in the results" in reintento
    concl = e.pasos[-1]                           # el informe falla dos veces -> queda el del código
    assert concl.texto_origen == "codigo" and "987,65" not in concl.texto


def test_sentido_equivocado_se_sustituye(ds):
    g = Guion(estudio_paso="La temperatura reduce el consumo.", estudio_informe="x")
    r = Q.RedactorQwen(g, ds, reintentos=0)
    e, _ = _ejecutado(ds, r)
    modelo = next(p for p in e.pasos if p.tipo == "modelo")
    assert modelo.texto_origen == "codigo" and modelo.verificacion == {}   # el ejecutor deja el texto del código
    assert not any(p.texto_origen == "qwen" for p in e.pasos if p.tipo == "modelo")


def test_informe_no_da_por_influyente_lo_descartado(ds):
    g = Guion(estudio_paso="", estudio_informe=["El ruido_a influye en el consumo.",
                                                ("La temperatura explica el consumo; el ruido_a no influye.")])
    e, _ = _ejecutado(ds, Q.RedactorQwen(g, ds))
    concl = e.pasos[-1]
    assert concl.texto_origen == "qwen" and "no influye" in concl.texto
    informe = [m for k, m, _ in g.mensajes if k == "estudio_informe"]
    assert "NOT INFLUENTIAL:" in informe[0][-1]["content"] and "ruido_a" in informe[0][-1]["content"]
    assert len(informe) == 2


def test_presupuesto_de_contexto(ds):
    g = Guion(estudio_paso=_copia_digest, estudio_informe="El consumo depende de la temperatura.")
    r = Q.RedactorQwen(g, ds)
    _ejecutado(ds, r)
    assert r.llamadas
    peor = max(c["aprox"] for c in r.llamadas)
    assert peor < PRESUPUESTO_TOKENS, peor
    for _, msgs, _ in g.mensajes:
        assert len(msgs) == 2                  # sin historial del chat


# ------------------------------------------------------------------------------------------ arranque desde [PLAN]
def test_plan_detecta_estudio(ds, rapido):
    ag = ChartAgent(MockLLM())
    rep = ag.ask("haz un estudio completo del consumo_kwh", ds)
    assert rep.estudio and rep.study.study.estado == "terminado" and rep.analyze and not rep.modelo
    rep = ag.ask("dame un gráfico de barras de consumo_kwh por zona", ds)
    assert not rep.estudio and rep.charts


def test_esquema_plan_tiene_estudio(ds):
    from data_board.template import response_schema

    assert response_schema(ds)["properties"]["study"] == {"type": "boolean"}


def test_mock_estudio_de_punta_a_punta(ds, rapido):
    """El modo demo recorre el estudio entero con Qwen falso: objetivo, plan, ejecución y textos verificados."""
    r = Q.RedactorQwen(MockLLM(), ds)
    obj = r.objetivo("explica qué influye en consumo_kwh")
    assert (obj.tipo, obj.respuesta) == ("explicar", "consumo_kwh")
    e = r.redactar_plan(construir(obj, ds.df))
    assert e.titulo == "Estudio (modo demo)"
    out = r.editar(e, "quita la serie")
    assert out and e.paso(next(p.id for p in e.pasos if p.tipo == "serie")).quitado
    e.aprobar()
    ctx = Contexto(dataset=ds, fichero="consumo.csv", datos=[1, 2], redactor=r)
    ejecutar_estudio(e, ctx)
    assert e.estado == "terminado"
    for p in e.pasos:
        if p.texto_origen == "qwen" and p.tipo != "conclusiones":
            ok, raras = verificar(p.texto, [ctx.vivos[c] for c in p.claves], extra=[p.titulo, e.objetivo.texto])
            assert ok, (p.id, raras)


def test_missing_values_that_reduce_the_sample_are_not_a_direction():
    from data_board.estudio.qwen import comprobar_sentido
    assert not comprobar_sentido("repwt tiene 17 valores nulos, lo que reduce el tamaño efectivo de la muestra.", {"repwt": 1})
    assert comprobar_sentido("Un repwt mayor reduce el peso.", {"repwt": 1})
