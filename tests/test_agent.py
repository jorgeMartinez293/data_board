from pathlib import Path

import pytest

from data_board.agent import ChartAgent, system_prompt
from data_board.template import response_schema, to_draft
from data_board.board import Board
from data_board.llm import LLMClient, LLMError, extract_json
from data_board.profile import load_dataset, profile_text, suggestions
from data_board.settings import Settings

from fake_llm import FakeLLM

EX = Path(__file__).parent.parent / "examples" / "data"

BAR = {"type": "bar", "title": "Importe por región", "x": "region", "y": "importe", "agg": "sum", "sort": "-y"}
BAD = {"type": "bar", "title": "Mala", "x": "zonas", "y": "importe"}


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


def client(f, **kw):
    return LLMClient(Settings(base_url=f.url, model="", timeout_s=10, **kw))


# ---------------------------------------------------------------- perfil
def test_profile_autodetects_european_csv():
    ds = load_dataset(EX / "medidas_es.csv")
    assert ds.source.delimiter == ";" and ds.source.decimal == ","
    assert "altura_cm" in ds.by_kind("numeric")
    txt = profile_text(ds)
    assert '"grupo"' in txt and "3 categories: " in txt
    assert suggestions(ds)


def test_profile_detects_dates():
    ds = load_dataset(EX / "ventas.csv")
    assert ds.by_kind("date") == ["fecha"] and ds.source.decimal == "."


# ---------------------------------------------------------------- plantilla
def test_schema_pins_columns_as_enums_per_dataset():
    ds = load_dataset(EX / "ventas.csv")
    props = response_schema(ds)["properties"]["charts"]["items"]["properties"]
    assert props["x"]["enum"] == ["fecha", "region", "producto", "unidades", "importe"]
    one, several = props["y"]["anyOf"]          # una columna o varias (una serie por columna)
    assert one["enum"] == several["items"]["enum"] == ["unidades", "importe"]  # y solo admite numéricas
    assert props["group"]["enum"] == ["region", "producto"]  # group solo categóricas
    assert len(str(response_schema(ds))) < 9000  # compacto (incluye acciones, consultas, tests y el bloque modelo con series)


def test_to_draft_expands_flat_template():
    ds = load_dataset(EX / "ventas.csv")
    d = to_draft({"type": "bar", "title": "T", "x": "region", "y": "importe", "agg": "sum", "sort": "-y",
                  "limit": 3, "horizontal": True, "stacked": True, "group": "producto"}, ds)
    assert d["encoding"] == {"x": "region", "y": ["importe"], "group": "producto"}
    assert d["transform"] == {"aggregate": "sum", "sort": "-y", "limit": 3}
    assert d["style"] == {"orientation": "horizontal", "stacked": True}


def test_to_draft_safety_nets():
    ds = load_dataset(EX / "ventas.csv")
    # sin agg y con varias filas por categoría: agrega solo
    assert to_draft({"type": "bar", "title": "t", "x": "region", "y": "importe"}, ds)["transform"]["aggregate"] == "sum"
    assert to_draft({"type": "pie", "title": "t", "x": "region"}, ds)["transform"] == {"aggregate": "count", "sort": "-y"}
    # el valor del filtro llega como texto y se convierte al tipo de la columna
    f = to_draft({"type": "bar", "title": "t", "x": "region", "y": "importe",
                  "filters": [{"col": "unidades", "op": ">", "value": "5"}]}, ds)["transform"]["filters"][0]
    assert f == {"column": "unidades", "op": ">", "value": 5}


def test_extract_json_handles_think_and_fences():
    assert extract_json('<think>hmm</think>\n```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(LLMError):
        extract_json("no hay json")


# ---------------------------------------------------------------- cliente
def test_client_autodetects_qwen_model(fake):
    f = fake([{"message": "hola", "charts": []}])
    c = client(f)
    assert Settings(base_url=f.url, model="").model == "" and LLMClient(Settings(base_url=f.url, model="")).model() == "qwen-fake:35b"
    c.chat([{"role": "user", "content": "x"}], {"type": "object"})
    assert f.requests[0]["model"] == "qwen-fake:35b"
    assert f.requests[0]["response_format"]["type"] == "json_schema"
    assert f.requests[0]["max_tokens"] == 1200
    assert f.requests[0]["chat_template_kwargs"] == {"enable_thinking": False, "reasoning_effort": "off"}


def test_client_falls_back_when_server_rejects_schema(fake):
    f = fake([{"message": "ok", "charts": []}], reject_schema=True)
    c = client(f)
    res = c.chat([{"role": "user", "content": "x"}], {"type": "object"})
    assert res.mode == 2 and f.requests[-1]["response_format"] == {"type": "json_object"}
    c.chat([{"role": "user", "content": "x"}], {"type": "object"})  # recuerda el modo que funcionó
    assert f.requests[-1]["response_format"] == {"type": "json_object"} and len(f.requests) == 4


def test_blank_reply_under_schema_is_cut_and_retried_without_schema_once(fake):
    # Qwen con el esquema forzado a veces solo escribe saltos de línea hasta agotar max_tokens: se corta en
    # cuanto se ve y esa petición se repite con json_object (sin olvidar el modo ni el «sin razonamiento»).
    f = fake([{"__blanco": 500}, {"message": "ok", "charts": []}, {"message": "otra", "charts": []}])
    c = client(f)
    res = c.chat([{"role": "user", "content": "x"}], {"type": "object"})
    assert extract_json(res.content)["message"] == "ok" and res.mode == 2
    assert f.requests[1]["response_format"] == {"type": "json_object"}
    assert f.requests[1]["chat_template_kwargs"]["enable_thinking"] is False
    c.chat([{"role": "user", "content": "x"}], {"type": "object"})
    assert f.requests[2]["response_format"]["type"] == "json_schema"   # la siguiente vuelve al esquema


def test_blank_reply_without_schema_is_a_clear_error(fake):
    f = fake([{"__blanco": 500}])
    with pytest.raises(LLMError, match="espacios en blanco"):
        client(f).chat([{"role": "user", "content": "x"}])


def test_error_inside_the_stream_is_shown(fake):
    f = fake([{"__error": "context size exceeded"}])
    with pytest.raises(LLMError, match="context size exceeded"):
        client(f).chat([{"role": "user", "content": "x"}], {"type": "object"})


def test_connection_error_is_friendly():
    c = LLMClient(Settings(base_url="http://127.0.0.1:9/v1", timeout_s=2))
    with pytest.raises(LLMError, match="No hay conexión"):
        c.list_models()


# ----------------------------------------------------------------- agente
def test_agent_builds_valid_charts_and_reports_timing(fake):
    f = fake([{"charts": [BAR], "analyze": False}])
    ds = load_dataset(EX / "ventas.csv")
    reply = ChartAgent(client(f)).ask("importe por región", ds, [])
    assert reply.message == "Listo: «Importe por región»." and len(reply.charts) == 1 and not reply.errors
    spec, payload = reply.charts[0]
    assert spec.source.path.endswith("ventas.csv") and payload["option"]["series"]
    assert reply.completion_tokens == 80 and reply.total_s >= reply.llm_s > 0
    # el perfil viaja en el system prompt y la petición en el user
    assert f.requests[0]["response_format"]["json_schema"]["schema"]["properties"]["charts"]["items"]["properties"]["x"]["enum"]
    msgs = f.requests[0]["messages"]
    assert '"region"' in msgs[0]["content"] and "importe por región" in msgs[-1]["content"]


def test_agent_retries_with_the_validation_error(fake):
    f = fake([{"message": "a", "charts": [BAR, BAD]}, {"message": "b", "charts": [BAR, {**BAD, "x": "region", "y": "unidades"}]}])
    ds = load_dataset(EX / "ventas.csv")
    reply = ChartAgent(client(f)).ask("dos gráficos", ds, [])
    assert reply.attempts == 2 and len(reply.charts) == 2 and not reply.errors
    retry_msg = f.requests[1]["messages"][-1]["content"]
    assert "zonas" in retry_msg and "region" in retry_msg  # el error trae la sugerencia


def test_agent_gives_up_after_max_retries_but_keeps_good_charts(fake):
    f = fake([{"message": "a", "charts": [BAR, BAD]}] * 3)
    ds = load_dataset(EX / "ventas.csv")
    reply = ChartAgent(client(f), max_retries=1).ask("x", ds, [])
    assert reply.attempts == 2 and len(reply.charts) == 1 and len(reply.errors) == 1
    assert len(f.requests) == 2


def test_agent_does_not_duplicate_charts_returned_again_on_retry(fake):
    f = fake([{"message": "a", "charts": [BAR, BAD]}, {"message": "b", "charts": [BAR]}])
    reply = ChartAgent(client(f)).ask("x", load_dataset(EX / "ventas.csv"), [])
    assert len(reply.charts) == 1


def test_agent_chat_only_answer(fake):
    f = fake([{"message": "Tiene 5 columnas.", "charts": []}])  # un servidor sin esquema forzado puede añadir message
    reply = ChartAgent(client(f)).ask("¿cuántas columnas?", load_dataset(EX / "ventas.csv"), [])
    assert reply.charts == [] and reply.message == "Tiene 5 columnas."


def test_history_is_compact_and_capped(fake):
    f = fake([{"message": f"m{i}", "charts": [BAR]} for i in range(6)])
    agent, ds = ChartAgent(client(f)), load_dataset(EX / "ventas.csv")
    for i in range(6):
        agent.ask(f"q{i}", ds, [])
    sent = f.requests[-1]["messages"]
    assert len(sent) == 12
    assert '"source"' not in sent[2]["content"] and '"x": "region"' in sent[2]["content"]  # plantilla corta, no la spec


# ----------------------------------------------------------------- tablero
def test_board_ops():
    from data_board.pipeline import payload_from_file

    ds = load_dataset(EX / "ventas.csv")
    from data_board.spec import ChartSpec

    spec = ChartSpec.model_validate({**to_draft(BAR, ds), "source": ds.source.model_dump()})
    b = Board()
    a, c = b.add(spec, {}), b.add(spec, {})
    assert b.active == a.id and len(b.summary()) == 2
    b.set_layout("tabs"); b.set_active(c.id)
    assert b.state()["active"] == c.id
    b.remove(c.id)
    assert b.active == a.id
    with pytest.raises(ValueError):
        b.set_layout("mosaico")


def test_llamacpp_timings_are_reported(fake):
    f = fake([{"message": "ok", "charts": [], "__timings": {"prompt_n": 1500, "prompt_ms": 6000, "predicted_n": 60, "predicted_ms": 3000}}])
    reply = ChartAgent(client(f)).ask("hola", load_dataset(EX / "ventas.csv"), [])
    assert reply.prompt_s == 6.0 and reply.gen_s == 3.0 and reply.stats()["gen_s"] == 3.0


# ------------------------------------------------- streaming: prompt vs generación
def test_streaming_separates_prompt_reading_from_generation(fake):
    f = fake([{"message": "ok", "analyze": False, "charts": []}], prefill_s=0.25)
    res = client(f).chat([{"role": "user", "content": "x"}], {"type": "object"})
    assert res.prompt_s >= 0.25 and res.gen_s > 0 and res.seconds >= res.prompt_s + res.gen_s - 0.01
    assert res.completion_tokens == 80 and res.tokens_per_s == pytest.approx(80 / res.gen_s)


def test_reasoning_tokens_are_counted_separately(fake):
    f = fake([{"analyze": False, "charts": [], "__think": 7}])
    res = client(f).chat([{"role": "user", "content": "x"}], {"type": "object"})
    assert res.reasoning_tokens == 7 and res.completion_tokens == 87


def test_on_first_and_on_text_callbacks(fake):
    f = fake(["hola mundo"])
    firsts, texts = [], []
    client(f).chat([{"role": "user", "content": "x"}], None, on_text=texts.append, on_first=firsts.append)
    assert firsts == ["content"] and texts[-1] == "hola mundo" and len(texts) > 1


# ------------------------------------------- análisis, propuestas, caché de prompt
def test_question_triggers_analysis_with_the_computed_tables(fake):
    f = fake([{"charts": [BAR], "analyze": True, "message": ""}, "La región con más importe es Centro, con 507.991 €."])
    ds, agent = load_dataset(EX / "ventas.csv"), None
    agent = ChartAgent(client(f))
    plan = agent.ask("¿qué región factura más?", ds, [])
    assert plan.analyze and plan.message == "" and len(plan.charts) == 1 and plan.tables[0].startswith("## CHART Importe por región")
    seen = []
    out = agent.analyze("¿qué región factura más?", ds, plan, progress=seen.append, on_text=lambda t: None)
    assert out.message.startswith("La región con más importe") and seen == ["analyze", "write"]
    asked = f.requests[1]["messages"][-1]["content"]
    assert asked.startswith("[ANSWER]") and "region | importe" in asked and "response_format" not in f.requests[1]
    # la respuesta queda en el historial para las preguntas siguientes
    assert "Centro" in agent._history[-1]["content"] and agent._history[-2]["content"].startswith("[ANSWER]")


def test_analysis_unwraps_json_answers(fake):
    f = fake([{"charts": [BAR], "analyze": True, "message": ""}, {"message": "Gana el Centro."}])
    ds, agent = load_dataset(EX / "ventas.csv"), ChartAgent(client(f))
    plan = agent.ask("¿quién gana?", ds, [])
    assert agent.analyze("¿quién gana?", ds, plan).message == "Gana el Centro."


def test_suggestions_come_from_the_model_with_static_fallback(fake):
    ds = load_dataset(EX / "ventas.csv")
    f = fake([{"suggestions": ["¿Qué región vende más?", "Evolución mensual", "Relación unidades-importe", "Distribución de importes"]}])
    items, _ = ChartAgent(client(f)).suggest(ds)
    assert items[0] == "¿Qué región vende más?" and len(items) == 2
    assert f.requests[0]["response_format"]["json_schema"]["schema"]["properties"]["suggestions"]["minItems"] == 2
    dead = LLMClient(Settings(base_url="http://127.0.0.1:9/v1", model="x", timeout_s=2))
    items, _ = ChartAgent(dead).suggest(ds)
    assert items  # propuestas deterministas


def test_system_prompt_is_identical_for_all_tasks_so_the_prefix_cache_hits(fake):
    f = fake([{"suggestions": ["a", "b", "c", "d"]}, {"charts": [BAR], "analyze": True, "message": ""}, "ok"])
    ds, agent = load_dataset(EX / "ventas.csv"), ChartAgent(client(f))
    agent.suggest(ds)
    plan = agent.ask("¿cuál?", ds, [])
    agent.analyze("¿cuál?", ds, plan)
    systems = {r["messages"][0]["content"] for r in f.requests}
    assert systems == {system_prompt(ds)}


# ------------------------------------------------------------------ API de la ventana
def test_dashboard_api_two_step_flow_with_mock():
    from data_board.dashboard import DashboardApi

    api = DashboardApi(Settings(), mock=True, dataset_path=str(EX / "ventas.csv"))
    sug = api.get_suggestions()
    assert sug["ok"] and len(sug["suggestions"]) == 2 and api.get_suggestions()["stats"] is None  # caché
    r = api.send("¿cuál es la región con más unidades?")
    assert r["ok"] and r["analyze"] and r["message"] == "" and len(r["new"]) == 1  # el mensaje llegará con answer()
    assert api.send("otra cosa")["error"]["title"] == "Estoy ocupado"  # hasta que termine answer()
    a = api.answer()
    assert a["ok"] and "Centro" in a["message"] and a["stats"]["gen_s"] > 0
    r2 = api.send("una tarta")
    assert r2["ok"] and r2["analyze"] and r2["message"].startswith("Listo:")      # respaldo; la frase corta llega con answer()
    assert "Aquí tienes" in api.answer()["message"]
    assert api.get_progress()["phase"] is None


def test_is_question_forces_analysis():
    from data_board.agent import is_question
    for q in ["que puedes decirme de estos datos?", "y que información puedes sacar de aquí?", "cuál es el producto más vendido",
              "¿Qué región vende más?", "dime algo interesante"]:
        assert is_question(q), q
    for q in ["muéstrame las ventas por región", "haz un gráfico de barras", "¿puedes hacerme un gráfico de ventas?", "ventas por mes"]:
        assert not is_question(q), q


def test_plan_reports_prefill_before_first_token(fake):
    f = fake([{"charts": [BAR], "analyze": False}])
    phases = []
    ChartAgent(client(f)).ask("ventas", load_dataset(EX / "ventas.csv"), [], phases.append)
    assert phases[0] == "prefill" and "plan" in phases and "build" in phases


def test_steps_only_announce_a_chart_when_one_is_drawn(fake):
    """«Cambia las entradas...» (a data edit) once showed «Creando el gráfico»: the steps say what is really done."""
    f = fake([{"columns": [{"name": "doble", "formula": "importe * 2"}], "message": "Hecho."}])
    phases = []
    ChartAgent(client(f)).ask("crea la columna doble", load_dataset(EX / "ventas.csv"), [], phases.append)
    assert "columns" in phases and "build" not in phases
    from data_board.dashboard import PHASES
    assert PHASES["plan"]["label"] != PHASES["build"]["label"] == "Creando el gráfico"


def test_dashboard_steps_of_a_plain_answer_have_no_chart():
    from data_board.dashboard import DashboardApi
    api = DashboardApi(Settings(), mock=True, dataset_path=str(EX / "ventas.csv"))
    seen = []
    api._set_phase = (lambda orig: lambda ph: (seen.append(ph), orig(ph)))(api._set_phase)
    ws = api._ws
    ws.agent.ask = lambda *a, **k: _reply_without_charts(a[3])
    api.send("hola")
    assert seen[0] == "prefill" and "build" not in seen


def _reply_without_charts(progress):
    from data_board.agent import AgentReply
    from data_board.protocol.language import SPANISH
    progress("prefill")
    progress("plan")
    return AgentReply(message="Hecho.", lang=SPANISH)


def test_one_chart_with_several_series_when_asked(fake):
    """«En un solo gráfico la evolución de vivienda, trastero y garaje»: Qwen wrote one chart per column."""
    lines = [{"type": "line", "title": "Evolución de unidades e importe", "x": "fecha", "y": "unidades", "agg": "sum", "bucket": "month"},
             {"type": "line", "x": "fecha", "y": "importe", "agg": "sum", "bucket": "month"}]
    f = fake([{"charts": lines, "message": "He creado dos gráficos separados.", "answer": False}])
    r = ChartAgent(client(f)).ask("muéstrame en un solo gráfico unidades e importe por mes", load_dataset(EX / "ventas.csv"))
    assert len(r.charts) == 1
    spec, payload = r.charts[0]
    assert spec.encoding.y == ["unidades", "importe"] and len(payload["option"]["series"]) == 2
    assert spec.title == "Evolución de unidades e importe" and "separados" not in r.message


def test_separate_charts_stay_separate_and_get_a_title(fake):
    lines = [{"type": "line", "x": "fecha", "y": "unidades", "agg": "sum", "bucket": "month"},
             {"type": "line", "x": "fecha", "y": "importe", "agg": "sum", "bucket": "month"}]
    f = fake([{"charts": lines, "answer": False}])
    r = ChartAgent(client(f)).ask("unidades e importe por mes", load_dataset(EX / "ventas.csv"))
    assert [s.title for s, _ in r.charts] == ["unidades por fecha", "importe por fecha"]


def test_default_titles():
    from data_board.protocol.plan import default_title
    from data_board.protocol.language import SPANISH, ENGLISH
    t = SPANISH.texts
    assert default_title({"type": "line", "x": "ano", "y": ["viv-pm2", "gar-pm2", "tras-pm2"]}, t) == "viv-pm2, gar-pm2 y tras-pm2 por ano"
    assert default_title({"type": "histogram", "x": "edad"}, t) == "Distribución de edad"
    assert default_title({"type": "scatter", "x": "a", "y": "b"}, ENGLISH.texts) == "b vs a"


def test_horizontal_bar_labels_stay_outside_the_bars():
    """The first label (top) was aligned "left", behind the bar, and the name of the category axis, rotated in the
    middle, fell on top of a label (CATALUÑA)."""
    ds = load_dataset(EX / "ventas.csv")
    _, payload, _ = ChartAgent._build({"type": "bar", "title": "t", "x": "region", "y": "importe", "agg": "mean",
                                       "sort": "-y", "horizontal": True}, ds)
    y, x = payload["option"]["yAxis"], payload["option"]["xAxis"]
    assert y["type"] == "category" and y["inverse"] and y["nameLocation"] == "start" and y.get("nameRotate") == 0
    assert "alignMinLabel" not in y["axisLabel"] and "alignMaxLabel" not in y["axisLabel"]
    assert x["axisLabel"]["alignMinLabel"] == "left"       # on the horizontal axis it still keeps 0 inside
    _, payload, _ = ChartAgent._build(BAR, ds)
    assert "alignMinLabel" not in payload["option"]["yAxis"]["axisLabel"]


# ------------------------------------------------------------------ control del tablero
def _board_with(n=3):
    from data_board.agent import ChartAgent as A
    ds = load_dataset(EX / "ventas.csv")
    b = Board()
    for t in ["a", "b", "c", "d"][:n]:
        spec, payload, _ = A._build({"type": "bar", "title": t, "x": "region", "y": "importe", "agg": "sum"}, ds)
        b.add(spec, payload)
    return b


def test_board_actions_size_move_pin_remove_focus_layout():
    b = _board_with(3)  # c1 c2 c3
    notes = b.apply_actions([
        {"op": "size", "id": "c2", "size": "l"},
        {"op": "move", "id": "c3", "to": 1},
        {"op": "pin", "id": "c2"},
        {"op": "remove", "id": "c2"},          # fijado: se niega
        {"op": "remove", "id": "c1"},
        {"op": "remove", "id": "c99"},         # no existe: nota, sin excepción
        {"op": "focus", "id": "c3"},
        {"op": "layout", "layout": "tabs"},
    ])
    assert [c.id for c in b.charts] == ["c2", "c3"]          # fijado primero, c1 quitado
    assert b.get("c2").size == "l" and b.get("c2").pinned
    assert b.layout == "tabs" and b.focus is None            # cambiar de distribución sale del modo ampliado
    assert any("fijado" in n for n in notes) and any("c99" in n for n in notes)
    b.apply_actions([{"op": "clear"}])
    assert [c.id for c in b.charts] == ["c2"]                # clear respeta los fijados
    assert b.state()["charts"][0]["size"] == "l"


def test_board_summary_uses_stable_ids():
    b = _board_with(3)
    b.remove("c1")
    assert [s.split()[0] for s in b.summary()] == ["c2", "c3"]


def test_agent_returns_actions_and_schema_pins_board_ids(fake):
    f = fake([{"charts": [], "actions": [{"op": "size", "id": "c1", "size": "l"}], "analyze": False}])
    ds = load_dataset(EX / "ventas.csv")
    r = ChartAgent(client(f)).ask("agranda el primero", ds, ["c1 [bar] Importe"], None, ["c1"])
    assert r.actions == [{"op": "size", "id": "c1", "size": "l"}] and r.message == "Hecho."
    schema = f.requests[0]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["actions"]["items"]["properties"]["id"]["enum"] == ["c1"]


def test_control_requests_are_not_questions():
    from data_board.agent import is_question
    for q in ["agranda el gráfico de regiones", "¿puedes quitar el último?", "pon el de ventas primero", "cambia a pestañas"]:
        assert not is_question(q), q


def test_dashboard_applies_actions_and_panel_to_new_chart():
    from data_board.dashboard import DashboardApi
    api = DashboardApi(Settings(), mock=True, dataset_path=str(EX / "ventas.csv"))
    api.send("una tarta"); api.answer()
    r = api.send("agranda el último y fija"); api.answer()
    st = r["board"]["charts"][0]
    assert st["size"] == "l" and st["pinned"] and any("tamaño" in n for n in r["notes"])
    assert api.cycle_size("c1")["board"]["charts"][0]["size"] == "g"   # l -> muy grande
    assert api.cycle_size("c1")["board"]["charts"][0]["size"] == "f"   # g -> todo el tablero
    assert api.cycle_size("c1")["board"]["charts"][0]["size"] is None   # f -> automático
    assert api.set_focus("c1")["board"]["focus"] == "c1"
    assert api.clear_board()["board"]["charts"][0]["id"] == "c1"  # el fijado sobrevive a "Limpiar"


# ------------------------------------------------------------------ ingesta / consultas
def test_queries_return_compact_summaries_and_never_raise():
    from data_board.queries import run_queries
    ds = load_dataset(EX / "ventas.csv")
    out = run_queries(ds, [{"op": "describe"}, {"op": "top", "col": "region", "n": 3},
                           {"op": "agg", "by": "region", "col": "importe", "agg": "sum"}, {"op": "top", "col": "nope"}])
    assert len(out) == 4 and "mean" in out[0] and "region | count" in out[1] and "sum_importe" in out[2]
    assert "could not be computed" in run_queries(ds, [{"op": "top", "col": "nope"}])[0]
    assert run_queries(ds, [{"op": "corr"}, {"op": "missing"}, {"op": "quantiles", "col": "importe"}, {"op": "sample", "n": 9}])


def test_queries_respect_budget():
    from data_board.queries import run_queries
    ds = load_dataset(EX / "ventas.csv")
    out = run_queries(ds, [{"op": "describe"}] * 4, budget=700)
    assert sum(len(t) for t in out) < 1300 and "budget" in out[-1]


def test_profile_has_fixed_budget_for_wide_and_huge_csv(tmp_path):
    import polars as pl
    n_cols, n_rows = 400, 3000
    df = pl.DataFrame({f"variable_larga_{i}": [(j * (i + 1)) % 97 + 0.5 for j in range(n_rows)] for i in range(n_cols)})
    df.write_csv(tmp_path / "ancho.csv")
    ds = load_dataset(tmp_path / "ancho.csv")
    txt = profile_text(ds)
    assert len(txt) < 8000 and "more columns" in txt and len(ds.columns) == 400
    assert len(system_prompt(ds)) < 19700           # +400 (14-dic): regla y ejemplo de diferencias entre columnas. El prompt NO crece con el nº de columnas (guía ~9 KB + perfil ≤ 6-7 KB)
    schema = response_schema(ds)["properties"]["charts"]["items"]["properties"]
    assert schema["x"] == {"type": "string"}        # >150 columnas: sin enum gigante (se valida después)


def test_agent_runs_queries_and_feeds_analysis(fake):
    f = fake([{"charts": [], "queries": [{"op": "describe", "col": "importe"}], "analyze": False}])
    ds = load_dataset(EX / "ventas.csv")
    r = ChartAgent(client(f)).ask("¿qué desviación tiene el importe?", ds, [], None, [])
    assert r.analyze and r.tables and "QUERY describe" in r.tables[0] and not r.charts


def test_drawable_queries_become_charts(fake):
    f = fake([{"charts": [], "queries": [{"op": "agg", "by": "region", "col": "importe", "agg": "sum", "n": 3},
                                         {"op": "top", "col": "producto", "n": 4}, {"op": "corr"}], "analyze": True}])
    ds = load_dataset(EX / "ventas.csv")
    r = ChartAgent(client(f)).ask("¿qué región vende más?", ds, [], None, [])
    assert len(r.charts) == 2 and [q["op"] for q in r.queries] == ["corr"]   # top y agg -> gráfico; corr sigue siendo consulta
    assert all(s.type == "bar" for s, _ in r.charts) and any("QUERY Pearson" in t for t in r.tables)


def test_dashboard_does_not_duplicate_and_highlights_answer():
    from data_board.dashboard import DashboardApi
    api = DashboardApi(Settings(), mock=True, dataset_path=str(EX / "ventas.csv"))
    api.send("una tarta"); api.answer()
    api.send("barras por región"); api.answer()
    r = api.send("¿cuál es la región con más unidades?")        # el mock repite las barras que ya están
    assert r["new"] == [] and any("ya estaba" in n for n in r["notes"])
    first = r["board"]["charts"][0]
    assert first["size"] == "l" and "region" in first["title"]   # lo existente se destaca y pasa al principio


def test_big_csv_profile_shows_only_first_rows(tmp_path):
    import polars as pl
    pl.DataFrame({"a": range(600_000), "b": ["x", "y", "z"] * 200_000}).write_csv(tmp_path / "g.csv")
    ds = load_dataset(tmp_path / "g.csv")
    txt = profile_text(ds)
    assert "Sample (5 rows" in txt and "a=4," in txt and "a=5," not in txt  # las 5 primeras, no al azar


# ------------------------------------------------------------------ rejilla fija 3x2
def _cells(places):
    seen = set()
    for c, r, w, h in places.values():
        for i in range(r, r + h):
            for j in range(c, c + w):
                assert (i, j) not in seen, "solapados"
                assert i < 2 and j < 6, "fuera de la rejilla"
                seen.add((i, j))
    return seen


def test_grid_always_fits_6x2_without_overlap_or_gaps_in_auto_mode():
    for n in range(1, 7):
        b = _board_with(4)
        while len(b.charts) < n:
            b.charts.append(b.charts[0].__class__(f"x{len(b.charts)}", b.charts[0].spec, b.charts[0].payload))
        b.charts = b.charts[:n]
        assert len(_cells(b.places())) == 12, n         # auto: rellena toda la rejilla


def test_manual_sizes_shrink_to_fit_and_fill_gaps():
    b = _board_with(4)
    for c in b.charts:
        c.size = "l"                                    # 4 grandes no caben: se reducen
    places = b.places()
    assert len(places) == 4 and len(_cells(places)) == 12
    assert all(c.size == "l" for c in b.charts)          # lo pedido se guarda; solo cede el reparto efectivo


def test_xl_is_fullscreen_and_board_caps_at_six():
    b = _board_with(3)
    b.apply_actions([{"op": "size", "id": "c2", "size": "xl"}])
    assert b.focus == "c2"
    b2 = _board_with(4)
    spec, payload = b2.charts[0].spec, b2.charts[0].payload
    for _ in range(2):
        b2.add(spec, payload)
    b2.set_pinned("c1", True)
    notes = b2.make_room(2)                              # 6 + 2 -> quita los 2 más antiguos sin fijar (c2, c3)
    assert len(notes) == 2 and [c.id for c in b2.charts][:1] == ["c1"] and "c2" not in [c.id for c in b2.charts]
    assert b2.room == 2


def test_dashboard_never_exceeds_six_charts():
    from data_board.dashboard import DashboardApi
    api = DashboardApi(Settings(), mock=True, dataset_path=str(EX / "ventas.csv"))
    for t in ["una tarta", "barras por región", "histograma", "evolución en el tiempo", "dispersión", "una tarta donut con productos", "histograma de importe"]:
        r = api.send(t)
        assert len(r["board"]["charts"]) <= 6 and all(c["place"] for c in r["board"]["charts"])
        if r["analyze"]:
            api.answer()
    assert len(api.get_state()["board"]["charts"]) <= 6


def test_followup_suggestions_use_conversation_and_prune_picks_main(fake):
    ds = load_dataset(EX / "ventas.csv")
    f = fake([{"charts": [BAR], "analyze": False}, {"suggestions": ["¿Y por producto?", "Evolución mensual"]},
              {"keep": ["c2", "c9"]}])
    agent = ChartAgent(client(f))
    agent.ask("ventas por región", ds, [], None, [])
    items, _ = agent.suggest(ds, None, followup=True)
    sent = f.requests[-1]["messages"]
    assert items == ["¿Y por producto?", "Evolución mensual"]
    assert any("ventas por región" in m["content"] for m in sent) and "[SUGGEST]" in sent[-1]["content"]   # ve la conversación
    keep = agent.pick_main(ds, "x", ["c1 a", "c2 b", "c3 c"], ["c1", "c2", "c3"], ["c3"], 2)
    assert keep[0] == "c3" and len(keep) == 2 and "c2" in keep                                          # fijado siempre; ids inventados se ignoran


def test_dashboard_prunes_to_six_by_asking_the_model():
    from data_board.dashboard import DashboardApi
    api = DashboardApi(Settings(), mock=True, dataset_path=str(EX / "ventas.csv"))
    for t in ["una tarta", "barras por región", "histograma", "evolución en el tiempo", "dispersión", "una tarta de productos con importe",
              "histograma de importe", "barras de productos"]:
        r = api.send(t)
        assert len(r["board"]["charts"]) <= 6
        if r["analyze"]:
            api.answer()
    assert api.next_suggestions()["ok"]


def test_requested_large_size_wins_and_is_not_overwritten():
    b = _board_with(3)                                  # c1 región, c2 evolución, c3 reparto
    b.set_size("c3", "l")                               # el modelo agranda el reparto (último en el orden)
    places = b.places()
    assert places["c3"][2:] == (3, 2)                   # ocupa media pantalla a doble alto
    assert b.get("c3").size == "l"                      # el reparto no modifica el tamaño pedido
    b.set_size("c1", "l")                               # ahora se pide grande otro: el último pedido gana
    p2 = b.places()
    assert p2["c1"][2:] == (3, 2) and b.get("c3").size == "l" and len(_cells(p2)) == 12


def test_agg_titles_are_in_spanish():
    from data_board.agent import queries_to_charts
    ds = load_dataset(EX / "ventas.csv")
    charts, _ = queries_to_charts([{"op": "agg", "by": "producto", "col": "importe", "agg": "mean"}], ds)
    assert charts[0]["title"] == "Media de importe por producto"


def test_missing_data_forces_analysis_and_reaches_the_answer(fake):
    ds = load_dataset(EX / "ventas.csv")
    f = fake([{"missing": "no hay columna de coste de producción", "charts": [], "analyze": False}, "No puedo calcular el margen: falta el coste."])
    agent = ChartAgent(client(f))
    reply = agent.ask("producto con más margen por unidad", ds, [], None, [])
    assert reply.analyze and "coste" in reply.missing
    agent.analyze("producto con más margen por unidad", ds, reply)
    assert "MISSING: no hay columna de coste" in f.requests[-1]["messages"][-1]["content"]


def test_same_information_charts_are_not_duplicated(fake):
    ds = load_dataset(EX / "ventas.csv")
    a = {"type": "bar", "title": "Importe medio por producto", "x": "producto", "y": "importe", "agg": "mean"}
    b = {"type": "bar", "title": "mean de importe por producto", "x": "producto", "y": "importe", "agg": "mean",
         "sort": "-y", "limit": 5}                                            # mismo contenido, distinto orden/límite/título
    c = {"type": "bar", "title": "Importe total por producto", "x": "producto", "y": "importe", "agg": "sum"}
    f = fake([{"charts": [a, b, c], "analyze": False}])
    reply = ChartAgent(client(f)).ask("productos", ds, [], None, [])
    assert [s.title for s, _ in reply.charts] == ["Importe medio por producto", "Importe total por producto"]


def test_dashboard_does_not_repeat_chart_already_on_board():
    from data_board.dashboard import DashboardApi
    api = DashboardApi(Settings(), mock=True, dataset_path=str(EX / "ventas.csv"))
    n = len(api.send("barras por región")["board"]["charts"]); api.answer()
    r = api.send("barras por región")
    assert len(r["board"]["charts"]) == n and any("ya estaba" in x for x in r["notes"])


def test_history_export_and_load_validates_and_trims(fake):
    from data_board.agent import HISTORY_CHARS
    agent = ChartAgent(client(fake([])))
    turn = [{"role": "user", "content": "[PLAN] q"}, {"role": "assistant", "content": "x" * 3000}]
    agent.load_history(turn * 20 + [{"role": "system", "content": "x"}, "basura", {"role": "user", "content": 5}])
    h = agent.export_history()
    assert 0 < sum(len(m["content"]) for m in h) <= HISTORY_CHARS // 2 and h[0]["content"].startswith("[PLAN]")
    n = len(h)
    h.clear()
    assert len(agent.export_history()) == n                      # es una copia


def test_calculated_column_is_used_in_the_same_turn_and_survives_reopening(tmp_path, fake):
    f = fake([{"columns": [{"name": "precio medio", "formula": "importe / unidades"}],
               "charts": [{**BAR, "y": "precio medio", "agg": "mean"}], "answer": False}, "Listo."])
    from data_board.dashboard import DashboardApi
    from data_board.settings import Settings
    api = DashboardApi(Settings(), mock=True, dataset_path=str(EX / "ventas.csv"), home=tmp_path)
    api._ws.agent.llm = client(f)
    r = api.send("precio medio por región")
    assert r["ok"] and len(r["new"]) == 1 and r["dataset"]["columns"][-1]["name"] == "precio medio"
    assert "precio medio" in r["notes"][0] and api.answer()["ok"]
    system = [q["messages"][0]["content"] for q in f.requests]
    assert len(set(system)) == 1                                  # the cached system message does not change
    again = DashboardApi(Settings(), mock=True, dataset_path=None, home=tmp_path)
    assert again._ws.dataset.df["precio medio"].equals(api._ws.dataset.df["precio medio"]) and len(again._board.charts) == 1


def test_wrong_formula_goes_back_to_the_model_and_the_plan_is_redone_whole(fake):
    f = fake([{"columns": [{"name": "m", "formula": "importe / unidade"}], "stats": [{"goal": "normality", "cols": ["m"]}], "answer": True},
              {"columns": [{"name": "m", "formula": "importe / unidades"}], "stats": [{"goal": "normality", "cols": ["m"]}], "answer": True}])
    reply = ChartAgent(client(f)).ask("is the mean price normal?", load_dataset(EX / "ventas.csv"), [])
    assert "unidades" in f.requests[1]["messages"][-1]["content"]
    assert reply.attempts == 2 and reply.results[0].estado == "ok" and reply.columns[0]["formula"] == "importe / unidades"


def test_words_about_an_earlier_result_are_the_answer_and_invented_figures_are_not(fake):
    f = fake([{"stats": [{"goal": "normality", "cols": ["importe"]}], "answer": True}, "It is not normal.",
              "It means most values are low and a few are very high.",
              "It means that 87654 rows are odd, so do not trust it.", {"queries": [{"op": "describe", "col": "importe"}], "answer": True}])
    agent, ds = ChartAgent(client(f)), load_dataset(EX / "ventas.csv")
    agent.analyze("is importe normal?", ds, agent.ask("is importe normal?", ds, []))
    r = agent.ask("what does that mean?", ds, [])
    assert r.direct and not r.analyze and not r.brief and r.message.startswith("It means most")
    r = agent.ask("and should I trust it?", ds, [])
    assert not r.direct and r.attempts == 2 and r.queries


def test_calc_query_gives_one_figure(fake):
    ds = load_dataset(EX / "ventas.csv")
    f = fake([{"queries": [{"op": "calc", "name": "share", "formula": 'sum_if(importe, region = "Norte") / sum(importe) * 100'}], "answer": True}])
    reply = ChartAgent(client(f)).ask("what share is Norte?", ds, [])
    import polars as pl
    v = ds.df.filter(pl.col("region") == "Norte")["importe"].sum() / ds.df["importe"].sum() * 100
    assert reply.tables[0].startswith(f"## QUERY calc share = {v:.4g}")


def test_each_call_extends_the_previous_one_word_for_word(fake):
    """The server only reuses its cache for an identical start: history goes out exactly as it was sent before."""
    f = fake([{"charts": [BAR], "answer": True}, "The Centro region leads.", {"charts": [], "answer": True}])
    agent, ds = ChartAgent(client(f)), load_dataset(EX / "ventas.csv")
    plan = agent.ask("which region leads?", ds, [])
    agent.analyze("which region leads?", ds, plan)
    agent.ask("why?", ds, [])
    sent = [r["messages"] for r in f.requests]
    assert sent[1][:2] == sent[0] and sent[2][:len(sent[1])] == sent[1]


def test_brief_reply_is_written_by_the_model_with_local_fallback(fake):
    ds = load_dataset(EX / "ventas.csv")
    f = fake([{"charts": [BAR], "analyze": False}, "Aquí tienes cómo se reparte el importe por región."])
    agent = ChartAgent(client(f))
    reply = agent.ask("muéstrame el importe por región", ds, [], None, [])
    assert reply.brief and not reply.analyze and reply.message.startswith("Listo")   # respaldo local
    out = agent.analyze("muéstrame el importe por región", ds, reply)
    assert out.message == "Aquí tienes cómo se reparte el importe por región."
    assert "[SAY]" in f.requests[-1]["messages"][-1]["content"] and "Importe por región" in f.requests[-1]["messages"][-1]["content"]


def test_brief_reply_falls_back_to_local_message_when_model_fails(fake):
    ds = load_dataset(EX / "ventas.csv")
    f = fake([{"charts": [BAR], "analyze": False}])
    agent = ChartAgent(client(f))
    reply = agent.ask("muéstrame el importe por región", ds, [], None, [])
    f.close()                                                       # el servidor cae
    assert agent.analyze("x", ds, reply).message.startswith("Listo")


def test_questions_and_missing_data_are_not_brief(fake):
    ds = load_dataset(EX / "ventas.csv")
    f = fake([{"charts": [BAR], "analyze": True}])
    assert not ChartAgent(client(f)).ask("¿cuál es la región con más importe?", ds, [], None, []).brief


def _csv_with_nulls(tmp_path):
    p = tmp_path / "stock.csv"
    p.write_text("producto,precio,stock\nMesa,10,5\nLámpara,5,\nSofá,300,2\nSilla,40,\nMesa,10,3\nSofá,300,1\n", encoding="utf-8")
    return p


def test_nulls_per_column_are_drawn_from_the_profile_not_a_data_column(fake, tmp_path):
    ds = load_dataset(_csv_with_nulls(tmp_path))
    wrong = {"type": "bar", "title": "Nulos por columna", "x": "producto", "agg": "count"}   # lo que hizo Qwen
    f = fake([{"charts": [wrong], "queries": [{"op": "missing"}], "analyze": True}])
    reply = ChartAgent(client(f)).ask("dame el número de nulos por columna", ds, [], None, [])
    assert [s.title for s, _ in reply.charts] == ["Nulos por columna"]          # el equivocado se sustituye
    spec = reply.charts[0][0]
    assert spec.view == "nulos" and spec.encoding.x == "columna"
    opt = reply.charts[0][1]["option"]
    assert set(opt["xAxis"]["data"]) == {"producto", "precio", "stock"}          # una barra por columna del dataset
    assert max(opt["series"][0]["data"]) == 2 and any("stock | 2" in t for t in reply.tables)   # y el texto sigue ahí


def test_nulls_chart_also_when_the_user_asks_to_draw_it(fake, tmp_path):
    ds = load_dataset(_csv_with_nulls(tmp_path))
    f = fake([{"charts": [], "analyze": False}])                                  # el modelo no hace nada
    reply = ChartAgent(client(f)).ask("muéstrame los nulos de cada columna", ds, [], None, [])
    assert [s.view for s, _ in reply.charts] == ["nulos"] and reply.analyze


def test_no_nulls_chart_when_nothing_is_missing(fake):
    ds = load_dataset(EX / "ventas.csv")
    if ds.df.null_count().sum_horizontal().item():
        pytest.skip("el CSV de ejemplo tiene nulos")
    f = fake([{"charts": [], "queries": [{"op": "missing"}], "analyze": True}])
    reply = ChartAgent(client(f)).ask("¿hay nulos?", ds, [], None, [])
    assert reply.charts == []


def test_distinct_values_per_column_view(fake, tmp_path):
    ds = load_dataset(_csv_with_nulls(tmp_path))
    f = fake([{"charts": [], "queries": [{"op": "unique"}], "analyze": True}])
    reply = ChartAgent(client(f)).ask("valores distintos por columna", ds, [], None, [])
    opt = reply.charts[0][1]["option"]
    assert dict(zip(opt["xAxis"]["data"], opt["series"][0]["data"]))["precio"] == 4


def test_a_second_look_stops_a_similar_column_from_answering(fake):
    plan = {"columns": [{"name": "pollen", "formula": "unidades / importe"}], "answer": True}
    ds = load_dataset(EX / "ventas.csv")
    f = fake([plan, {"data_hold_it": False, "not_in_data": "No hay datos de polen."}])
    reply = ChartAgent(client(f)).ask("kg de polen por cuadro", ds, [])
    assert reply.missing == "No hay datos de polen." and not reply.columns and reply.dataset is None and reply.analyze
    f = fake([plan])                                    # both columns are named: nothing to look at twice
    reply = ChartAgent(client(f)).ask("divide unidades entre importe", ds, [])
    assert len(f.requests) == 1 and reply.columns and not reply.missing


def test_unescaped_quotes_inside_a_formula_are_mended():
    from data_board.llm import extract_json
    bad = '{"columns":[{"name":"kg","formula":"sum_if([Miel (kg)], a = "Sierra Alta") / sum_if(b, a = \\"Sur\\")"}],"answer":true}'
    assert extract_json(bad)["columns"][0]["formula"] == 'sum_if([Miel (kg)], a = "Sierra Alta") / sum_if(b, a = "Sur")'


def _provincias(tmp_path, n):
    rows = ["prv,precio"] + [f"Provincia {i:02d},{1000 + 10 * i}" for i in range(n) for _ in range(2)]
    p = tmp_path / f"prov{n}.csv"
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return load_dataset(p)


def test_bars_show_30_and_carry_the_rest_for_show_all(tmp_path):
    """52 provincias: se cortaba a 30 sin decirlo (faltaba Murcia). Decisión de jorge: 30 por defecto, el gráfico
    dice cuántas faltan y un botón las muestra todas, finas y sin nombres en el eje (chart.js)."""
    from data_board.template import AUTO_LIMIT
    ds = _provincias(tmp_path, 52)
    spec, payload, _ = ChartAgent._build({"type": "bar", "title": "t", "x": "prv", "y": "precio", "agg": "mean", "sort": "-y",
                                          "horizontal": True}, ds)
    assert AUTO_LIMIT == 30 and len(payload["option"]["yAxis"]["data"]) == 30
    todas = payload["todas"]
    assert len(todas["cats"]) == 52 and len(todas["series"][0]) == 52 and todas["cats"][0] == "Provincia 51"
    assert todas["mas"] == "30 de 52 · Ver todas" and todas["menos"] == "52 de 52 · Ver solo 30"
    assert payload["recorte"] == "30 de 52 valores de prv: los de mayor valor" and not spec.subtitle


def test_all_categories_are_capped(tmp_path):
    ds = _provincias(tmp_path, 320)
    _, payload, _ = ChartAgent._build({"type": "bar", "title": "t", "x": "prv", "y": "precio", "agg": "mean", "sort": "-y"}, ds)
    assert len(payload["todas"]["cats"]) == 300 and payload["todas"]["mas"] == "30 de 320 · Ver las 300 mayores"


def test_few_categories_have_no_button(tmp_path):
    _, payload, _ = ChartAgent._build({"type": "bar", "title": "t", "x": "prv", "y": "precio", "agg": "mean"}, _provincias(tmp_path, 25))
    assert "todas" not in payload and "recorte" not in payload


def test_a_cut_is_said_in_the_reply(tmp_path, fake):
    ds = _provincias(tmp_path, 52)
    f = fake([{"charts": [{"type": "bar", "title": "Precio por provincia", "x": "prv", "y": "precio", "agg": "mean", "sort": "-y",
                           "horizontal": True}], "message": "Gráfico del precio de cada provincia.", "answer": False}])
    r = ChartAgent(client(f)).ask("precio medio por provincia", ds)
    assert "se ven 30 de 52 valores de prv" in r.message and "botón" in r.message


def test_an_asked_top_is_not_repeated_in_the_reply(tmp_path, fake):
    ds = _provincias(tmp_path, 52)
    f = fake([{"charts": [{"type": "bar", "title": "Las 10 más caras", "x": "prv", "y": "precio", "agg": "mean", "sort": "-y",
                           "limit": 10}], "message": "Las 10 provincias más caras.", "answer": False}])
    r = ChartAgent(client(f)).ask("las 10 provincias más caras", ds)
    assert r.charts[0][1]["todas"]["mas"] == "10 de 52 · Ver todas" and r.message == "Las 10 provincias más caras."
