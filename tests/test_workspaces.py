"""Varios CSV abiertos (espacios de trabajo), vista «Datos», menú de tarjeta, nueva conversación y arrastrar."""

import json
from pathlib import Path

from data_board.dashboard import DashboardApi
from data_board.llm import LLMResult
from data_board.settings import Settings

EX = Path(__file__).resolve().parent.parent / "examples" / "data"
DIRTY = "zona,ventas\nNorte,10\nnorte ,12\nSur,7\nSur,7\n"


def _api(home, path=None):
    return DashboardApi(Settings(), mock=True, dataset_path=str(path) if path else None, home=home)


def _turn(api, text, chart_id=None):
    r = api.send(text, chart_id)
    assert r["ok"], r
    if r["analyze"]:
        assert api.answer()["ok"]
    return r


def test_each_csv_keeps_its_own_charts_and_chat(tmp_path):
    api = _api(tmp_path)
    a = api.open_dataset(str(EX / "ventas.csv"))
    assert a["ok"] and not a["reopened"] and a["dataset"]["name"] == "ventas.csv"
    _turn(api, "una tarta")
    b = api.open_dataset(str(EX / "liga.csv"))
    assert b["ok"] and b["active"] != a["active"] and b["board"]["charts"] == [] and b["chat"] == []
    assert [w["name"] for w in b["workspaces"]] == ["ventas.csv", "liga.csv"]
    back = api.switch_workspace(a["active"])
    assert back["dataset"]["name"] == "ventas.csv" and len(back["board"]["charts"]) == 1
    assert [m["role"] for m in back["chat"]] == ["user", "assistant"] and back["chat"][0]["text"] == "una tarta"
    assert set(back["payloads"]) == {c["id"] for c in back["board"]["charts"]}
    # abrir otra vez el mismo fichero no duplica: vuelve a su espacio
    again = api.open_dataset(str(EX / "ventas.csv"))
    assert again["reopened"] and len(again["workspaces"]) == 2


def test_the_app_works_on_a_copy_inside_the_workspace(tmp_path):
    src = tmp_path / "d.csv"
    src.write_text(DIRTY, encoding="utf-8")
    api = _api(tmp_path / "home", src)
    ds_path = Path(api._dataset.source.path)
    assert ds_path != src and ds_path.is_relative_to(tmp_path / "home" / "workspaces")
    res = api.clean_dataset()
    assert res["changed"] and res["entry"]["kind"] == "clean" and Path(res["copy"]).parent == ds_path.parent
    assert src.read_text(encoding="utf-8") == DIRTY and not (tmp_path / "d.limpio.csv").exists()
    assert api.get_state()["dataset"]["cleaned"] is True


def test_everything_survives_a_restart(tmp_path):
    api = _api(tmp_path, EX / "ventas.csv")
    _turn(api, "¿cuál es la región con más unidades?")
    api.set_layout("tabs")
    api.open_dataset(str(EX / "liga.csv"))
    first = api.list_workspaces()["open"][0]["id"]
    api.switch_workspace(first)
    before = api.get_state()
    hist = api._ws.agent._history

    api2 = _api(tmp_path)
    after = api2.get_state()
    assert after["active"] == before["active"] and [w["id"] for w in after["workspaces"]] == [w["id"] for w in before["workspaces"]]
    assert after["board"] == before["board"] and after["board"]["layout"] == "tabs"
    assert after["payloads"] == before["payloads"]  # se recalculan con los datos
    assert after["chat"] == before["chat"] and [m["kind"] for m in after["chat"]] == ["message", "plan", "analysis"]
    assert api2._ws.agent._history == hist  # el modelo recuerda la conversación


def test_close_keeps_it_in_recent_and_delete_erases_it(tmp_path):
    api = _api(tmp_path, EX / "ventas.csv")
    _turn(api, "una tarta")
    ventas = api.get_state()["active"]
    api.open_dataset(str(EX / "liga.csv"))
    liga = api.get_state()["active"]
    api.open_dataset(str(EX / "gastos_hogar.csv"))
    api.switch_workspace(liga)
    st = api.close_workspace(liga)  # el activo: pasa al de la derecha
    assert st["ok"] and st["dataset"]["name"] == "gastos_hogar.csv"
    st = api.close_workspace(ventas)
    assert [w["name"] for w in st["workspaces"]] == ["gastos_hogar.csv"]
    recent = api.list_workspaces()["recent"]
    assert {r["name"] for r in recent} == {"ventas.csv", "liga.csv"}
    re = api.open_dataset(str(EX / "ventas.csv"))  # mismo fichero sin cambios: recupera su chat y gráficos
    assert re["reopened"] and re["active"] == ventas and len(re["board"]["charts"]) == 1 and len(re["chat"]) == 2
    api.delete_workspace(ventas)
    assert not (tmp_path / "workspaces" / ventas).exists()
    assert ventas not in [w["id"] for w in api.list_workspaces()["open"] + api.list_workspaces()["recent"]]
    st = api.close_workspace(api.get_state()["active"])
    assert st["active"] is None and st["dataset"] is None and st["workspaces"] == []


def test_a_changed_file_gets_a_new_copy(tmp_path):
    src = tmp_path / "d.csv"
    src.write_text("a,b\n1,2\n", encoding="utf-8")
    api = _api(tmp_path / "home", src)
    first = api.get_state()["active"]
    src.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
    r = api.open_dataset(str(src))
    assert not r["reopened"] and r["active"] != first and r["dataset"]["rows"] == 2


def test_bad_file_leaves_the_bar_untouched(tmp_path):
    api = _api(tmp_path, EX / "ventas.csv")
    r = api.open_dataset(str(tmp_path / "no_existe.csv"))
    assert not r["ok"] and api.get_state()["dataset"]["name"] == "ventas.csv"
    assert len(api.list_workspaces()["open"]) == 1


def test_move_workspace_reorders_the_bar(tmp_path):
    api = _api(tmp_path, EX / "ventas.csv")
    api.open_dataset(str(EX / "liga.csv"))
    liga = api.get_state()["active"]
    r = api.move_workspace(liga, 1)
    assert [w["name"] for w in r["workspaces"]] == ["liga.csv", "ventas.csv"]
    assert [w["name"] for w in _api(tmp_path).get_state()["workspaces"]] == ["liga.csv", "ventas.csv"]


# ------------------------------------------------------------------ vista «Datos»
def test_data_view_pages_sorts_and_searches(tmp_path):
    api = _api(tmp_path, EX / "liga.csv")
    full = api._dataset.df
    r = api.get_rows(0, 5)
    assert r["ok"] and len(r["rows"]) == 5 and r["total"] == full.height == r["n_rows"]
    assert [c["name"] for c in r["columns"]] == full.columns and r["row_numbers"] == [1, 2, 3, 4, 5]
    num = next(c["name"] for c in r["columns"] if c["kind"] == "numeric")
    s = api.get_rows(0, 3, sort=num, desc=True)
    vals = [row[full.columns.index(num)] for row in s["rows"]]
    assert vals == sorted(vals, reverse=True) and vals[0] == full[num].max()
    txt = str(full.row(4)[0])
    f = api.get_rows(0, 50, search=txt[1:].upper())
    assert f["total"] >= 1 and 5 in f["row_numbers"]
    assert api.get_rows(10_000, 10)["rows"] == []
    assert len(api.get_rows(0, 10_000)["rows"]) == min(full.height, 1000)
    json.dumps(api.get_rows(0, 1000))  # todo serializable


def test_data_view_can_show_the_original_before_cleaning(tmp_path):
    src = tmp_path / "d.csv"
    src.write_text(DIRTY, encoding="utf-8")
    api = _api(tmp_path / "home", src)
    api.clean_dataset()
    clean, orig = api.get_rows(), api.get_rows(original=True)
    assert clean["cleaned"] and not clean["original"] and orig["original"]
    assert orig["n_rows"] == 4 and clean["n_rows"] < orig["n_rows"]  # el duplicado ya no está en la limpia


def test_data_layout_stays_when_a_new_chart_arrives(tmp_path):
    # jorge: viendo la tabla no se salta a los gráficos; el nuevo va al tablero y la app avisa con un punto azul
    api = _api(tmp_path, EX / "ventas.csv")
    assert api.set_layout("data")["board"]["layout"] == "data"
    r = _turn(api, "una tarta")
    assert r["board"]["layout"] == "data" and len(r["new"]) == 1
    assert api.set_layout("nada")["board"]["layout"] == "data"  # se ignora


# ------------------------------------------------------------------ menú de la tarjeta
def test_chart_menu_data_and_spec(tmp_path):
    api = _api(tmp_path, EX / "ventas.csv")
    cid = _turn(api, "una tarta")["new"][0]["id"]
    d = api.get_chart_data(cid)
    assert d["ok"] and d["rows"] and len(d["columns"]) >= 2 and d["total"] == len(d["rows"]) and not d["truncated"]
    s = api.get_chart_spec(cid)
    assert s["ok"] and s["spec"]["type"] and json.loads(s["json"]) == s["spec"]
    assert not api.get_chart_data("c99")["ok"] and not api.get_chart_spec("c99")["ok"]
    assert api.set_size(cid, "w")["board"]["charts"][0]["size"] == "w"


def test_copy_image_rejects_what_is_not_a_png(tmp_path):
    api = _api(tmp_path)
    assert api.copy_image("data:image/png;base64,aG9sYQ==")["error"]["title"] == "Imagen no válida"


# ------------------------------------------------------------------ preguntar sobre un gráfico
def test_asking_about_a_chart_sends_its_data_to_the_analysis(tmp_path):
    api = _api(tmp_path, EX / "ventas.csv")
    chart = _turn(api, "una tarta")["new"][0]
    r = api.send("¿qué destaca aquí?", chart["id"])
    assert r["ok"] and r["analyze"] and r["user"]["chart"] == {"id": chart["id"], "title": chart["title"]}
    ws, text, plan = api._pending
    assert text == "¿qué destaca aquí?" and plan.tables[0].startswith(f"## CHART {chart['title']}")
    assert chart["id"] in ws.agent._history[-2]["content"]  # el modelo supo de qué gráfico se hablaba
    assert api.answer()["ok"]
    assert api.send("hola", "c99")["error"]["title"] == "No encontrado"


# ------------------------------------------------------------------ nueva conversación
def test_new_conversation_forgets_clears_board_and_archives(tmp_path):
    api = _api(tmp_path, EX / "ventas.csv")
    _turn(api, "una tarta")
    ws_id = api.get_state()["active"]
    r = api.new_conversation()
    assert r["ok"] and r["chat"] == [] and api._ws.agent._history == []
    assert r["board"]["charts"] == [] and r["kept"] == 0      # clean board: old charts answer nothing new
    st = api.get_state()
    assert st["chat"] == [] and st["board"]["charts"] == []
    assert len(list((tmp_path / "workspaces" / ws_id / "chats").glob("*.json"))) == 1
    assert _api(tmp_path).get_state()["chat"] == []
    assert _api(tmp_path).get_state()["board"]["charts"] == []   # also after reopening


def test_new_conversation_keeps_pinned_charts(tmp_path):
    api = _api(tmp_path, EX / "ventas.csv")
    _turn(api, "una tarta")
    _turn(api, "un histograma del precio")
    ids = [c["id"] for c in api.get_state()["board"]["charts"]]
    assert len(ids) >= 2
    api.set_pinned(ids[0], True)
    r = api.new_conversation()
    assert [c["id"] for c in r["board"]["charts"]] == [ids[0]] and r["kept"] == 1


# ------------------------------------------------------------------ gráficos de preguntas anteriores
def _plans(api, *plans):
    """The model answers these plans, one per request, and keeps the BOARD it was given each time."""
    boards, plans = [], list(plans)

    def chat(messages, schema=None, context=None, on_text=None, on_first=None):
        if (context or {}).get("kind") != "plan":
            return LLMResult("Listo.", 0, 0, 0, 0, 0, 0, 0)
        boards.append(messages[-1]["content"])
        return LLMResult(json.dumps(plans.pop(0)), 0, 0, 0, 0, 0, 0, 0)

    api._ws.agent.llm.chat = chat
    return boards


PIE = {"type": "pie", "title": "Reparto", "x": "region", "y": "importe", "agg": "sum"}
HIST = {"type": "histogram", "title": "Precios", "x": "importe"}
BARS = {"type": "bar", "title": "Unidades por región", "x": "region", "y": "unidades", "agg": "sum"}


def test_board_says_which_request_each_chart_was_drawn_for(tmp_path):
    api = _api(tmp_path, EX / "ventas.csv")
    boards = _plans(api, {"charts": [PIE], "answer": False}, {"charts": [PIE], "answer": False}, {"charts": [HIST], "answer": False})
    _turn(api, "reparto por\n región " + "muy largo " * 30)
    _turn(api, "¿quién vende más?")                               # the chart on screen answers this one too
    hint = "These charts are from earlier requests"
    assert hint not in boards[0] and hint in boards[1]            # only when there is something on the board
    assert 'drawn for "reparto por región muy largo' in boards[1] and boards[1].count("muy largo") < 12
    _turn(api, "añade un histograma del importe")
    assert hint not in boards[2]                                  # asked to add: no reminder to remove
    again = _api(tmp_path)                                        # and it is kept after reopening
    assert again._board.summary() == api._board.summary() and 'drawn for "¿quién vende más?"' in again._board.summary()[0]


def test_model_removes_charts_of_the_previous_question_but_never_a_pinned_one(tmp_path):
    api = _api(tmp_path, EX / "ventas.csv")
    gone = [{"op": "remove", "id": "c1"}, {"op": "remove", "id": "c2"}]
    _plans(api, {"charts": [PIE, HIST], "answer": False}, {"charts": [BARS], "actions": gone, "answer": True})
    _turn(api, "reparto y precios")
    api.set_pinned("c1", True)
    r = _turn(api, "¿qué región vende más unidades?")
    assert [c["id"] for c in r["board"]["charts"]] == ["c1", "c3"]
    assert "«Precios»: quitado." in r["notes"] and any("«Reparto» está fijado" in n for n in r["notes"])
    assert r["board"]["charts"][1]["size"] == "l"                 # the answer still stands out, removing is not arranging


# ------------------------------------------------------------------ arrastrar
def test_drop_notifies_the_page_with_real_paths(tmp_path):
    api = _api(tmp_path)
    sent = []

    class W:
        def evaluate_js(self, js):
            sent.append(js)

    api._window = W()
    api._on_drop({"dataTransfer": {"files": [{"name": "a.csv", "pywebviewFullPath": "/x/a.csv"},
                                             {"name": "b.pdf", "pywebviewFullPath": "/x/b.pdf"}, {"name": "c.csv"}]}})
    assert len(sent) == 1 and "databoard:drop" in sent[0]
    detail = json.loads(sent[0].split("detail: ", 1)[1].rsplit("}))", 1)[0])
    assert detail == {"paths": ["/x/a.csv"], "rejected": ["b.pdf"]}


# ------------------------------------------------------------------ tamaño pedido: el tablero siempre lleno
def test_requested_size_is_kept_and_board_has_no_free_cells():
    from data_board.board import Board
    from data_board.spec import ChartSpec
    spec = ChartSpec.model_validate({"version": 1, "type": "bar", "title": "t", "source": {"path": "x.csv"},
                                     "encoding": {"x": "a", "y": ["b"]}})
    b = Board()
    b.add(spec, {})
    b.add(spec, {})
    assert b.state()["free"] == []                       # automático: rellena todo
    b.set_size("c1", "t")                                # encoger a 2×2: el otro crece (nunca queda hueco)
    st = b.state()
    places = {c["id"]: c["place"] for c in st["charts"]}
    assert places["c1"] == (0, 0, 2, 2) and places["c2"] == (2, 0, 4, 2)
    assert st["free"] == []
    b.set_layout("tabs")
    assert b.state()["free"] == []


# ------------------------------------------------------------------ parar
def _bg(fn, *a):
    import threading
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", fn(*a)))
    t.start()
    return t, out


def test_cancel_during_plan_and_during_analysis(tmp_path):
    import time
    api = _api(tmp_path, EX / "ventas.csv")
    assert api.cancel() == {"ok": True, "cancelled": False}   # nada en marcha
    t, out = _bg(api.send, "una tarta")
    time.sleep(0.2)
    assert api.cancel()["cancelled"]
    t.join(3)
    r = out["r"]
    assert r["cancelled"] and not r["ok"] and r["entry"]["cancelled"] and api.get_state()["board"]["charts"] == []
    assert not api.next_suggestions()["ok"]                    # tras parar no se piden propuestas
    # el siguiente mensaje funciona con normalidad
    r = api.send("¿cuál es la región con más unidades?")
    assert r["ok"] and r["analyze"]
    t, out = _bg(api.answer)
    while not api.get_progress()["partial"]:
        time.sleep(0.02)
    api.cancel()
    t.join(3)
    a = out["r"]
    assert a["cancelled"] and a["message"] and a["entry"]["kind"] == "analysis" and a["entry"]["cancelled"]
    assert api.get_chat()["chat"][-1]["text"] == a["message"]
    assert api.send("una tarta")["ok"]


def test_cancel_cuts_the_real_http_stream():
    import threading
    import time
    from data_board.llm import LLMCancelled, LLMClient
    from fake_llm import FakeLLM
    f = FakeLLM(["x" * 200], prefill_s=3.0)
    try:
        c = LLMClient(Settings(base_url=f.url, model="qwen-fake:35b"))
        threading.Timer(0.3, c.abort).start()
        t0 = time.perf_counter()
        try:
            c.chat([{"role": "user", "content": "hola"}])
            raise AssertionError("no se canceló")
        except LLMCancelled:
            pass
        assert time.perf_counter() - t0 < 2.0
    finally:
        f.close()


# ------------------------------------------------------------------ guardar
def test_save_writes_the_working_copy_where_the_user_says(tmp_path):
    src = tmp_path / "d.csv"
    src.write_text(DIRTY, encoding="utf-8")
    api = _api(tmp_path / "home", src)
    assert api.save_dataset() == {"ok": False, "cancelled": True}  # sin ventana
    r = api._save_dataset_to(tmp_path / "igual.csv")
    assert r["ok"] and (tmp_path / "igual.csv").read_text(encoding="utf-8") == DIRTY  # sin limpiar: tal cual
    api.clean_dataset()
    r = api._save_dataset_to(tmp_path / "limpio.csv")
    from data_board.profile import load_dataset
    assert r["ok"] and load_dataset(tmp_path / "limpio.csv").n_rows == api._dataset.n_rows
    assert api._save_dataset_to(tmp_path / "t.tsv")["ok"] and "\t" in (tmp_path / "t.tsv").read_text().splitlines()[0]
    assert src.read_text(encoding="utf-8") == DIRTY


def test_save_dialog_defaults_to_clean_name_next_to_original(tmp_path):
    src = tmp_path / "d.csv"
    src.write_text(DIRTY, encoding="utf-8")
    api = _api(tmp_path / "home", src)
    calls = []

    class W:
        def create_file_dialog(self, kind, **kw):
            calls.append(kw)
            return str(tmp_path / "elegido.csv")

        def evaluate_js(self, js):
            calls.append(js)

    api._window = W()
    r = api.save_dataset()
    assert r["ok"] and r["path"].endswith("elegido.csv")
    assert calls[0] == {"directory": str(tmp_path), "save_filename": "d.limpio.csv"}
    api._menu("save")
    assert "databoard:menu" in calls[-1] and '"save"' in calls[-1]
