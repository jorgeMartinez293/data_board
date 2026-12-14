"""Ventana del tablero: chat con el modelo + varios gráficos a la vez, con varios CSV abiertos.

``DashboardApi`` es el objeto que pywebview expone a JavaScript
(``window.pywebview.api.<método>``). Cada método público es una "llamada
remota" desde la página; los que empiezan por ``_`` son internos y no se
exponen. pywebview ejecuta cada llamada en su propio hilo, así que un
``send`` que tarda segundos (el LLM) no congela la ventana.

Cada CSV abierto es un *espacio de trabajo* (ver ``workspaces.py``): una copia interna del fichero, su tablero, su
chat y el historial del agente, guardados en disco. La barra superior cambia entre ellos; todos los métodos de
gráficos/chat actúan sobre el espacio ACTIVO.

Un mensaje del usuario son hasta DOS llamadas desde JS, para que el gráfico se vea
antes de que termine el análisis:

    send(texto, chart_id?) -> [PLAN]     gráficos nuevos (+ si hay que analizar)
    answer()               -> [ANALISIS] la respuesta con datos, en streaming

Mientras tanto JS pregunta cada ~200 ms a ``get_progress()`` qué está haciendo el agente
(leer el CSV, crear un gráfico, analizar...) para mostrar el orbe y la frase correspondientes.
"""

from __future__ import annotations

import base64
import shutil
import datetime as dt
import json
import math
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from . import avance
from .agent import AgentReply, ChartAgent, table_digest
from .board import LAYOUTS, MAX_ON_BOARD, SIZES, Board
from .builder import build_payload
from .formulas import FormulaError, FormulaOp
from .cambios import ROW as ROW_COL, Cambios, Registro, page_marks
from .cleaning import apply_fixes, is_copy, propose_fixes, write_copy
from .data import DataError, prepare
from .historial import Historial
from .modelos.enlace import remember
from .spec import chart_key
from .llm import LLMCancelled, LLMClient, LLMError
from .mock import MockLLM
from .pipeline import WEB_DIR
from .profile import Dataset, load_dataset, suggestions as static_suggestions
from .settings import Settings
from .workspaces import WorkspaceMeta, WorkspaceStore, fingerprint

DATA_TYPES = ("Datos (*.csv;*.tsv;*.txt;*.parquet)", "Todos los ficheros (*.*)")
DATA_SUFFIXES = {".csv", ".tsv", ".txt", ".parquet"}
MAX_ROWS_PAGE = 1000  # vista «Datos»: filas por petición como mucho
CHART_DATA_ROWS = 500  # «Ver datos del gráfico»

# Qué hace el agente -> frase y orbe (thinkingorbs.com). JS solo pinta lo que le llega.
PHASES: dict[str, dict[str, Any]] = {
    "read": {"label": "Leyendo el CSV", "orb": {"state": "searching"}},
    "wait": {"label": "Esperando al modelo", "orb": {"state": "waiting"}},
    "clean": {"label": "Revisando el CSV", "orb": {"state": "searching"}},  # mismo orbe que "leer el CSV"
    "suggest": {"label": "Preparando propuestas", "orb": {"state": "background", "variant": "spiral"}},
    "prefill": {"label": "Leyendo la petición", "orb": {"state": "idle"}},
    # «plan»: el modelo escribe su plan (gráficos, consultas, cambios en los datos...); aún no se sabe qué hará.
    # Los pasos concretos se anuncian después, solo si ocurren («columns», «build», «tests», «model»).
    "plan": {"label": "Decidiendo qué hacer", "orb": {"state": "working"}},
    "fix": {"label": "Corrigiendo la respuesta", "orb": {"state": "retrying"}},
    "columns": {"label": "Cambiando los datos", "orb": {"state": "working"}},
    "build": {"label": "Creando el gráfico", "orb": {"state": "working"}},
    "estudio_objetivo": {"label": "Preparando el estudio", "orb": {"state": "idle"}},
    "estudio_pasos": {"label": "Calculando los pasos del estudio", "orb": {"state": "compacting", "variant": "squeeze"}},
    "estudio_informe": {"label": "Escribiendo las conclusiones", "orb": {"state": "compacting", "variant": "squeeze"}},
    "analyze": {"label": "Analizando los datos", "orb": {"state": "compacting", "variant": "squeeze"}},
    "write": {"label": "Redactando la respuesta", "orb": {"state": "reasoning"}},
    "think": {"label": "Pensando", "orb": {"state": "reasoning", "variant": "twins"}},
    "tests": {"label": "Calculando los contrastes", "orb": {"state": "working", "variant": "gyro"}},
    "model": {"label": "Ajustando el modelo", "orb": {"state": "working", "variant": "gyro"}},
    "prune": {"label": "Eligiendo los 6 principales", "orb": {"state": "compacting", "variant": "fuse"}},
    "test": {"label": "Probando la conexión", "orb": {"state": "searching", "variant": "lighthouse"}},
}


# Steps that are real work (something was changed or drawn): shown even if they took a few milliseconds.
_DONE_STEPS = {"columns", "build"}


def _err(title: str, detail: str) -> dict:
    return {"ok": False, "error": {"title": title, "detail": detail}}


def _cell(v: Any) -> Any:
    """Valor de polars -> JSON (fechas en ISO, NaN/inf como null)."""
    if isinstance(v, float):
        return None if math.isnan(v) or math.isinf(v) else v
    if isinstance(v, (dt.date, dt.datetime, dt.time)):
        return v.isoformat()
    if isinstance(v, dt.timedelta):
        return v.total_seconds()
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, (list, dict, bytes)):
        return str(v)
    return v


def _table(df: pl.DataFrame) -> dict:
    return {"columns": df.columns, "rows": [[_cell(v) for v in row] for row in df.iter_rows()]}


# Historial del agente (contexto para el modelo). agent.py lo guarda en ``_history``; si algún día expone
# ``export_history``/``load_history`` se usan esas.
def _get_history(agent: ChartAgent) -> list[dict]:
    f = getattr(agent, "export_history", None)
    return list(f()) if callable(f) else list(getattr(agent, "_history", []))


def _set_history(agent: ChartAgent, history: list[dict]) -> None:
    f = getattr(agent, "load_history", None)
    if callable(f):
        f(history)
    else:
        agent._history = [m for m in history if isinstance(m, dict) and "role" in m and "content" in m][-12:]


@dataclass
class _Workspace:
    """Un CSV abierto, en memoria. El dataset (y los payloads del tablero) se cargan la primera vez que se activa."""

    meta: WorkspaceMeta
    agent: ChartAgent
    board: Board = field(default_factory=Board)
    dataset: Dataset | None = None
    original: Dataset | None = None  # el fichero tal cual llegó (para la vista «Datos» sin limpiar)
    chat: list[dict] = field(default_factory=list)
    lost: list[str] = field(default_factory=list)  # gráficos guardados que ya no se pudieron reconstruir
    historial: Historial = field(default_factory=Historial)  # pila de gráficos del modo «pestañas»
    loaded: bool = False
    cambios: Cambios | None = None   # qué cambió la limpieza (vista «Datos»); se lee al pedirlo
    cambios_leidos: bool = False

    @property
    def id(self) -> str:
        return self.meta.id


class DashboardApi:
    def __init__(self, settings: Settings | None = None, mock: bool = False, dataset_path: str | None = None,
                 home: Path | None = None):
        self._settings = settings or Settings.load()
        self._mock = mock
        self._store = WorkspaceStore(home)
        self._open: dict[str, _Workspace] = {}  # en el orden de la barra
        self._active: str | None = None
        self._window = None
        self._llm_lock = threading.Lock()  # el servidor atiende de uno en uno: hacemos cola nosotros
        self._io_lock = threading.RLock()  # abrir/cerrar/guardar espacios
        self._sending = False
        self._phase: str | None = None
        self._partial = ""
        self._pasos: list[dict] | None = None   # steps of the current turn (what was done and how long it took)
        self._pending: tuple[_Workspace, str, AgentReply] | None = None  # plan a la espera de su [ANALISIS]
        self._cancel = threading.Event()  # «parar»: lo comparte el cliente LLM (corta la petición en curso)
        self._rebuild_llm()
        avance.fijar(self._avance)
        self._restore()
        if dataset_path:
            self._open_path(dataset_path)

    # ----------------------------------------------------------- internos
    def _rebuild_llm(self) -> None:
        self._llm = MockLLM() if self._mock else LLMClient(self._settings)
        self._llm.cancel_event = self._cancel
        for ws in getattr(self, "_open", {}).values():  # mismo historial, cliente nuevo
            ws.agent.llm = self._llm
            ws.agent.max_retries = self._settings.max_retries

    def _new_agent(self) -> ChartAgent:
        return ChartAgent(self._llm, max_retries=self._settings.max_retries)

    def _set_phase(self, phase: str | None) -> None:
        self._phase = phase
        if phase in ("analyze", None):
            self._partial = ""
        pasos = self._pasos
        if pasos is not None and phase and phase in PHASES and (not pasos or pasos[-1]["phase"] != phase):
            now = time.perf_counter()
            if pasos and pasos[-1]["t1"] is None and now - pasos[-1]["t0"] < 0.05 and pasos[-1]["phase"] not in _DONE_STEPS:
                pasos.pop()   # a step that took no time (a mere hand-over) is not shown
            elif pasos and pasos[-1]["t1"] is None:
                pasos[-1]["t1"] = now
            pasos.append({"phase": phase, "label": PHASES[phase]["label"], "t0": now, "t1": None,
                          "detalle": None, "hecho": None, "total": None})

    def _avance(self, texto: str, hecho: int | None, total: int | None) -> None:
        """Notice from the engine or the server (avance.informar): detail of the current step."""
        pasos = self._pasos
        if pasos and pasos[-1]["t1"] is None:
            pasos[-1].update(detalle=texto, hecho=hecho, total=total)

    def _empezar_pasos(self) -> None:
        self._pasos = []

    def _pasos_vista(self) -> list[dict]:
        now = time.perf_counter()
        return [{"label": p["label"], "s": round((p["t1"] or now) - p["t0"], 2), "done": p["t1"] is not None,
                 **({"detalle": p["detalle"]} if p["detalle"] else {}),
                 **({"hecho": p["hecho"], "total": p["total"]} if p["total"] else {})} for p in self._pasos or []]

    def _cerrar_pasos(self) -> list[dict]:
        """End of the turn: closes the last step and returns the summary (it goes with the message stats)."""
        pasos = self._pasos or []
        if pasos and pasos[-1]["t1"] is None:
            pasos[-1]["t1"] = time.perf_counter()
        self._pasos = None
        out = []
        for p in pasos:   # consecutive steps with the same label (e.g. two reads) are added up
            s = p["t1"] - p["t0"]
            if out and out[-1]["label"] == p["label"]:
                out[-1]["s"] = round(out[-1]["s"] + s, 2)
            else:
                out.append({"label": p["label"], "s": round(s, 2)})
        return out

    def _stats_turno(self, reply: AgentReply) -> dict:
        return {**reply.stats(), "pasos": self._cerrar_pasos()}

    def _acquire_llm(self) -> None:
        if not self._llm_lock.acquire(blocking=False):
            self._set_phase("wait")
            self._llm_lock.acquire()

    @property
    def _ws(self) -> _Workspace | None:
        return self._open.get(self._active) if self._active else None

    # Compatibilidad: el resto del código (y los tests) hablan de "el dataset" y "el tablero" del espacio activo.
    @property
    def _dataset(self) -> Dataset | None:
        return self._ws.dataset if self._ws else None

    @property
    def _board(self) -> Board:
        return self._ws.board if self._ws else Board()

    # ------------------------------------------------- espacios: disco <-> memoria
    def _restore(self) -> None:
        idx = self._store.index()
        for ws_id in idx["open"]:
            meta = self._store.meta(ws_id)
            if meta:
                self._open[ws_id] = _Workspace(meta, self._new_agent())
        self._active = idx["active"]
        if self._ws and self._ensure_loaded(self._ws):
            self._active = None  # el fichero interno falta o está roto: se queda en la barra, sin activar

    def _ensure_loaded(self, ws: _Workspace) -> dict | None:
        """Carga el dataset del espacio, su tablero (recalculando payloads), chat e historial. Devuelve error o None."""
        if ws.loaded:
            return None
        path = self._store.data_path(ws.meta)
        try:
            ws.dataset = load_dataset(path)
        except (DataError, OSError) as exc:
            return _err("No se pudo abrir el fichero", str(exc))
        except Exception as exc:  # noqa: BLE001
            return _err(type(exc).__name__, str(exc))
        for op in self._store.load_part(ws.id, "formulas", []):
            try:
                ws.dataset = ws.dataset.with_formulas([op])
            except (FormulaError, KeyError, ValueError):   # el fichero cambió y ya no tiene esas columnas
                continue
        ds = ws.dataset
        ws.historial = Historial.from_list(self._store.load_part(ws.id, "historial", []))
        saved = self._store.load_part(ws.id, "board", {})
        in_use = self._datos_en_uso(ws)
        remember(ds.df, ws.historial.models(*in_use),                 # boards saved before the payload was kept
                 [m.get("peticion") or {} for c in saved.get("charts", []) if (m := (c.get("spec") or {}).get("modelo"))])
        ws.board, ws.lost = Board.from_dict(saved,
                                            lambda spec: build_payload(spec, prepare(spec, ds.df), ds.df),
                                            same_data=saved.get("data") == list(in_use))
        ws.chat = self._store.load_part(ws.id, "chat", [])
        _set_history(ws.agent, self._store.load_part(ws.id, "history", []))
        ws.agent.load_familia(self._store.load_part(ws.id, "familia", {}))
        ws.agent.load_almacen(self._store.load_part(ws.id, "modelos", {}))
        ws.meta.rows, ws.meta.columns = ds.n_rows, len(ds.columns)
        ws.loaded = True
        return None

    def _save(self, ws: _Workspace | None,
              parts: tuple[str, ...] = ("board", "chat", "history", "familia", "modelos", "historial", "formulas", "meta")) -> None:
        if ws is None or not ws.loaded:
            return
        with self._io_lock:
            if "board" in parts:
                self._store.save_part(ws.id, "board", {**ws.board.to_dict(), "data": self._datos_en_uso(ws)})
                ws.meta.charts = len(ws.board.charts)
            if "chat" in parts:
                self._store.save_part(ws.id, "chat", ws.chat)
            if "history" in parts:
                self._store.save_part(ws.id, "history", _get_history(ws.agent))
            if "formulas" in parts:
                self._store.save_part(ws.id, "formulas", ws.dataset.formulas)
            if "familia" in parts:
                self._store.save_part(ws.id, "familia", ws.agent.export_familia())
            if "modelos" in parts:
                self._store.save_part(ws.id, "modelos", ws.agent.export_almacen())
            if "historial" in parts:
                self._store.save_part(ws.id, "historial", ws.historial.to_list())
            self._store.save_meta(ws.meta)

    def _save_index(self) -> None:
        self._store.save_index(list(self._open), self._active)

    def _activate(self, ws_id: str) -> dict | None:
        ws = self._open[ws_id]
        err = self._ensure_loaded(ws)
        if err:
            return err
        self._active = ws_id
        ws.meta.opened = time.time()
        self._store.save_meta(ws.meta)
        self._save_index()
        return None

    def _open_path(self, path: str) -> dict:
        """Abre un fichero: si ya está abierto lo activa; si se abrió antes y no ha cambiado, recupera su espacio
        (gráficos y chat); si no, crea un espacio nuevo con una copia del fichero."""
        with self._io_lock:
            src = Path(path).expanduser()
            meta = self._store.find(src)
            created = False
            if meta is None:
                try:
                    meta = self._store.create(src)
                except OSError as exc:
                    return _err("No se pudo abrir el fichero", str(exc))
                created = True
            was_open = meta.id in self._open
            if not was_open:
                self._open[meta.id] = _Workspace(meta, self._new_agent())
            err = self._activate(meta.id)
            if err:
                if not was_open:
                    self._open.pop(meta.id, None)
                if created:
                    self._store.delete(meta.id)
                if self._active not in self._open:
                    self._active = next(reversed(self._open), None)
                self._save_index()
                return err
            self._save(self._ws)
            return {"ok": True, "reopened": not created, **self.get_state()}

    def _dataset_info(self) -> dict | None:
        ws = self._ws
        ds = ws.dataset if ws else None
        if not ds:
            return None
        return {"name": ds.name, "rows": ds.n_rows, "delimiter": ds.source.delimiter, "decimal": ds.source.decimal,
                "columns": [{"name": c.name, "kind": c.kind} for c in ds.columns],
                "suggestions": ws.meta.suggestions or static_suggestions(ds),
                "workspace": ws.id, "original": ws.meta.original, "cleaned": ws.meta.cleaned}

    def _ws_info(self, ws: _Workspace) -> dict:
        m = ws.meta
        return {"id": m.id, "name": m.name, "original": m.original, "rows": m.rows, "columns": m.columns,
                "charts": len(ws.board.charts) if ws.loaded else m.charts, "cleaned": m.cleaned,
                "active": m.id == self._active, "opened": m.opened}

    # -- chat guardado
    def _log(self, ws: _Workspace, role: str, text: str, kind: str, **extra) -> dict:
        n = int(ws.chat[-1]["id"][1:]) + 1 if ws.chat else 1
        entry = {"id": f"m{n}", "role": role, "kind": kind, "text": text, "ts": time.time(),
                 **{k: v for k, v in extra.items() if v not in (None, [], "")}}
        ws.chat.append(entry)
        return entry

    # ------------------------------------------------------ API para JS
    def get_state(self) -> dict:
        s = self._settings
        ws = self._ws
        return {"dataset": self._dataset_info(), "board": self._board.state(), "mock": self._mock,
                "model": self._llm.model() if self._mock else (s.model or "(autodetectar)"), "base_url": s.base_url,
                "phases": PHASES, "payloads": {c.id: c.payload for c in self._board.charts},
                "workspaces": [self._ws_info(w) for w in self._open.values()], "active": self._active,
                "chat": ws.chat if ws else [], "lost": ws.lost if ws else [], "busy": self._sending}

    def get_progress(self) -> dict:
        ph = self._phase
        return {"phase": ph, "partial": self._partial, "pasos": self._pasos_vista(), **({"label": PHASES[ph]["label"], "orb": PHASES[ph]["orb"]} if ph else {})}

    def pick_file(self) -> dict:
        if self._window is None:
            return {"ok": False, "cancelled": True}
        import webview

        kind = webview.FileDialog.OPEN if hasattr(webview, "FileDialog") else webview.OPEN_DIALOG
        picked = self._window.create_file_dialog(kind, file_types=DATA_TYPES)
        if not picked:
            return {"ok": False, "cancelled": True}
        return {"ok": True, "path": picked[0] if isinstance(picked, (list, tuple)) else picked}

    # -- varios CSV
    def open_dataset(self, path: str) -> dict:
        """Abre un CSV como espacio (o vuelve al suyo). Devuelve el estado completo del espacio activo."""
        self._set_phase("read")
        t0 = time.perf_counter()
        try:
            return self._open_path(path)
        finally:
            self._set_phase(None)
            self._load_s = time.perf_counter() - t0

    def load_dataset(self, path: str) -> dict:
        """Nombre antiguo (el que usa JS hoy): igual que open_dataset."""
        return self.open_dataset(path)

    def list_workspaces(self) -> dict:
        """Abiertos (barra) y recientes (cerrados que siguen en disco, para reabrirlos con su chat)."""
        recent = [m for m in self._store.all() if m.id not in self._open]
        return {"open": [self._ws_info(w) for w in self._open.values()], "active": self._active,
                "recent": [{"id": m.id, "name": m.name, "original": m.original, "rows": m.rows, "charts": m.charts,
                            "opened": m.opened, "cleaned": m.cleaned} for m in recent]}

    def switch_workspace(self, ws_id: str) -> dict:
        """Cambia al CSV ``ws_id`` (abierto o reciente). Devuelve el estado completo (tablero, payloads, chat)."""
        with self._io_lock:
            reopened = ws_id not in self._open
            if reopened:
                meta = self._store.meta(ws_id)
                if meta is None:
                    return _err("No encontrado", "Ese fichero ya no está guardado.")
                self._open[ws_id] = _Workspace(meta, self._new_agent())  # reabrir uno reciente
            err = self._activate(ws_id)
            if err:
                if reopened:
                    self._open.pop(ws_id, None)
                return err
            return {"ok": True, **self.get_state()}

    def close_workspace(self, ws_id: str) -> dict:
        """Lo quita de la barra (sigue en «recientes» con su chat y gráficos). Si era el activo, pasa al de al lado."""
        with self._io_lock:
            ws = self._open.get(ws_id)
            if ws is None:
                return {"ok": True, **self.get_state()}
            if self._pending and self._pending[0] is ws:
                return _err("Estoy ocupado", "Espera a que termine la respuesta sobre este fichero.")
            self._save(ws)
            pos = list(self._open).index(ws_id)
            del self._open[ws_id]
            if self._active == ws_id:
                rest = list(self._open)
                self._active = None
                for cand in rest[pos:] + rest[:pos][::-1]:  # el de la derecha; si no, el de la izquierda
                    if not self._activate(cand):
                        break
            self._save_index()
            return {"ok": True, **self.get_state()}

    def delete_workspace(self, ws_id: str) -> dict:
        """Borra del disco la copia, el chat y los gráficos de un fichero (no toca el original). Irreversible."""
        with self._io_lock:
            if ws_id in self._open:
                res = self.close_workspace(ws_id)
                if not res.get("ok"):
                    return res
            self._store.delete(ws_id)
            return {"ok": True, **self.get_state()}

    def move_workspace(self, ws_id: str, to: int) -> dict:
        """Reordena la barra. ``to`` empieza en 1."""
        with self._io_lock:
            if ws_id in self._open:
                ids = [i for i in self._open if i != ws_id]
                ids.insert(max(0, min(len(ids), int(to) - 1)), ws_id)
                self._open = {i: self._open[i] for i in ids}
                self._save_index()
            return {"ok": True, "workspaces": [self._ws_info(w) for w in self._open.values()]}

    # -- vista «Datos»
    def get_rows(self, offset: int = 0, limit: int = 200, sort: str | None = None, desc: bool = False,
                 search: str | None = None, original: bool = False, quitadas: bool = False) -> dict:
        """Una página de la tabla del CSV activo. ``original``: el fichero tal cual llegó (sin la limpieza).
        ``search``: texto que aparezca en cualquier columna (sin distinguir mayúsculas). ``row_numbers``: fila del
        fichero (desde 1), para que coincida con lo que dicen los avisos de limpieza.
        Sobre la copia limpia, ``cambios`` dice qué tocó la limpieza: columnas editadas/nuevas/quitadas, celdas de la
        página con su valor de antes y, con ``quitadas`` (solo sin orden ni búsqueda), las filas quitadas intercaladas
        en su sitio."""
        ws = self._ws
        if ws is None or ws.dataset is None:
            return _err("Falta el dataset", "Abre primero un CSV.")
        ds = ws.dataset
        if original and ws.meta.cleaned:
            if ws.original is None:
                try:
                    ws.original = load_dataset(self._store.original_copy(ws.meta))
                except Exception as exc:  # noqa: BLE001
                    return _err("No se pudo leer el original", str(exc))
            ds = ws.original
        is_orig = ds is not ws.dataset
        ch = None if is_orig else self._cambios(ws)
        cols = [{"name": c.name, "kind": c.kind} for c in ds.columns]
        names = ds.df.columns
        offset, limit = max(0, int(offset)), max(1, min(MAX_ROWS_PAGE, int(limit)))
        plain = not (search and search.strip()) and not (sort and sort in names)
        mix = bool(quitadas and ch is not None and len(ch.gone) and plain)
        gone_page: dict[int, dict] = {}   # fila de la página -> texto original de la fila quitada (+ __motivo)
        if mix:   # posición en la tabla = fila del fichero: las quitadas van en su sitio
            total = ds.df.height + len(ch.gone)
            origs = list(range(offset, min(total, offset + limit)))
            is_gone = np.isin(origs, ch.gone)
            kept = [o for o, g in zip(origs, is_gone) if not g]
            page = ds.df[ch.to_clean(kept).tolist()] if kept else ds.df.clear()
            kept_rows = iter(_table(page)["rows"])
            gone_df = ch.gone_rows([o for o, g in zip(origs, is_gone) if g])
            by_row = {r[ROW_COL]: r for r in gone_df.iter_rows(named=True)}
            rows = []
            for i, (o, g) in enumerate(zip(origs, is_gone)):
                if g:
                    r = by_row.get(o, {})
                    rows.append([r.get(ch.original_name(c)) for c in names])
                    gone_page[i] = r
                else:
                    rows.append(next(kept_rows))
            row_numbers = [o + 1 for o in origs]
            orig_rows: list[int | None] = [None if g else o for o, g in zip(origs, is_gone)]
        else:
            df = ds.df.with_row_index("__fila")
            if search and search.strip():
                q = search.strip().lower()
                df = df.filter(pl.any_horizontal([
                    pl.col(c).cast(pl.Utf8, strict=False).str.to_lowercase().str.contains(q, literal=True).fill_null(False)
                    for c in names]))
            if sort and sort in names:
                df = df.sort(sort, descending=bool(desc), nulls_last=True)
            total = df.height
            page = df.slice(offset, limit)
            rows = _table(page.drop("__fila"))["rows"]
            idx = page["__fila"].to_list()
            orig_rows = ch.to_original(idx).tolist() if ch is not None else idx
            row_numbers = [o + 1 for o in orig_rows]
        out = {"ok": True, "columns": cols, "rows": rows, "row_numbers": row_numbers,
               "offset": offset, "total": total, "n_rows": ds.n_rows, "original": is_orig,
               "cleaned": ws.meta.cleaned, "sort": sort, "desc": bool(desc), "search": search or ""}
        if ch is not None or (not is_orig and ds.formulas):
            out["cambios"] = self._page_changes(ch, ds, names, orig_rows, gone_page, mix)
        return out

    def _cambios(self, ws: _Workspace) -> Cambios | None:
        if not ws.cambios_leidos:
            ws.cambios = Cambios.load(self._store.dir(ws.id)) if ws.meta.cleaned else None
            ws.cambios_leidos = True
        return ws.cambios

    @staticmethod
    def _page_changes(ch: Cambios | None, ds: Dataset, names: list[str], orig_rows: list,
                      gone_page: dict[int, dict], mix: bool) -> dict:
        """Las marcas de una página: columnas (siempre todas), celdas cambiadas, filas quitadas, columnas quitadas."""
        formulas = list(ds.formulas or [])
        out: dict = {"columnas": (ch.columns(names, formulas) if ch is not None
                                  else Cambios.formula_columns(names, formulas)),
                     "eliminadas": [], "celdas": [], "intercaladas": mix,
                     "filas": [{"i": i, "motivo": r.get("__motivo") or "Quitada"} for i, r in gone_page.items()],
                     "n_quitadas": int(len(ch.gone)) if ch is not None else 0}
        if ch is None:
            return out
        marked = {j for j, c in enumerate(names) if out["columnas"].get(c, {}).get("celdas")}
        out["celdas"] = [m for m in page_marks(ch, orig_rows, names) if m[1] in marked]
        gone_cols = ch.dropped()
        if gone_cols:   # columnas quitadas: su valor en cada fila de la página (las filas quitadas, de su texto)
            want = [o for o in orig_rows if o is not None]
            vals = {r[ROW_COL]: r for r in ch.dropped_values(want).iter_rows(named=True)} if want else {}
            for col in gone_cols:
                c, src = col["name"], ch.original_name(col["name"])
                col["values"] = [vals.get(o, {}).get(c) if o is not None else gone_page.get(i, {}).get(src)
                                 for i, o in enumerate(orig_rows)]
            out["eliminadas"] = gone_cols
        return out

    # -- menú ⋯ de la tarjeta
    def get_chart_data(self, chart_id: str) -> dict:
        """La tabla que dibuja el gráfico (ya agregada/filtrada), como mucho 500 filas."""
        item = self._board.get(chart_id)
        if item is None or self._dataset is None:
            return _err("No encontrado", f"No hay ningún gráfico {chart_id}.")
        try:
            df = prepare(item.spec, self._dataset.df)
            if item.spec.analisis is not None:   # test: las columnas que usa, tal cual
                from .stats.enlace import columnas_usadas
                df = df.select([c for c in columnas_usadas(item.spec.analisis.peticion) if c in df.columns] or df.columns)
            if item.spec.modelo is not None:     # modelo: respuesta, predictores y exposición
                from .modelos.enlace import columnas_usadas as columnas_modelo
                df = df.select([c for c in columnas_modelo(item.spec.modelo.peticion) if c in df.columns] or df.columns)
        except Exception as exc:  # noqa: BLE001
            return _err("No se pudieron calcular los datos", str(exc))
        t = _table(df.head(CHART_DATA_ROWS))
        return {"ok": True, "id": chart_id, "title": item.title, **t, "total": df.height,
                "truncated": df.height > CHART_DATA_ROWS}

    def get_chart_spec(self, chart_id: str) -> dict:
        item = self._board.get(chart_id)
        if item is None:
            return _err("No encontrado", f"No hay ningún gráfico {chart_id}.")
        spec = item.spec.model_dump(mode="json", exclude_none=True)
        return {"ok": True, "id": chart_id, "title": item.title, "spec": spec,
                "json": json.dumps(spec, ensure_ascii=False, indent=2)}

    def copy_image(self, data_url: str) -> dict:
        """Copia un PNG (``chart.getDataURL({type:'png'})`` de ECharts) al portapapeles del sistema."""
        try:
            png = base64.b64decode(data_url.split(",", 1)[-1])
        except Exception as exc:  # noqa: BLE001
            return _err("Imagen no válida", str(exc))
        if not png.startswith(b"\x89PNG"):
            return _err("Imagen no válida", "Se esperaba un PNG.")
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            f.write(png)
            tmp = f.name
        try:
            if sys.platform == "darwin":
                cmd = ["osascript", "-e", f'set the clipboard to (read (POSIX file "{tmp}") as «class PNGf»)']
            elif sys.platform.startswith("linux"):
                cmd = ["xclip", "-selection", "clipboard", "-t", "image/png", "-i", tmp]
            else:
                cmd = ["powershell", "-NoProfile", "-Command",
                       "Add-Type -AssemblyName System.Windows.Forms; Add-Type -AssemblyName System.Drawing; "
                       f"[Windows.Forms.Clipboard]::SetImage([Drawing.Image]::FromFile('{tmp}'))"]
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if r.returncode != 0:
                return _err("No se pudo copiar", (r.stderr or "").strip() or "El sistema rechazó la imagen.")
        except (OSError, subprocess.TimeoutExpired) as exc:
            return _err("No se pudo copiar", str(exc))
        finally:
            Path(tmp).unlink(missing_ok=True)
        return {"ok": True}

    def save_image(self, data_url: str, name: str = "grafico.png") -> dict:
        """Guarda el PNG donde elija el usuario (diálogo «Guardar»)."""
        if self._window is None:
            return {"ok": False, "cancelled": True}
        import webview

        kind = webview.FileDialog.SAVE if hasattr(webview, "FileDialog") else webview.SAVE_DIALOG
        picked = self._window.create_file_dialog(kind, save_filename=name if name.endswith(".png") else name + ".png")
        if not picked:
            return {"ok": False, "cancelled": True}
        out = picked[0] if isinstance(picked, (list, tuple)) else picked
        try:
            Path(out).write_bytes(base64.b64decode(data_url.split(",", 1)[-1]))
        except Exception as exc:  # noqa: BLE001
            return _err("No se pudo guardar", str(exc))
        return {"ok": True, "path": str(out)}

    # -- parar
    def cancel(self) -> dict:
        """Botón de parar: corta la petición en curso al modelo (plan, análisis, propuestas o limpieza). La llamada
        que estaba esperando (send/answer/...) vuelve con ``cancelled: true``; en el chat queda lo escrito hasta
        ese momento, marcado con ``cancelled``. Si el modelo aún está leyendo el prompt, el corte llega en cuanto
        el servidor empieza a responder."""
        busy = self._sending or self._phase is not None or self._llm_lock.locked()
        if busy:
            self._llm.abort()
        return {"ok": True, "cancelled": busy}

    def _start(self) -> None:
        """Al empezar algo nuevo que pidió el usuario, se olvida un «parar» anterior."""
        self._cancel.clear()

    # -- guardar
    def save_dataset(self) -> dict:
        """Archivo > Guardar (⌘S): guarda la copia de trabajo (limpia) donde elija el usuario. Por defecto
        «<nombre>.limpio.csv» junto al original. La extensión elegida manda: .tsv con tabuladores, .parquet,
        si no CSV."""
        ws = self._ws
        if ws is None or ws.dataset is None:
            return _err("Falta el dataset", "Abre primero un CSV.")
        if self._window is None:
            return {"ok": False, "cancelled": True}
        import webview

        orig = Path(ws.meta.original)
        stem = orig.name[: -len(orig.suffix)] if orig.suffix else orig.name
        kind = webview.FileDialog.SAVE if hasattr(webview, "FileDialog") else webview.SAVE_DIALOG
        picked = self._window.create_file_dialog(kind, directory=str(orig.parent) if orig.parent.is_dir() else "",
                                                 save_filename=f"{stem}.limpio.csv")
        if not picked:
            return {"ok": False, "cancelled": True}
        return self._save_dataset_to(picked[0] if isinstance(picked, (list, tuple)) else picked)

    def _save_dataset_to(self, out: str | Path) -> dict:
        ws = self._ws
        out = Path(out)
        try:
            suffix = out.suffix.lower()
            if suffix == ".tsv":
                ws.dataset.df.write_csv(out, separator="\t")
            elif suffix == ".parquet":
                ws.dataset.df.write_parquet(out)
            elif ws.meta.cleaned or suffix != ".csv":
                ws.dataset.df.write_csv(out, quote_style="non_numeric")
            else:  # sin limpiar y a .csv: el fichero tal cual llegó
                shutil.copyfile(self._store.data_path(ws.meta), out)
        except Exception as exc:  # noqa: BLE001
            return _err("No se pudo guardar", str(exc))
        return {"ok": True, "path": str(out), "name": out.name}

    def _menu(self, action: str) -> None:
        """Menú nativo de la ventana: avisa a la página con ``databoard:menu`` (detail.action) y JS hace lo mismo
        que con el atajo de teclado (p. ej. save -> api.save_dataset())."""
        if self._window is not None:
            self._window.evaluate_js(
                f"window.dispatchEvent(new CustomEvent('databoard:menu', {{detail: {json.dumps({'action': action})}}}))")

    # -- chat
    def new_conversation(self) -> dict:
        """Empieza un chat nuevo en el CSV activo: el modelo olvida la conversación y el tablero se limpia (los fijados se quedan).
        La anterior se archiva en disco (carpeta chats/ del espacio), no se borra."""
        ws = self._ws
        if ws is None:
            return _err("Falta el dataset", "Abre primero un CSV.")
        if self._sending:
            return _err("Estoy ocupado", "Espera a que termine la respuesta.")
        self._store.archive_chat(ws.id, ws.chat, _get_history(ws.agent),
                                 {"familia": ws.agent.export_familia(), "modelos": ws.agent.export_almacen(),
                                  "historial": ws.historial.to_list()})
        ws.chat = []
        ws.agent.reset()   # vacía también la familia de contrastes: la corrección es por conversación
        ws.historial = Historial()
        # the board also starts clean (pinned charts stay): the previous charts answer nothing in the new
        # conversation, and the model no longer remembers why they were there
        ws.board.clear(keep_pinned=True)
        self._save(ws, ("chat", "history", "familia", "modelos", "historial", "board", "meta"))
        return {"ok": True, "chat": [], "board": ws.board.state(),
                "kept": len(ws.board.charts)}

    # -- histórico de gráficos (modo «pestañas»)
    def _datos_en_uso(self, ws: _Workspace) -> tuple[str, list[int]]:
        """(fichero, [tamaño, mtime_ns]) del CSV con el que se trabaja ahora: así se sabe qué entradas quedaron viejas."""
        try:
            return ws.meta.data_file, fingerprint(self._store.data_path(ws.meta))
        except OSError:
            return ws.meta.data_file, []

    def _vista_historial(self, ws: _Workspace, ids: list[str] | None = None) -> list[dict]:
        fichero, huella = self._datos_en_uso(ws)
        return ws.historial.vista(fichero, huella, ids)

    def get_historial(self) -> dict:
        """La pila entera (más nuevo primero) con sus payloads, reconstruida del disco sin recalcular nada.
        ``stale``: el CSV en uso cambió desde que se hizo ese gráfico."""
        ws = self._ws
        if ws is None or not ws.loaded:
            return {"ok": True, "items": []}
        return {"ok": True, "items": self._vista_historial(ws), "workspace": ws.id}

    def get_chat(self) -> dict:
        ws = self._ws
        return {"ok": True, "chat": ws.chat if ws else [], "workspace": self._active}

    # -- limpieza y propuestas
    def clean_dataset(self) -> dict:
        """Tras abrir un CSV: el código propone arreglos, el modelo aprueba los que tienen sentido y se aplican sobre
        una COPIA (``<nombre>.limpio.csv`` dentro del espacio), que pasa a ser el dataset. El original no se toca."""
        ws = self._ws
        ds = ws.dataset if ws else None
        if ds is None or ws.meta.cleaned or is_copy(ds.source.path):
            return {"ok": True, "changed": False}
        fixes = propose_fixes(ds)
        if not fixes:
            return {"ok": True, "changed": False}
        self._start()
        self._acquire_llm()
        try:
            self._set_phase("clean")
            approved, message, st = ws.agent.review_fixes(ds, fixes, self._set_phase)
        finally:
            self._set_phase(None)
            self._llm_lock.release()
        if self._cancel.is_set():
            return {"ok": True, "changed": False, "cancelled": True}
        chosen = [f for f in fixes if f.id in approved]
        if not chosen:
            return {"ok": True, "changed": False}
        reg = Registro(ds.df)
        try:
            path = write_copy(ds.source.path, apply_fixes(ds.df, chosen, reg))
            clean = load_dataset(path)
        except Exception as exc:  # noqa: BLE001 - si la copia falla, se sigue con el original
            return {"ok": True, "changed": False, "error": str(exc)}
        try:   # para marcar en la vista «Datos» qué cambió; si falla, la tabla sale sin marcas
            reg.save(self._store.dir(ws.id))
        except Exception:  # noqa: BLE001
            pass
        ws.cambios, ws.cambios_leidos = None, False
        if ws.dataset is not ds:  # mientras tanto se recargó
            return {"ok": True, "changed": False}
        # Sin recargar el espacio: no se borra el historial ni un análisis pendiente si el usuario ya escribió algo.
        ws.dataset, ws.original = clean, ds
        try:
            ws.meta.data_file = str(Path(path).resolve().relative_to(self._store.dir(ws.id).resolve()))
        except ValueError:
            ws.meta.data_file = str(path)
        ws.meta.cleaned, ws.meta.rows, ws.meta.columns = True, clean.n_rows, len(clean.columns)
        entry = self._log(ws, "assistant", message, "clean", stats=st.stats())
        self._save(ws)
        return {"ok": True, "changed": True, "message": message, "copy": str(path),
                "dataset": self._dataset_info() if ws is self._ws else None, "workspace": ws.id,
                "entry": entry, "stats": st.stats()}

    def get_suggestions(self) -> dict:
        """Propuestas hechas por el modelo para este CSV (también calienta la caché del prompt)."""
        ws = self._ws
        if ws is None or ws.dataset is None:
            return {"ok": False}
        if ws.meta.suggestions:
            return {"ok": True, "suggestions": ws.meta.suggestions, "stats": None}
        self._start()
        self._acquire_llm()
        try:
            self._set_phase("suggest")
            items, st = ws.agent.suggest(ws.dataset, self._set_phase)
        except LLMError as exc:
            return {"ok": False, "error": {"title": exc.title, "detail": exc.detail}}
        finally:
            self._set_phase(None)
            self._llm_lock.release()
        if self._cancel.is_set():  # las de reserva no se guardan: la próxima vez se piden al modelo
            return {"ok": True, "suggestions": items, "stats": None, "cancelled": True}
        ws.meta.suggestions = items
        self._store.save_meta(ws.meta)
        return {"ok": True, "suggestions": items, "stats": st.stats()}

    def next_suggestions(self) -> dict:
        """Tras cada turno: 2 propuestas nuevas, la siguiente pregunta razonable en el contexto de la conversación."""
        ws = self._ws
        if ws is None or ws.dataset is None:
            return {"ok": False}
        if self._cancel.is_set():  # tras «parar» no se piden propuestas nuevas
            return {"ok": False, "cancelled": True}
        self._acquire_llm()
        try:
            self._set_phase("suggest")
            items, st = ws.agent.suggest(ws.dataset, self._set_phase, followup=True)
        except LLMError as exc:
            return {"ok": False, "error": {"title": exc.title, "detail": exc.detail}}
        finally:
            self._set_phase(None)
            self._llm_lock.release()
        if self._cancel.is_set():
            return {"ok": False, "cancelled": True}
        return {"ok": True, "suggestions": items, "stats": st.stats()}

    # -- mensaje del usuario
    def send(self, text: str, chart_id: str | None = None) -> dict:
        """[PLAN]: crea los gráficos. Si el usuario hizo una pregunta, ``analyze`` es true y JS llama a answer().
        ``chart_id``: «Preguntar sobre este gráfico»: el modelo recibe ese gráfico como contexto y su tabla de datos
        llega al análisis (la respuesta siempre se analiza)."""
        text = (text or "").strip()
        if not text:
            return _err("Mensaje vacío", "Escribe qué quieres ver.")
        ws = self._ws
        if ws is None or ws.dataset is None:
            return _err("Falta el dataset", "Abre primero un CSV con el botón «Abrir CSV».")
        if self._sending:
            return _err("Estoy ocupado", "Aún estoy respondiendo a tu mensaje anterior.")
        board, ds = ws.board, ws.dataset
        cited = board.get(chart_id) if chart_id else None
        if chart_id and cited is None:
            return _err("No encontrado", "Ese gráfico ya no está en el tablero.")
        self._sending = True
        self._start()
        self._empezar_pasos()
        keep_busy = False  # si hay análisis pendiente seguimos "ocupados" hasta que termine answer()
        hist_mode = board.layout == "tabs"   # modo histórico: el agente no organiza, solo crea gráficos que se apilan
        user = self._log(ws, "user", text, "message", chart={"id": cited.id, "title": cited.title} if cited else None)
        prompt = text
        if cited:
            prompt = f"{text}\n(Pregunta sobre el gráfico {cited.id} «{cited.title}», que ya está en pantalla.)"
        try:
            self._acquire_llm()
            try:
                self._set_phase("prefill")   # hasta saber qué pide el plan, no se anuncia ningún gráfico
                if hist_mode:
                    reply = ws.agent.ask(prompt, ds, ["MODO HISTÓRICO: los gráficos nuevos se apilan solos; no uses actions."],
                                         self._set_phase, [])
                    reply.actions = []
                else:
                    reply = ws.agent.ask(prompt, ds, board.summary(), self._set_phase, board.ids())
            except LLMCancelled:
                entry = self._log(ws, "assistant", "", "plan", cancelled=True)
                self._save(ws, ("chat", "meta"))
                return {"ok": False, "cancelled": True, "message": "", "workspace": ws.id, "user": user, "entry": entry}
            except LLMError as exc:
                self._log(ws, "assistant", exc.detail, "error", title=exc.title)
                self._save(ws, ("chat", "meta"))
                return {"ok": False, "error": {"title": exc.title, "detail": exc.detail}, "can_configure": True,
                        "workspace": ws.id, "user": user}
            finally:
                self._llm_lock.release()
                self._set_phase(None)
            if cited:  # la tabla del gráfico citado, primero, para que el análisis hable de ESE gráfico
                try:
                    reply.tables.insert(0, table_digest(cited.spec, prepare(cited.spec, ds.df, sample=False), ds.df))
                except Exception:  # noqa: BLE001
                    pass
                reply.analyze = True
            if reply.dataset is not None:
                ws.dataset = ds = reply.dataset
                ws.meta.columns = len(ds.columns)
            notes = [FormulaOp.from_dict(c).summary() + "." for c in reply.columns]
            notes += board.apply_actions(reply.actions)  # primero lo que ya había en pantalla
            existing = {} if hist_mode else {chart_key(c.spec): c for c in board.charts}
            candidates, shown_now = [], []
            for i, (spec, payload) in enumerate(reply.charts):
                dup = existing.get(chart_key(spec))
                if dup is not None:  # ya está en pantalla: no se repite, se destaca ese
                    dup.request = text   # now it answers this question too
                    shown_now.append(dup)
                    notes.append(f"«{dup.title}» ya estaba en pantalla.")
                else:
                    candidates.append((i, spec, payload))
            added = []
            stacked: list[str] = []   # ids del histórico creados en este turno
            fichero, huella = self._datos_en_uso(ws)
            if reply.modelo_resultado:   # la vista del modelo (todos sus gráficos) siempre va al histórico
                entry_h = ws.historial.agregar_modelo(reply.modelo_resultado, fichero, huella)
                if entry_h is not None:
                    stacked.append(entry_h["id"])
                    if hist_mode:
                        notes.append(f"Añadido al histórico «{entry_h['title']}».")
            for i, spec, payload in candidates:
                if spec.modelo is not None:   # ya están en la vista del modelo: no se apilan sueltos
                    entry_h = None
                    if hist_mode:
                        continue
                else:
                    entry_h = ws.historial.agregar(spec, payload, fichero, huella, reply.resultados.get(chart_key(spec)))
                if entry_h is not None:
                    stacked.append(entry_h["id"])
                if hist_mode:   # solo se apila: el tablero no se toca
                    notes.append(f"Añadido al histórico «{spec.title or spec.type}»." if entry_h else
                                 f"«{spec.title or spec.type}» ya estaba arriba del histórico.")
                    continue
                item = board.add(spec, payload, text)
                panel = reply.panels[i] if i < len(reply.panels) else None
                if panel in SIZES or panel == "xl":
                    board.set_size(item.id, panel)
                shown_now.append(item)
                added.append((item, payload))
                notes.append(f"Creado «{item.title}».")
            if reply.modelo_resultado and not hist_mode:
                # a new model replaces the charts of earlier models (forecast, residuals, ACF…): two forecasts at
                # once are confusing and take room from the answer. They stay in the history.
                de_ahora = {it.id for it in shown_now}
                for c in [c for c in board.charts if c.spec.modelo is not None and not c.pinned
                          and c.id not in de_ahora]:
                    board.remove(c.id)
                    notes.append(f"«{c.title}»: quitado (era de un modelo anterior).")
            if not hist_mode and len(board.charts) > MAX_ON_BOARD:   # no caben: el modelo elige los 6 principales
                notes += self._choose_main(ws, text)
                added = [(it, p) for it, p in added if board.get(it.id)]
                shown_now = [it for it in shown_now if board.get(it.id)]
            pred = next((it for it in shown_now if it.spec.modelo is not None
                         and it.spec.modelo.grafico in ("prediccion", "prediccion_serie")), None)
            if pred is not None:
                # un modelo nuevo: su predicción es la respuesta y manda en el tablero (ancho completo arriba);
                # lo grande que hubiera antes vuelve al reparto automático para dejarle sitio
                for c in board.charts:
                    if c.id != pred.id and c.size in ("w", "l", "g", "f"):
                        board.set_size(c.id, None)
                board.set_size(pred.id, "w" if pred.spec.modelo.grafico == "prediccion_serie" else "l")
                board.move(pred.id, 1)
            # Red de seguridad: en una pregunta, si el modelo no tocó el tablero, destacamos lo que responde.
            # (quitar los de la pregunta anterior no es organizar la respuesta)
            elif (reply.analyze and shown_now and not any(reply.panels)
                  and all(a.get("op") == "remove" for a in reply.actions)):
                top = shown_now[0]
                if top.size not in ("l", "w"):
                    board.set_size(top.id, "l")
                board.move(top.id, 1)
            new = [{**item.meta(), "payload": payload} for item, payload in added]
            # Viendo la tabla (Datos) no se salta a los gráficos: la app marca con un punto azul el icono del tablero.
            needs_text = reply.analyze or reply.brief     # brief: el modelo redacta una frase corta tras mostrar los gráficos
            self._pending = (ws, text, reply) if needs_text else None
            keep_busy = needs_text
            st = reply.stats() if needs_text else self._stats_turno(reply)
            entry = self._log(ws, "assistant", reply.message, "plan", notes=notes, errors=reply.errors,
                              stats=None if needs_text else st)
            self._save(ws)
            return {"ok": True, "message": reply.message, "new": new, "errors": reply.errors, "notes": notes,
                    "analyze": needs_text, "stats": st, "board": board.state(), "workspace": ws.id,
                    "historial": self._vista_historial(ws, stacked) if stacked else [],
                    "user": user, "entry": entry,
                    **({"dataset": self._dataset_info()} if reply.dataset is not None and ws is self._ws else {})}
        finally:
            if not keep_busy:
                self._sending = False
                self._pasos = None

    def _choose_main(self, ws: _Workspace, text: str) -> list[str]:
        """Más de 6 gráficos: pregunta al modelo cuáles se quedan (los fijados siempre) y quita el resto."""
        b = ws.board
        ids = b.ids()
        self._acquire_llm()
        try:
            keep = ws.agent.pick_main(ws.dataset, text, b.summary(), ids, [c.id for c in b.charts if c.pinned],
                                      MAX_ON_BOARD, self._set_phase)
        except LLMError:
            keep = [c.id for c in b.charts if c.pinned] + [i for i in reversed(ids)]
            keep = keep[:MAX_ON_BOARD]
        finally:
            self._set_phase(None)
            self._llm_lock.release()
        return [f"«{t}»: quitado (el modelo eligió los {MAX_ON_BOARD} principales)." for t in b.keep_only(keep)]

    def answer(self) -> dict:
        """[ANALISIS]: la respuesta con datos a la pregunta del usuario, en streaming (ver get_progress().partial)."""
        pending, self._pending = self._pending, None
        if pending is None:
            self._sending = False
            self._pasos = None
            return _err("Nada que analizar", "No hay ninguna pregunta pendiente.")
        ws, text, plan = pending
        if self._cancel.is_set():  # «parar» entre el plan y el análisis
            self._sending = False
            self._pasos = None
            entry = self._log(ws, "assistant", "", "analysis", cancelled=True)
            self._save(ws, ("chat", "meta"))
            return {"ok": False, "cancelled": True, "message": "", "workspace": ws.id, "entry": entry}
        try:
            self._acquire_llm()
            try:
                self._set_phase("analyze")
                out = ws.agent.analyze(text, ws.dataset, plan, self._set_phase, self._on_partial)
            except LLMCancelled as exc:
                partial = exc.partial or self._partial
                entry = self._log(ws, "assistant", partial, "analysis", cancelled=True, stats=plan.stats())
                self._save(ws, ("chat", "meta"))
                return {"ok": False, "cancelled": True, "message": partial, "workspace": ws.id, "entry": entry}
            except LLMError as exc:
                self._log(ws, "assistant", exc.detail, "error", title=exc.title)
                self._save(ws, ("chat", "meta"))
                return {"ok": False, "error": {"title": exc.title, "detail": exc.detail}, "can_configure": True,
                        "workspace": ws.id}
            finally:
                self._llm_lock.release()
                self._set_phase(None)
            plan.merge(out)
            st = self._stats_turno(plan)
            extra = {}
            if plan.brief and ws.chat and ws.chat[-1].get("kind") == "plan":   # una sola burbuja: la frase corta lleva las notas
                prev = ws.chat.pop()
                extra = {k: prev[k] for k in ("notes", "errors") if k in prev}
            # (la verificación va en `out`, no en `plan`: merge() solo suma tiempos y tokens)
            verif = out.verificacion if out.verificacion and out.verificacion.get("modo") in ("sustituida", "sin_comprobar") else None
            if verif:
                extra["verificacion"] = verif   # el chat lo marca: texto sustituido por la conclusión, o cifras sin comprobar
            entry = self._log(ws, "assistant", out.message, "analysis", stats=st, **extra)
            self._save(ws, ("chat", "history", "meta"))
            return {"ok": True, "message": out.message, "stats": st, "workspace": ws.id, "entry": entry,
                    "verificacion": verif}
        finally:
            self._sending = False
            self._pasos = None

    def _on_partial(self, text: str) -> None:
        self._partial = text

    # -- tablero (espacio activo)
    def _board_changed(self) -> dict:
        self._save(self._ws, ("board", "meta"))
        return {"board": self._board.state()}

    def set_layout(self, layout: str) -> dict:
        """``grid`` | ``tabs`` | ``data`` (la tabla del CSV)."""
        if layout in LAYOUTS:
            self._board.set_layout(layout)
        return self._board_changed()

    def set_active(self, chart_id: str) -> dict:
        self._board.set_active(chart_id)
        return self._board_changed()

    def remove_chart(self, chart_id: str) -> dict:
        self._board.remove(chart_id)
        return self._board_changed()

    def clear_board(self) -> dict:
        self._board.clear(keep_pinned=True)
        return self._board_changed()

    def cycle_size(self, chart_id: str) -> dict:
        self._board.cycle_size(chart_id)
        return self._board_changed()

    def preview_size(self, chart_id: str, size: str, at: list[int] | None = None) -> dict:
        """Mientras se arrastra un borde: dónde quedaría cada gráfico con ese tamaño (no cambia nada)."""
        return {"ok": True, "places": self._board.preview(chart_id, size, at)}

    def set_size(self, chart_id: str, size: str | None = None, at: list[int] | None = None) -> dict:
        """Tamaño por nombre (ver board.SIZES; xl=pantalla completa; null=automático), para el menú ⋯ y para
        arrastrar un borde. ``at`` = [columna, fila] donde la silueta dejó el gráfico (opcional)."""
        if size is None or size in SIZES or size == "xl":
            self._board.set_size(chart_id, size, at)
        return self._board_changed()

    def set_pinned(self, chart_id: str, pinned: bool) -> dict:
        self._board.set_pinned(chart_id, bool(pinned))
        return self._board_changed()

    def set_focus(self, chart_id: str | None = None) -> dict:
        self._board.set_focus(chart_id or None)
        return self._board_changed()

    def move_chart(self, chart_id: str, to: int) -> dict:
        self._board.move(chart_id, int(to))
        return self._board_changed()

    # ---------------------------------------------------------- ajustes
    def get_settings(self) -> dict:
        return asdict(self._settings)

    def save_settings(self, data: dict) -> dict:
        self._settings.update(data)
        self._settings.save()
        self._rebuild_llm()
        for ws in self._open.values():  # otro modelo: sus propuestas pueden ser otras
            ws.meta.suggestions = None
            self._store.save_meta(ws.meta)
        return {"ok": True, "settings": self.get_settings()}

    def test_connection(self, data: dict) -> dict:
        probe = Settings(**{**self.get_settings()}).update(data)
        t0 = time.perf_counter()
        try:
            info = (MockLLM() if self._mock else LLMClient(probe)).test()
        except LLMError as exc:
            return _err(exc.title, exc.detail)
        return {"ok": True, "models": info["models"], "seconds": time.perf_counter() - t0}

    # ------------------------------------------------- arrastrar un fichero
    def _on_drop(self, event: dict) -> None:
        """Handler de pywebview (evento ``drop`` del documento). Avisa a JS con ``databoard:drop``; JS decide
        (normalmente llama a open_dataset con la ruta y sigue el flujo de siempre)."""
        files = (event.get("dataTransfer") or {}).get("files") or []
        paths = [f.get("pywebviewFullPath") for f in files if f.get("pywebviewFullPath")]
        ok = [p for p in paths if Path(p).suffix.lower() in DATA_SUFFIXES]
        detail = {"paths": ok, "rejected": [Path(p).name for p in paths if p not in ok]}
        if self._window is not None:
            self._window.evaluate_js(
                f"window.dispatchEvent(new CustomEvent('databoard:drop', {{detail: {json.dumps(detail)}}}))")

    def _bind_drop(self) -> None:
        try:
            from webview.dom import DOMEventHandler

            doc = self._window.dom.document
            doc.events.dragover += DOMEventHandler(lambda _e: None, prevent_default=True)
            doc.events.drop += DOMEventHandler(self._on_drop, prevent_default=True, stop_propagation=True)
        except Exception:  # noqa: BLE001 - sin arrastrar, la app sigue funcionando con «Abrir CSV»
            pass


def run_dashboard(settings: Settings, mock: bool = False, dataset: str | None = None, debug: bool = False) -> None:
    import webview

    api = DashboardApi(settings, mock=mock, dataset_path=dataset)
    api._window = webview.create_window(
        "Data board", url=str(WEB_DIR / "dashboard.html"), js_api=api,
        width=1500, height=900, min_size=(900, 560), background_color="#141414",
    )
    api._window.events.loaded += api._bind_drop
    if not mock and api._dataset is None:
        threading.Thread(target=api._llm.warm, daemon=True).start()
    from webview.menu import Menu, MenuAction

    menu = [Menu("Archivo", [MenuAction("Abrir…", lambda: api._menu("open")),
                             MenuAction("Guardar…", lambda: api._menu("save"))])]
    webview.start(debug=debug, menu=menu)
