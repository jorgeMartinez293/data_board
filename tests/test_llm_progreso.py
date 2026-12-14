"""Prompt reading with progress (llama.cpp `return_progress`) and the fallback when the server does not know it."""

import json
import time
from contextlib import contextmanager

import httpx

from data_board import avance, llm
from data_board.llm import LLMClient
from data_board.settings import Settings


class _Resp:
    def __init__(self, status: int, lines: list[str] | None = None, body: bytes = b""):
        self.status_code, self._lines, self._body, self.extensions = status, lines or [], body, {}

    def iter_lines(self):
        yield from self._lines

    def read(self):
        return self._body


def _sse(*objs) -> list[str]:
    return [f"data: {json.dumps(o)}" for o in objs] + ["data: [DONE]"]


OK = _sse({"prompt_progress": {"total": 1000, "cache": 200, "processed": 600, "time_ms": 10}, "choices": []},
          {"prompt_progress": {"total": 1000, "cache": 200, "processed": 1000, "time_ms": 20}, "choices": []},
          {"choices": [{"delta": {"content": "hola"}}]},
          {"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 1}})


def test_consume_reports_prompt_progress_without_cached_part():
    vistos = []
    with avance.escuchar(lambda t, h, n: vistos.append((t, h, n))):
        res = LLMClient._consume(_Resp(200, OK), time.perf_counter(), 0, None, None)
    assert res.content == "hola"
    assert vistos == [("Leyendo la petición", 400, 800), ("Leyendo la petición", 800, 800)]


def test_server_that_rejects_return_progress_keeps_the_structured_mode(monkeypatch):
    payloads = []

    @contextmanager
    def fake_stream(method, url, headers=None, json=None, timeout=None):
        payloads.append(json)
        yield _Resp(400, body=b"unknown field return_progress") if "return_progress" in json else _Resp(200, OK)

    monkeypatch.setattr(httpx, "stream", fake_stream)
    c = LLMClient(Settings())
    c._resolved_model, c._strata = "m", False   # Strata gets no schema: here, a server that does
    res = c.chat([{"role": "user", "content": "x"}], schema={"type": "object"})
    assert res.content == "hola" and res.mode == 0 and c._mode == 0   # the field did not lower the mode
    assert "return_progress" in payloads[0] and "return_progress" not in payloads[1]
    assert payloads[1].get("response_format", {}).get("type") == "json_schema"
    c.chat([{"role": "user", "content": "x"}])
    assert "return_progress" not in payloads[-1]                       # and it is never sent again


def test_without_listener_nothing_happens():
    assert avance._oyente is None or callable(avance._oyente)
    avance.informar("nada", 1, 2)   # it never breaks, with or without a listener
    assert llm.informar is avance.informar
