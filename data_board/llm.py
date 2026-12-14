"""Cliente mínimo para servidores compatibles con la API de OpenAI.

Ollama (…:11434/v1), LM Studio (…:1234/v1) y llama.cpp (…:8080/v1) exponen el
mismo endpoint ``/chat/completions``, así que no dependemos de ningún SDK:
solo ``httpx``.

Salida estructurada: cada servidor soporta un "grado" distinto, así que el
cliente prueba de más estricto a más laxo y recuerda el primero que funciona:

    0  json_schema + parámetros para desactivar el razonamiento
    1  json_schema
    2  json_object   (JSON válido, sin forzar el esquema)
    3  texto libre   (se extrae el JSON a mano)

El esquema forzado hace que Qwen *no pueda* escribir una clave inventada; la
validación con pydantic (agent.py) cubre lo que el esquema no expresa.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

import socket
import threading

import httpx

from .avance import informar
from .protocol.guide import DATASET_MARK, GUIDE
from .settings import Settings


class LLMError(RuntimeError):
    """Error con mensaje pensado para mostrarlo tal cual al usuario."""

    def __init__(self, title: str, detail: str):
        super().__init__(f"{title}: {detail}")
        self.title, self.detail = title, detail


class _Degenerada(Exception):
    """El modelo se quedó escribiendo solo espacios o saltos de línea (pasa con el esquema forzado: si el
    modelo quiere escribir algo que la gramática no deja, a veces lo único permitido que elige es blanco, y
    sigue así hasta agotar max_tokens). Se corta en cuanto se ve y la petición se repite sin el esquema."""


BLANCO_INICIAL = 32   # caracteres en blanco antes de cualquier otro: respuesta degenerada
BLANCO_SEGUIDO = 200  # blancos seguidos en mitad de la respuesta (ningún JSON nuestro los tiene)


class LLMCancelled(LLMError):
    """El usuario pulsó «parar». ``partial``: lo que el modelo había escrito hasta ese momento."""

    def __init__(self, partial: str = ""):
        super().__init__("Detenido", "Has detenido la respuesta.")
        self.partial = partial


@dataclass
class LLMResult:
    content: str
    seconds: float  # total, de enviar a recibir el último token
    prompt_tokens: int | None = None
    completion_tokens: int | None = None  # TODOS los tokens generados (razonamiento incluido)
    mode: int = 0
    prompt_s: float | None = None  # hasta el PRIMER token: lectura del prompt (prefill) + 1er token
    gen_s: float | None = None  # del primer al último token: generación pura
    reasoning_tokens: int = 0  # tokens de "pensamiento" (si el servidor los separa como reasoning_content)

    @property
    def tokens_per_s(self) -> float | None:
        """Velocidad de GENERACIÓN (sin contar la lectura del prompt)."""
        return self.completion_tokens / self.gen_s if self.completion_tokens and self.gen_s and self.gen_s > 0 else None


_THINK = re.compile(r"<think>.*?</think>", re.S)


# A formula ends at the quote followed by the next key or by the end of its object.
_FORMULA = re.compile(r'("formula"\s*:\s*")(.*?)("\s*(?:,\s*"\w+"\s*:|\}))', re.S)


def _escape_quotes(m: re.Match) -> str:
    """{"formula":"sum_if(kg, place = "North")"}: the quotes of the texts inside a formula, without their backslash."""
    return m[1] + re.sub(r'(?<!\\)"', r'\\"', m[2]) + m[3]


def extract_json(text: str) -> dict:
    """Saca el objeto JSON de la respuesta aunque venga con <think>, ```json o texto alrededor."""
    text = _THINK.sub("", text).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        a, b = text.find("{"), text.rfind("}")
        if a < 0 or b <= a:
            raise LLMError("Respuesta no válida", f"El modelo no devolvió JSON:\n{text[:400]}") from None
        try:
            obj = json.loads(text[a : b + 1])
        except json.JSONDecodeError as exc:
            try:
                obj = json.loads(_FORMULA.sub(_escape_quotes, text[a : b + 1]))
            except json.JSONDecodeError:
                raise LLMError("JSON mal formado", f"{exc}\n{text[:400]}") from None
    if not isinstance(obj, dict):
        raise LLMError("Respuesta no válida", "Se esperaba un objeto JSON.")
    return obj


class LLMClient:
    def __init__(self, settings: Settings):
        self.cancel_event = threading.Event()  # puesto: cortar la petición en curso (y no empezar otras)
        self._resp: httpx.Response | None = None
        self.s = settings
        self._mode = 0  # primer modo de salida estructurada que probar
        self._resolved_model: str | None = None
        self._guide_kept = False  # the guide is already in the server's cache (Strata)
        self._strata: bool | None = None  # None = not asked yet
        # llama.cpp (and its forks) report how much of the prompt they have read when asked with `return_progress`;
        # if the server rejects the field, it is no longer sent (and the request is repeated without it)
        self._progress = True

    # -------------------------------------------------------------- utilidades
    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.s.api_key:
            h["Authorization"] = f"Bearer {self.s.api_key}"
        return h

    def _connect_error(self, exc: Exception) -> LLMError:
        return LLMError(
            "No hay conexión con el modelo",
            f"No se pudo conectar con {self.s.base_url}. ¿Está el servidor arrancado?\n"
            "• Ollama: `ollama serve` (puerto 11434)\n• LM Studio: Developer → Start Server (puerto 1234)\n"
            f"• llama.cpp: `llama-server` (puerto 8080)\nDetalle: {exc}",
        )

    def list_models(self) -> list[str]:
        try:
            r = httpx.get(f"{self.s.base_url}/models", headers=self._headers(), timeout=10)
        except httpx.TransportError as exc:
            raise self._connect_error(exc) from None
        if r.status_code != 200:
            raise LLMError("El servidor no listó los modelos", f"HTTP {r.status_code}: {r.text[:300]}")
        return [m["id"] for m in r.json().get("data", [])]

    def model(self) -> str:
        if self.s.model:
            return self.s.model
        if not self._resolved_model:
            models = self.list_models()
            if not models:
                raise LLMError("Sin modelos", "El servidor no tiene ningún modelo cargado.")
            self._resolved_model = next((m for m in models if "qwen" in m.lower()), models[0])
        return self._resolved_model

    # ------------------------------------------------------------------- chat
    def _payload(self, messages: list[dict], schema: dict | None, mode: int, kwargs_ok: bool = False) -> dict:
        p: dict = {"model": self.model(), "messages": messages, "temperature": self.s.temperature,
                   "max_tokens": self.s.max_tokens, "stream": True,
                   "stream_options": {"include_usage": True}}
        if schema is not None and self._is_strata():
            pass   # Strata has no grammar: it would paste the whole schema into the prompt (~1,900 tokens) and break
            # the shared prefix. The guide already describes the JSON and the agent validates it.
        elif schema is not None and mode <= 1:
            p["response_format"] = {"type": "json_schema",
                                    "json_schema": {"name": "chart_reply", "strict": True, "schema": schema}}
        elif schema is not None and mode == 2:
            p["response_format"] = {"type": "json_object"}
        if self._progress:
            p["return_progress"] = True
        if (mode == 0 or kwargs_ok) and self.s.disable_thinking:
            # La plantilla de Qwen4 en Strata acepta reasoning_effort = off|low|high|xhigh (no "none").
            p["chat_template_kwargs"] = {"enable_thinking": False, "reasoning_effort": "off"}
        if self._is_strata():
            # Strata only reuses a prompt prefix it was told to keep. Marking the system message (guide + dataset
            # profile) turns a ~14-18 s prompt read into ~0.5 s from the second call on.
            p["strata_prefix"] = self._shared_prefix(messages)
        return p

    def _shared_prefix(self, messages: list[dict]) -> dict:
        """The first request marks only the guide, so that opening another file reads its profile (~2 s) and not
        everything again (~9 s). From then on, the whole system message."""
        guide = messages[0]["content"].find(DATASET_MARK)
        if guide > 0 and not self._guide_kept:
            self._guide_kept = True
            return {"message": 0, "chars": guide}
        return {"messages": 1}

    def warm(self) -> None:
        """Makes the server read the guide while the user is still choosing a file. Only Strata; errors do not matter."""
        try:
            if self._is_strata():
                messages = [{"role": "system", "content": GUIDE + DATASET_MARK}, {"role": "user", "content": "[SAY]"}]
                payload = {**self._payload(messages, None, 0), "max_tokens": 1, "stream": False}
                payload.pop("stream_options")
                payload.pop("return_progress", None)
                httpx.post(f"{self.s.base_url}/chat/completions", headers=self._headers(), timeout=60, json=payload)
        except (httpx.HTTPError, LLMError):
            self._guide_kept = False

    def _is_strata(self) -> bool:
        """Other servers may reject unknown fields, so the prefix mark is only sent to Strata (it says so in /health)."""
        if self._strata is None:
            try:
                r = httpx.get(self.s.base_url.removesuffix("/v1") + "/health", headers=self._headers(), timeout=5)
                self._strata = r.status_code == 200 and r.json().get("service") == "strata"
            except (httpx.TransportError, ValueError, AttributeError):
                return False
        return self._strata

    def chat(self, messages: list[dict], schema: dict | None = None, context: object = None,
             on_text=None, on_first=None) -> LLMResult:
        """Pide una respuesta en STREAMING (así se separa leer el prompt de generar).

        ``on_text(parcial)``: cada vez que llega contenido. ``on_first(kind)``: al llegar el primer token
        ("content" o "reasoning"). ``context`` lo ignora el cliente real (el modo demo lo usa)."""
        last_err: LLMError | None = None
        partial: list[str] = []
        degradada = False  # esta petición bajó de modo por una respuesta en blanco: no se recuerda
        mode = self._mode - 1
        while mode < 3:
            mode += 1
            if degradada and mode < 2:   # tras una respuesta en blanco, directamente sin esquema
                continue
            t0 = time.perf_counter()
            payload = self._payload(messages, schema, mode, kwargs_ok=degradada and self._mode == 0)
            if self.cancel_event.is_set():
                raise LLMCancelled()
            try:
                with httpx.stream("POST", f"{self.s.base_url}/chat/completions", headers=self._headers(),
                                  json=payload,
                                  timeout=httpx.Timeout(self.s.timeout_s, connect=10)) as r:
                    self._resp = r
                    if self.cancel_event.is_set():
                        raise LLMCancelled()
                    if r.status_code in (400, 422):
                        body = r.read().decode(errors="replace")
                        if self._progress and "progress" in body.lower():
                            self._progress = False   # unknown field: same mode, without it
                            mode -= 1
                            continue
                        if mode < 3:
                            last_err = LLMError("El servidor rechazó la petición", f"HTTP {r.status_code}: {body[:300]}")
                            continue
                        raise LLMError("Error del servidor", f"HTTP {r.status_code}: {body[:400]}")
                    if r.status_code != 200:
                        raise LLMError("Error del servidor", f"HTTP {r.status_code}: {r.read().decode(errors='replace')[:400]}")
                    res = self._consume(r, t0, mode, on_text, on_first, self.cancel_event, partial)
                    if (res.prompt_s or 0) > 6 and payload.get("strata_prefix") == {"messages": 1}:
                        self._guide_kept = False      # it read everything: the server was restarted or dropped the mark
            except _Degenerada:
                partial.clear()
                if schema is not None and mode < 2:
                    degradada = True   # se repite con json_object (o texto libre): el modelo puede escribir
                    last_err = LLMError("Respuesta vacía", "El modelo solo escribió espacios en blanco.")
                    continue
                raise LLMError("Respuesta vacía", "El modelo solo escribió espacios en blanco. "
                               "Prueba a reformular la petición.") from None
            except LLMCancelled:
                raise
            except Exception as exc:
                if self.cancel_event.is_set():  # cortamos nosotros la conexión (abort)
                    raise LLMCancelled("".join(partial)) from None
                if isinstance(exc, httpx.TimeoutException):
                    raise LLMError("El modelo tardó demasiado",
                                   f"Sin respuesta en {self.s.timeout_s:.0f} s. Sube el tiempo límite en ⚙ o usa un modelo más pequeño.") from None
                if isinstance(exc, httpx.TransportError):
                    raise self._connect_error(exc) from None
                raise
            finally:
                self._resp = None
            if not degradada:
                self._mode = mode
            return res
        raise last_err or LLMError("Sin respuesta", "Ningún modo de salida funcionó.")

    def abort(self) -> None:
        """Desde otro hilo: marca la cancelación y cierra la conexión en curso (el servidor deja de generar)."""
        self.cancel_event.set()
        r = self._resp
        if r is None:
            return
        try:  # cerrar la respuesta no despierta una lectura bloqueada: hay que apagar el socket
            sock = r.extensions["network_stream"].get_extra_info("socket")
            if sock is not None:
                sock.shutdown(socket.SHUT_RDWR)
        except Exception:  # noqa: BLE001
            pass

    @staticmethod
    def _consume(r: httpx.Response, t0: float, mode: int, on_text, on_first,
                 cancel: threading.Event | None = None, content: list[str] | None = None) -> LLMResult:
        content = [] if content is None else content
        t_first = None
        n_chunks = n_reason = 0
        blanco, visto = 0, False  # blancos seguidos al final y si ya llegó algo que no lo sea
        usage: dict = {}
        tm: dict = {}
        for line in r.iter_lines():
            if cancel is not None and cancel.is_set():
                raise LLMCancelled("".join(content))
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if isinstance(obj.get("error"), (dict, str)) and not obj.get("choices"):
                e = obj["error"]
                raise LLMError("Error del servidor", str(e.get("message") if isinstance(e, dict) else e)[:400])
            usage = obj.get("usage") or usage
            pp = obj.get("prompt_progress")
            if isinstance(pp, dict) and t_first is None:   # prompt reading: only the new part, not the cached one
                try:
                    cache = int(pp.get("cache") or 0)
                    informar("Leyendo la petición", int(pp["processed"]) - cache, int(pp["total"]) - cache)
                except (KeyError, TypeError, ValueError):
                    pass
            tm = obj.get("timings") or tm
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                piece, think = d.get("content") or "", d.get("reasoning_content") or d.get("reasoning") or ""
                if not (piece or think):
                    continue
                n_chunks += 1
                if t_first is None:
                    t_first = time.perf_counter()
                    on_first and on_first("reasoning" if think and not piece else "content")
                if think:
                    n_reason += 1
                if piece:
                    content.append(piece)
                    if piece.isspace():
                        blanco += len(piece)
                        if blanco >= (BLANCO_SEGUIDO if visto else BLANCO_INICIAL):
                            raise _Degenerada()
                    else:
                        visto, blanco = True, len(piece) - len(piece.rstrip())
                    on_text and on_text("".join(content))
        t_end = time.perf_counter()
        text = "".join(content)
        if not text.strip():
            hint = " (el modelo solo produjo razonamiento: sube max_tokens en ⚙)" if n_reason else ""
            raise LLMError("Respuesta vacía", f"El modelo no devolvió contenido{hint}.")
        t_first = t_first or t_end
        return LLMResult(
            text, t_end - t0, usage.get("prompt_tokens") or tm.get("prompt_n"),
            usage.get("completion_tokens") or tm.get("predicted_n") or n_chunks, mode,
            tm["prompt_ms"] / 1000 if "prompt_ms" in tm else t_first - t0,
            tm["predicted_ms"] / 1000 if "predicted_ms" in tm else t_end - t_first,
            n_reason,
        )

    def test(self) -> dict:
        t0 = time.perf_counter()
        models = self.list_models()
        return {"models": models, "seconds": time.perf_counter() - t0}
