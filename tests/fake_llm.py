"""Servidor falso compatible con OpenAI (stdlib) para probar cliente y agente sin modelo."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeLLM:
    """``script``: lista de contenidos (str) o dicts que se devuelven en orden, uno por petición.
    ``reject_modes``: si True, responde 400 cuando la petición trae response_format json_schema."""

    def __init__(self, script, reject_schema: bool = False, models=("qwen-fake:35b", "otro"), prefill_s: float = 0.0):
        self.prefill_s = prefill_s
        self.script, self.reject_schema, self.models = list(script), reject_schema, list(models)
        self.requests: list[dict] = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):  # silencio
                pass

            def _send(self, code, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path.endswith("/models"):
                    self._send(200, {"data": [{"id": m} for m in outer.models]})
                else:
                    self._send(404, {"error": "no"})

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(req)
                rf = (req.get("response_format") or {}).get("type")
                if outer.reject_schema and rf == "json_schema":
                    return self._send(400, {"error": "response_format json_schema not supported"})
                item = outer.script.pop(0) if outer.script else {"message": "ok", "charts": []}
                timings = item.pop("__timings", None) if isinstance(item, dict) else None
                think = item.pop("__think", 0) if isinstance(item, dict) else 0  # nº de tokens de razonamiento
                blanco = item.pop("__blanco", 0) if isinstance(item, dict) else 0  # respuesta degenerada: solo "\n"
                error = item.pop("__error", None) if isinstance(item, dict) else None  # error dentro del stream
                content = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
                usage = {"prompt_tokens": 500, "completion_tokens": 80 + think}
                if not req.get("stream"):
                    body = {"choices": [{"message": {"content": content}}], "usage": usage}
                    return self._send(200, {**body, **({"timings": timings} if timings else {})})
                # streaming SSE: 1 pausa "de lectura del prompt", luego el contenido en trozos
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()

                def sse(obj):
                    self.wfile.write(b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj).encode()) + b"\n\n")
                    self.wfile.write(b"")
                    self.wfile.flush()

                time.sleep(outer.prefill_s)
                if blanco or error:
                    try:
                        for _ in range(blanco):
                            sse({"choices": [{"delta": {"content": "\n"}}]})
                        if error:
                            sse({"error": {"message": error}})
                        sse(b"[DONE]")
                    except OSError:  # el cliente cortó al ver la respuesta degenerada
                        pass
                    return
                for _ in range(think):
                    sse({"choices": [{"delta": {"reasoning_content": "hmm"}}]})
                step = max(1, len(content) // 4)
                for i in range(0, len(content), step):
                    time.sleep(0.02)
                    sse({"choices": [{"delta": {"content": content[i:i + step]}}]})
                sse({"choices": [], "usage": usage, **({"timings": timings} if timings else {})})
                sse(b"[DONE]")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
