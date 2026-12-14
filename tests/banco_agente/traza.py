"""Envoltorio del cliente LLM que guarda la TRAZA completa de cada llamada: qué vio el modelo y qué contestó en bruto.

Para diagnosticar un fallo hace falta ver el prompt exacto, la respuesta sin procesar, los reintentos con su error de
validación y los tokens/tiempos; con solo «qué test eligió» no se sabe si falló por una descripción del catálogo,
por el esquema JSON o por el modelo. El system prompt (perfil del dataset + guía, ~10k tokens) es el mismo en todas las
llamadas de un dataset: se guarda UNA vez en <carpeta>/prompts/<sha>.txt y cada llamada lleva solo el sha.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

from data_board.llm import LLMError


class Grabador:
    def __init__(self, llm, carpeta: Path):
        self._llm = llm
        self._prompts = Path(carpeta) / "prompts"
        self._prompts.mkdir(parents=True, exist_ok=True)
        self.llamadas: list[dict] = []

    def __getattr__(self, nombre):   # cancel_event, abort, test…: lo demás es del cliente de verdad
        return getattr(self._llm, nombre)

    def tomar(self) -> list[dict]:
        out, self.llamadas = self.llamadas, []
        return out

    def chat(self, messages, schema=None, context=None, **kw):
        sistema = next((m["content"] for m in messages if m["role"] == "system"), "")
        sha = hashlib.sha1(sistema.encode()).hexdigest()[:10]
        ruta = self._prompts / f"{sha}.txt"
        if not ruta.exists():
            ruta.write_text(sistema, encoding="utf-8")
        reg = {"tipo": (context or {}).get("kind"), "reintento": bool((context or {}).get("retry")),
               "system_sha": sha, "con_esquema": schema is not None,
               "mensajes": [m for m in messages if m["role"] != "system"]}
        t0 = time.perf_counter()
        try:
            res = self._llm.chat(messages, schema, context=context, **kw)
        except LLMError as e:
            reg.update(error=f"{e.title}: {e.detail}"[:500], segundos=round(time.perf_counter() - t0, 1))
            self.llamadas.append(reg)
            raise
        reg.update(respuesta=res.content, prompt_tokens=res.prompt_tokens, gen_tokens=res.completion_tokens,
                   razonamiento_tokens=res.reasoning_tokens, prompt_s=res.prompt_s, gen_s=res.gen_s,
                   modo_salida=res.mode, segundos=round(time.perf_counter() - t0, 1))
        self.llamadas.append(reg)
        return res
