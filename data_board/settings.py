"""Ajustes del cliente LLM (servidor compatible con la API de OpenAI).

Se guardan en ``~/.data_board/settings.json`` (los edita el panel ⚙ de la
ventana) y se pueden pisar con variables de entorno o flags del CLI:

    DATA_BOARD_BASE_URL, DATA_BOARD_MODEL, DATA_BOARD_API_KEY

Valores por defecto: Strata en local (~/LLM), puerto 8080. Otros servidores: Ollama
http://localhost:11434/v1, LM Studio http://localhost:1234/v1.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

SETTINGS_PATH = Path.home() / ".data_board" / "settings.json"


@dataclass
class Settings:
    base_url: str = "http://127.0.0.1:8080/v1"  # Strata / llama.cpp
    model: str = "qwen4-35b-a3b-ud-q4_k_xl"  # vacío = autodetectar (prefiere uno con "qwen" en el nombre)
    api_key: str = ""  # los servidores locales no suelen pedirla
    temperature: float = 0.2
    max_tokens: int = 1200
    timeout_s: float = 300.0  # Strata lee los expertos del SSD: la primera respuesta puede tardar
    disable_thinking: bool = True  # pide al servidor que no "razone" antes de contestar (más rápido)
    max_retries: int = 2  # reintentos con el error de validación si Qwen se equivoca

    @classmethod
    def load(cls, path: Path = SETTINGS_PATH) -> "Settings":
        data: dict = {}
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                data = {}
        known = {f.name for f in fields(cls)}
        s = cls(**{k: v for k, v in data.items() if k in known})
        s.base_url = os.environ.get("DATA_BOARD_BASE_URL", s.base_url)
        s.model = os.environ.get("DATA_BOARD_MODEL", s.model)
        s.api_key = os.environ.get("DATA_BOARD_API_KEY", s.api_key)
        return s

    def save(self, path: Path = SETTINGS_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")

    def update(self, data: dict) -> "Settings":
        """Aplica un dict del formulario, convirtiendo tipos y ignorando claves raras."""
        for f in fields(self):
            if f.name not in data:
                continue
            v, cur = data[f.name], getattr(self, f.name)
            try:
                setattr(self, f.name, type(cur)(v) if not isinstance(cur, bool) else bool(v))
            except (TypeError, ValueError):
                pass
        self.base_url = self.base_url.strip().rstrip("/")
        self.model = self.model.strip()
        return self
