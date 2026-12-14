"""Varios CSV abiertos a la vez: cada uno es un *espacio de trabajo* con su copia del fichero, su tablero y su chat.

Todo vive en ``~/.data_board/workspaces/<id>/`` (o ``$DATA_BOARD_HOME/workspaces``):

    meta.json      nombre, ruta original, fichero de datos en uso, filas, propuestas...
    data/<fichero> COPIA del CSV que abrió el usuario (el original no se vuelve a leer ni se toca nunca)
    data/<nombre>.limpio.csv   copia limpia, si el modelo aprobó arreglos (pasa a ser el fichero en uso)
    board.json     gráficos (specs, tamaños, fijados, vista) sin payloads: se recalculan al abrir
    chat.json      la conversación tal y como se ve en la ventana
    history.json   el historial compacto que el agente manda al modelo (contexto de las preguntas siguientes)
    familia.json   contrastes de la conversación (corrección de falsos descubrimientos, Benjamini-Hochberg)
    modelos.json   modelos ajustados en la conversación (para cambiarlos con `base` o predecir con ellos)
    historial.json histórico de gráficos (modo pestañas: pila, el más nuevo primero)
    chats/         conversaciones anteriores (al pulsar «Nueva conversación» no se borra nada)

``index.json`` (en la carpeta workspaces) guarda qué espacios están abiertos, en qué orden, y cuál está activo.
Cerrar un espacio solo lo quita de los abiertos: sigue en disco (``recent``) hasta que se borra.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_HOME = Path.home() / ".data_board"


def store_home() -> Path:
    return Path(os.environ.get("DATA_BOARD_HOME") or DEFAULT_HOME)


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _write_json(path: Path, data: Any) -> None:
    """Escritura atómica: si la app se cierra a mitad, queda el fichero anterior, nunca uno roto."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def fingerprint(path: str | Path) -> list[int]:
    st = Path(path).stat()
    return [st.st_size, st.st_mtime_ns]


@dataclass
class WorkspaceMeta:
    id: str
    name: str  # nombre del fichero original (lo que se ve en la barra)
    original: str  # ruta absoluta del fichero que abrió el usuario
    data_file: str  # fichero en uso, relativo a la carpeta del espacio ("data/x.csv" o "data/x.limpio.csv")
    fingerprint: list[int] = field(default_factory=list)  # [tamaño, mtime_ns] del original al copiarlo
    created: float = 0.0
    opened: float = 0.0
    rows: int = 0
    columns: int = 0
    charts: int = 0
    cleaned: bool = False
    suggestions: list[str] | None = None  # propuestas del modelo (caché: no se vuelven a pedir al reabrir)

    @classmethod
    def from_dict(cls, d: dict) -> "WorkspaceMeta":
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in known})


class WorkspaceStore:
    def __init__(self, home: Path | None = None):
        self.root = (home or store_home()) / "workspaces"
        self.root.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------- índice
    def index(self) -> dict:
        idx = _read_json(self.root / "index.json", {})
        open_ids = [i for i in idx.get("open", []) if (self.root / i / "meta.json").exists()]
        active = idx.get("active") if idx.get("active") in open_ids else (open_ids[-1] if open_ids else None)
        return {"open": open_ids, "active": active}

    def save_index(self, open_ids: list[str], active: str | None) -> None:
        _write_json(self.root / "index.json", {"open": open_ids, "active": active})

    # ---------------------------------------------------------- espacios
    def dir(self, ws_id: str) -> Path:
        return self.root / ws_id

    def create(self, original: str | Path) -> WorkspaceMeta:
        """Copia el fichero dentro de un espacio nuevo. Lanza OSError si no se puede leer/copiar."""
        src = Path(original).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"No existe el fichero: {src}")
        ws_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        d = self.dir(ws_id)
        (d / "data").mkdir(parents=True)
        try:
            shutil.copy2(src, d / "data" / src.name)
        except OSError:
            shutil.rmtree(d, ignore_errors=True)
            raise
        now = time.time()
        meta = WorkspaceMeta(ws_id, src.name, str(src), f"data/{src.name}", fingerprint(src), now, now)
        self.save_meta(meta)
        return meta

    def meta(self, ws_id: str) -> WorkspaceMeta | None:
        d = _read_json(self.dir(ws_id) / "meta.json", None)
        return WorkspaceMeta.from_dict(d) if d else None

    def save_meta(self, meta: WorkspaceMeta) -> None:
        _write_json(self.dir(meta.id) / "meta.json", meta.__dict__)

    def all(self) -> list[WorkspaceMeta]:
        out = [m for p in self.root.iterdir() if p.is_dir() and (m := self.meta(p.name))]
        return sorted(out, key=lambda m: -m.opened)

    def find(self, original: str | Path) -> WorkspaceMeta | None:
        """Un espacio del MISMO fichero sin cambios desde que se copió (si cambió, toca copiarlo otra vez)."""
        src = Path(original).expanduser().resolve()
        try:
            fp = fingerprint(src)
        except OSError:
            return None
        return next((m for m in self.all() if m.original == str(src) and m.fingerprint == fp), None)

    def data_path(self, meta: WorkspaceMeta) -> Path:
        return self.dir(meta.id) / meta.data_file

    def original_copy(self, meta: WorkspaceMeta) -> Path:
        return self.dir(meta.id) / "data" / meta.name

    def delete(self, ws_id: str) -> None:
        if ws_id and (self.root / ws_id).resolve().parent == self.root.resolve():
            shutil.rmtree(self.root / ws_id, ignore_errors=True)

    # ------------------------------------------------- tablero/chat/historial
    def load_part(self, ws_id: str, part: str, default: Any) -> Any:
        return _read_json(self.dir(ws_id) / f"{part}.json", default)

    def save_part(self, ws_id: str, part: str, data: Any) -> None:
        _write_json(self.dir(ws_id) / f"{part}.json", data)

    def archive_chat(self, ws_id: str, chat: list, history: list, extra: dict | None = None) -> None:
        """``extra``: lo demás que pertenece a la conversación (familia de contrastes, histórico de gráficos)."""
        if chat:
            _write_json(self.dir(ws_id) / "chats" / f"{time.strftime('%Y%m%d-%H%M%S')}.json",
                        {"chat": chat, "history": history, **(extra or {})})
