"""Los estudios se guardan con el CSV (espacio de trabajo), no con la conversación:

    <espacio>/estudios/
        index.json            [{id, titulo, estado, creado, actualizado}] + cuál está activo
        e1.json               objetivo, pasos, estados, textos, notas, huellas
        e1.resultados.json    resultados de los motores (tests y modelos, con sus tablas para redibujar)
        e1.informe.md         las conclusiones (se regeneran desde e1.json)

Se escribe de forma atómica tras cada cambio de estado: si la app se cierra a mitad, queda el último paso terminado.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .modelo import Estudio


def _leer(path: Path, defecto: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return defecto


def _escribir(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    texto = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, indent=1, default=str)
    tmp.write_text(texto, encoding="utf-8")
    os.replace(tmp, path)


class Estudios:
    def __init__(self, carpeta: str | Path):
        self.dir = Path(carpeta)

    # ------------------------------------------------------------------ índice
    def indice(self) -> dict:
        d = _leer(self.dir / "index.json", {})
        return {"activo": d.get("activo"), "estudios": [x for x in d.get("estudios") or [] if isinstance(x, dict)]}

    def nuevo_id(self) -> str:
        usados = {x["id"] for x in self.indice()["estudios"]} | {p.stem for p in self.dir.glob("e*.json")
                                                                 if p.stem[1:].isdigit()}
        n = max((int(i[1:]) for i in usados if str(i)[1:].isdigit()), default=0)
        return f"e{n + 1}"

    def activo(self) -> Estudio | None:
        a = self.indice()["activo"]
        return self.cargar(a) if a else None

    def activar(self, id_: str | None) -> None:
        idx = self.indice()
        idx["activo"] = id_
        _escribir(self.dir / "index.json", idx)

    # ------------------------------------------------------------------ estudio
    def guardar(self, e: Estudio, activar: bool = True) -> None:
        from .informe import informe_codigo

        _escribir(self.dir / f"{e.id}.resultados.json", e.resultados)
        _escribir(self.dir / f"{e.id}.json", e.to_dict())
        fin = next((p for p in e.pasos if p.tipo == "conclusiones"), None)
        informe = e.informe or (fin.texto if fin is not None and fin.estado == "hecho" else "") or ""
        if informe or e.estado == "terminado":
            _escribir(self.dir / f"{e.id}.informe.md", informe or informe_codigo(e))
        idx = self.indice()
        fila = {"id": e.id, "titulo": e.titulo, "estado": e.estado, "creado": e.creado, "actualizado": e.actualizado}
        idx["estudios"] = [x for x in idx["estudios"] if x.get("id") != e.id] + [fila]
        if activar:
            idx["activo"] = e.id
        _escribir(self.dir / "index.json", idx)

    def cargar(self, id_: str) -> Estudio | None:
        d = _leer(self.dir / f"{id_}.json", None)
        if not isinstance(d, dict) or "id" not in d:
            return None
        res = _leer(self.dir / f"{id_}.resultados.json", {})
        e = Estudio.from_dict(d, res if isinstance(res, dict) else {})
        e.reabrir()
        return e

    def borrar(self, id_: str) -> None:
        for suf in (".json", ".resultados.json", ".informe.md"):
            (self.dir / f"{id_}{suf}").unlink(missing_ok=True)
        idx = self.indice()
        idx["estudios"] = [x for x in idx["estudios"] if x.get("id") != id_]
        if idx["activo"] == id_:
            idx["activo"] = None
        _escribir(self.dir / "index.json", idx)


def comprobar_huellas(e: Estudio, fichero: str, datos: list[int]) -> list[str]:
    """Marca desactualizados los pasos hechos con otro CSV (o con el mismo fichero ya modificado). Devuelve los ids
    que cambiaron. La limpieza dentro del estudio no cuenta: los pasos anteriores a ella se hicieron a propósito
    con el original y lo dicen en su huella."""
    cambiados: list[str] = []
    limpio_en = next((p for p in e.pasos if p.tipo == "limpieza" and p.estado == "hecho"), None)
    for p in e.pasos:
        if p.estado != "hecho" or not p.huella or p.tipo == "conclusiones":
            continue
        if limpio_en is not None and e.pasos.index(p) <= e.pasos.index(limpio_en):
            continue
        if p.huella.get("fichero") != fichero or list(p.huella.get("datos") or []) != list(datos):
            cambiados += e.marcar_desactualizado(p.id, "el CSV en uso cambió después de calcular este paso")
    return list(dict.fromkeys(cambiados))
