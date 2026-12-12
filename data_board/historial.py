"""Histórico de gráficos (modo «pestañas»): una pila, el más nuevo primero.

Aquí el agente NO organiza nada: cada gráfico que crea se apila y ya está. Se guarda con el chat de cada CSV
(``historial.json`` del espacio de trabajo) y se reconstruye al abrir SIN recalcular nada:

* gráfico de un test (``type="analisis"``): se guarda el resultado del test (dict) y se vuelve a dibujar con
  ``stats.graficos.construir``, que es determinista y no vuelve a ejecutar el test;
* cualquier otro gráfico: se guarda el payload que ya se calculó.

Cada entrada recuerda con qué fichero de datos se hizo (nombre + [tamaño, mtime_ns]). Si el CSV en uso cambió
(p. ej. se aplicó una limpieza), la entrada se marca «desactualizada»: se sigue viendo tal como era.
"""

from __future__ import annotations

import time
from typing import Any

from .spec import ChartSpec, chart_key
from .stats.graficos import construir

MAX_ENTRADAS = 200


class Historial:
    def __init__(self, items: list[dict] | None = None):
        # más nuevo primero
        self.items: list[dict] = [i for i in (items or []) if isinstance(i, dict) and i.get("id")][:MAX_ENTRADAS]
        self._seq = max((int(str(i["id"])[1:]) for i in self.items if str(i["id"])[1:].isdigit()), default=0)

    # ------------------------------------------------------------------ alta
    def agregar(self, spec: ChartSpec, payload: dict, fichero: str, huella: list[int],
                resultado: dict | None = None, ts: float | None = None) -> dict | None:
        """Apila un gráfico arriba del todo. Devuelve la entrada, o None si ya estaba arriba sin cambios
        (mismo gráfico y mismos datos: no se repite)."""
        key = chart_key(spec)
        if any(i.get("key") == key and not self._desactualizada(i, fichero, huella) for i in self.items):
            return None
        self._seq += 1
        entry: dict[str, Any] = {
            "id": f"h{self._seq}", "ts": ts or time.time(), "key": key,
            "title": spec.title or spec.type, "subtitle": spec.subtitle or "", "type": spec.type,
            "spec": spec.model_dump(mode="json", exclude_none=True),
            "fichero": fichero, "huella": list(huella)}
        if resultado is not None and spec.analisis is not None:
            entry["resultado"] = resultado
            entry["grafico"] = spec.analisis.grafico
        else:
            entry["payload"] = payload
        self.items.insert(0, entry)
        del self.items[MAX_ENTRADAS:]
        return entry

    # --------------------------------------------------------------- lectura
    @staticmethod
    def _desactualizada(entry: dict, fichero: str, huella: list[int]) -> bool:
        return entry.get("fichero") != fichero or list(entry.get("huella") or []) != list(huella)

    @staticmethod
    def payload(entry: dict) -> dict | None:
        """El payload de la entrada, sin recalcular el test ni consultar el CSV."""
        if "resultado" in entry:
            return construir(entry["resultado"], entry.get("grafico") or "")
        return entry.get("payload")

    def vista(self, fichero: str, huella: list[int], ids: list[str] | None = None) -> list[dict]:
        """Lo que se manda a la ventana: entradas (todas, o solo ``ids``) con su payload y si están desactualizadas."""
        out = []
        for e in self.items:
            if ids is not None and e["id"] not in ids:
                continue
            out.append({"id": e["id"], "ts": e.get("ts"), "title": e.get("title", ""), "subtitle": e.get("subtitle", ""),
                        "type": e.get("type"), "stale": self._desactualizada(e, fichero, huella),
                        "payload": self.payload(e)})
        return out

    # ------------------------------------------------------------ persistencia
    def to_list(self) -> list[dict]:
        return list(self.items)

    @classmethod
    def from_list(cls, data: Any) -> "Historial":
        return cls(data if isinstance(data, list) else [])

    def __len__(self) -> int:
        return len(self.items)
