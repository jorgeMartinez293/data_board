"""Histórico de gráficos (modo «pestañas»): una pila, el más nuevo primero.

Aquí el agente NO organiza nada: cada gráfico que crea se apila y ya está. Se guarda con el chat de cada CSV
(``historial.json`` del espacio de trabajo) y se reconstruye al abrir SIN recalcular nada:

* gráfico de un test (``type="analisis"``): se guarda el resultado del test (dict) y se vuelve a dibujar con
  ``stats.graficos.construir``, que es determinista y no vuelve a ejecutar el test;
* vista de modelo (``type="modelo"``): se guarda el resultado del modelo (o de la comparación) y se redibuja la
  vista entera (todos sus gráficos) con ``modelos.graficos``, sin reajustar;
* cualquier otro gráfico: se guarda el payload que ya se calculó.

Cada entrada recuerda con qué fichero de datos se hizo (nombre + [tamaño, mtime_ns]). Si el CSV en uso cambió
(p. ej. se aplicó una limpieza), la entrada se marca «desactualizada»: se sigue viendo tal como era.
"""

from __future__ import annotations

import json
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

    def agregar_modelo(self, resultado: dict, fichero: str, huella: list[int], ts: float | None = None) -> dict | None:
        """Apila la vista de un modelo (todos sus gráficos) o de una comparación de modelos."""
        if not resultado or resultado.get("estado") != "ok":
            return None
        comparacion = resultado.get("test") == "comparar_modelos"
        pet = (resultado.get("extra") or {}).get("peticion") or resultado.get("spec") or {}
        key = json.dumps(["vista_modelo", resultado.get("id") if comparacion else pet], sort_keys=True, default=str)
        if any(i.get("key") == key and not self._desactualizada(i, fichero, huella) for i in self.items):
            return None
        self._seq += 1
        if comparacion:
            titulo = "Comparación de modelos"
            sub = " frente a ".join(c.get("nombre_modelo", "") for c in resultado.get("candidatos") or [])
        else:
            titulo = f"{resultado.get('nombre_modelo', 'Modelo')} · {(resultado.get('columnas') or {}).get('respuesta', '')}"
            sub = resultado.get("formula", "") + (" · definido a mano" if resultado.get("modo") == "manual" else "")
        entry: dict[str, Any] = {"id": f"h{self._seq}", "ts": ts or time.time(), "key": key, "title": titulo,
                                 "subtitle": sub, "type": "comparacion" if comparacion else "modelo",
                                 "fichero": fichero, "huella": list(huella), "modelo": resultado}
        self.items.insert(0, entry)
        del self.items[MAX_ENTRADAS:]
        return entry

    # --------------------------------------------------------------- lectura
    def models(self, fichero: str, huella: list[int]) -> list[dict]:
        """The saved results of the models fitted on the data in use, the oldest first."""
        return [e["modelo"] for e in reversed(self.items) if e.get("type") == "modelo" and not self._desactualizada(e, fichero, huella)]

    @staticmethod
    def _desactualizada(entry: dict, fichero: str, huella: list[int]) -> bool:
        return entry.get("fichero") != fichero or list(entry.get("huella") or []) != list(huella)

    @staticmethod
    def payload(entry: dict) -> dict | None:
        """El payload de la entrada, sin recalcular el test ni consultar el CSV."""
        if "resultado" in entry:
            return construir(entry["resultado"], entry.get("grafico") or "")
        return entry.get("payload")

    @staticmethod
    def vista_modelo(entry: dict) -> dict | None:
        if "modelo" not in entry:
            return None
        from .modelos.graficos import vista_comparacion, vista_modelo

        d = entry["modelo"]
        return vista_comparacion(d) if d.get("test") == "comparar_modelos" else vista_modelo(d)

    def vista(self, fichero: str, huella: list[int], ids: list[str] | None = None) -> list[dict]:
        """Lo que se manda a la ventana: entradas (todas, o solo ``ids``) con su payload y si están desactualizadas."""
        out = []
        for e in self.items:
            if ids is not None and e["id"] not in ids:
                continue
            out.append({"id": e["id"], "ts": e.get("ts"), "title": e.get("title", ""), "subtitle": e.get("subtitle", ""),
                        "type": e.get("type"), "stale": self._desactualizada(e, fichero, huella),
                        "payload": self.payload(e), **({"vista": self.vista_modelo(e)} if "modelo" in e else {})})
        return out

    # ------------------------------------------------------------ persistencia
    def to_list(self) -> list[dict]:
        return list(self.items)

    @classmethod
    def from_list(cls, data: Any) -> "Historial":
        return cls(data if isinstance(data, list) else [])

    def __len__(self) -> int:
        return len(self.items)
