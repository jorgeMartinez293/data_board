"""El tablero: qué gráficos hay, en qué orden y cómo se muestran.

Vive en Python (no en JS) a propósito: es la fuente de verdad. La ventana solo
lo dibuja. Así, en la fase siguiente, el LLM podrá gestionar pestañas y
distribución llamando a las MISMAS operaciones (add/remove/set_layout/
set_active) que ya usan los botones de la interfaz.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from textwrap import shorten
from typing import Any, Callable, Literal

from .protocol import vocabulary as V
from .spec import ChartSpec

# "tabs": el histórico (pila de gráficos, el más nuevo primero; ver historial.py), no el tablero; "data": la tabla del CSV
Layout = Literal["grid", "tabs", "data"]
LAYOUTS = ("grid", "tabs", "data")

# Rejilla FIJA de 6 columnas × 2 filas (3 columnas "visuales" de 2 celdas): como mucho 6 gráficos a la vez y
# nunca hay scroll. Tamaños = (columnas, filas): anchos 2, 3, 4 o 6 columnas × 1 o 2 filas. "f" (6×2) ocupa todo
# el tablero (solo cabe si está solo); "xl" no ocupa celdas: es pantalla completa (focus) por encima de los demás. Son los mismos anchos que usa el reparto
# automático, así que todo lo que el reparto hace solo también se puede pedir a mano (arrastrando un borde).
GRID_COLS, GRID_ROWS, MAX_ON_BOARD = 6, 2, 6
SIZES: dict[str, tuple[int, int]] = {"s": (2, 1), "m": (3, 1), "a": (4, 1), "w": (6, 1),
                                     "t": (2, 2), "l": (3, 2), "g": (4, 2), "f": (6, 2)}
ACTION_SIZES = [*SIZES, "xl"]
SIZE_NAMES = {"s": "pequeño", "m": "mediano", "a": "amplio", "w": "ancho completo", "t": "alto", "l": "grande",
              "g": "muy grande", "f": "todo el tablero", "xl": "pantalla completa"}
SIZE_BY_DIMS = {dims: key for key, dims in SIZES.items()}
# El tablero está SIEMPRE lleno (decisión de jorge, 2026-12-10): el reparto es una teselación de la rejilla 6×2 en
# tantos rectángulos como gráficos. Con anchos ≥ 2 solo hay 1, 4, 13, 18, 9 y 1 teselaciones para 1…6 gráficos, y
# todas sus piezas son tamaños de SIZES (nunca sale un ancho 5 ni 1), así que se prueban todas y se elige la mejor.
# Reparto automático (ningún gráfico con tamaño propio): (col, fila, ancho, alto) según cuántos haya.
AUTO: dict[int, list[tuple[int, int, int, int]]] = {
    1: [(0, 0, 6, 2)],
    2: [(0, 0, 3, 2), (3, 0, 3, 2)],
    3: [(0, 0, 3, 2), (3, 0, 3, 1), (3, 1, 3, 1)],
    4: [(0, 0, 3, 1), (3, 0, 3, 1), (0, 1, 3, 1), (3, 1, 3, 1)],
    5: [(0, 0, 2, 1), (2, 0, 2, 1), (4, 0, 2, 1), (0, 1, 3, 1), (3, 1, 3, 1)],
    6: [(c * 2, r, 2, 1) for r in range(2) for c in range(3)],
}


@dataclass
class BoardChart:
    id: str
    spec: ChartSpec
    payload: dict
    size: str | None = None  # None = reparto automático; si no, una clave de SIZES
    pinned: bool = False  # fijado: va el primero y ni "quitar" ni "limpiar" lo borran
    sized_at: int = 0  # cuándo se pidió su tamaño (0 = nunca): si no cabe todo, cede primero lo más antiguo
    anchor: tuple[int, int] | None = None  # (columna, fila) donde lo dejó el usuario al arrastrar un borde
    request: str = ""  # what the user asked when it was drawn: tells the model which charts belong to an earlier question

    @property
    def title(self) -> str:
        return self.spec.title or f"{self.spec.type}: {self.spec.encoding.x}"

    def meta(self) -> dict:
        return {"id": self.id, "title": self.title, "subtitle": self.spec.subtitle or "", "type": self.spec.type,
                "size": self.size, "pinned": self.pinned}


class Board:
    def __init__(self) -> None:
        self.charts: list[BoardChart] = []
        self.layout: Layout = "grid"
        self.active: str | None = None
        self.focus: str | None = None  # gráfico ampliado a pantalla completa
        self.chart_layout: Layout = "grid"  # última vista de gráficos (para volver desde "data")
        self._seq = 0
        self._size_seq = 0
        self._prev: dict[str, tuple[int, int]] = {}  # dónde estaba cada uno en el último reparto (para no barajar)

    def add(self, spec: ChartSpec, payload: dict, request: str = "") -> BoardChart:
        self._seq += 1
        item = BoardChart(f"c{self._seq}", spec, payload, request=request)
        self.charts.append(item)
        self._sort()
        if self.active is None:
            self.active = item.id
        return item

    def get(self, chart_id: str) -> BoardChart | None:
        return next((c for c in self.charts if c.id == chart_id), None)

    def remove(self, chart_id: str) -> None:
        self.charts = [c for c in self.charts if c.id != chart_id]
        if self.active == chart_id:
            self.active = self.charts[-1].id if self.charts else None
        if self.focus == chart_id:
            self.focus = None

    def clear(self, keep_pinned: bool = False) -> None:
        self.charts = [c for c in self.charts if keep_pinned and c.pinned]
        self.active = self.charts[-1].id if self.charts else None
        self.focus = None

    def _sort(self) -> None:
        self.charts.sort(key=lambda c: not c.pinned)  # estable: los fijados primero, el resto en su orden

    def set_size(self, chart_id: str, size: str | None, at: tuple[int, int] | list[int] | None = None) -> None:
        """``at`` = (columna, fila) de la esquina superior izquierda donde se quiere (al arrastrar un borde la
        silueta lo enseña ahí): el reparto lo pone en el hueco libre más cercano a ese sitio."""
        item = self.get(chart_id)
        if item and size == "xl":
            self.set_layout("grid")
            self.set_focus(chart_id)
        elif item and (size is None or size in SIZES):
            item.size = size
            self._size_seq += 1
            item.sized_at = self._size_seq if size else 0
            item.anchor = None
            if size and at is not None:
                try:
                    w, h = SIZES[size]
                    col, row = int(at[0]), int(at[1])
                    item.anchor = (max(0, min(GRID_COLS - w, col)), max(0, min(GRID_ROWS - h, row)))
                except (TypeError, ValueError, IndexError):
                    item.anchor = None

    def make_room(self, n_new: int) -> list[str]:
        """Hace sitio para ``n_new`` gráficos nuevos quitando los más antiguos sin fijar (máximo 6 a la vez)."""
        notes = []
        while len(self.charts) + n_new > MAX_ON_BOARD:
            victim = next((c for c in self.charts if not c.pinned), None)
            if victim is None:
                break
            self.remove(victim.id)
            notes.append(f"«{victim.title}»: quitado para hacer sitio (máximo {MAX_ON_BOARD} gráficos).")
        return notes

    def keep_only(self, ids: list[str]) -> list[str]:
        """Quita todos los gráficos que no están en ``ids``. Devuelve los títulos quitados."""
        gone = [c for c in self.charts if c.id not in ids]
        for c in gone:
            self.remove(c.id)
        return [c.title for c in gone]

    @property
    def room(self) -> int:
        return max(0, MAX_ON_BOARD - len(self.charts))

    def places(self) -> dict[str, tuple[int, int, int, int]]:
        """Dónde va cada gráfico en la rejilla 6×2: (columna, fila, ancho, alto). La rejilla queda SIEMPRE llena y
        los tamaños guardados no se tocan (solo los efectivos de este reparto). Entre todas las teselaciones posibles
        se elige la que (por este orden de importancia):
        1. da al último tamaño pedido exactamente lo pedido (si existe alguna así) y, si se arrastró un borde, lo
           deja donde lo soltó el usuario;
        2. respeta los demás tamaños pedidos, más cuanto más reciente es el pedido;
        3. deja a cada gráfico donde estaba (no baraja) y sigue el orden del tablero (fijados primero)."""
        items = self.charts[:MAX_ON_BOARD]
        if not items:
            return {}
        if not any(c.size for c in items):
            out = {c.id: pos for c, pos in zip(items, AUTO[len(items)])}
        else:
            out = _best_tiling(items, self._prev)
        self._prev = {k: (v[0], v[1]) for k, v in out.items()}
        return out

    def preview(self, chart_id: str, size: str, at: tuple[int, int] | list[int] | None = None) -> dict:
        """Cómo quedaría el reparto si se pidiera ``size`` (en ``at``) para ``chart_id``, SIN cambiar nada: para que la
        ventana enseñe, mientras se arrastra un borde, cómo se recolocan también los demás."""
        item = self.get(chart_id)
        if not item or size not in SIZES:
            return {}
        saved = (item.size, item.sized_at, item.anchor, self._size_seq, dict(self._prev))
        try:
            self.set_size(chart_id, size, at)
            return self.places()
        finally:
            item.size, item.sized_at, item.anchor, self._size_seq, self._prev = saved

    def fits(self) -> dict[str, list[str]]:
        """Para cada gráfico, los tamaños que puede tener DE VERDAD con los que hay (con la rejilla llena).
        Depende solo de cuántos gráficos hay: p. ej. con 4, un 3×2 dejaría 3×2 para 3 gráficos de ancho ≥ 2, que no
        se puede llenar. La ventana lo usa para que la silueta al arrastrar un borde solo salte a tamaños posibles."""
        items = self.charts[:MAX_ON_BOARD]
        ok = [k for k in SIZES if SIZES[k] in _dims_for(len(items))]
        return {c.id: list(ok) for c in items}

    def free_cells(self, places: dict[str, tuple[int, int, int, int]] | None = None) -> list[list[int]]:
        """Huecos de la rejilla que no ocupa ningún gráfico, como rectángulos [col, fila, ancho, alto]."""
        places = self.places() if places is None else places
        if not places or self.layout != "grid":
            return []
        occ = [[False] * GRID_COLS for _ in range(GRID_ROWS)]
        for c, r, w, h in places.values():
            for i in range(r, r + h):
                for j in range(c, c + w):
                    occ[i][j] = True
        out = []
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                if occ[r][c]:
                    continue
                w = 1
                while c + w < GRID_COLS and not occ[r][c + w]:
                    w += 1
                h = 1
                while r + h < GRID_ROWS and all(not occ[r + h][j] for j in range(c, c + w)):
                    h += 1
                for i in range(r, r + h):
                    for j in range(c, c + w):
                        occ[i][j] = True
                out.append([c, r, w, h])
        return out

    def cycle_size(self, chart_id: str) -> None:
        order = [None, *SIZES]  # automático -> s -> m -> a -> w -> t -> l -> g -> f -> automático (xl = ⤢ pantalla completa)
        item = self.get(chart_id)
        if item:
            self.set_size(chart_id, order[(order.index(item.size) + 1) % len(order)])

    def set_pinned(self, chart_id: str, pinned: bool) -> None:
        item = self.get(chart_id)
        if item:
            item.pinned = pinned
            self._sort()

    def move(self, chart_id: str, to: int) -> None:
        """``to``: posición final, empezando en 1."""
        item = self.get(chart_id)
        if item:
            self.charts.remove(item)
            self.charts.insert(max(0, min(len(self.charts), to - 1)), item)
            self._sort()

    def set_focus(self, chart_id: str | None) -> None:
        self.focus = chart_id if chart_id is None or self.get(chart_id) else self.focus
        if self.focus:
            self.active = self.focus

    def apply_actions(self, actions: list[dict[str, Any]]) -> list[str]:
        """Ejecuta las acciones que pide el modelo (mismas operaciones que los botones). Nunca lanza:
        devuelve frases cortas con lo hecho (o por qué no se pudo) para mostrarlas en el chat."""
        notes: list[str] = []
        for a in actions or []:
            if not isinstance(a, dict):
                continue
            op, cid = a.get("op"), a.get("id")
            item = self.get(cid) if cid else None
            name = f"«{item.title}»" if item else ""
            if op in ("size", "move", "remove", "pin", "unpin", "focus") and not item:
                notes.append(f"No encontré el gráfico {cid or '(sin id)'}.")
            elif op == "size":
                size = a.get("size")
                if size in ACTION_SIZES:
                    self.set_size(cid, size)
                    notes.append(f"{name}: tamaño {SIZE_NAMES[size]}.")
            elif op == "move":
                to = int(a.get("to") or 1)
                self.move(cid, to)
                notes.append(f"{name}: movido a la posición {self.charts.index(item) + 1}.")
            elif op == "remove":
                if item.pinned:
                    notes.append(f"{name} está fijado: no lo quito (desfíjalo antes).")
                else:
                    self.remove(cid)
                    notes.append(f"{name}: quitado.")
            elif op in ("pin", "unpin"):
                self.set_pinned(cid, op == "pin")
                notes.append(f"{name}: {'fijado' if op == 'pin' else 'desfijado'}.")
            elif op == "focus":
                self.set_layout("grid")
                self.set_focus(cid)
                notes.append(f"{name}: ampliado a pantalla completa.")
            elif op == "unfocus":
                self.focus = None
                notes.append("Vuelvo a la vista normal.")
            elif op == "layout" and a.get("layout") in LAYOUTS:
                self.set_layout(a["layout"])
                self.focus = None
                notes.append("Vista: " + {"grid": "rejilla.", "tabs": "histórico (pila de gráficos).", "data": "datos (tabla del CSV)."}[a["layout"]])
            elif op == "reset":
                for c in self.charts:
                    c.size, c.sized_at = None, 0
                notes.append("Tamaños automáticos.")
            elif op == "clear":
                n = len([c for c in self.charts if not c.pinned])
                self.clear(keep_pinned=True)
                notes.append(f"Tablero limpio ({n} gráficos quitados" + ("; los fijados se quedan)." if self.charts else ")."))
        return notes

    def set_layout(self, layout: str) -> None:
        if layout not in LAYOUTS:
            raise ValueError(f"layout desconocido: {layout}")
        self.layout = layout  # type: ignore[assignment]
        if layout != "data":
            self.chart_layout = layout  # type: ignore[assignment]

    def show_charts(self) -> None:
        """Si se está viendo la tabla del CSV, vuelve a la última vista de gráficos (p. ej. al llegar uno nuevo)."""
        if self.layout == "data":
            self.layout = self.chart_layout

    # ------------------------------------------------------- persistencia
    def to_dict(self) -> dict:
        """Lo necesario para reconstruir el tablero . Sin payloads (se recalculan con el dataset al abrirlo), salvo
        los de modelos: ajustar uno otra vez puede tardar minutos."""
        return {"layout": self.layout, "chart_layout": self.chart_layout, "active": self.active, "focus": self.focus,
                "seq": self._seq, "size_seq": self._size_seq,
                "charts": [{"id": c.id, "spec": c.spec.model_dump(mode="json", exclude_none=True), "size": c.size,
                            "pinned": c.pinned, "sized_at": c.sized_at, "request": c.request,
                            **({"payload": c.payload} if c.spec.modelo else {})}
                           for c in self.charts]}

    @classmethod
    def from_dict(cls, data: dict, rebuild: Callable[[ChartSpec], dict], same_data: bool = False) -> tuple["Board", list[str]]:
        """``rebuild(spec) -> payload``. Un gráfico que ya no se puede construir se descarta (devuelve sus títulos).
        ``same_data``: the file has not changed, so a model chart is drawn as it was saved instead of fitting it again."""
        b, lost = cls(), []
        b._seq, b._size_seq = int(data.get("seq", 0)), int(data.get("size_seq", 0))
        for c in data.get("charts", []):
            try:
                spec = ChartSpec.model_validate(c["spec"])
                payload = (c.get("payload") if same_data else None) or rebuild(spec)
            except Exception:  # noqa: BLE001 - p. ej. una columna que ya no existe
                lost.append(str((c.get("spec") or {}).get("title") or c.get("id")))
                continue
            size = c.get("size") if c.get("size") in SIZES else None
            b.charts.append(BoardChart(c["id"], spec, payload, size, bool(c.get("pinned")), int(c.get("sized_at", 0)),
                                       request=str(c.get("request") or "")))
        b._sort()
        ids = b.ids()
        b.layout = data.get("layout") if data.get("layout") in LAYOUTS else "grid"
        b.chart_layout = data.get("chart_layout") if data.get("chart_layout") in ("grid", "tabs") else "grid"
        b.active = data.get("active") if data.get("active") in ids else (ids[-1] if ids else None)
        b.focus = data.get("focus") if data.get("focus") in ids else None
        return b, lost

    def set_active(self, chart_id: str) -> None:
        if self.get(chart_id):
            self.active = chart_id

    def state(self) -> dict:
        """Solo metadatos (los payloads, pesados, se envían una vez al crear el gráfico)."""
        places = self.places()
        return {"layout": self.layout, "active": self.active, "focus": self.focus, "max": MAX_ON_BOARD,
                "charts": [{**c.meta(), "place": places.get(c.id)} for c in self.charts],
                "free": self.free_cells(places), "fits": self.fits() if self.layout == "grid" else {}}

    def summary(self) -> list[str]:
        """Lo que ya está en pantalla, para el prompt. El id es ESTABLE (no cambia si se borran otros)."""
        return [line + (f' drawn for "{shorten(c.request, 90, placeholder="…")}"' if c.request else "")
                for c, line in zip(self.charts, self._lines())]

    def _lines(self) -> list[str]:
        out = []
        for c in self.charts:
            flags = ", ".join(f for f in (f"size {c.size}" if c.size else "", "pinned" if c.pinned else "", "focused" if c.id == self.focus else "") if f)
            if c.spec.modelo is not None:
                pet = c.spec.modelo.peticion
                out.append(f"{c.id} [model of {pet.get('respuesta')}] {c.title} "
                           f"({c.spec.modelo.grafico}" + (f"; {flags}" if flags else "") + ")")
                continue
            if c.spec.analisis is not None:
                pet = c.spec.analisis.peticion
                cols = ",".join(str(pet[k]) for k in ("col", "col2", "grupo") if pet.get(k)) or "-"
                out.append(f"{c.id} [{V.TEST_NAMES.get(pet.get('test'), 'test')}] {c.title} ({cols}" + (f"; {flags}" if flags else "") + ")")
                continue
            out.append(f"{c.id} [{c.spec.type}] {c.title} (x={c.spec.encoding.x}, y={','.join(c.spec.encoding.y) or '-'}"
                       + (f"; {flags}" if flags else "") + ")")
        return out

    def ids(self) -> list[str]:
        return [c.id for c in self.charts]


# ------------------------------------------------------------------ reparto: teselaciones de la rejilla 6×2
_TILINGS: dict[int, list[tuple[tuple[int, int, int, int], ...]]] = {}


def _tilings(n: int) -> list[tuple[tuple[int, int, int, int], ...]]:
    """Todas las formas de llenar la rejilla con ``n`` rectángulos (col, fila, ancho, alto) de ancho ≥ 2.
    Se calculan una vez por ``n`` (son pocas: 1, 4, 13, 18, 9, 1)."""
    if n in _TILINGS:
        return _TILINGS[n]
    out: list[tuple[tuple[int, int, int, int], ...]] = []
    occ = [[False] * GRID_COLS for _ in range(GRID_ROWS)]
    cur: list[tuple[int, int, int, int]] = []

    def rec(left: int) -> None:
        cell = next(((r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS) if not occ[r][c]), None)
        if cell is None:
            if len(cur) == n:
                out.append(tuple(cur))
            return
        k = n - len(cur)
        if k <= 0 or left < 2 * k:
            return
        r, c = cell
        for h in range(1, GRID_ROWS - r + 1):
            for w in range(2, GRID_COLS - c + 1):
                if (w, h) not in SIZE_BY_DIMS or left - w * h < 2 * (k - 1):
                    continue
                if any(occ[i][j] for i in range(r, r + h) for j in range(c, c + w)):
                    continue
                _mark(occ, r, c, w, h, True)
                cur.append((c, r, w, h))
                rec(left - w * h)
                cur.pop()
                _mark(occ, r, c, w, h, False)

    rec(GRID_COLS * GRID_ROWS)
    _TILINGS[n] = out
    return out


def _dims_for(n: int) -> set[tuple[int, int]]:
    return {(w, h) for t in _tilings(n) for (_, _, w, h) in t}


def _mark(occ: list[list[bool]], r: int, c: int, w: int, h: int, value: bool) -> None:
    for i in range(r, r + h):
        for j in range(c, c + w):
            occ[i][j] = value


def _best_tiling(items: list[BoardChart], prev: dict[str, tuple[int, int]]) -> dict[str, tuple[int, int, int, int]]:
    """Elige teselación y qué gráfico va en cada pieza minimizando un coste (ver Board.places)."""
    n = len(items)
    stamps = sorted({c.sized_at for c in items if c.size and c.sized_at})
    latest = max(items, key=lambda c: c.sized_at)
    latest_id = latest.id if latest.size and latest.sized_at else None
    want = {c.id: SIZES[c.size] for c in items if c.size}
    weight = {c.id: 1 + stamps.index(c.sized_at) if c.sized_at in stamps else 1 for c in items}

    def dev(cid: str, w: int, h: int) -> float:
        rw, rh = want[cid]
        return abs(w - rw) / 2 + abs(h - rh) * 1.5

    best, best_cost = None, None
    for tiling in _tilings(n):
        # orden de lectura de las piezas, para penalizar que el orden del tablero quede al revés
        rank = {t: i for i, t in enumerate(sorted(tiling, key=lambda t: (t[1], t[0])))}
        for perm in itertools.permutations(tiling):
            cost = 0.0
            for idx, (c, t) in enumerate(zip(items, perm)):
                if c.id in want:
                    d = dev(c.id, t[2], t[3])
                    cost += (1000 if c.id == latest_id and d else 0) + d * 10 * weight[c.id]
                    if c.id == latest_id and c.anchor:
                        cost += 3 * (abs(t[0] - c.anchor[0]) + abs(t[1] - c.anchor[1]))
                if c.id in prev:
                    cost += abs(t[0] - prev[c.id][0]) + abs(t[1] - prev[c.id][1])
                for c2, t2 in zip(items[idx + 1:], perm[idx + 1:]):
                    if rank[t] > rank[t2]:
                        cost += 3
            if best_cost is None or cost < best_cost - 1e-9:
                best, best_cost = perm, cost
    assert best is not None
    return {c.id: t for c, t in zip(items, best)}
