"""Formato de cifras para la tarjeta y para la redacción de Qwen.

Reglas (plan, «Formato del resultado»):
- coma decimal, como el resto de la interfaz;
- p-valores: con p >= 0,001, como mucho 3 cifras significativas («p = 0,032»); por debajo, «p < 0,001»;
  nunca «p = 0,000»;
- IC con corchetes y punto y coma, para no chocar con la coma decimal: «[0,78; 2,90]».
"""

from __future__ import annotations

import math


def num(x: float | int | None, cifras: int = 3) -> str:
    """Número con `cifras` significativas, coma decimal y espacio fino de miles."""
    if x is None:
        return "—"
    if isinstance(x, bool):
        return "sí" if x else "no"
    if isinstance(x, int) or (isinstance(x, float) and x.is_integer() and abs(x) < 1e15):
        return _miles(f"{int(x):d}")
    if not math.isfinite(x):
        return "∞" if x > 0 else ("−∞" if x < 0 else "—")
    if x == 0:
        return "0"
    mag = math.floor(math.log10(abs(x)))
    dec = max(0, cifras - 1 - mag)
    s = f"{x:.{dec}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    ent, _, frac = s.partition(".")
    out = _miles(ent)
    return out + ("," + frac if frac else "")


def _miles(ent: str) -> str:
    signo = "−" if ent.startswith("-") else ""
    ent = ent.lstrip("-")
    if len(ent) <= 4:
        return signo + ent
    grupos = []
    while ent:
        grupos.append(ent[-3:])
        ent = ent[:-3]
    return signo + " ".join(reversed(grupos))


def p(valor: float | None) -> str:
    if valor is None or (isinstance(valor, float) and math.isnan(valor)):
        return "p no disponible"
    if valor < 0.001:
        return "p < 0,001"
    return "p = " + _p3(valor)


def _p3(v: float) -> str:
    # 0,032 / 0,41 / 0,050: tres decimales como mucho, sin ceros de cola salvo que sean significativos
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return s.replace(".", ",")


def ic(lo: float | None, hi: float | None, cifras: int = 3, unidad: str = "") -> str:
    u = f" {unidad}" if unidad else ""
    return f"[{num(lo, cifras)}; {num(hi, cifras)}]{u}"


def con_ic(nombre: str, valor: float, lo: float | None, hi: float | None, cifras: int = 3, unidad: str = "") -> str:
    u = f" {unidad}" if unidad else ""
    if lo is None or hi is None:
        return f"{nombre} = {num(valor, cifras)}{u}"
    return f"{nombre} = {num(valor, cifras)}{u} {ic(lo, hi, cifras)}"


def n(total: int, usado: int | None = None) -> str:
    if usado is None or usado == total:
        return f"n = {num(total)}"
    return f"n = {num(usado)} de {_corto(total)}"


def _corto(x: int) -> str:
    if x >= 1_000_000:
        return num(x / 1_000_000, 2) + " M"
    if x >= 10_000:
        return num(x / 1000, 3) + " mil"
    return num(x)
