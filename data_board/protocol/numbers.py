"""Figures in the language of the protocol: decimal point, no thousands separator, 4 significant digits."""

from __future__ import annotations

import math


def num(x: float | int | None, digits: int = 4) -> str:
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, str):
        return x
    if isinstance(x, int):
        return str(x)
    if not math.isfinite(x):
        return "-" if math.isnan(x) else ("infinite" if x > 0 else "-infinite")
    if x.is_integer() and abs(x) < 1e15:
        return str(int(x))
    if 0 < abs(x) < 1e-6:
        return f"{x:.2e}"
    dec = max(0, digits - 1 - math.floor(math.log10(abs(x))))
    s = f"{x:.{dec}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def pvalue(p: float | None) -> str:
    if p is None or math.isnan(p):
        return "p not available"
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def ci(value: float | None, interval: list | None, digits: int = 3) -> str:
    if not interval or interval[0] is None or interval[1] is None:
        return num(value, digits)
    return f"{num(value, digits)} (95% CI {num(interval[0], digits)} to {num(interval[1], digits)})"
