"""Barra de progreso de las evaluaciones de fórmulas con Qwen (se actualiza sola).

Uso:  uv run python tests/progreso_eval.py        (Ctrl+C para salir)

Lee los registros /tmp/eval*_<lote>.log que escribe tests/eval_formulas.py y cuenta los casos hechos
(✔ aciertos, ✘ fallos) frente al total de examples/formulas/<lote>/casos.json.
"""
import glob
import json
import os
import re
import sys
import time

RAIZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples", "formulas")
ANCHO = 30


def total(lote: str) -> int:
    try:
        with open(os.path.join(RAIZ, lote, "casos.json"), encoding="utf-8") as f:
            return len(json.load(f))
    except Exception:  # noqa: BLE001
        return 0


def filas():
    logs = sorted(glob.glob("/tmp/eval*_*.log"), key=os.path.getmtime)
    for path in logs[-6:]:
        m = re.match(r"eval(v?)_(.+)\.log", os.path.basename(path))
        if not m:
            continue
        lote = m.group(2)
        txt = open(path, encoding="utf-8", errors="replace").read()
        ok, ko = txt.count("\n✔") + txt.startswith("✔"), txt.count("\n✘") + txt.startswith("✘")
        n, tot = ok + ko, total(lote) or 1
        acabado = re.search(r"\d+/\d+ = [\d.]+%", txt)
        viejo = time.time() - os.path.getmtime(path)
        estado = "terminado" if acabado else ("en marcha" if viejo < 120 else f"sin cambios hace {int(viejo // 60)} min")
        barra = "█" * int(ANCHO * n / tot) + "░" * (ANCHO - int(ANCHO * n / tot))
        pct = f"{100 * ok / n:5.1f} % acierto" if n else "     —"
        nombre = lote + (" (re-medida)" if m.group(1) else "")
        yield f"{nombre:18} {barra} {n:3}/{tot:<3} {pct}  ✘ {ko}  · {estado}"


def main():
    try:
        while True:
            lineas = list(filas()) or ["(no hay ninguna evaluación en marcha)"]
            sys.stdout.write("\033[2J\033[H" + time.strftime("%H:%M:%S") + "  evaluación de fórmulas con Qwen\n\n"
                             + "\n".join(lineas) + "\n\nCtrl+C para salir\n")
            sys.stdout.flush()
            time.sleep(5)
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
