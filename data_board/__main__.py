"""CLI de Data board.

    data-board                          abre el tablero con chat (necesita un servidor LLM, o --mock)
    data-board datos.csv                igual, con el CSV ya cargado
    data-board spec.json                visor de UN gráfico a partir de una spec (fase 1)
    data-board spec.json --export o.html | --check
    data-board --schema                 imprime el JSON Schema de la spec
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .pipeline import export_html, payload_from_file
from .spec import json_schema

DATA_SUFFIXES = {".csv", ".tsv", ".txt", ".parquet"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="data-board", description="Data board: gráficos animados + chat con un modelo local.")
    ap.add_argument("path", nargs="?", help="Un .json (spec de un gráfico) o un fichero de datos (.csv, .tsv, .parquet)")
    ap.add_argument("--export", metavar="HTML", help="Spec: genera un HTML autocontenido, sin ventana")
    ap.add_argument("--check", action="store_true", help="Spec: valida y muestra el payload, sin ventana")
    ap.add_argument("--schema", action="store_true", help="Imprime el JSON Schema de la spec")
    ap.add_argument("--no-watch", action="store_true", help="Spec: no recargar al cambiar ficheros")
    ap.add_argument("--debug", action="store_true", help="Abre las devtools del webview")
    ap.add_argument("--mock", action="store_true", help="Tablero: modo demo, respuestas simuladas sin modelo")
    ap.add_argument("--base-url", help="Tablero: URL del servidor LLM (p. ej. http://localhost:1234/v1)")
    ap.add_argument("--model", help="Tablero: nombre del modelo (vacío = autodetectar)")
    a = ap.parse_args(argv)

    if a.schema:
        print(json_schema())
        return 0

    is_spec = bool(a.path) and Path(a.path).suffix.lower() == ".json"

    if is_spec and (a.check or a.export):
        payload = payload_from_file(a.path)
        if "error" in payload:
            print(f"{payload['error']['title']}:\n{payload['error']['detail']}", file=sys.stderr)
            return 1
        if a.export:
            print(f"HTML generado: {export_html(payload, a.export)}")
        else:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if is_spec:
        from .app import Viewer  # import tardío: --check/--export no necesitan pywebview

        Viewer(a.path, watch=not a.no_watch).run(debug=a.debug)
        return 0

    if a.path and Path(a.path).suffix.lower() not in DATA_SUFFIXES:
        ap.error(f"no sé qué hacer con «{a.path}» (esperaba .json, .csv, .tsv o .parquet)")

    from .dashboard import run_dashboard
    from .settings import Settings

    s = Settings.load()
    if a.base_url:
        s.base_url = a.base_url.rstrip("/")
    if a.model:
        s.model = a.model
    run_dashboard(s, mock=a.mock, dataset=a.path, debug=a.debug)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
