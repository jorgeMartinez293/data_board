"""Une las piezas: ruta del JSON -> payload (o payload de error).

Es la única función que la ventana necesita conocer. Cuando llegue el agente,
también será lo que llame (o un MCP server) para "pintar esta spec".
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from .builder import THEME, build_payload
from .data import DataError, load_frame, prepare, resolve_path
from .spec import ChartSpec, load_spec

WEB_DIR = Path(__file__).parent / "web"


def payload_from_spec(spec: ChartSpec, base_dir: Path) -> dict:
    df = load_frame(spec.source, base_dir)
    return build_payload(spec, prepare(spec, df), df)


def payload_from_file(spec_path: str | Path) -> dict:
    """Nunca lanza: si algo falla devuelve {"error": ...} para mostrarlo en la ventana."""
    spec_path = Path(spec_path).resolve()
    try:
        spec = load_spec(spec_path)
        return payload_from_spec(spec, spec_path.parent)
    except ValidationError as exc:
        lines = [f"• {'.'.join(map(str, e['loc'])) or '(raíz)'}: {e['msg']}" for e in exc.errors()]
        return _error("El JSON no cumple el esquema", "\n".join(lines))
    except (DataError, json.JSONDecodeError, OSError) as exc:
        return _error("Error con los datos", str(exc))
    except Exception as exc:  # noqa: BLE001 - polars puede lanzar muchas cosas
        return _error(type(exc).__name__, str(exc))


def watched_files(spec_path: str | Path) -> list[Path]:
    """Ficheros cuya modificación debe redibujar: el JSON y, si es válido, sus datos."""
    spec_path = Path(spec_path).resolve()
    files = [spec_path]
    try:
        files.append(resolve_path(load_spec(spec_path).source, spec_path.parent))
    except Exception:  # noqa: BLE001
        pass
    return files


def _error(title: str, detail: str) -> dict:
    return {"error": {"title": title, "detail": detail}, "theme": THEME["dark"]}


def export_html(payload: dict, out: str | Path) -> Path:
    """HTML autocontenido (ECharts + payload inline). Útil para compartir y para tests."""
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    inline = (
        "<script>" + (WEB_DIR / "echarts.min.js").read_text(encoding="utf-8") + "</script>\n"
        "<script>" + (WEB_DIR / "chart.js").read_text(encoding="utf-8") + "</script>\n"
        "<script>window.renderChart(" + json.dumps(payload).replace("</", "<\\/") + ");</script>"
    )
    html = html.replace('<link rel="stylesheet" href="stats.css">',
                        "<style>" + (WEB_DIR / "stats.css").read_text(encoding="utf-8") + "</style>")
    html = html.replace('<script src="echarts.min.js"></script>', "").replace(
        '<script src="chart.js"></script>', inline
    )
    out = Path(out)
    out.write_text(html, encoding="utf-8")
    return out
