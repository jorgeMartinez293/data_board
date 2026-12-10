"""Ventana de escritorio (pywebview).

pywebview abre una ventana nativa con el motor web del sistema
(WKWebView en macOS, WebView2 en Windows, GTK/Qt en Linux). Mucho más ligero
que empaquetar Chromium (QtWebEngine/Electron) y nos da HTML/JS para ECharts.

Flujo:
  1. create_window carga web/index.html (ECharts + chart.js en local, sin internet).
  2. Cuando la página termina de cargar (evento ``loaded``) mandamos el payload.
  3. Un hilo vigila el JSON y el fichero de datos (mtime cada 0.4 s). Si cambian,
     recalcula el payload y lo vuelve a enviar => "hot reload" mientras editas.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import webview

from .pipeline import WEB_DIR, payload_from_file, watched_files


class Viewer:
    def __init__(self, spec_path: str | Path, watch: bool = True):
        self.spec_path = Path(spec_path).resolve()
        self.watch = watch
        self.window: webview.Window | None = None
        self._ready = threading.Event()

    # -- envío a la página
    def push(self) -> None:
        payload = payload_from_file(self.spec_path)
        # json.dumps produce un literal JS válido; evaluate_js lo ejecuta en la página.
        self.window.evaluate_js(f"window.renderChart({json.dumps(payload)})")

    def _on_loaded(self) -> None:
        self._ready.set()
        self.push()

    # -- vigilancia de ficheros (polling simple: sin dependencias y multiplataforma)
    def _watch_loop(self) -> None:
        self._ready.wait()
        mtimes: dict[Path, float] = {}
        while True:
            files = watched_files(self.spec_path)  # se recalcula: el JSON puede cambiar de fuente
            current = {f: (f.stat().st_mtime if f.exists() else 0.0) for f in files}
            if mtimes and current != mtimes:
                time.sleep(0.1)  # deja que el editor termine de escribir
                self.push()
                current = {f: (f.stat().st_mtime if f.exists() else 0.0) for f in files}
            mtimes = current
            time.sleep(0.4)

    def run(self, debug: bool = False) -> None:
        self.window = webview.create_window(
            f"Data board — {self.spec_path.name}",
            url=str(WEB_DIR / "index.html"),
            width=1200, height=780, min_size=(640, 420),
            background_color="#191919",
        )
        self.window.events.loaded += self._on_loaded
        func = self._watch_loop if self.watch else None
        webview.start(func, debug=debug)  # bloquea hasta cerrar la ventana
