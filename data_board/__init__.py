"""Data board — fase 1: visor de gráficos animados a partir de una spec JSON."""

from .pipeline import export_html, payload_from_file, payload_from_spec
from .spec import ChartSpec, load_spec

__all__ = ["ChartSpec", "load_spec", "payload_from_file", "payload_from_spec", "export_html"]
__version__ = "0.1.0"
