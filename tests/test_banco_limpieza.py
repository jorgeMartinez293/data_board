"""El banco de CSV sucios (examples/sucios) como test: todo error se detecta y lo que tiene arreglo, se corrige."""

import pytest

from banco_limpieza import CASES, evaluate

RESULTS = {(r["csv"], r["error"]): r for r in evaluate()}


@pytest.mark.parametrize("csv, error", [(c[0], c[1]) for c in CASES])
def test_banco(csv, error):
    r = RESULTS[(csv, error)]
    assert r["detectado"] == "sí", r
    assert r["corregido"] in ("sí", "solo aviso"), r
