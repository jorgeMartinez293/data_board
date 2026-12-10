"""Bancos ciegos (examples/ciegos/lote*): CSV sucios creados por un agente sin contexto del motor, con su
manifest.json. Aquí solo se comprueba lo automático: todo se carga, se limpia y la copia se relee; los controles
no proponen nada; ningún arreglo vacía valores que no estuvieran ya vacíos, salvo los marcadores de "sin dato".
La puntuación caso a caso (puntuacion.json) es manual: ✔ bien, ◐ parcial/solo aviso, ✘ no detectado, ⚠ dañino."""

import json
import shutil
from pathlib import Path

import pytest

from data_board.cleaning import apply_fixes, propose_fixes, write_copy
from data_board.profile import load_dataset

ROOT = Path(__file__).resolve().parent.parent / "examples" / "ciegos"
FILES = sorted(p for p in ROOT.glob("lote*/*") if p.name not in ("manifest.json", "puntuacion.json"))
NULLING = {"nulls", "sentinel"}


@pytest.mark.parametrize("path", FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_blind_file_cleans_without_losing_data(path, tmp_path):
    p = tmp_path / path.name
    shutil.copy(path, p)
    ds = load_dataset(p)
    fixes = propose_fixes(ds)
    df = apply_fixes(ds.df, fixes)
    again = load_dataset(write_copy(p, df))
    assert again.df.shape == df.shape
    manifest = json.loads((path.parent / "manifest.json").read_text())
    if any(m["file"] == path.name and "control" in m["problem"] for m in manifest):
        assert fixes == []
    if df.height == ds.df.height:
        nulled = {f.column for f in fixes if f.kind in NULLING or "vacíos escritos como texto" in f.description}
        for c in df.columns:
            if c in ds.df.columns and c not in nulled:
                assert df[c].null_count() <= ds.df[c].null_count(), c
