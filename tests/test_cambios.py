"""Vista «Datos»: la copia limpia marca qué cambió (columnas, celdas, filas y columnas quitadas)."""

from pathlib import Path

import polars as pl

from data_board.cambios import Cambios, Registro, page_marks
from data_board.cleaning import apply_fixes, propose_fixes
from data_board.dashboard import DashboardApi
from data_board.profile import load_dataset
from data_board.settings import Settings

SUCIOS = Path(__file__).resolve().parent.parent / "examples" / "sucios"
DIRTY = ("zona,ventas,vacia\nNorte,10,\nnorte ,12,\nSur,7,\nSur,7,\nSur,-999,\nNorte,3,\nNorte,4,\nSur,5,\n"
         "Norte,6,\nSur,8,\n")


def test_tracking_does_not_change_the_cleaning():
    for p in sorted(SUCIOS.iterdir()):
        ds = load_dataset(p)
        fixes = propose_fixes(ds)
        assert apply_fixes(ds.df, fixes).equals(apply_fixes(ds.df, fixes, Registro(ds.df))), p.name


def test_cells_rows_and_columns_are_recorded(tmp_path):
    ds = load_dataset(SUCIOS / "06_duplicados_totales_centinela.csv")
    reg = Registro(ds.df)
    clean = apply_fixes(ds.df, propose_fixes(ds), reg)
    reg.save(tmp_path)
    ch = Cambios(tmp_path)
    assert ch.n_original == ds.df.height and len(ch.gone) == ds.df.height - clean.height
    orig = ch.to_original(range(clean.height))
    assert not set(orig.tolist()) & set(ch.gone.tolist())
    assert ch.to_clean(orig).tolist() == list(range(clean.height))
    marks = page_marks(ch, orig.tolist(), clean.columns)
    assert marks and all(m[2] == "-999" for m in marks)
    for i, j, _ in marks:   # la celda marcada quedó vacía en la copia
        assert clean[i, j] is None
    gone = ch.gone_rows(ch.gone.tolist())
    assert gone.height == len(ch.gone) and gone["__motivo"].null_count() == 0


def test_get_rows_marks_changes_and_interleaves_removed_rows(tmp_path):
    src = tmp_path / "d.csv"
    src.write_text(DIRTY, encoding="utf-8")
    api = DashboardApi(Settings(), mock=True, dataset_path=str(src), home=tmp_path / "home")
    assert api.clean_dataset()["changed"]
    r = api.get_rows()
    ch = r["cambios"]
    assert ch["columnas"]["zona"]["tipo"] == "editada" and ch["n_quitadas"] >= 1
    zona = [c["name"] for c in r["columns"]].index("zona")
    assert [zona, "norte "] in [[m[1], m[2]] for m in ch["celdas"]]
    assert [c["name"] for c in ch["eliminadas"]] == ["vacia"]
    assert len(ch["eliminadas"][0]["values"]) == len(r["rows"])
    assert r["row_numbers"][:3] == [1, 2, 3] and len(r["row_numbers"]) == r["total"]
    assert r["row_numbers"][3] == 5   # la fila 4 (copia de la 3) se quitó: la numeración sigue la del fichero
    mixed = api.get_rows(quitadas=True)
    assert mixed["cambios"]["intercaladas"] and mixed["total"] == 10 and mixed["row_numbers"] == list(range(1, 11))
    gone = mixed["cambios"]["filas"]
    assert [g["i"] for g in gone] == [3] and gone[0]["motivo"].startswith("Copia exacta")
    assert mixed["rows"][3][zona] == "Sur"
    # con orden o búsqueda no se intercalan
    assert not api.get_rows(sort="ventas", quitadas=True)["cambios"]["intercaladas"]
    # el original no lleva marcas
    assert "cambios" not in api.get_rows(original=True)
