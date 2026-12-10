from pathlib import Path

import polars as pl
import pytest

from data_board.builder import build_payload
from data_board.data import DataError, load_frame, prepare
from data_board.pipeline import export_html, payload_from_file
from data_board.spec import ChartSpec

EX = Path(__file__).parent.parent / "examples"


@pytest.mark.parametrize("path", sorted(p for p in EX.glob("*.json") if not p.name.startswith("99")), ids=lambda p: p.name)
def test_every_example_renders(path, tmp_path):
    payload = payload_from_file(path)
    assert "error" not in payload, payload.get("error")
    assert payload["option"]["series"]
    html = export_html(payload, tmp_path / "out.html")
    assert "renderChart" in html.read_text()


def test_broken_example_returns_error_payload():
    p = payload_from_file(EX / "99_error_a_proposito.json")
    assert "tittle" in p["error"]["detail"]


def test_european_csv_is_numeric():
    spec = ChartSpec.model_validate({"type": "histogram", "encoding": {"x": "altura_cm"},
                                     "source": {"path": "data/medidas_es.csv", "decimal": ","}})
    df = load_frame(spec.source, EX)
    assert df["altura_cm"].dtype == pl.Float64  # ';' detectado y ',' decimal


def _df():
    return pl.DataFrame({"cat": ["a", "b", "a", "c", "b", "a"], "v": [1, 2, 3, 4, 5, 6],
                         "g": ["x", "y", "x", "y", "x", "y"]})


def test_aggregate_sort_limit():
    spec = ChartSpec.model_validate({"type": "bar", "source": {"path": "-"},
                                     "encoding": {"x": "cat", "y": "v"},
                                     "transform": {"aggregate": "sum", "sort": "-y", "limit": 2}})
    out = prepare(spec, _df())
    assert out["cat"].to_list() == ["a", "b"] and out["v"].to_list() == [10, 7]


def test_typo_in_column_suggests_fix():
    spec = ChartSpec.model_validate({"type": "bar", "source": {"path": "-"}, "encoding": {"x": "catt", "y": "v"}})
    with pytest.raises(DataError, match="Querías decir 'cat'"):
        prepare(spec, _df())


def test_group_pivot_fills_missing_with_none():
    spec = ChartSpec.model_validate({"type": "bar", "source": {"path": "-"},
                                     "encoding": {"x": "cat", "y": "v", "group": "g"},
                                     "transform": {"aggregate": "sum"}})
    payload = build_payload(spec, prepare(spec, _df()))
    series = {s["name"]: s["data"] for s in payload["option"]["series"]}
    assert payload["option"]["xAxis"]["data"] == ["a", "b", "c"]
    assert series == {"x": [4, 5, None], "y": [6, 2, 4]}


def test_stagger_is_capped_for_many_elements():
    df = pl.DataFrame({"cat": [str(i) for i in range(500)], "v": list(range(500))})
    spec = ChartSpec.model_validate({"type": "bar", "source": {"path": "-"}, "encoding": {"x": "cat", "y": "v"}})
    anim = build_payload(spec, prepare(spec, df))["anim"]
    assert anim["stagger"] * 500 <= spec.animation.max_total_ms


def test_stacked_bars_round_only_the_top_segment():
    df = pl.DataFrame({"cat": ["a", "a", "b", "b"], "g": ["x", "y", "x", "y"], "v": [1, 2, 3, 0]})
    spec = ChartSpec.model_validate({"type": "bar", "source": {"path": "-"},
                                     "encoding": {"x": "cat", "y": "v", "group": "g"},
                                     "transform": {"aggregate": "sum"}, "style": {"stacked": True}})
    payload = build_payload(spec, prepare(spec, df))
    radius = {s["name"]: [d["itemStyle"]["borderRadius"] for d in s["data"]] for s in payload["option"]["series"]}
    assert radius["x"] == [0, [4, 4, 0, 0]]  # en "b" el tramo y vale 0 -> el superior es x
    assert radius["y"] == [[4, 4, 0, 0], 0]
    assert payload["anim"]["stacked"] is True


def test_axis_texts_are_kept_inside_the_chart_area():
    """El nombre del eje Y va alineado a la izquierda del eje (no se sale por la izquierda) y las etiquetas del eje X
    omiten solapes y no se salen por los extremos. (Medido en Chromium: 0 textos fuera de la tarjeta.)"""
    from data_board.builder import build_payload
    from data_board.data import prepare
    from data_board.spec import ChartSpec
    import polars as pl
    df = pl.DataFrame({"f": ["2026-03-01", "2026-03-02", "2026-03-03"], "Consumo medio diario": [1.0, 2.0, 3.0]})
    spec = ChartSpec.model_validate({"type": "line", "source": {"path": "x.csv"}, "version": 1,
                                     "encoding": {"x": "f", "y": ["Consumo medio diario"]}})
    opt = build_payload(spec, prepare(spec, df))["option"]
    assert opt["yAxis"]["nameTextStyle"]["align"] == "left"
    lab = opt["xAxis"]["axisLabel"]
    assert lab["hideOverlap"] and lab["alignMaxLabel"] == "right" and lab["alignMinLabel"] == "left"
