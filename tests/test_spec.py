import pytest
from pydantic import ValidationError

from data_board.spec import ChartSpec

BASE = {"source": {"path": "x.csv"}}


def spec(**kw):
    return ChartSpec.model_validate({**BASE, **kw})


def test_minimal_bar_and_y_as_string():
    s = spec(type="bar", encoding={"x": "region", "y": "importe"})
    assert s.encoding.y == ["importe"]
    assert s.animation.enabled and s.style.theme == "dark"


def test_unknown_keys_are_rejected():
    with pytest.raises(ValidationError, match="tittle"):
        spec(type="bar", tittle="x", encoding={"x": "a", "y": "b"})


@pytest.mark.parametrize("kw, msg", [
    ({"type": "bar", "encoding": {"y": "b"}}, "encoding.x"),
    ({"type": "pie", "encoding": {"x": "a", "y": ["b", "c"]}}, "una sola"),
    ({"type": "scatter", "encoding": {"x": "a"}}, "exactamente una"),
    ({"type": "histogram", "encoding": {"x": "a", "y": "b"}}, "solo usa"),
    ({"type": "bar", "encoding": {"x": "a", "y": ["b", "c"], "group": "g"}}, "group O"),
])
def test_rules_by_type(kw, msg):
    with pytest.raises(ValidationError, match=msg):
        spec(**kw)


def test_count_does_not_need_y():
    spec(type="pie", encoding={"x": "region"}, transform={"aggregate": "count"})


def test_schema_is_exportable():
    assert "properties" in ChartSpec.model_json_schema()
