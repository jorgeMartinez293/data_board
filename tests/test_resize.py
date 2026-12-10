"""Tamaños del tablero y redimensionado arrastrando bordes. El tablero está SIEMPRE lleno (sin huecos)."""
import itertools
import random

import pytest

from data_board.board import GRID_COLS, GRID_ROWS, SIZE_BY_DIMS, SIZES, Board, _tilings
from data_board.spec import ChartSpec

SPEC = ChartSpec.model_validate({"version": 1, "type": "bar", "title": "t", "source": {"path": "x.csv"},
                                 "encoding": {"x": "a", "y": ["b"]}})


def board(n: int) -> Board:
    b = Board()
    for _ in range(n):
        b.add(SPEC, {})
    return b


def check_full(b: Board) -> dict:
    """Sin solapes, dentro de la rejilla y las 12 celdas ocupadas."""
    places = b.places()
    assert len(places) == len(b.charts)
    seen = set()
    for c, r, w, h in places.values():
        assert 0 <= c and c + w <= GRID_COLS and 0 <= r and r + h <= GRID_ROWS
        assert (w, h) in SIZE_BY_DIMS                       # cada pieza es un tamaño con nombre
        cells = {(r + i, c + j) for i in range(h) for j in range(w)}
        assert not cells & seen, "dos gráficos se solapan"
        seen |= cells
    assert len(seen) == GRID_COLS * GRID_ROWS, "queda un hueco"
    assert b.state()["free"] == []
    return places


def test_tilings_are_few_and_use_only_named_sizes():
    assert [len(_tilings(n)) for n in range(1, 7)] == [1, 4, 13, 18, 9, 1]
    for n in range(1, 7):
        for t in _tilings(n):
            assert sum(w * h for _, _, w, h in t) == 12 and all((w, h) in SIZE_BY_DIMS for _, _, w, h in t)


def test_fits_depends_on_how_many_charts():
    names = lambda n: set(board(n).fits()["c1"])  # noqa: E731
    assert names(1) == {"f"}                              # solo: ocupa todo, no hay nada que cambiar
    assert names(2) == {"w", "t", "l", "g"}              # mitades o 2×2 + 4×2
    assert names(4) == {"s", "m", "a", "w", "t"}         # 3×2 no: los otros 3 no llenarían 3×2
    assert names(6) == {"s"}


@pytest.mark.parametrize("n", range(1, 7))
def test_every_offered_size_is_given_exactly_and_board_stays_full(n):
    for cid in board(n).ids():
        for key in board(n).fits()[cid]:
            b = board(n)
            b.places()
            b.set_size(cid, key)
            assert check_full(b)[cid][2:] == SIZES[key], (n, cid, key)


def test_shrinking_one_makes_the_neighbours_grow():
    b = board(2)                                          # automático: dos 3×2
    b.places()
    b.set_size("c1", "t")                                 # encoger a 2×2
    p = check_full(b)
    assert p["c1"] == (0, 0, 2, 2) and p["c2"] == (2, 0, 4, 2)


def test_intermediate_width_and_tall_sizes():
    b = board(3)
    b.places()
    b.set_size("c1", "a")
    assert check_full(b)["c1"][2:] == (4, 1)
    b.set_size("c2", "t")
    p = check_full(b)
    assert p["c2"][2:] == (2, 2)


def test_top_edge_of_second_row_chart_grows_upwards_in_place():
    b = board(3)                                          # automático: c3 abajo a la derecha
    assert b.places()["c3"] == (3, 1, 3, 1)
    b.set_size("c3", "l", at=(3, 0))
    assert check_full(b)["c3"] == (3, 0, 3, 2)


def test_left_edge_grows_leftwards_and_does_not_shuffle_the_top_row():
    b = board(4)                                          # 2×2 de 3×1
    before = b.places()
    b.set_size("c4", "a", at=(2, 1))
    p = check_full(b)
    assert p["c4"] == (2, 1, 4, 1) and p["c3"] == (0, 1, 2, 1)
    assert p["c1"] == before["c1"] and p["c2"] == before["c2"]


def test_very_large_in_the_middle_can_grow_to_both_sides():
    b = board(2)
    b.places()
    b.set_size("c2", "g", at=(2, 0))                      # 4×2 a la derecha, el otro 2×2
    assert check_full(b)["c2"] == (2, 0, 4, 2)
    b.set_size("c2", "w", at=(0, 0))                      # ahora a lo ancho: el otro pasa abajo, también ancho
    p = check_full(b)
    assert p["c2"][2:] == (6, 1) and p["c1"][2:] == (6, 1)


def test_impossible_request_still_fills_the_board():
    b = board(4)
    b.set_size("c1", "g")                                 # 4×2 con 4 gráficos no se puede: se acerca y llena
    check_full(b)
    assert b.get("c1").size == "g"                        # lo pedido se guarda tal cual


def test_preview_does_not_change_anything():
    b = board(3)
    before = b.places()
    prev = b.preview("c1", "s", (0, 0))
    assert prev["c1"][2:] == (2, 1) and sum(w * h for _, _, w, h in prev.values()) == 12
    assert b.get("c1").size is None and b.places() == before


def test_anchor_is_clamped_and_cleared_by_requests_without_position():
    b = board(3)
    b.set_size("c2", "g", at=(5, 1))
    assert b.get("c2").anchor == (2, 0)
    b.set_size("c2", "m")
    assert b.get("c2").anchor is None
    b.set_size("c2", "m", at="basura")
    assert b.get("c2").anchor is None


def test_every_combination_fills_the_board():
    keys = [None, *SIZES]
    rng = random.Random(7)
    for n in range(1, 7):
        combos = list(itertools.product(keys, repeat=n))
        for combo in rng.sample(combos, min(len(combos), 300)):
            b = board(n)
            for i, k in enumerate(combo):
                at = (rng.randrange(GRID_COLS), rng.randrange(GRID_ROWS)) if rng.random() < .5 else None
                b.set_size(f"c{i + 1}", k, at)
            check_full(b)
            assert all(c.size == k for c, k in zip(b.charts, combo))   # el reparto no cambia lo pedido


def test_model_actions_fill_the_board_too():
    rng = random.Random(3)
    for n in range(1, 7):
        for _ in range(60):
            b = board(n)
            for c in b.charts:
                b.apply_actions([{"op": "size", "id": c.id, "size": rng.choice([*SIZES, "xl"])}])
            check_full(b)


def test_new_sizes_survive_save_and_load():
    b = board(2)
    b.set_size("c1", "g")
    b2, lost = Board.from_dict(b.to_dict(), lambda spec: {})
    assert not lost and b2.get("c1").size == "g"


def test_state_includes_fits_only_in_grid():
    b = board(2)
    assert set(b.state()["fits"]) == {"c1", "c2"}
    b.set_layout("tabs")
    assert b.state()["fits"] == {}


def test_dashboard_api_position_and_preview(tmp_path):
    from pathlib import Path

    from data_board.dashboard import DashboardApi
    from data_board.settings import Settings
    ex = Path(__file__).resolve().parent.parent / "examples" / "data" / "ventas.csv"
    api = DashboardApi(Settings(), mock=True, dataset_path=str(ex), home=tmp_path)
    for text in ("una tarta", "barras por región", "una línea por mes"):
        r = api.send(text)
        assert r["ok"], r
        if r["analyze"]:
            assert api.answer()["ok"]
    ids = [c["id"] for c in api.get_state()["board"]["charts"]]
    assert len(ids) == 3
    pv = api.preview_size(ids[-1], "a", [2, 1])
    assert pv["ok"] and tuple(pv["places"][ids[-1]]) == (2, 1, 4, 1)
    st = api.set_size(ids[-1], "a", [2, 1])["board"]
    place = {c["id"]: tuple(c["place"]) for c in st["charts"]}
    assert place[ids[-1]] == (2, 1, 4, 1) and st["free"] == []
