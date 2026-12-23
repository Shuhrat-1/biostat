"""Карта остатков на поле: необязательные колонки «Ряд/Колонка поля»."""

from __future__ import annotations

import numpy as np

from core.validation.catalog import CATALOG, FIELD_METHODS, FIELD_SLOTS
from tests import bridge_runner as br

ROLES = {"value": "y", "group": "trt", "block": "blk", "field_row": "row", "field_col": "col"}


def _field(gradient: float = 0.5, seed: int = 3) -> dict[str, list]:
    """RCBD 6 × 4 на поле 4 ряда × 6 колонок; строки файла перемешаны."""
    rng = np.random.default_rng(seed)
    cols: dict[str, list] = {"y": [], "trt": [], "blk": [], "row": [], "col": []}
    for b in range(4):
        for c, t in enumerate(rng.permutation(6)):
            cols["y"].append(round(40 + t * 0.6 + b + gradient * c + rng.normal(0, 0.5), 3))
            cols["trt"].append(f"N{t * 40}")
            cols["blk"].append(f"B{b + 1}")
            cols["row"].append(b + 1)
            cols["col"].append(c + 1)
    order = rng.permutation(24)
    return {k: [v[i] for i in order] for k, v in cols.items()}


def test_field_slots_in_catalog_and_optional() -> None:
    for spec in CATALOG:
        has = set(FIELD_SLOTS) <= set(spec.slots)
        assert has == (spec.method in FIELD_METHODS), spec.method
        if has:
            assert set(FIELD_SLOTS) <= set(spec.optional_slots)


def test_field_columns_do_not_change_the_analysis() -> None:
    cols = _field()
    with_field = br.run("rcbd_anova", cols, roles=ROLES)
    plain = br.run("rcbd_anova", cols, roles={k: ROLES[k] for k in ("value", "group", "block")})
    assert with_field["statistics"] == plain["statistics"]


def test_each_cell_is_its_own_plot() -> None:
    cols = _field()
    br.run("rcbd_anova", cols, roles=ROLES)
    plots = br.plots("rcbd_anova", roles=ROLES)
    fm = plots["field_map"]
    assert fm["rows"] == ["1", "2", "3", "4"] and fm["cols"] == [str(c) for c in range(1, 7)]
    assert len(fm["cells"]) == 24
    for ci, ri, resid, label, row in fm["cells"]:
        i = row - 2
        assert str(cols["row"][i]) == fm["rows"][ri] and str(cols["col"][i]) == fm["cols"][ci]
        assert cols["trt"][i] == label
    rv = plots["residual_vs_fitted"]
    by_row = dict(zip(rv["rows"], rv["residuals"]))
    assert all(abs(by_row[c[4]] - c[2]) < 1e-3 for c in fm["cells"])


def test_gradient_shows_on_the_map() -> None:
    """Градиент по колонкам блоки (ряды) не снимают: левые остатки ниже правых."""
    br.run("rcbd_anova", _field(gradient=1.0), roles=ROLES)
    cells = br.plots("rcbd_anova", roles=ROLES)["field_map"]["cells"]
    left = np.mean([c[2] for c in cells if c[0] <= 1])
    right = np.mean([c[2] for c in cells if c[0] >= 4])
    assert left < 0 < right


def test_no_map_without_columns_or_with_clashes() -> None:
    cols = _field()
    roles = {k: ROLES[k] for k in ("value", "group", "block")}
    br.run("rcbd_anova", cols, roles=roles)
    assert "field_map" not in br.plots("rcbd_anova", roles=roles)
    clash = {**cols, "col": [1] * 24}  # все делянки в одной колонке — неоднозначно
    br.run("rcbd_anova", clash, roles=ROLES)
    plots = br.plots("rcbd_anova", roles=ROLES)
    assert "field_map" not in plots
    note = plots["field_note"]
    assert note["reason"] == "clash" and note["cell"][1] == "1"
    assert len({str(clash["row"][line - 2]) for line in note["lines"]}) == 1  # обе строки — одна клетка


def test_missing_coordinates_are_named() -> None:
    cols = _field()
    cols["row"][5] = None
    br.run("rcbd_anova", cols, roles=ROLES)
    assert br.plots("rcbd_anova", roles=ROLES)["field_note"] == {"reason": "missing", "lines": [7]}


def test_latin_square_uses_its_rows_and_columns() -> None:
    br.run("latin_square_anova", br.table("latin_square_anova", 36))
    fm = br.plots("latin_square_anova")["field_map"]
    assert len(fm["rows"]) == len(fm["cols"]) and len(fm["cells"]) == len(fm["rows"]) ** 2


def test_factorial_with_field_columns() -> None:
    cols = br.table("factorial_anova", 60)
    n = len(cols["y"])
    cols["frow"] = [i // 6 + 1 for i in range(n)]
    cols["fcol"] = [i % 6 + 1 for i in range(n)]
    roles = {**br.CASES["factorial_anova"][1], "field_row": "frow", "field_col": "fcol"}
    res = br.run("factorial_anova", cols, roles=roles)
    assert not br.errors(res)
    assert len(br.plots("factorial_anova", roles=roles)["field_map"]["cells"]) == n
