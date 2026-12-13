"""Обзор файла графиками для сводной описательной статистики (core/stats/overview.py).

milho — урожай кукурузы за 33 года, сценарий владельца (tests/test_milho_r.py);
корреляции сверены с scipy. Правила графиков — Witte, стр. 31, 53–54, 112,
119–122; пропуски — Welham, стр. 274–275.
"""

from __future__ import annotations

import builtins
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from core.stats import overview as ov
from core.validation.parser import parse_file

MILHO = Path(__file__).parent / "data" / "milho.tsv"


@pytest.fixture(scope="module")
def milho() -> tuple:
    table = parse_file(MILHO.read_bytes())
    return table, ov.overview(table)


def test_every_numeric_column_gets_a_histogram_and_a_box(milho):
    table, out = milho
    names = [p.name for p in table.profiles]
    assert [h["name"] for h in out["histograms"]] == names  # col1 = годы — тоже число
    assert out["z_boxes"]["labels"] == names
    y = np.asarray(table.numeric_column("y"))
    hist = out["histograms"][-1]
    assert hist["mean"] == pytest.approx(y.mean()) and hist["median"] == pytest.approx(np.median(y))
    assert sum(hist["counts"]) == y.size == 33


def test_boxes_are_z_scores_with_the_scale_kept(milho):
    """Общая ось z (решение владельца 06.12): медиана коробки = (медиана − x̄)/s."""
    table, out = milho
    y = np.asarray(table.numeric_column("y"))
    mean, sd = out["z_boxes"]["scale"]["y"]
    assert (mean, sd) == pytest.approx((y.mean(), y.std(ddof=1)))
    median_z = out["z_boxes"]["boxes"][-1][2]
    assert median_z == pytest.approx((np.median(y) - mean) / sd)


def test_correlations_match_scipy_for_every_pair(milho):
    table, out = milho
    names = out["correlations"]["names"]
    cols = table.aligned_numeric(names)
    assert len(out["correlations"]["pearson"]) == len(names) * (len(names) - 1) // 2 == 55
    for (i, j, r_p, n), (_, _, r_s, _) in zip(out["correlations"]["pearson"],
                                             out["correlations"]["spearman"]):
        assert i > j and n == 33
        assert r_p == pytest.approx(stats.pearsonr(cols[i], cols[j]).statistic)
        assert r_s == pytest.approx(stats.spearmanr(cols[i], cols[j]).statistic)
    pairs = {(names[c[0]], names[c[1]]): c[2] for c in out["correlations"]["pearson"]}
    assert pairs[("y", "x1")] == pytest.approx(0.75, abs=0.01)  # тренд по годам — как в milho


def test_scatter_matrix_covers_all_pairs(milho):
    _, out = milho
    panels = out["scatter_matrix"]["panels"]
    assert len(panels) == 55 and all(len(p["points"]) == 33 for p in panels)
    assert out["missing"] is None and out["categories"] == []
    json.dumps(out, allow_nan=False)


def test_pairs_use_complete_rows_and_skip_constant_columns():
    cols = [[1.0, 2.0, np.nan, 4.0, 5.0], [2.0, 4.1, 6.0, np.nan, 9.9], [3.0] * 5]
    out = ov.correlations(["a", "b", "k"], cols)
    a_b = out["pearson"][0]
    assert a_b[:2] == [1, 0] and a_b[3] == 3
    assert a_b[2] == pytest.approx(stats.pearsonr([1, 2, 5], [2, 4.1, 9.9]).statistic)
    assert [c[2] for c in out["pearson"][1:]] == [None, None]  # k постоянна — r нет
    assert ov.z_boxes(dict(zip("abk", cols)))["labels"] == ["a", "b"]


def test_scatter_points_are_capped_and_reproducible():
    rng = np.random.default_rng(0)
    cols = rng.normal(size=(2, 1000)).tolist()
    first = ov.scatter_matrix(["a", "b"], cols)["panels"][0]["points"]
    assert len(first) == ov.MAX_SCATTER_POINTS
    assert first == ov.scatter_matrix(["a", "b"], cols)["panels"][0]["points"]


def test_missing_map_bands_rows_as_in_excel():
    """Номера строк как в Excel: заголовок — строка 1, первая строка данных — 2."""
    n = 250
    flags = {"y": [i in (0, 1, 2, 200) for i in range(n)], "x": [False] * n}
    out = ov.missing_map(flags, n)
    assert out["step"] == 3 and out["rows"][:2] == [2, 5]
    assert out["totals"] == {"y": 4, "x": 0}
    assert [0, 0, 1.0] in out["cells"] and [0, 66, pytest.approx(1 / 3, abs=1e-3)] in out["cells"]
    assert ov.missing_map({"x": [False] * 5}, 5) is None


def test_category_counts_skip_missing_markers_and_keep_file_order():
    """Witte, стр. 31: порядковые категории — не по частоте; маркер пропуска — не уровень."""
    values = ["low", "none", "high", "low", "", "mid", "NA", "low"]
    out = ov.category_counts({"score": values})[0]
    pairs = [(it["label"], it["count"]) for it in out["items"]]
    assert pairs == [("low", 3), ("high", 1), ("mid", 1)]
    many = [f"v{i:02d}" for i in range(20) for _ in range(20 - i)]
    items = ov.category_counts({"k": many})[0]["items"]
    assert len(items) == ov.MAX_LEVELS + 1 and items[-1]["levels"] == 5
    assert items[-1]["count"] == sum(range(1, 6))


def test_bridge_sends_the_overview_for_describe_all():
    """Шаблон моста getPlotData: у сводной статистики — блок overview с пропусками и категориями."""
    from tests import bridge_runner as br

    cols = br.table("describe_all", 60)
    cols["y"] = [None if i % 7 == 0 else v for i, v in enumerate(cols["y"])]
    br.run("describe_all", cols)
    bundle = br.plots("describe_all")
    view = bundle["overview"]
    assert view["missing"]["totals"]["y"] == 9
    assert {c["name"] for c in view["categories"]} >= {"trt", "cat1"}
    assert len(view["histograms"]) == len(builtins.__biostat_last.parameters["summary"])


def test_scatter_panels_carry_line_and_smoother() -> None:
    """Прямая МНК и loess в каждой клетке: кривая уходит от прямой при нелинейной связи."""
    import numpy as np

    from core.stats.overview import scatter_matrix

    x = np.linspace(0, 3, 60)
    sm = scatter_matrix(["x", "y"], [list(x), list(np.exp(x))])
    panel = sm["panels"][0]
    a, b = panel["line"]
    assert abs(b - np.polyfit(x, np.exp(x), 1)[0]) < 1e-9
    curve = np.array(panel["smooth"])
    mid = curve[len(curve) // 2]
    assert mid[1] < a + b * mid[0]  # выпуклая кривая ниже прямой в середине
