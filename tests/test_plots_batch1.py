"""Графики, партия 1: точки на коробках и средних, среднее на коробке,
Q-Q с 95 % полосой (Aldor-Noiman et al. 2013), loess остатков, строки Excel.
"""

from __future__ import annotations

import numpy as np

from core.stats.plotdata import (
    MAX_POINTS,
    bar_means_data,
    boxplot_data,
    qq_band,
    qq_data,
    qq_with_band,
    residual_smooth,
    swarm_offsets,
)
from core.validation.parser import parse_file
from tests import bridge_runner as br


def test_box_has_means_and_points_with_rows() -> None:
    out = boxplot_data({"a": [1, 2, 2, 3, 10], "b": [4, 5, 6]}, {"a": [2, 3, 5, 6, 9], "b": [4, 7, 8]})
    assert out["means"] == [3.6, 5.0]
    assert len(out["points"]) == 8
    assert sorted(p[2] for p in out["points"]) == [2, 3, 4, 5, 6, 7, 8, 9]
    assert all(abs(p[0] - round(p[0])) <= 0.15 + 1e-9 for p in out["points"])


def test_no_points_when_any_group_is_large() -> None:
    out = boxplot_data({"a": list(range(MAX_POINTS + 1)), "b": [1.0, 2.0]})
    assert "points" not in out and "means" in out
    assert "points" in bar_means_data({"a": [1.0, 2.0, 3.0]})
    assert "points" not in bar_means_data({"a": list(range(MAX_POINTS + 1))})


def test_strip_offsets_are_deterministic_and_spread() -> None:
    v = np.array([5.0] * 6)
    a, b = swarm_offsets(v), swarm_offsets(v)
    assert np.array_equal(a, b) and len(set(np.round(a, 6))) == 6


def test_group_rows_are_excel_rows() -> None:
    raw = b"g,y\n\na,1\nb,2\n\na,\na,4\n"
    t = parse_file(raw)
    assert t.groups_by("y", "g") == {"a": [1.0, 4.0], "b": [2.0]}
    # Заголовок — строка 1, пустые строки считаются: a,1 — строка 3.
    assert t.group_rows("y", "g") == {"a": [3, 7], "b": [4]}


def test_qq_band_has_simultaneous_95_coverage() -> None:
    for n in (8, 40, 300):
        lower, upper = qq_band(n)
        sims = np.random.default_rng(7).standard_normal((3000, n))
        sims = (sims - sims.mean(1, keepdims=True)) / sims.std(1, ddof=1, keepdims=True)
        sims.sort(axis=1)
        cover = np.mean(np.all((sims >= lower) & (sims <= upper), axis=1))
        assert 0.93 <= cover <= 0.97, (n, cover)
        assert upper[-1] - lower[-1] > upper[n // 2] - lower[n // 2]  # хвосты шире


def test_qq_line_follows_sample_scale() -> None:
    """Остатки не в стандартизованной шкале: линия y = x была бы неверной."""
    x = np.random.default_rng(3).normal(10, 4, 50)
    qq = qq_with_band(qq_data(list(x)) | {"sample_quantiles": sorted(x.tolist())})
    assert abs(qq["line"]["slope"] - x.std(ddof=1)) < 1e-9
    assert abs(qq["line"]["intercept"] - x.mean()) < 1e-9
    assert len(qq["band"]["lower"]) == 50
    assert qq_with_band({"theoretical_quantiles": [0, 1], "sample_quantiles": [1, 1]}) == \
        {"theoretical_quantiles": [0, 1], "sample_quantiles": [1, 1]}


def test_loess_shows_curvature() -> None:
    x = np.linspace(0, 10, 40)
    resid = (x - 5) ** 2 - np.mean((x - 5) ** 2)
    curve = np.array(residual_smooth(list(x), list(resid)))
    assert curve[0, 1] > 0 and curve[len(curve) // 2, 1] < 0 and curve[-1, 1] > 0
    assert residual_smooth([1, 2, 3], [0, 0, 0]) is None


def test_bridge_adds_band_smooth_and_points() -> None:
    br.run("one_way_anova", br.table("one_way_anova", 60))
    box = br.plots("one_way_anova")["boxplot"]
    assert box["means"] and box["points"] and all(p[2] >= 2 for p in box["points"])
    br.run("mixed_model", br.table("mixed_model", 60))
    plots = br.plots("mixed_model")
    assert "band" in plots["qq"] and "line" in plots["qq"]
    assert plots["residual_vs_fitted"]["smooth"]
