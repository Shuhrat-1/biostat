"""τ Кендалла: эталоны scipy, точный P при совпадениях (перебор), ДИ, прямая Тейла–Сена, карта."""

from __future__ import annotations

from itertools import permutations

import numpy as np
import pytest
from scipy import stats

from core.runner import run_method
from core.stats.kendall import kendall_correlation, sen_line
from core.stats.plotsummary import summary_plots
from core.stats.rank_exact import discordant_distribution, kendall_p
from core.validation.recognize import recognize
from tests.kendall_example import bloom_columns
from tests.serial_example import yearly_columns
from tests.test_tobit import _table

SIDES = ("two-sided", "greater", "less")


def _brute(x, y, side: str) -> float:
    s = lambda v: sum(np.sign(x[i] - x[j]) * np.sign(v[i] - v[j]) for i in range(len(x)) for j in range(i))  # noqa: E731
    seen, null = s(y), np.array([s(v) for v in permutations(y)])
    return float(np.mean({"two-sided": abs(null) >= abs(seen), "greater": null >= seen, "less": null <= seen}[side]))


@pytest.mark.parametrize("n", [5, 12, 40, 100])
@pytest.mark.parametrize("side", SIDES)
def test_without_ties_as_scipy(n, side) -> None:
    x, y = np.random.default_rng(n).normal(size=(2, n))
    y = y + 0.4 * x
    res, ref = kendall_correlation(x, y, side), stats.kendalltau(x, y, method="exact", alternative=side)
    assert res.statistics["tau_b"] == pytest.approx(ref.statistic) and res.p_value == pytest.approx(ref.pvalue, rel=1e-9)
    assert res.parameters["p_method"] == "exact"


@pytest.mark.parametrize("x,y", [
    ([0, 0, 0, 1, 1, 2], [3, 1, 4, 6, 5, 9]), ([1, 5, 2, 8, 3, 4], [2, 2, 1, 3, 3, 1]),  # совпадения в одной
    ([0, 0, 1, 1, 2, 2], [1, 1, 1, 2, 3, 3]), ([1, 1, 1, 2, 2, 5], [4, 4, 2, 2, 4, 1]),  # в обеих
])
@pytest.mark.parametrize("side", SIDES)
def test_exact_p_with_ties_is_the_permutation_p(x, y, side) -> None:
    assert kendall_p(x, y, side) == pytest.approx(_brute(x, y, side), abs=1e-12)


def test_distribution_with_groups_is_jonckheere() -> None:
    dist = discordant_distribution([3, 4, 2])
    assert dist.size == 3 * 4 + 3 * 2 + 4 * 2 + 1 and dist.sum() == pytest.approx(1) and np.allclose(dist, dist[::-1])
    assert np.allclose(discordant_distribution([5, 6]), _mann_whitney(5, 6))


def _mann_whitney(m: int, n: int) -> np.ndarray:
    """Распределение Манна–Уитни перебором разбиений."""
    from itertools import combinations

    out = np.zeros(m * n + 1)
    for c in combinations(range(m + n), m):
        out[sum(c) - m * (m - 1) // 2] += 1
    return out / out.sum()


def test_many_ties_use_the_corrected_normal() -> None:
    rng = np.random.default_rng(3)
    x, y = rng.integers(1, 6, 40), rng.integers(1, 6, 40)
    res, ref = kendall_correlation(x, y), stats.kendalltau(x, y, method="asymptotic")
    assert res.parameters["p_method"] == "ties" and res.p_value == pytest.approx(ref.pvalue)
    st = res.statistics
    assert st["n_concordant"] + st["n_discordant"] + st["n_tied"] == 40 * 39 / 2


def test_small_p_keeps_its_digits() -> None:
    x = np.arange(60.0)
    p = kendall_correlation(x, x + 0.1 * np.sin(x)).p_value
    assert p == pytest.approx(2 / float(np.prod(np.arange(1, 61, dtype=float))), rel=1e-9)


def test_interval_covers_and_bounds() -> None:
    """ДИ τ при баллах (совпадения в обеих переменных): накрытие близко к 95%."""
    rng, hit, m = np.random.default_rng(8), 0, 400
    score = lambda v: np.floor(5 * stats.norm.cdf(v))  # noqa: E731
    big = rng.normal(size=(2, 30_000))
    true = stats.kendalltau(score(big[0]), score(0.5 * big[0] + 0.866 * big[1])).statistic
    for _ in range(m):
        a, b = rng.normal(size=(2, 25))
        ci = kendall_correlation(score(a), score(0.5 * a + 0.866 * b)).parameters["tau"]
        hit += ci["ci_lower"] <= true <= ci["ci_upper"]
    assert 0.92 < hit / m < 0.985
    perfect = kendall_correlation(range(8), range(8)).parameters["tau"]
    assert perfect == {"estimate": 1.0, "ci_lower": None, "ci_upper": None}


def test_sen_line() -> None:
    x, y = np.random.default_rng(1).normal(size=(2, 30))
    line, ref = sen_line(x, y, 0.95), stats.theilslopes(y, x)
    assert line["slope"] == pytest.approx(ref.slope) and line["intercept"] == pytest.approx(np.median(y - ref.slope * x))
    below = np.cumsum(discordant_distribution([1] * 30))
    assert below[line["k"] - 1] <= 0.025 < below[line["k"]] and line["ci_lower"] < ref.slope < line["ci_upper"]
    few = sen_line(np.array([1.0, 2, 3]), np.array([1.0, 3, 2]), 0.95)
    assert few["ci_lower"] is None and few["slope"] == 0.5


def test_slope_interval_agrees_with_the_test() -> None:
    """ДИ наклона не содержит 0 ровно тогда, когда точный P < 0.05."""
    rng = np.random.default_rng(12)
    for _ in range(150):
        x = np.repeat([0.0, 1, 2, 4], 4)
        y = 0.35 * x + rng.normal(0, 1, 16)
        res = kendall_correlation(x, y)
        line = res.parameters["line"]
        assert (res.p_value <= 0.05) == (line["ci_lower"] > 0 or line["ci_upper"] < 0)


def test_example_least_squares_misses_the_trend() -> None:
    d = {k: np.array(v, float) for k, v in bloom_columns().items()}
    res = kendall_correlation(d["год"], d["цветение"])
    assert res.p_value < 0.05 < stats.linregress(d["год"], d["цветение"]).pvalue
    assert res.parameters["line"]["ci_upper"] < 0


def test_p_and_interval_may_differ_at_the_border() -> None:
    d = {k: np.array(v, float) for k, v in bloom_columns(26).items()}
    res = kendall_correlation(d["год"], d["цветение"])
    assert res.p_value < 0.05 and res.parameters["tau"]["ci_upper"] > 0 and "kendall_ci_differs" in {w.code for w in res.warnings}


def test_large_n_and_refusals() -> None:
    x = np.random.default_rng(0).normal(size=(2, 2100))
    res = kendall_correlation(*x)
    assert "line" not in res.parameters and "kendall_many" in {w.code for w in res.warnings}
    assert res.p_value == pytest.approx(stats.kendalltau(*x).pvalue)
    assert kendall_correlation([1, 2], [2, 3]).p_value is None and kendall_correlation([1, 1, 1], [2, 3, 4]).p_value is None
    with pytest.raises(ValueError):
        kendall_correlation([1, 2, 3], [1, 2, 3], alternative="up")


def test_map_reads_a_trend() -> None:
    def fired(columns, y):
        return {f["id"]: f for f in recognize(_table(columns), {"x": "год", "y": y})["fired"]}

    assert fired(bloom_columns(), "цветение")["A0.2"]["message"]["params"] == {"x": "год", "y": "цветение"}
    assert "A0.2" not in fired(yearly_columns(), "урожай")  # соседние годы похожи: это автокорреляция
    twice = {k: v + v for k, v in bloom_columns().items()}
    assert "A0.2" not in fired(twice, "цветение")


def test_runner_and_plot() -> None:
    res = run_method(_table(bloom_columns()), "kendall_correlation", {"x": "год", "y": "цветение"}, {}, module="core.stats.kendall", kind="xy").to_dict()
    plot = summary_plots("kendall_correlation", res)["kendall"]
    assert len(plot["x"]) == 30 and plot["slope"] == res["statistics"]["sen_slope"]
