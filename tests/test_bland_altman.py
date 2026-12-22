"""Бланд–Альтман: пределы и точные ДИ, повторы на объекте (Zou 2013), отношение, вывод по допуску, пометки, карта."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from core.runner import run_method
from core.stats.bland_altman import _repeated, _single, bland_altman
from core.stats.plotsummary import summary_plots
from core.validation.recognize import recognize
from tests.bland_example import moisture_columns
from tests.test_tobit import _codes, _table

Z = stats.norm.ppf(0.975)
# [предл.: Bland & Altman 1986] пиковая скорость выдоха (л/мин), 17 человек, первые измерения двумя приборами.
WRIGHT = [494, 395, 516, 434, 476, 557, 413, 442, 650, 433, 417, 656, 267, 478, 178, 423, 427]
MINI = [512, 430, 520, 428, 500, 600, 364, 380, 658, 445, 432, 626, 260, 477, 259, 350, 451]


def _run(columns: dict[str, list], **kw) -> dict:
    a, b, *unit = columns
    kw = ({"unit": unit[0]} if unit else {}) | kw
    return bland_altman(_table({k: [str(v) for v in c] for k, c in columns.items()}), a, b, **kw).to_dict()


def _lines(res: dict) -> dict[str, dict]:
    return {r["line"]: r for r in res["parameters"]["limits"]}


def test_bland_and_altman_peak_flow() -> None:
    """Статья 1986: сдвиг −2.1 л/мин, SD 38.8, r = 0.94."""
    res = _run({"Wright": WRIGHT, "mini": MINI})
    st = res["statistics"]
    assert (round(st["bias"], 1), round(st["sd_difference"], 1), round(res["parameters"]["correlation"], 2)) == (-2.1, 38.8, 0.94)
    assert (st["loa_lower"], st["loa_upper"]) == pytest.approx((st["bias"] - Z * st["sd_difference"], st["bias"] + Z * st["sd_difference"]))


def test_bias_is_the_paired_t_test() -> None:
    ref = stats.ttest_rel(WRIGHT, MINI)
    res = _run({"Wright": WRIGHT, "mini": MINI})
    ci = ref.confidence_interval(0.95)
    assert (res["statistics"]["t"], res["p_value"]) == pytest.approx((ref.statistic, ref.pvalue))
    assert (_lines(res)["bias"]["ci_lower"], _lines(res)["bias"]["ci_upper"]) == pytest.approx((ci.low, ci.high))


def test_exact_interval_of_a_limit_by_definition() -> None:
    """Граница L верхнего предела: при истинном пределе L такие данные или дальше — ровно в 2.5% выборок."""
    d = np.array(WRIGHT, float) - MINI
    n, s = len(d), _single(d, 0.05)
    draws = np.random.default_rng(1).normal(size=(200_000, n))
    pivot = (draws.mean(axis=1) + Z) / draws.std(axis=1, ddof=1)
    near, far = ((x - d.mean()) / d.std(ddof=1) for x in s["upper_ci"])
    assert np.mean(pivot < near) == pytest.approx(0.025, abs=0.002) and np.mean(pivot > far) == pytest.approx(0.025, abs=0.002)
    assert s["lower_ci"][0] - s["bias"] == pytest.approx(-(s["upper_ci"][1] - s["bias"]))


def _pairs(n: int, between: float, within: float, rng: np.random.Generator) -> pd.DataFrame:
    sizes = rng.integers(1, 6, n)
    sizes[0] = 3
    s = np.repeat(np.arange(n), sizes)
    return pd.DataFrame({"s": s, "d": 1 + rng.normal(0, between, n)[s] + rng.normal(0, within, len(s))})


def test_repeated_pairs_keep_the_coverage_and_ignoring_them_does_not() -> None:
    rng, hits, true = np.random.default_rng(3), np.zeros(4), 1 + Z * 2
    for _ in range(600):
        frame = _pairs(12, np.sqrt(3), 1.0, rng)
        right, naive = _repeated(frame, 0.05), _single(frame["d"].to_numpy(), 0.05)
        hits += [f(q) for q in (right, naive) for f in (lambda q: q["bias_ci"][0] <= 1 <= q["bias_ci"][1],
                                                          lambda q: q["upper_ci"][0] <= true <= q["upper_ci"][1])]
    bias, limit, naive_bias, naive_limit = hits / 600
    assert 0.92 < bias < 0.98 and 0.93 < limit < 0.99 and naive_bias < 0.85 and naive_limit < 0.88


def test_repeated_variance_components_match_anova() -> None:
    frame = _pairs(10, 1.0, 0.5, np.random.default_rng(5))
    s = _repeated(frame, 0.05)
    groups = [g["d"].to_numpy() for _, g in frame.groupby("s")]
    within = sum(((g - g.mean()) ** 2).sum() for g in groups) / (len(frame) - len(groups))
    part = 1 - np.mean([1 / len(g) for g in groups])
    assert s["within_sd"] == pytest.approx(np.sqrt(within))
    assert s["sd"] ** 2 == pytest.approx(np.var([g.mean() for g in groups], ddof=1) + part * within)


def test_unit_with_single_pairs_changes_nothing() -> None:
    plain = _run({"a": WRIGHT, "b": MINI})
    unit = _run({"a": WRIGHT, "b": MINI, "человек": [f"p{i}" for i in range(17)]})
    assert unit["statistics"] == pytest.approx(plain["statistics"]) and "repeats" not in unit["parameters"]


def _growing(seed: int = 1) -> dict[str, list]:
    rng = np.random.default_rng(seed)
    true = np.exp(rng.uniform(1, 5, 60))
    return {"a": (true * np.exp(rng.normal(0.1, 0.1, 60))).round(3).tolist(), "b": (true * np.exp(rng.normal(0, 0.1, 60))).round(3).tolist()}


def test_growing_error_asks_for_the_ratio() -> None:
    d = _growing()
    assert "ba_spread_ratio" in _codes(_run(d))
    ratio = _run(d, scale="ratio")
    assert not {"ba_spread_ratio", "ba_spread"} & set(_codes(ratio))
    logs = _single(np.log(d["a"]) - np.log(d["b"]), 0.05)
    assert _lines(ratio)["upper"]["estimate"] == pytest.approx(np.exp(logs["upper"]))
    assert _lines(ratio)["lower"]["ci_lower"] == pytest.approx(np.exp(logs["lower_ci"][0]))


def test_verdict_depends_on_the_allowed_difference() -> None:
    d = moisture_columns()
    lines = _lines(_run(d))
    tight = max(-lines["lower"]["estimate"], lines["upper"]["estimate"])
    wide = max(-lines["lower"]["ci_lower"], lines["upper"]["ci_upper"])
    answers = [_run(d, limit=str(v))["parameters"]["verdict"]["answer"] for v in (1, (tight + wide) / 2, wide + 0.01)]
    assert answers == ["no", "unclear", "yes"]
    ratio = _run(_growing(), scale="ratio", limit="60")["parameters"]["verdict"]
    assert (ratio["allowed_lower"], ratio["allowed_upper"]) == pytest.approx((1 / 1.6, 1.6)) and ratio["answer"] == "yes"
    assert [_run(d, limit=v)["parameters"]["limit"] for v in ("0,5", "1.250", "1,250")] == [0.5, 1.25, 1.25]  # не тысячи
    with pytest.raises(ValueError, match="больше нуля"):
        _run(d, limit="-1")


def test_slopes_match_regression_on_the_mean() -> None:
    rng = np.random.default_rng(2)
    x = rng.uniform(10, 50, 50)
    d = {"a": (1.2 * x + rng.normal(0, 1, 50)).round(3).tolist(), "b": (x + rng.normal(0, 1, 50)).round(3).tolist()}
    res = _run(d)
    a, b = np.array(d["a"]), np.array(d["b"])
    ref = stats.linregress((a + b) / 2, a - b)
    assert (res["parameters"]["trend"]["slope"], res["parameters"]["trend"]["p"]) == pytest.approx((ref.slope, ref.pvalue))
    assert "ba_trend" in _codes(res)


@pytest.mark.parametrize(("columns", "kw", "code"), [
    ({"a": [1, 2, 3], "b": [2, 2, 4]}, {}, "ba_few"),
    ({"a": [1, 2, 3, 4, 5], "b": [2, 3, 4, 5, 6]}, {}, "ba_no_spread"),
    ({"a": [0, 2, 3, 4, 5], "b": [2, 2, 4, 5, 6]}, {"scale": "ratio"}, "ba_not_positive"),
])
def test_refusals(columns: dict, kw: dict, code: str) -> None:
    res = _run(columns, **kw)
    assert _codes(res) == [code] and res["p_value"] is None


def test_outlier_is_reported_as_not_normal() -> None:
    d = moisture_columns()
    d["прибор"][0] = "40"
    assert "ba_not_normal" in _codes(_run(d))


def test_example_has_high_correlation_and_no_agreement() -> None:
    res = _run(moisture_columns(), limit="1")
    assert res["parameters"]["correlation"] > 0.99 and res["parameters"]["verdict"]["answer"] == "no" and res["p_value"] < 0.001
    assert _codes(res) == []


def test_map_offers_bland_altman_for_two_instruments() -> None:
    fired = {f["id"]: f for f in recognize(_table(moisture_columns()), {})["fired"]}
    assert set(fired) == {"M.1"} and fired["M.1"]["message"]["params"]["variant"] == "pair"
    table = _table(dict(zip(("x1", "x2"), moisture_columns().values())))
    assigned = {f["id"]: f for f in recognize(table, {"rater_a": "x1", "rater_b": "x2"}, method="bland_altman")["fired"]}
    assert assigned["M.1"]["message"]["params"]["variant"] == "pair" and "B0.2" not in assigned


def test_plots_and_runner() -> None:
    res = run_method(_table(moisture_columns()), "bland_altman", {"rater_a": "прибор", "rater_b": "лаборатория"}, {"limit": "1"},
                     module="core.stats.bland_altman", kind="by_table").to_dict()
    plot = summary_plots("bland_altman", res)["bland"]
    assert plot["allowed"] == [-1, 1] and plot["trend"] is None and len(plot["mean"]) == 40 and len(plot["bias"]) == 3
