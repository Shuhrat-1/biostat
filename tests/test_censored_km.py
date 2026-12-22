"""Каплан–Мейер с пределом обнаружения: перевёрнутая шкала против statsmodels, квантили, пороги, границы среднего."""

import numpy as np
import pandas as pd
import pytest
from statsmodels.duration.survfunc import SurvfuncRight, survdiff

from core.runner import run_method
from core.stats.censored_km import _curve, _summary, censored_km
from core.stats.plotsummary import summary_plots
from core.stats.tobit import censored_regression
from tests.censored_example import residue_columns
from tests.test_tobit import RESIDUES, _codes, _table


def _run(columns: dict[str, list], value: str = "y", **kw) -> dict:
    return censored_km(_table(columns), value, **kw).to_dict()


def _group(res: dict, i: int = 0) -> dict:
    return res["parameters"]["groups"][i]


def _random(n: int = 120, seed: int = 9) -> dict[str, list]:
    rng = np.random.default_rng(seed)
    g, limit = rng.integers(0, 3, n), rng.choice([0.5, 1.0, 2.0], n)
    y = np.exp(rng.normal(0.4 * g, 0.9)).round(2)
    return {"y": [f"{v}" if v > m else f"<{m}" for v, m in zip(y, limit)], "g": [f"g{k}" for k in g],
            "b": [f"b{k}" for k in rng.integers(0, 4, n)]}


def _parsed(columns: dict[str, list]) -> tuple[np.ndarray, np.ndarray]:
    return np.array([float(c.lstrip("<")) for c in columns["y"]]), np.array([int(not c.startswith("<")) for c in columns["y"]])


def test_curve_matches_statsmodels_on_the_flipped_scale() -> None:
    d = _random()
    y, seen = _parsed(d)
    ref = SurvfuncRight(100 - y, seen)
    curve = {r["value"]: r["cdf"] for r in _run(d)["parameters"]["curve"]}
    values = sorted(curve)
    for t, s in zip(ref.surv_times, ref.surv_prob):  # S(t) = P(Y < 100 − t) — доля на предыдущем значении
        below = [v for v in values if v < 100 - t - 1e-9]
        if below:
            assert curve[below[-1]] == pytest.approx(s)


@pytest.mark.parametrize(("name", "kw"), [("peto", {"weight_type": "fh", "fh_p": 1}), ("logrank", {})])
def test_group_test_matches_statsmodels(name: str, kw: dict) -> None:
    d = _random()
    y, seen = _parsed(d)
    g, b = np.array(d["g"]), np.array(d["b"])
    res = _run(d, group="g", rank_test=name)
    assert (res["statistics"]["chi2"], res["p_value"]) == pytest.approx(survdiff(100 - y, seen, g, **kw))
    if name == "logrank":
        strat = _run(d, group="g", block="b", rank_test=name)
        assert (strat["statistics"]["chi2"], strat["p_value"]) == pytest.approx(survdiff(100 - y, seen, g, strata=b))
        assert strat["parameters"]["n_strata"] == 4


def test_without_censoring_it_is_the_empirical_distribution() -> None:
    y = [3.1, 0.4, 2.2, 5.0, 1.7, 2.2, 0.9]
    res = _run({"y": y}, thresholds="2; 9")
    assert {r["value"]: r["cdf"] for r in res["parameters"]["curve"]} == pytest.approx({v: np.mean(np.array(y) <= v) for v in y})
    g = _group(res)
    assert g["median"] == np.median(y) and g["unresolved"] == 0
    assert g["mean_low"] == pytest.approx(np.mean(y)) and g["mean_high"] == pytest.approx(np.mean(y))
    assert [r["share_above"] for r in res["parameters"]["above"]] == pytest.approx([4 / 7, 0])


def test_single_limit_leaves_everything_above_it_untouched() -> None:
    """Один предел: доли выше него — обычные частоты, медиана — та же, что у полных данных."""
    y = np.random.default_rng(3).lognormal(0, 1, 101).round(3)
    limit = np.quantile(y, 0.3).round(3)
    res = _run({"y": [str(v) if v >= limit else f"<{limit}" for v in y]}, thresholds="1.5")
    assert _group(res)["median"] == pytest.approx(np.median(y))
    assert res["parameters"]["above"][0]["share_above"] == pytest.approx(np.mean(y > 1.5))
    assert _group(res)["mean_low"] < y.mean() < _group(res)["mean_high"]


def test_median_below_the_limit_is_reported_as_such() -> None:
    res = censored_km(_table(residue_columns()), **RESIDUES).to_dict()
    last = _group(res, 2)
    assert last["median"] is None and last["floor"] == 0.05 and last["ci_lower"] is None and last["ci_upper"] == pytest.approx(0.06)
    note = next(w for w in res["warnings"] if w["code"] == "censored_median_hidden")
    assert note["params"]["groups"] == "14 дней: < 0.05"


def test_medians_agree_with_tobit_where_the_model_is_right() -> None:
    rng = np.random.default_rng(7)
    y = np.exp(rng.normal(np.log(0.1), 0.8, 1500))
    table = _table({"y": [f"{v:.4f}" if v >= m else f"<{m}" for v, m in zip(y, rng.choice([0.03, 0.08], 1500))]})
    km, tobit = censored_km(table, "y").to_dict(), censored_regression(table, "y").to_dict()
    assert _group(km)["median"] == pytest.approx(_group(tobit)["estimate"], rel=0.06)


def test_median_interval_covers_the_truth_at_the_stated_rate() -> None:
    """Два предела вперемешку, 400 повторов: доля накрытий близка к 95% (симуляция на 2000 дала 0.9495)."""
    rng, hits = np.random.default_rng(0), 0
    for _ in range(400):
        y, limit = np.exp(rng.normal(np.log(0.1), 0.8, 150)).round(4), rng.choice([0.03, 0.08], 150)
        value = np.maximum(y, limit)
        frame = pd.DataFrame({"time": -value, "event": (y >= limit).astype(int)})
        g = _summary("", _curve(frame, 0.05), True)
        hits += (g["ci_lower"] or 0) <= 0.1 <= (g["ci_upper"] or np.inf)
    assert 0.92 <= hits / 400 <= 0.98


def test_threshold_below_all_limits_gives_only_a_lower_bound() -> None:
    res = _run({"y": ["<0.5", "<0.5", 1, 2, 3, 4]}, thresholds="0,1; 0.5; 2.5; 4")
    low, at, mid, top = res["parameters"]["above"]
    assert low["share_above"] is None and low["at_least"] == pytest.approx(4 / 6)
    assert at["share_above"] == pytest.approx(4 / 6) and mid["share_above"] == pytest.approx(2 / 6)
    assert mid["ci_lower"] < 2 / 6 < mid["ci_upper"] and top["share_above"] == 0 and top["ci_lower"] is None


def test_group_entirely_below_the_limit_is_still_compared() -> None:
    cells = [1.2, 0.9, 2.1, 1.7, 3.0, 1.1, 2.4, 1.9] + ["<0.5"] * 8
    res = _run({"y": cells, "g": ["a"] * 8 + ["b"] * 8}, group="g")
    assert res["p_value"] < 1e-3 and _group(res, 1)["median"] is None and _group(res, 1)["mean_high"] == 0.5


def test_negative_values_have_no_lower_bound_of_the_mean() -> None:
    assert _group(_run({"y": ["<-1", -0.5, 0.3, 1.2]}))["mean_low"] is None


def test_refusals() -> None:
    assert "censored_none_detected" in _codes(_run({"y": ["<1", "<2", "<1"]}))
    assert "censored_no_limit" in _codes(_run({"y": ["ND", 2, 3]}))
    apart = _run({"y": [5, 5, 5, "<1", "<1"], "g": list("aaabb")}, group="g")
    assert "censored_few_expected" in _codes(apart) or "censored_no_comparison" in _codes(apart)


def test_runner_and_plot() -> None:
    res = run_method(_table(residue_columns()), "censored_km", RESIDUES, {"thresholds": "0.2"}, module="core.stats.censored_km",
                     kind="by_table").to_dict()
    assert "missing_dropped" not in _codes(res) and res["n"] == 42
    plot = summary_plots("censored_km", res)["cdf"]
    last = plot["groups"][-1]
    assert plot["log"] and plot["thresholds"] == [0.2] and last["limits"] == [[0.05, pytest.approx(10 / 14)]]
    assert [s[1] for s in last["steps"]] == sorted(s[1] for s in last["steps"]) and last["steps"][-1][1] == 1
