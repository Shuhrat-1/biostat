"""Каплан–Мейер и лог-ранг (core/stats/survival.py): опубликованные наборы, statsmodels, цензура, отказы."""

import numpy as np
import pytest
from statsmodels.duration.survfunc import SurvfuncRight, survdiff

from core.runner import run_method
from core.stats.plotsummary import summary_plots
from core.stats.survival import crossing, guess_event_level, kaplan_meier
from core.validation.parser import parse_file
from core.validation.recognize import recognize
from tests.survival_data import PLACEBO, SIX_MP, aml_columns, gehan_columns


@pytest.fixture(scope="module")
def gehan() -> dict:
    d = gehan_columns()
    return kaplan_meier(d["недели"], d["событие"], d["группа"], times="10; 20,5").to_dict()


def _codes(res: dict) -> list[str]:
    return [w["code"] for w in res["warnings"]]


def _random(n: int = 90, seed: int = 4) -> dict[str, list]:
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 3, n)
    t, stop = rng.exponential(10 + 6 * g), rng.exponential(25, n)
    return {"time": np.ceil(np.minimum(t, stop)).tolist(), "event": (t <= stop).astype(int).tolist(),
            "group": [f"g{v}" for v in g], "block": [f"b{v}" for v in rng.integers(0, 4, n)]}


def test_published_leukemia_results(gehan) -> None:
    """χ² = 16.8, медианы 23 и 8 недель, S(6) = 0.857 — как у Kalbfleisch & Prentice и в R (survival)."""
    st, (drug, placebo) = gehan["statistics"], gehan["parameters"]["groups"]
    assert st["chi2"] == pytest.approx(16.79, abs=0.005) and st["df"] == 1
    assert gehan["p_value"] == pytest.approx(4.17e-5, rel=1e-3)
    assert (drug["median"], placebo["median"]) == (23, 8) and (drug["events"], drug["censored"]) == (9, 12)
    assert (drug["median_lower"], drug["median_upper"]) == (13, None)
    first = gehan["parameters"]["survival_table"][0]
    assert first["survival"] == pytest.approx(18 / 21) and first["se"] == pytest.approx(0.0764, abs=5e-5)
    assert [r["expected"] for r in gehan["parameters"]["observed_expected"]] == pytest.approx([19.25, 10.75], abs=0.005)


def test_aml_matches_r_documentation() -> None:
    """survdiff(Surv(time, status) ~ x, data = aml): χ² = 3.4, P = 0.07; медианы 31 и 23."""
    d = aml_columns()
    res = kaplan_meier(d["time"], d["status"], d["arm"]).to_dict()
    assert res["statistics"]["chi2"] == pytest.approx(3.396, abs=5e-4) and res["p_value"] == pytest.approx(0.0653, abs=5e-5)
    assert [g["median"] for g in res["parameters"]["groups"]] == [31, 23]


def test_curve_and_median_interval_match_statsmodels() -> None:
    for sample in (SIX_MP, PLACEBO):
        time, event = np.array(sample, float).T
        ref = SurvfuncRight(time, event)
        res = kaplan_meier(time.tolist(), event.astype(int).tolist()).to_dict()
        rows = [r for r in res["parameters"]["survival_table"] if r["events"]]
        assert [r["survival"] for r in rows] == pytest.approx(ref.surv_prob.tolist())
        assert [r["at_risk"] for r in rows] == ref.n_risk.tolist()
        alive = [i for i, r in enumerate(rows) if r["survival"] > 0]
        assert [rows[i]["se"] for i in alive] == pytest.approx([ref.surv_prob_se[i] for i in alive])
        assert res["p_value"] is None and "observed_expected" not in res["parameters"]


@pytest.mark.parametrize(("test", "kw"), [("logrank", {}), ("peto", {"weight_type": "fh", "fh_p": 1})])
def test_three_groups_strata_and_pairs_match_statsmodels(test: str, kw: dict) -> None:
    d = _random()
    time, event, group, block = (np.array(d[k]) for k in ("time", "event", "group", "block"))
    plain = kaplan_meier(d["time"], d["event"], d["group"], test=test).to_dict()
    assert (plain["statistics"]["chi2"], plain["p_value"]) == pytest.approx(survdiff(time, event, group, **kw))
    if test == "logrank":
        strat = kaplan_meier(d["time"], d["event"], d["group"], d["block"]).to_dict()
        assert (strat["statistics"]["chi2"], strat["p_value"]) == pytest.approx(survdiff(time, event, group, strata=block))
        assert strat["parameters"]["n_strata"] == 4
    pairs = plain["parameters"]["pairwise"]
    raw = []
    for r in pairs:
        keep = np.isin(group, [r["group1"], r["group2"]])
        raw.append(survdiff(time[keep], event[keep], group[keep], **kw)[1])
    assert [r["p"] for r in pairs] == pytest.approx(raw)
    assert min(r["p_adjusted"] for r in pairs) == pytest.approx(min(1, 3 * min(raw)))


def test_no_censoring_gives_the_empirical_proportion() -> None:
    time = [1, 2, 2, 3, 5, 8]
    par = kaplan_meier(time, [1] * 6).to_dict()["parameters"]
    assert [r["survival"] for r in par["survival_table"]] == pytest.approx([5 / 6, 3 / 6, 2 / 6, 1 / 6, 0])
    assert par["groups"][0]["rmst"] == pytest.approx(np.mean(time))  # без цензуры — обычное среднее
    assert par["groups"][0]["rmst_se"] == pytest.approx(np.std(time) / np.sqrt(6))
    assert par["groups"][0]["median"] == 2.5  # S = 0.5 ровно: середина плато, как в survfit


def test_values_at_given_times(gehan) -> None:
    at = {(r["group"], r["time"]): r for r in gehan["parameters"]["at_times"]}
    assert at["6-MP", 10.0]["survival"] == pytest.approx(0.7529, abs=5e-5) and at["6-MP", 10.0]["at_risk"] == 15
    assert at["плацебо", 20.5]["survival"] == pytest.approx(2 / 21)
    late = kaplan_meier([1, 2, 3], [1, 1, 0], times="0; 3; 4").to_dict()["parameters"]["at_times"]
    assert [r["survival"] for r in late] == [1.0, pytest.approx(1 / 3), None]


@pytest.mark.parametrize(("levels", "column", "expected"), [
    (["0", "1"], "событие", "1"), (["1", "2"], "status", "2"), (["0", "1"], "censored", "0"), (["1"], "event", "1"),
    (["0"], "event", "1"), (["да", "нет"], "погибло", "да"), (["да", "нет"], "цензура", "нет"),
    (["alive", "dead"], "status", "dead"), (["жив", "ушёл"], "исход", "ушёл"), (["a", "b"], "status", None), (["3", "7"], "x", None)])
def test_event_value_is_guessed_only_when_clear(levels: list[str], column: str, expected: str | None) -> None:
    assert guess_event_level(levels, column) == expected


def test_event_value_can_be_set_and_is_reported() -> None:
    d = gehan_columns()
    auto = kaplan_meier(d["недели"], d["событие"], column_names={"event": "событие"}).to_dict()
    assert next(w for w in auto["warnings"] if w["code"] == "survival_event_value")["params"] == {"event": "1", "other": "0"}
    flipped = kaplan_meier(d["недели"], d["событие"], event_value="0").to_dict()
    assert flipped["statistics"]["n_events"] == 12 and "survival_event_value" not in _codes(flipped)
    with pytest.raises(ValueError, match="колонке события"):
        kaplan_meier(d["недели"], d["событие"], event_value="7")


@pytest.mark.parametrize(("time", "event", "code"), [
    ([1, 2, 3], ["a", "b", "a"], "survival_event_unknown"), ([1, 2, 3], ["0", "1", "2"], "survival_event_levels"),
    ([-1, 2, 3], ["0", "1", "1"], "survival_negative_time"), ([1, 2, 3], ["0", "0", "0"], "survival_no_events"),
    ([1, None, None], ["1", "1", "0"], "survival_no_data")])
def test_refusals(time: list, event: list, code: str) -> None:
    res = kaplan_meier(time, event).to_dict()
    assert code in _codes(res) and res["p_value"] is None and "groups" not in res["parameters"]


def test_groups_never_observed_together_cannot_be_compared() -> None:
    res = kaplan_meier([5, 5, 5, 5], [1, 1, 1, 1], ["a", "a", "b", "b"]).to_dict()
    assert res["p_value"] is None and "survival_no_comparison" in _codes(res)


def test_missing_rows_are_dropped_and_few_events_are_noted() -> None:
    res = kaplan_meier([1, 2, None, 4, 6], [1, 1, 1, "", 0], ["a", "b", "a", "b", "b"]).to_dict()
    assert res["n"] == 3 and {"missing_dropped", "survival_few_expected"} <= set(_codes(res))


def test_median_crossing_takes_the_middle_of_the_plateau() -> None:
    t = np.array([1.0, 3.0, 4.0, 9.0])
    assert crossing(t, np.array([0.8, 0.5, 0.5, 0.2])) == 6
    assert crossing(t, np.array([0.8, 0.5, 0.5, 0.5])) == 3
    assert crossing(t, np.array([0.9, 0.8, 0.7, 0.6])) is None


def _table(columns: dict[str, list]):
    rows = zip(*[[str(v) for v in col] for col in columns.values()])
    return parse_file(("\n".join(";".join(r) for r in [columns, *rows]) + "\n").encode())


def test_runner_and_plot() -> None:
    cols = {"value": "недели", "event": "событие", "group": "группа"}
    res = run_method(_table(gehan_columns()), "kaplan_meier", cols, {}, module="core.stats.survival", kind="categorical").to_dict()
    assert res["parameters"]["time_name"] == "недели"
    plot = summary_plots("kaplan_meier", res)["survival"]
    assert plot["ticks"] == [0, 10, 20, 30] and [g["name"] for g in plot["groups"]] == ["6-MP", "плацебо"]
    assert [g["at_risk"] for g in plot["groups"]] == [[21, 15, 8, 4], [21, 8, 2, 0]]
    assert len(plot["groups"][0]["censored"]) == 11  # два больных с цензурой на 32-й неделе — одна отметка


def _fired(roles: dict) -> dict[str, dict]:
    return {f["id"]: f for f in recognize(_table(gehan_columns()), roles)["fired"]}


def test_map_hints_by_name_and_points_when_assigned() -> None:
    hint = _fired({"value": "недели", "group": "группа"})["R2.15"]
    assert hint["strength"] == "hint" and hint["message"]["params"]["e"] == "событие"
    assigned = _fired({"value": "недели", "group": "группа", "event": "событие"})
    assert set(assigned) == {"R2.15"} and assigned["R2.15"]["strength"] == "strong"


def test_map_ignores_ordinary_binary_columns() -> None:
    d = gehan_columns()
    table = _table({"группа": d["группа"], "недели": d["недели"], "полив": d["событие"]})
    fired = recognize(table, {"value": "недели", "group": "группа"})["fired"]
    assert "R2.15" not in {f["id"] for f in fired}
