"""Графики-итоги (пакет 1): средние с ДИ, взаимодействие, ДИ разностей."""

from __future__ import annotations

import json

import pytest

from core.stats.anova import tukey_hsd
from core.stats.goodness_of_fit import chi2_goodness_of_fit
from core.stats.oneway import scheffe_test, welch_anova
from core.stats.plotsummary import (
    MAX_PAIRS,
    differences_from,
    interaction_from_rows,
    means_from_rows,
    summary_plots,
)
from core.stats.proportions import mcnemar_test, one_proportion, two_proportions
from core.stats.repeated import rm_anova
from core.stats.simple_effects import simple_effects
from core.stats.transforms import transformed_means
from tests import witte_data as W
from tests.test_transforms import BEETLES
from tests.test_treatment_means import CALCIUM


def _cell(a: str, b: str, mean: float, **extra) -> dict:
    return {"label": f"A={a} × B={b}", "mean": mean, "ci_lower": mean - 1,
            "ci_upper": mean + 1, **extra}


# --- Разности ------------------------------------------------------------------------

def test_tukey_calcium_label_follows_core_sign():
    """Разность ядра — group2 − group1: подпись «B − A», знак как в mean_diff."""
    res = tukey_hsd(*CALCIUM.values(), labels=list(CALCIUM)).to_dict()
    diff = summary_plots("tukey_hsd", res)["differences"]
    first = res["parameters"]["comparisons"][0]
    item = diff["items"][0]
    assert item["label"] == f"{first['group2']} − {first['group1']}"
    assert item["diff"] == first["mean_diff"]
    assert item["lower"] < item["diff"] < item["upper"]
    assert diff["reference"] == 0.0
    json.dumps(diff, allow_nan=False)


def test_scheffe_differences_wider_than_tukey():
    """scheffe_test — тот же график ДИ разностей, что у tukey_hsd; ДИ Шеффе шире."""
    sch = scheffe_test(*CALCIUM.values(), labels=list(CALCIUM)).to_dict()
    tuk = tukey_hsd(*CALCIUM.values(), labels=list(CALCIUM)).to_dict()
    d_s = summary_plots("scheffe_test", sch)["differences"]
    d_t = summary_plots("tukey_hsd", tuk)["differences"]
    assert [i["label"] for i in d_s["items"]] == [i["label"] for i in d_t["items"]]
    for a, b in zip(d_s["items"], d_t["items"]):
        assert a["diff"] == pytest.approx(b["diff"])
        assert a["upper"] - a["lower"] > b["upper"] - b["lower"]
    json.dumps(d_s, allow_nan=False)


def test_welch_draws_its_games_howell_pairs():
    """welch_anova: пары Геймса–Хауэлла уже в результате — ДИ разностей, как у Тьюки
    (пакет 6; раньше считались, но не рисовались)."""
    res = welch_anova(*CALCIUM.values(), labels=list(CALCIUM)).to_dict()
    diff = summary_plots("welch_anova", res)["differences"]
    pairs = res["parameters"]["comparisons"]
    assert len(diff["items"]) == len(pairs) == 6
    first = pairs[0]
    assert diff["items"][0] == {"label": f"{first['group2']} − {first['group1']}",
                                "diff": first["mean_diff"], "lower": first["ci_lower"],
                                "upper": first["ci_upper"]}


def test_rm_anova_differences_from_tukey_block():
    """rm_anova: ДИ разностей — из блока Тьюки на MS_error (Witte, Table 17.8: разности 3, 6, 3)."""
    values = [v for row in W.RM_SLEEP for v in row]
    cond = ["0", "24", "48"] * 3
    subj = [s for s in "ABC" for _ in range(3)]
    res = rm_anova(values, cond, subj).to_dict()
    diff = summary_plots("rm_anova", res)["differences"]
    assert [i["diff"] for i in diff["items"]] == pytest.approx([3, 6, 3])
    assert diff["items"][1]["lower"] == pytest.approx(res["parameters"]["comparisons"][1]["ci_lower"])
    json.dumps(diff, allow_nan=False)


def test_simple_effects_interaction_and_differences():
    """simple_effects: график взаимодействия по средним ячеек (Table 18.1: неопасно 10, 17, 21)
    и ДИ разностей пар ячеек."""
    res = simple_effects(*W.SMOKE, column_names={"factor_a": "crowd", "factor_b": "danger"}).to_dict()
    out = summary_plots("simple_effects", res)
    inter = out["interaction"]
    assert (inter["factor_a"], inter["factor_b"]) == ("crowd", "danger")
    non = next(s for s in inter["series"] if s["name"] == "nondangerous")
    assert non["values"] == pytest.approx([10, 17, 21])
    assert len(out["differences"]["items"]) == len(res["parameters"]["comparisons"])
    json.dumps(out, allow_nan=False)


def test_chi2_goodness_of_fit_shares_with_wilson_ci():
    """chi2_goodness_of_fit: наблюдаемые доли с ДИ Уилсона (Witte, Table 19.1: тип B — 20 из 100)."""
    res = chi2_goodness_of_fit(["O", "A", "B", "AB"], [38, 38, 20, 4],
                               proportions="O=.44; A=.41; B=.10; AB=.05").to_dict()
    means = summary_plots("chi2_goodness_of_fit", res)["means_ci"]
    b = next(i for i in means["items"] if i["label"] == "B")
    assert b["mean"] == pytest.approx(0.2)
    assert b["lower"] == pytest.approx(res["parameters"]["cells"][2]["ci_lower"])
    json.dumps(means, allow_nan=False)


def test_one_proportion_share_with_wilson_ci():
    """one_proportion: доля «успехов» с ДИ Уилсона (Witte 12.7: 64 % из 1500)."""
    res = one_proportion(["yes", "no"], [960, 540], success="yes").to_dict()
    item = summary_plots("one_proportion", res)["means_ci"]["items"][0]
    assert (item["label"], item["mean"]) == ("yes", pytest.approx(0.64))
    assert item["lower"] == pytest.approx(res["statistics"]["ci_lower"])
    json.dumps(item, allow_nan=False)


def test_two_proportions_difference_and_shares():
    """two_proportions: ДИ разности (Ньюкомб) и доли групп с ДИ Уилсона (Witte, Review 19.14)."""
    res = two_proportions(["lived", "perished"] * 2, ["cabin", "cabin", "steerage", "steerage"],
                          [299, 280, 186, 526], success="lived").to_dict()
    out = summary_plots("two_proportions", res)
    item = out["differences"]["items"][0]
    assert item["diff"] == pytest.approx(res["statistics"]["diff"])
    assert item["lower"] == pytest.approx(res["statistics"]["ci_lower"])
    assert [i["mean"] for i in out["means_ci"]["items"]] == pytest.approx([299 / 579, 186 / 712])
    json.dumps(out, allow_nan=False)


def test_mcnemar_difference_of_paired_shares():
    """mcnemar_test: ДИ разности связанных долей (второе − первое)."""
    first = ["y"] * 17 + ["n"] * 13
    second = ["y"] * 10 + ["n"] * 7 + ["y"] * 2 + ["n"] * 11
    res = mcnemar_test(first, second, success="y").to_dict()
    item = summary_plots("mcnemar_test", res)["differences"]["items"][0]
    assert item["diff"] == pytest.approx(12 / 30 - 17 / 30)
    assert item["upper"] == pytest.approx(res["statistics"]["ci_upper"])
    json.dumps(item, allow_nan=False)


def test_half_width_used_when_ci_missing():
    out = differences_from([{"group1": "a", "group2": "b", "mean_diff": 2.0, "half_width": 0.5}])
    assert (out["items"][0]["lower"], out["items"][0]["upper"]) == (1.5, 2.5)


def test_too_many_pairs_left_to_table():
    pairs = [{"group1": "a", "group2": str(i), "mean_diff": 1.0, "ci_lower": 0.0,
              "ci_upper": 2.0} for i in range(MAX_PAIRS + 1)]
    assert differences_from(pairs) is None


def test_equivalence_percent_margin_and_control_label():
    params = {"margin": 10, "margin_kind": "percent", "control_mean": 200.0, "control": "C",
              "equivalence": [{"level": "T", "difference": 5.0, "ci_lower": -3.0,
                               "ci_upper": 13.0}]}
    out = summary_plots("equivalence_test", {"parameters": params})["differences"]
    assert out["margin"] == pytest.approx(20.0)
    assert out["items"][0]["label"] == "T − C"


# --- Средние --------------------------------------------------------------------------

def test_transformed_means_on_original_scale_table_6_1():
    """Гл. 6: средние после log10 на исходной шкале — ДИ асимметричен; отношения — около 1."""
    res = transformed_means(*BEETLES.values(), labels=list(BEETLES)).to_dict()
    out = summary_plots("transformed_means", res)
    item = out["means_ci"]["items"][0]
    assert item["label"] == "1"
    assert item["upper"] - item["mean"] > item["mean"] - item["lower"] > 0
    assert out["differences"]["kind"] == "ratio" and out["differences"]["reference"] == 1.0


def test_back_scale_and_non_estimable_rows():
    rows = [{"label": "a", "mean": 1.0, "ci_lower": 0.5, "ci_upper": 1.5,
             "back_mean": 10.0, "back_ci_lower": 3.0, "back_ci_upper": 30.0},
            {"label": "b", "mean": 2.0, "ci_lower": 1.0, "ci_upper": 3.0, "estimable": False}]
    out = means_from_rows(rows, back=True)
    assert out["items"] == [{"label": "a", "mean": 10.0, "lower": 3.0, "upper": 30.0}]


def test_polynomial_levels_become_numeric_axis():
    means = [{"level": lv, "mean": m, "ci_lower": m - 1, "ci_upper": m + 1}
             for lv, m in (("0", 1.0), ("2,5", 2.0), ("5", 3.0))]
    out = summary_plots("polynomial_contrasts", {"parameters": {"means": means}})["means_ci"]
    assert out["numeric"] and [it["x"] for it in out["items"]] == [0.0, 2.5, 5.0]


def test_ancova_adjusted_means_are_se_bars():
    params = {"adjusted_means": [{"group": "g", "mean": 3.0, "se": 0.2}]}
    out = summary_plots("ancova", {"parameters": params})["means_ci"]
    assert out["interval"] == "se" and out["items"][0]["upper"] == pytest.approx(3.2)


# --- Взаимодействие ------------------------------------------------------------------

def test_interaction_grid_with_missing_cell():
    rows = [_cell("a1", "b1", 1.0), _cell("a2", "b1", 2.0), _cell("a1", "b2", 3.0)]
    out = interaction_from_rows(rows, back=False)
    assert (out["factor_a"], out["factor_b"]) == ("A", "B")
    assert out["levels_a"] == ["a1", "a2"]
    assert out["series"][1] == {"name": "b2", "values": [3.0, None], "lower": [2.0, None],
                                "upper": [4.0, None]}


def test_single_factor_or_three_factor_rows_are_not_interaction():
    assert interaction_from_rows([{"label": "A=a1", "mean": 1.0, "ci_lower": 0,
                                   "ci_upper": 2}], back=False) is None
    three = [{"label": "A=a × B=b × C=c", "mean": 1.0, "ci_lower": 0, "ci_upper": 2}]
    assert interaction_from_rows(three, back=False) is None


def test_model_table_not_drawn_twice():
    params = {"tables": [{"term": "A.B", "rows": [_cell("a1", "b1", 1.0), _cell("a2", "b1", 2.0)]},
                         {"term": "A", "rows": [{"label": "A=a1", "mean": 1.0, "ci_lower": 0,
                                                 "ci_upper": 2}]}]}
    out = summary_plots("factorial_anova", {"parameters": params})
    assert set(out) == {"interaction", "means_ci"}
    assert out["means_ci"]["term"] == "A"


def test_methods_without_summary_return_nothing():
    assert summary_plots("simple_linear_regression", {"parameters": {"x": [1, 2]}}) == {}


# --- Пакет 2: кривые по группам, графики против x -----------------------------------------

def test_group_lines_forest_table_15_2():
    """Регрессия с группами: точки с метками групп и по линии на группу; scatter моста убирается."""
    from tests.test_regression_groups import _forest

    out = summary_plots("regression_with_groups", _forest().to_dict())
    g = out["group_curves"]
    assert [c["name"] for c in g["curves"]] == ["Coigue", "Rauli", "Roble"]
    assert {p[2] for p in g["points"]} == {"Coigue", "Rauli", "Roble"}
    assert out["scatter"] is None
    json.dumps(g, allow_nan=False)


def test_block_curves_need_two_groups_and_keep_finite_band():
    cv = {"x": [0.0, 1.0], "fitted": [1.0, 2.0], "lower": [0.5, 1.5], "upper": [1.5, 2.5]}
    params = {"points": {"x": [0.0, 1.0], "y": [1.1, 1.9]},
              "curves": [{"group": "A", **cv},
                         {"group": "B", **cv, "upper": [1.5, float("nan")]}]}
    g = summary_plots("nonlinear_in_blocks", {"parameters": params})["group_curves"]
    assert "band" in g["curves"][0] and "band" not in g["curves"][1]
    assert g["points"][0] == [0.0, 1.1, None]
    one = {"parameters": {**params, "curves": params["curves"][:1]}}
    assert "group_curves" not in summary_plots("curve_in_blocks", one)


def test_extra_scatters_with_reference_lines():
    plots = {"leverage_vs_x": {"x": [1.0, 2.0], "leverage": [0.2, 0.6]},
             "cook_vs_fitted": {"fitted": [1.0, 2.0], "cook": [0.1, 2.5]},
             "residual_vs_x1": [1.0, 2.0], "residual_vs_x2": [5.0, 6.0],
             "std_residuals": [0.3, -0.3]}
    params = {"plots": plots, "variables": ["H", "I"],
              "thresholds": {"leverage": 0.5, "modified_cook": 1.73}}
    extra = {(e["kind"], e["x_name"]): e for e in
             summary_plots("regression_diagnostics", {"parameters": params})["extra_scatter"]}
    assert extra[("leverage_vs_x", "")]["ref"] == [0.5]
    assert extra[("cook_vs_fitted", "")]["ref"] == [1.73]
    assert extra[("residual_vs_x", "I")]["points"] == [[5.0, 0.3], [6.0, -0.3]]


# --- Пакет 3: GLM, порядковые, сопряжённость, парные -------------------------------------

def _pred(level: str, natural: float, lo, hi, factor: str = "A") -> dict:
    return {"factor": factor, "level": level, "natural": natural, "natural_lower": lo,
            "natural_upper": hi}


def test_glm_predictions_first_factor_on_natural_scale():
    preds = [_pred("a", 0.2, 0.1, 0.35), _pred("b", 0.4, 0.3, 0.5),
             _pred("x", 5.0, 4.0, 6.0, factor="B")]
    out = summary_plots("glm_analysis", {"parameters": {"factor_predictions": preds}})["means_ci"]
    assert (out["term"], out["title"], out["interval"]) == ("A", "predictions", "ci")
    assert [it["label"] for it in out["items"]] == ["a", "b"]
    assert out["items"][0]["upper"] - 0.2 > 0.2 - out["items"][0]["lower"]  # асимметрия


def test_predictions_without_ci_are_points_only():
    preds = [_pred("a", 4.6, None, None), _pred("b", 15.4, None, None)]
    out = summary_plots("count_regression", {"parameters": {"factor_predictions": preds}})
    assert out["means_ci"]["interval"] == "none"
    assert out["means_ci"]["items"][0]["lower"] == out["means_ci"]["items"][0]["upper"] == 4.6


def test_ordinal_probabilities_keep_category_order():
    params = {"categories": ["healthy", "slight", "severe"],
              "category_probabilities": [{"factor": "A", "level": "c", "probabilities":
                                          {"severe": 0.1, "healthy": 0.6, "slight": 0.3}}]}
    st = summary_plots("ordinal_regression", {"parameters": params})["stacked"]
    assert st["categories"] == ["healthy", "slight", "severe"]
    assert st["rows"] == [{"label": "c", "values": [0.6, 0.3, 0.1]}]


def test_contingency_cells_indexed_by_table_order():
    params = {"table": {"rows": ["A", "B"], "columns": ["x", "y"]},
              "cells": [{"row": "B", "column": "y", "observed": 9.0, "expected": 5.0,
                         "adjusted_residual": 2.5}]}
    heat = summary_plots("contingency_test", {"parameters": params})["heatmap"]
    assert heat["cells"] == [[1, 1, 2.5, 9.0, 5.0]]


def test_paired_differences_follow_core_sign_and_line_limit():
    from core.stats.hypothesis import paired_t
    from core.stats.plotsummary import MAX_PAIR_LINES, paired_plot

    before, after = [12.1, 14.3, 11.8, 15.2], [13.0, 15.1, 11.2, 16.8]
    pp = paired_plot(before, after, ("до", "после"))
    mean_diff = sum(b - a for b, a in zip(before, after)) / 4
    core = paired_t(before, after).to_dict()
    assert core["statistics"]["mean_diff"] == pytest.approx(mean_diff)
    assert sum(pp["diff_hist"]["counts"]) == 4 and pp["labels"] == ["до", "после"]
    many = paired_plot([1.0] * (MAX_PAIR_LINES + 1), [2.0] * (MAX_PAIR_LINES + 1), ("a", "b"))
    assert many["pairs"] is None


# --- Пакет 4: мощность, отбор подмножеств, MSEP, поверхность ----------------------------

def test_power_curve_with_target_line():
    rows = [{"n": n, "power": pw} for n, pw in ((2, 0.15), (3, 0.24), (4, None))]
    params = {"replication_table": rows, "target_power": 0.8}
    (power,) = summary_plots("replication_power", {"parameters": params})["extra_scatter"]
    assert power["kind"] == "power_vs_n" and power["line"] is True
    assert power["points"] == [[2, 0.15], [3, 0.24]] and power["ref"] == [0.8]


def test_subsets_cp_has_diagonal_and_terms_as_labels():
    subsets = [{"terms": ["a"], "p": 2, "cp": 5.0, "adj_r_squared": 0.4},
               {"terms": ["a", "b"], "p": 3, "cp": 3.1, "adj_r_squared": 0.6}]
    extra = {e["kind"]: e for e in summary_plots(
        "regression_subsets", {"parameters": {"subsets": subsets}})["extra_scatter"]}
    assert extra["cp_vs_p"]["diagonal"] and not extra["adj_r2_vs_p"]["diagonal"]
    assert extra["cp_vs_p"]["labels"] == ["a", "a, b"]
    assert extra["adj_r2_vs_p"]["points"] == [[2, 0.4], [3, 0.6]]


def test_cv_models_mark_best():
    params = {"models": [{"terms": ["L", "H"], "msep": 8.4}, {"terms": ["L"], "msep": 8.7}],
              "best": ["L", "H"]}
    bars = summary_plots("model_cross_validation", {"parameters": params})["bars"]
    assert bars["best"] == "L, H" and [it["value"] for it in bars["items"]] == [8.4, 8.7]


def test_surface_grid_indices_and_shape_guard():
    sf = {"x1": [0.0, 1.0], "x2": [0.0, 10.0, 20.0], "fitted": [[1, 2, 3], [4, 5, 6]]}
    out = summary_plots("response_surface", {"parameters": {"surface": sf, "variables": ["N", "P"]}})
    assert out["surface"]["names"] == ["N", "P"]
    assert out["surface"]["cells"][-1] == [1, 2, 6]
    bad = {**sf, "fitted": [[1, 2], [4, 5]]}
    assert "surface" not in summary_plots("response_surface", {"parameters": {"surface": bad}})


# --- Пакет 5: кривые моделей в сравнении --------------------------------------------------

def test_curve_comparison_curves_marked_by_criteria_table_17_12():
    """Table 17.12: R²adj и AIC — у полинома 8, SBC — у inverse_linear."""
    from core.stats.nonlinear import curve_comparison
    from tests.book_ch17_data import OLSEN_P, YIELD

    res = curve_comparison(OLSEN_P, YIELD, "log10, poly2, poly8, inverse_linear").to_dict()
    g = summary_plots("curve_comparison", res)["group_curves"]
    names = [c["name"] for c in g["curves"]]
    assert names == ["log10", "poly2", "poly8 (R²adj, AIC)", "inverse_linear (SBC)"]
    assert g["title"] == "models" and len(g["points"]) == len(OLSEN_P)
    json.dumps(g, allow_nan=False)


# --- Witte: профили, наблюдаемые/ожидаемые, таблица частот ------------------------------

def test_rm_profiles_lines_and_condition_means():
    pr = {"subjects": ["s1", "s2"], "conditions": ["c1", "c2", "c3"],
          "values": [[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]]}
    out = summary_plots("rm_anova", {"parameters": {"profiles": pr}})["profiles"]
    assert out["means"] == [2.0, 3.0, 4.0] and len(out["lines"]) == 2


def test_rm_profiles_hide_lines_for_many_subjects():
    from core.stats.plotsummary import MAX_PAIR_LINES

    rows = [[1.0, 2.0]] * (MAX_PAIR_LINES + 1)
    pr = {"conditions": ["a", "b"], "values": rows}
    out = summary_plots("rm_anova", {"parameters": {"profiles": pr}})["profiles"]
    assert out["lines"] == [] and out["means"] == [1.0, 2.0]


def test_goodness_of_fit_observed_expected():
    cells = [{"category": "red", "observed": 12.0, "expected": 8.0},
             {"category": "blue", "observed": 4.0, "expected": 8.0}]
    out = summary_plots("chi2_goodness_of_fit", {"parameters": {"cells": cells}})
    assert out["observed_expected"] == {"labels": ["red", "blue"], "observed": [12.0, 4.0],
                                        "expected": [8.0, 8.0]}


@pytest.mark.parametrize("kind, adjacent", [("grouped", True), ("ungrouped", False),
                                            ("categorical", False)])
def test_frequency_bars_adjacent_only_for_classes(kind, adjacent):
    """Witte стр. 34, 39: классы — без зазоров (гистограмма), категории и дискретные — с зазорами."""
    table = [{"class": "35–39", "f": 1.0}, {"class": "40–44", "f": 3.0}]
    out = summary_plots("frequency_table", {"parameters": {"table": table, "kind": kind}})
    assert out["frequency"]["adjacent"] is adjacent and out["frequency"]["f"] == [1.0, 3.0]


def test_friedman_profiles_and_hl_differences():
    """friedman: профили как у rm_anova и ДИ сдвигов ХЛ пар (пример RoundingTimes из R,
    22 субъекта). При n = 6 (Witte, Progress Check 17.2, стр. 332) ДИ с Бонферрони не
    ограничены — графика разностей нет, профили есть."""
    from core.stats.friedman import friedman
    from tests.test_friedman import METHODS, ROUNDING, _long

    res = friedman(*_long(ROUNDING, METHODS)).to_dict()
    out = summary_plots("friedman", res)
    assert out["profiles"]["conditions"] == METHODS
    assert len(out["profiles"]["lines"]) == len(ROUNDING)
    assert [i["diff"] for i in out["differences"]["items"]] == pytest.approx(
        [c["hl_shift"] for c in res["parameters"]["comparisons"]])
    json.dumps(out, allow_nan=False)
    small = friedman([v for row in W.RM_NOISE for v in row], W.RM_NOISE_LABELS * 6,
                     [str(i) for i in range(6) for _ in range(3)]).to_dict()
    out = summary_plots("friedman", small)
    assert "differences" not in out and len(out["profiles"]["lines"]) == 6


def test_one_sample_wilcoxon_uses_histogram_qq_branch():
    """one_sample_wilcoxon: гистограмма и Q-Q из ветки one_sample_t моста (симметрию
    распределения видно на гистограмме); своих итоговых графиков нет."""
    from pathlib import Path

    from core.stats import plotdata
    from core.stats.hypothesis import one_sample_wilcoxon

    bridge = (Path(__file__).resolve().parents[1] / "web/src/pyodide/bridge.ts").read_text("utf-8")
    assert '"one_sample_t", "one_sample_wilcoxon")' in bridge
    values = [1.83, 0.50, 1.62, 2.48, 1.68, 1.88, 1.55, 3.06, 1.30]
    res = one_sample_wilcoxon(values, popmean=1.0).to_dict()
    assert summary_plots("one_sample_wilcoxon", res) == {}
    json.dumps({"histogram": plotdata.histogram_data(values), "qq": plotdata.qq_data(values)},
               allow_nan=False)


def test_spearman_scatter_uses_ranks_in_pearson_branch():
    """spearman_correlation: ветка рассеяния pearson_correlation моста, точки — ранги
    (Witte, стр. 119: ρ — r Пирсона по рангам; Table 6.1, стр. 108)."""
    from pathlib import Path

    from core.stats import plotdata
    from core.stats.correlation import spearman_correlation

    bridge = (Path(__file__).resolve().parents[1] / "web/src/pyodide/bridge.ts").read_text("utf-8")
    assert '_method in ("pearson_correlation", "spearman_correlation")' in bridge
    res = spearman_correlation(W.CARDS_SENT, W.CARDS_RECEIVED).to_dict()
    x, y = res["parameters"]["x"], res["parameters"]["y"]
    assert sorted(x) == [1, 2, 3, 4, 5] and sorted(y) == [1, 2, 3, 4, 5]
    json.dumps(plotdata.scatter_regression_data(x, y, 0.9, 0.3), allow_nan=False)
    assert summary_plots("spearman_correlation", res) == {}


# --- Пакет 6: две группы, контрасты, путь отбора, мощность схем, регрессия в блоках -----

def test_two_groups_difference_is_second_minus_first():
    """t: ядро даёт a − b; на графике, как у пар, вторая − первая.

    CALCIUM: B − A = 75.8 − 64.2 = 11.6.
    """
    from core.stats.hypothesis import mann_whitney, two_sample_t
    from core.stats.plotsummary import two_group_difference

    res = two_sample_t(CALCIUM["A"], CALCIUM["B"]).to_dict()
    item = two_group_difference(res, ["A", "B"])["items"][0]
    st = res["statistics"]
    assert item["label"] == "B − A" and item["diff"] == pytest.approx(11.6)
    assert (item["lower"], item["upper"]) == (-st["ci_upper"], -st["ci_lower"])
    mw = mann_whitney(CALCIUM["A"], CALCIUM["B"]).to_dict()
    hl = two_group_difference(mw, ["A", "B"])
    assert hl["title"] == "two" and hl["items"][0]["diff"] == -mw["statistics"]["hl_shift"]
    assert two_group_difference(res, ["A"]) is None


def test_contrasts_are_drawn_with_their_ci():
    from core.stats.contrasts import treatment_contrasts

    values = [v for vs in CALCIUM.values() for v in vs]
    groups = [g for g, vs in CALCIUM.items() for _ in vs]
    res = treatment_contrasts(values, groups, contrasts="D vs A, B, C; A vs B").to_dict()
    diff = summary_plots("treatment_contrasts", res)["differences"]
    rows = res["parameters"]["contrasts"]
    assert diff["title"] == "contrasts" and len(diff["items"]) == len(rows) == 2
    assert [it["diff"] for it in diff["items"]] == [r["estimate"] for r in rows]
    json.dumps(diff, allow_nan=False)


def test_stepwise_path_follows_the_milho_step_in_r():
    """milho: step() в R — −x7, −x8, −x4, −x3, −x5 (tests/test_milho_r.py); AIC падает."""
    from tests.test_milho_r import XS, _run

    res = _run("stepwise_selection", {"variables": XS, "strategy": "backward_stepwise",
                                      "criterion": "AIC"})
    path = summary_plots("stepwise_selection", res)["bars"]
    assert path["kind"] == "steps_aic"
    assert [it["label"] for it in path["items"]] == ["− x7", "− x8", "− x4", "− x3", "− x5"]
    values = [it["value"] for it in path["items"]]
    assert values == sorted(values, reverse=True)
    res = _run("stepwise_selection", {"variables": XS, "strategy": "backward_stepwise"})
    assert summary_plots("stepwise_selection", res)["bars"]["kind"] == "steps_f"


def test_sampling_schemes_power_bars():
    """Case Study 19.3 (компоненты дисперсии): подпись — блоки × образцы (всего измерений)."""
    from core.stats.sampling import sampling_scheme_power

    res = sampling_scheme_power("Rep=0.0050; Unit=0.0046; Branch=0.0031; Pod=0.0017",
                                "4 2 2 2; 4 3 2 1", delta=0.16).to_dict()
    bars = summary_plots("sampling_scheme_power", res)["bars"]
    schemes = res["parameters"]["schemes"]
    assert bars["kind"] == "power" and [it["value"] for it in bars["items"]] == \
        [sc["power"] for sc in schemes]
    first = schemes[0]
    sub = "×".join(map(str, first["subsamples"]))
    assert bars["items"][0]["label"] == f"{first['n_blocks']} × {sub} ({first['measurements']})"


def test_blocked_regression_keeps_points_for_the_averaged_line():
    """Table 15.11 (FORAGE): точки в шкале анализа для графика с прямой Table 15.14."""
    from tests.test_ancova import _forage

    res = _forage().to_dict()
    pts, line = res["parameters"]["points"], res["parameters"]["line"]
    assert len(pts["x"]) == len(pts["y"]) == res["n"]
    assert {"slope", "intercept"} <= set(line)
