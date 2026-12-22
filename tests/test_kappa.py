"""Каппа Коэна: книжный пример Agresti, statsmodels (веса, SE, Стюарт–Максвелл), покрытие ДИ, пометки, карта."""

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.contingency_tables import SquareTable
from statsmodels.stats.inter_rater import cohens_kappa

from core.runner import run_method
from core.stats.kappa import cohen_kappa, kappa, kappa_interval, largest_kappa, marginal_test, weight_matrix
from core.stats.plotsummary import summary_plots
from core.validation.recognize import recognize
from tests.kappa_example import LEVELS, rater_columns
from tests.test_tobit import _codes, _table

ORDER = ", ".join(LEVELS)
# [предл.: Agresti 2002, Table 10.8] два патолога, 118 препаратов, четыре степени поражения.
PATHOLOGISTS = np.array([[22, 2, 2, 0], [5, 7, 14, 0], [0, 2, 36, 0], [0, 1, 17, 10]], float)


def _columns(counts: np.ndarray, names: list[str] | None = None) -> dict[str, list[str]]:
    names = names or [str(i + 1) for i in range(len(counts))]
    pairs = [(names[i], names[j]) for i, row in enumerate(counts) for j, n in enumerate(row) for _ in range(int(n))]
    return {"a": [p[0] for p in pairs], "b": [p[1] for p in pairs]}


def _run(columns: dict[str, list[str]], **kw) -> dict:
    a, b = columns
    return cohen_kappa(_table(columns), a, b, **kw).to_dict()


def test_agresti_pathologists() -> None:
    """Agresti: κ = 0.493, SE 0.057."""
    res = _run(_columns(PATHOLOGISTS))
    st = res["statistics"]
    assert (round(st["kappa"], 3), round(st["se"], 3), res["n"]) == (0.493, 0.057, 118)
    assert res["parameters"]["table"]["counts"] == PATHOLOGISTS.astype(int).tolist()
    assert set(_codes(res)) == {"kappa_use_weights", "kappa_bias"}


@pytest.mark.parametrize("weights", ["none", "linear", "quadratic"])
def test_matches_statsmodels(weights: str) -> None:
    res = _run(_columns(PATHOLOGISTS), weights=weights)
    ref = cohens_kappa(PATHOLOGISTS, wt=None if weights == "none" else weights)
    st = res["statistics"]
    assert (st["kappa"], st["se"], st["z"]) == pytest.approx((ref.kappa, ref.std_kappa, ref.z_value))
    assert res["p_value"] == pytest.approx(ref.pvalue_two_sided)


def test_marginal_test_matches_statsmodels_and_mcnemar() -> None:
    ref = SquareTable(PATHOLOGISTS, shift_zeros=False).homogeneity(method="stuart_maxwell")
    got = marginal_test(PATHOLOGISTS)
    assert (got["chi2"], got["df"], got["p"]) == pytest.approx((ref.statistic, ref.df, ref.pvalue))
    assert marginal_test(np.array([[40, 12], [3, 20.0]]))["chi2"] == pytest.approx(9 ** 2 / 15)  # две категории — Мак-Немар
    extra = np.zeros((3, 3))
    extra[:2, :2], extra[2, 2] = [[40, 12], [3, 20]], 7  # категория без расхождений теста не меняет
    assert marginal_test(extra) == pytest.approx({"chi2": 81 / 15, "df": 1, "p": stats.chi2.sf(81 / 15, 1)})
    assert marginal_test(np.diag([5.0, 6, 7])) is None


def test_two_categories_do_not_depend_on_weights() -> None:
    d = _columns(np.array([[40, 12], [3, 20]]))
    values = [_run(d, weights=w)["statistics"]["kappa"] for w in ("none", "linear", "quadratic")]
    assert values == pytest.approx([values[0]] * 3)


@pytest.mark.parametrize("weights", ["none", "linear", "quadratic"])
def test_largest_kappa_is_reached_by_no_better_table(weights: str) -> None:
    """Случайные таблицы с теми же частотами категорий не превосходят kappa_max."""
    w, rng = weight_matrix(4, weights), np.random.default_rng(4)
    a = np.repeat(np.arange(4), PATHOLOGISTS.sum(axis=1).astype(int))
    b = np.repeat(np.arange(4), PATHOLOGISTS.sum(axis=0).astype(int))
    top = largest_kappa(PATHOLOGISTS, w)
    for _ in range(200):
        table = np.zeros((4, 4))
        order = b.copy()
        swap = rng.choice(118, rng.integers(2, 20), replace=False)
        order[swap] = rng.permutation(order[swap])
        np.add.at(table, (a, order), 1)
        assert kappa(table, w)["kappa"] <= top + 1e-12


def test_interval_covers_better_than_the_plain_one() -> None:
    """Три категории, n = 50, истинная κ = 0.8: ДИ на шкале arctanh против κ ± 1.96·SE."""
    share = np.array([0.5, 0.3, 0.2])
    joint = 0.2 * np.outer(share, share) + 0.8 * np.diag(share)
    w, hits = np.eye(3), np.zeros(2)
    draws = np.random.default_rng(2).multinomial(50, joint.ravel(), 2000).reshape(-1, 3, 3).astype(float)
    for table in draws:
        fit = kappa(table, w)
        low, high = kappa_interval(fit, 0.05)
        hits += [low is not None and low <= 0.8 <= high, abs(fit["kappa"] - 0.8) <= 1.96 * fit["se"]]
    better, plain = hits / 2000
    assert 0.94 < better < 0.98 and plain < better


def test_order_of_categories() -> None:
    d = rater_columns()
    named = _run(d, weights="quadratic", levels=ORDER)
    free = _run(d, weights="quadratic")
    assert named["parameters"]["levels"] == list(LEVELS) and "kappa_order" not in _codes(named)
    assert "kappa_order" in _codes(free) and free["statistics"]["kappa"] != pytest.approx(named["statistics"]["kappa"])
    assert _run(d)["statistics"]["kappa"] == pytest.approx(_run(d, levels=ORDER)["statistics"]["kappa"])
    with pytest.raises(ValueError, match="сильное"):
        _run(d, levels="нет, слабое, среднее")


def test_specific_agreement_and_shares() -> None:
    res = _run(_columns(PATHOLOGISTS))
    first = res["parameters"]["categories"][0]
    assert (first["n_first"], first["n_second"], first["n_both"]) == (26, 27, 22) and first["agreement"] == pytest.approx(44 / 53)
    ag = res["parameters"]["agreement"]
    ci = stats.binomtest(75, 118).proportion_ci(method="wilson")
    assert ag["matches"] == 75 and (ag["share_lower"], ag["share_upper"]) == pytest.approx((ci.low, ci.high))


def test_notes_and_refusals() -> None:
    paradox = _run(_columns(np.array([[90, 5], [4, 1]])))
    assert {"kappa_paradox", "kappa_small"} <= set(_codes(paradox)) and paradox["statistics"]["kappa"] < 0.2
    perfect = _run(_columns(np.diag([20, 20])))
    assert perfect["statistics"]["kappa"] == pytest.approx(1) and perfect["parameters"]["agreement"]["ci_lower"] is None
    assert _codes(perfect) == ["kappa_perfect"]
    one = _run({"a": ["x"] * 9, "b": ["x"] * 9})
    assert _codes(one) == ["kappa_one_level"] and one["p_value"] is None
    many = _run({"a": [str(i) for i in range(30)], "b": [str(i + 1) for i in range(30)]})
    assert _codes(many) == ["kappa_many_levels"]
    with pytest.raises(ValueError, match="две разные"):
        cohen_kappa(_table({"a": ["x", "y"], "b": ["x", "y"]}), "a", "a")


def test_missing_ratings_drop_the_pair() -> None:
    d = _columns(PATHOLOGISTS)
    d["a"][0], d["b"][50] = "", ""
    assert _run(d)["n"] == 116


@pytest.mark.parametrize("names", [("эксперт А", "эксперт Б"), ("rater1", "rater2"), ("Avaliador 1", "Avaliador 2")])
def test_map_recognizes_two_raters(names: tuple[str, str]) -> None:
    fired = {f["id"]: f for f in recognize(_table(dict(zip(names, rater_columns().values()))), {})["fired"]}
    assert fired["M.1"]["strength"] == "strong" and "R2.5" not in fired
    assert fired["M.1"]["message"]["params"] == {"a": names[0], "b": names[1], "variant": "categories"}


def test_map_hints_when_names_say_nothing_and_is_silent_on_other_scales() -> None:
    a, b = rater_columns().values()
    fired = {f["id"]: f for f in recognize(_table({"q1": a, "q2": b}), {})["fired"]}
    assert "M.1" not in fired and fired["R2.5"]["message"]["params"]["variant"] == "same_scale" and fired["R2.5"]["strength"] == "hint"
    assigned = {f["id"] for f in recognize(_table({"q1": a, "q2": b}), {"rater_a": "q1", "rater_b": "q2"}, method="cohen_kappa")["fired"]}
    assert assigned == {"M.1"}
    other = {f["id"] for f in recognize(_table({"эксперт 1": a, "эксперт 2": ["x", "y", "z"] * 20}), {})["fired"]}
    assert "M.1" not in other


def test_numeric_scores_and_plots() -> None:
    d = {n: [str(LEVELS.index(v)) for v in c] for n, c in rater_columns().items()}
    table = _table(d)
    fired = {f["id"]: f for f in recognize(table, {})["fired"]}
    assert "M.1" in fired
    res = run_method(table, "cohen_kappa", {"rater_a": "эксперт А", "rater_b": "эксперт Б"}, {"weights": "quadratic"},
                     module="core.stats.kappa", kind="by_table").to_dict()
    assert res["parameters"]["levels"] == ["0", "1", "2", "3"] and "kappa_order" not in _codes(res)
    plot = summary_plots("cohen_kappa", res)["raters"]
    assert plot["levels"] == ["0", "1", "2", "3"] and sum(map(sum, plot["counts"])) == 60
