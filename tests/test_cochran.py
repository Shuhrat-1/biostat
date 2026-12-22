"""Q Кокрена: statsmodels и Фридман, точный P перебором, пары Мак-Немара, ДИ разности, отказы, карта, графики."""

from itertools import combinations, product

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.contingency_tables import cochrans_q

from core.runner import run_method
from core.stats.cochran import _MAX_STATES, cochran_q, compare_pairs, exact_p, q_statistic
from core.stats.plotsummary import summary_plots
from core.stats.proportions import mcnemar_test
from core.validation.recognize import recognize
from tests.cochran_example import VARIETIES, tasting_answers
from tests.test_tobit import _codes, _table

COLUMNS = {"response": "купил бы", "condition": "сорт", "subject": "дегустатор"}


def _long(y: np.ndarray, labels: tuple[str, str] = ("1", "0")) -> dict[str, list[str]]:
    n, k = y.shape
    return {"s": [f"s{i}" for i in range(n) for _ in range(k)], "c": [f"c{j}" for _ in range(n) for j in range(k)],
            "y": [labels[0] if v else labels[1] for v in y.ravel()]}


def _run(y: np.ndarray, **kw) -> dict:
    return cochran_q(_table(_long(y)), "y", "c", "s", **kw).to_dict()


def _random(n: int, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.normal(size=(n, 1)) + 0.8 * np.arange(k) - 1 + rng.normal(size=(n, k)) > 0).astype(int)


@pytest.mark.parametrize(("n", "k"), [(12, 3), (30, 4), (15, 6)])
def test_matches_statsmodels_and_friedman(n: int, k: int) -> None:
    y = _random(n, k, 3)
    res = _run(y)
    ref = cochrans_q(y)
    assert (res["statistics"]["Q"], res["statistics"]["p_chi2"]) == pytest.approx((ref.statistic, ref.pvalue))
    assert res["statistics"]["Q"] == pytest.approx(stats.friedmanchisquare(*y.T).statistic)


@pytest.mark.parametrize(("n", "k", "seed"), [(7, 3, 1), (6, 4, 2), (9, 3, 5), (4, 5, 4)])
def test_exact_p_is_the_full_enumeration(n: int, k: int, seed: int) -> None:
    y = _random(n, k, seed)
    observed, hit, total = q_statistic(y), 0, 0
    for places in product(*[list(combinations(range(k), int(r))) for r in y.sum(axis=1)]):
        z = np.zeros_like(y)
        for row, where in zip(z, places):
            row[list(where)] = 1
        total += 1
        hit += q_statistic(z) >= observed - 1e-9
    assert exact_p(y) == pytest.approx(hit / total)


def test_two_conditions_are_mcnemar() -> None:
    y = _random(20, 2, 7)
    res = _run(y)
    ref = mcnemar_test([str(v) for v in y[:, 0]], [str(v) for v in y[:, 1]]).to_dict()
    assert res["p_value"] == pytest.approx(ref["p_value"]) and res["statistics"]["Q"] == pytest.approx(ref["statistics"]["chi2"])
    assert "cochran_two" in _codes(res)


def test_objects_with_one_answer_do_not_matter_for_q() -> None:
    y = _random(12, 3, 3)
    more = np.vstack([y, np.ones((5, 3), int), np.zeros((4, 3), int)])
    a, b = _run(y), _run(more)
    assert a["statistics"]["Q"] == pytest.approx(b["statistics"]["Q"]) and a["p_value"] == pytest.approx(b["p_value"])
    assert b["n"] == a["n"] + 9 and a["statistics"]["n_informative"] == b["statistics"]["n_informative"]


def test_large_table_falls_back_to_chi2() -> None:
    y = _random(200, 5, 1)
    assert 201 ** 4 > _MAX_STATES and exact_p(y) is None
    res = _run(y)
    assert "p_exact" not in res["statistics"] and res["p_value"] == res["statistics"]["p_chi2"]


def test_pairs_are_exact_mcnemar_with_holm() -> None:
    y = _random(25, 3, 2)
    rows = compare_pairs(y, ["a", "b", "c"], 0.05)
    raw = [mcnemar_test([str(v) for v in y[:, i]], [str(v) for v in y[:, j]]).to_dict()["p_value"] for i, j in combinations(range(3), 2)]
    assert [r["p"] for r in rows] == pytest.approx(raw)
    order = np.argsort(raw)
    holm = np.minimum(1, np.maximum.accumulate(np.array(raw)[order] * [3, 2, 1]))
    assert np.array([r["p_adj"] for r in rows])[order] == pytest.approx(holm)
    assert rows[0]["difference"] == pytest.approx(y[:, 1].mean() - y[:, 0].mean())


def test_interval_of_a_difference_covers() -> None:
    """Две зависимые доли 0.3 и 0.5, n = 25: ДИ Бонетта–Прайса накрывает 0.2 примерно в 95% выборок."""
    rng, hits = np.random.default_rng(1), 0
    joint = [0.25, 0.05, 0.25, 0.45]  # (1,1) (1,0) (0,1) (0,0)
    cells = np.array([[1, 1], [1, 0], [0, 1], [0, 0]])
    for _ in range(1500):
        row = compare_pairs(cells[rng.choice(4, 25, p=joint)], ["a", "b"], 0.05)[0]
        hits += row["ci_lower"] <= 0.2 <= row["ci_upper"]
    assert 0.93 < hits / 1500 < 0.98


def test_example_is_missed_by_the_independent_test() -> None:
    res = cochran_q(_table(tasting_answers()), **COLUMNS).to_dict()
    yes = [r["n_yes"] for r in res["parameters"]["shares"]]
    independent = stats.chi2_contingency([yes, [24 - v for v in yes]]).pvalue
    assert res["p_value"] < 0.01 and independent > 0.05
    assert res["parameters"]["conditions"] == list(VARIETIES) and res["parameters"]["success"] == "да"
    assert [r["letters"] for r in res["parameters"]["shares"]] == ["b", "ab", "a"]


def test_incomplete_objects_are_excluded() -> None:
    d = tasting_answers()
    d["купил бы"][4] = ""
    res = cochran_q(_table(d), **COLUMNS).to_dict()
    assert res["n"] == 23 and "cochran_incomplete" in _codes(res)


@pytest.mark.parametrize(("columns", "code"), [
    ({"s": list("aabb"), "c": list("xyxy"), "y": ["1", "2", "3", "1"]}, "cochran_levels"),
    ({"s": list("aaab"), "c": list("xxyx"), "y": ["1", "0", "0", "1"]}, "cochran_duplicates"),
    ({"s": list("aaa"), "c": list("xyz"), "y": ["1", "0", "0"]}, "cochran_few"),
])
def test_refusals(columns: dict, code: str) -> None:
    res = cochran_q(_table(columns), "y", "c", "s").to_dict()
    assert code in _codes(res) and res["p_value"] is None


def test_no_changes_and_order_of_conditions() -> None:
    same = _run(np.repeat([[1], [0], [1], [0]], 3, axis=1))
    assert same["p_value"] == 1 and same["statistics"]["Q"] == 0 and "cochran_no_change" in _codes(same)
    months = {"s": [f"p{i}" for i in range(6) for _ in range(3)], "c": ["июнь", "июль", "август"] * 6, "y": ["да", "нет", "да"] * 5 + ["да"] * 3}
    assert cochran_q(_table(months), "y", "c", "s").to_dict()["parameters"]["conditions"] == ["июнь", "июль", "август"]
    doses = months | {"c": ["10", "5", "0"] * 6}
    assert cochran_q(_table(doses), "y", "c", "s").to_dict()["parameters"]["conditions"] == ["0", "5", "10"]


def test_map_leads_to_cochran() -> None:
    table = _table(tasting_answers())
    fired = {f["id"]: f for f in recognize(table, COLUMNS)["fired"]}
    assert fired["B0.5"]["strength"] == "strong" and fired["B0.5"]["message"]["params"]["variant"] == "binary"
    zero_one = _table(_long(_random(12, 3, 3)))
    assert {f["id"]: f for f in recognize(zero_one, {"value": "y", "condition": "c", "subject": "s"})["fired"]}["B0.5"]["message"]["params"]["variant"] == "binary"
    d = tasting_answers()
    months = _table({"дерево": d["дегустатор"], "месяц": d["сорт"], "болезнь": d["купил бы"]})
    assert fired["B0.5"]["message"]["params"]["method"] == "cochran_q"  # rm_anova — сам метод: без method карта увела бы на ANOVA
    hint = {f["id"]: f for f in recognize(months, {"response": "болезнь", "group": "месяц"})["fired"]}["B0.3"]
    assert hint["message"]["params"] == {"t": "месяц", "o": "дерево", "branch": "B0.cochran", "also": "G1.glmm", "variant": "binary"}


def test_plots_and_runner() -> None:
    res = run_method(_table(tasting_answers()), "cochran_q", COLUMNS, {}, module="core.stats.cochran", kind="by_table").to_dict()
    plot = summary_plots("cochran_q", res)["cochran"]
    assert np.shape(plot["values"]) == (24, 3) and len(plot["shares"]) == len(plot["letters"]) == 3
