"""Регрессия с пределом обнаружения: чтение «<0.05», правдоподобие против прямой оптимизации, особые случаи."""

import numpy as np
import pytest
from scipy import optimize, stats

from core.runner import run_method
from core.stats.censored_data import _flag_level
from core.stats.plotsummary import summary_plots
from core.stats.tobit import censored_regression, fit_tobit
from core.validation.parser import parse_file
from core.validation.recognize import recognize
from core.validation.types import below_limit
from tests.censored_example import residue_columns

RESIDUES = {"value": "остаток", "group": "срок"}


def _table(columns: dict[str, list], decimal: str = "."):
    rows = zip(*[[str(v) for v in col] for col in columns.values()])
    raw = "\n".join(";".join(r) for r in [columns, *rows]) + "\n"
    return parse_file(raw.encode(), delimiter=";", decimal=decimal, has_header=True)


def _run(columns: dict[str, list], value: str = "y", **kw) -> dict:
    return censored_regression(_table(columns), value, **kw).to_dict()


def _codes(res: dict) -> list[str]:
    return [w["code"] for w in res["warnings"]]


def _sample(n: int = 70, seed: int = 3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.column_stack([np.ones(n), rng.normal(50, 9, n), rng.integers(0, 2, n)])
    y = x @ [1.0, 0.04, -1.2] + rng.normal(0, 0.9, n)
    limit = np.where(rng.random(n) < 0.5, 1.6, 2.1)
    return np.maximum(y, limit), y < limit, x


def test_maximum_and_errors_match_direct_optimization() -> None:
    y, below, x = _sample()

    def loss(q: np.ndarray) -> float:
        z = (y - x @ q[:3]) / np.exp(q[3])
        return -np.where(below, stats.norm.logcdf(z), stats.norm.logpdf(z) - q[3]).sum()

    fit = fit_tobit(y, below, x)
    at = np.append(fit["beta"], np.log(fit["sigma"]))
    assert fit["converged"] and fit["loglik"] == pytest.approx(-loss(at))
    best = optimize.minimize(loss, at + 0.05, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 9000, "maxfev": 9000})
    assert -best.fun <= fit["loglik"] + 1e-9 and best.x == pytest.approx(at, abs=1e-3)
    step = np.array([1e-3, 2e-5, 1e-3, 1e-3])
    hess = np.empty((4, 4))
    for i in range(4):
        for j in range(4):
            a, b = np.eye(4)[i] * step, np.eye(4)[j] * step
            hess[i, j] = (loss(at + a + b) - loss(at + a - b) - loss(at - a + b) + loss(at - a - b)) / (4 * step[i] * step[j])
    assert np.sqrt(np.diag(fit["cov"])) == pytest.approx(np.sqrt(np.diag(np.linalg.inv(hess))), rel=1e-3)


def test_without_censoring_it_is_ordinary_regression() -> None:
    """Ничего не цензурировано: средние групп — обычные, σ — корень из SSE / n."""
    rng = np.random.default_rng(1)
    g, y = np.repeat(["a", "b", "c"], 12), rng.normal(10, 2, 36).round(3)
    res = _run({"g": g.tolist(), "y": y.tolist()}, group="g", distribution="normal")
    means = [y[g == k].mean() for k in "abc"]
    assert [r["estimate"] for r in res["parameters"]["groups"]] == pytest.approx(means)
    sse = sum(((y[g == k] - m) ** 2).sum() for k, m in zip("abc", means))
    assert res["statistics"]["sigma"] == pytest.approx(np.sqrt(sse / 36))
    assert res["statistics"]["chi2"] == pytest.approx(36 * np.log(((y - y.mean()) ** 2).sum() / sse))
    assert "censored_none" in _codes(res)


def test_loglik_is_the_density_of_the_measurement() -> None:
    """Логнормальная модель: log L — плотность самого y (с якобианом), как в survreg."""
    y = [1.2, 3.4, 0.8, 2.2, 5.1, 1.9, 0.7, 2.8]
    res = _run({"y": y})
    ref = stats.lognorm.logpdf(y, s=np.std(np.log(y)), scale=np.exp(np.mean(np.log(y)))).sum()
    assert res["statistics"]["loglik"] == pytest.approx(ref) and res["p_value"] is None


def test_group_ratios_agree_with_group_means() -> None:
    res = censored_regression(_table(residue_columns()), **RESIDUES).to_dict()
    par = res["parameters"]
    mean = {g["group"]: g["estimate"] for g in par["groups"]}
    assert list(mean) == ["3 дня", "7 дней", "14 дней"] and [g["below"] for g in par["groups"]] == [0, 2, 10]
    for r in par["pairwise"]:
        assert r["estimate"] == pytest.approx(mean[r["group2"]] / mean[r["group1"]])
        assert r["ci_lower"] < r["estimate"] < r["ci_upper"] and r["p_adjusted"] >= r["p"]
    assert res["n"] == 42 and res["statistics"]["n_below"] == 12 and res["statistics"]["df"] == 2


def test_simulated_means_are_recovered_where_substitution_fails() -> None:
    rng = np.random.default_rng(12)
    y = np.exp(rng.normal(np.log(0.05), 0.8, 4000))
    cells = [f"{v:.5f}" if v >= 0.05 else "<0.05" for v in y]
    res = _run({"y": cells})
    assert res["parameters"]["groups"][0]["estimate"] == pytest.approx(0.05, rel=0.04)
    assert res["statistics"]["sigma"] == pytest.approx(0.8, rel=0.05)


def test_three_ways_to_mark_a_limit_agree() -> None:
    cells = residue_columns()
    plain = [c.lstrip("<") for c in cells["остаток"]]
    marks = [int(c.startswith("<")) for c in cells["остаток"]]
    base = censored_regression(_table(cells), **RESIDUES).to_dict()["statistics"]
    flagged = _table(cells | {"остаток": plain, "<LOD": marks})
    by_flag = censored_regression(flagged, **RESIDUES, below="<LOD").to_dict()
    assert by_flag["statistics"] == pytest.approx(base) and "censored_flag_value" in _codes(by_flag)
    zeros = [0 if m else v for v, m in zip(plain, marks)]
    for column in (zeros, ["ND" if m else v for v, m in zip(plain, marks)]):
        by_number = censored_regression(_table(cells | {"остаток": column}), **RESIDUES, lod="0,05").to_dict()
        assert by_number["statistics"]["sigma"] == pytest.approx(base["sigma"], rel=1e-9)


def test_decimal_comma_and_own_limits() -> None:
    cells = ["1,5", "<0,5", "2,5", "≤ 0,2", "0,9", "3,1", "< 1", "1,1"]
    res = censored_regression(_table({"y": cells}, ","), "y").to_dict()
    assert next(w for w in res["warnings"] if w["code"] == "censored_counts")["params"] == {"k": 3, "n": 8, "limits": "0.2, 0.5, 1"}
    assert [below_limit(c, ",") for c in ("<0,5", "0,5", "<LOD", "<= 2")] == [0.5, None, None, 2.0]


@pytest.mark.parametrize(("levels", "column", "expected"), [
    (["0", "1"], "ниже предела", "1"), (["0", "1"], "detected", "0"), (["<"], "знак", "<"), (["<", "="], "qualifier", "<"),
    (["да", "нет"], "обнаружено", "нет"), (["да", "нет"], "ниже", "да"), (["a", "b"], "код", None), (["1", "2", "3"], "код", None)])
def test_flag_column_is_read_only_when_clear(levels: list[str], column: str, expected: str | None) -> None:
    assert _flag_level(levels, column, "") == expected


def test_group_entirely_below_the_limit_has_no_mean() -> None:
    cells = [1.2, 0.9, 2.1, 1.7, 3.0, 1.1] + ["<0.5"] * 6 + [4.2, 2.6, 5.5, "<0.5", 3.9, 6.1]
    res = _run({"y": cells, "g": ["a"] * 6 + ["b"] * 6 + ["c"] * 6}, group="g")
    par = res["parameters"]
    assert par["groups"][1]["estimate"] is None and "censored_all_below" in _codes(res)
    assert [r.get("direction") for r in par["pairwise"]] == ["down", None, "up"]
    assert res["p_value"] < 1e-3 and res["statistics"]["df"] == 2


def test_blocks_covariates_and_control() -> None:
    rng = np.random.default_rng(6)
    n = 60
    g, b, x = np.tile(["контроль", "А", "Б"], 20), np.repeat([f"r{i}" for i in range(4)], 15), rng.normal(10, 2, n).round(2)
    log = 0.6 * (g == "Б") + 0.1 * x + np.repeat(rng.normal(0, 0.4, 4), 15) + rng.normal(0, 0.5, n)
    cells = [f"{v:.3f}" if v > 1.8 else "<1.8" for v in np.exp(log)]
    res = _run({"y": cells, "g": g.tolist(), "b": b.tolist(), "x": x.tolist()}, group="g", block="b", covariates="x", control="контроль")
    par = res["parameters"]
    assert [(r["group1"], r["group2"]) for r in par["pairwise"]] == [("контроль", "А"), ("контроль", "Б")]
    assert [t["term"] for t in par["term_tests"]] == ["g", "x"] and res["statistics"]["df"] == 3
    assert par["effects"][0]["estimate"] == pytest.approx(np.exp(0.1), rel=0.1) and "equal_spread" not in par


def test_unequal_spread_is_noted() -> None:
    rng = np.random.default_rng(2)
    y = np.exp(np.concatenate([rng.normal(1, 0.2, 40), rng.normal(1, 1.2, 40)])).round(4)
    res = _run({"y": y.tolist(), "g": ["a"] * 40 + ["b"] * 40}, group="g")
    assert "censored_unequal_spread" in _codes(res)
    assert [s["sigma"] for s in res["parameters"]["equal_spread"]["sigmas"]] == pytest.approx([0.2, 1.2], rel=0.25)


@pytest.mark.parametrize(("cells", "kw", "code"), [
    (["ND", 1, 2, 3], {}, "censored_no_limit"), (["<1", "<1", 2, 2], {}, "censored_too_few"),
    ([0, 1, 2, 3], {}, "censored_nonpositive"), (["<1", 2, 3, 4], {"group": "one"}, "censored_one_group"),
    (["<1", 2, 3, 4], {"covariates": "one_x"}, "cox_constant"), (["<1", 2, 3, 4], {"group": "each"}, "censored_too_many_terms"),
    (["<1", 2, 3, 4], {"below": "odd"}, "censored_flag_unknown")])
def test_refusals(cells: list, kw: dict, code: str) -> None:
    res = _run({"y": cells, "one": ["a"] * 4, "one_x": [5] * 4, "each": list("abcd"), "odd": list("pqrs")}, **kw)
    assert code in _codes(res) and res["p_value"] is None and "groups" not in res["parameters"]


def test_unreadable_cells_are_listed_and_cells_below_are_not_missing() -> None:
    table = _table({"y": ["<0.5", "1.2", "3.l", "", *[str(1 + i / 7) for i in range(30)]], "n": list(range(34))})
    res = run_method(table, "censored_regression", {"value": "y"}, {}, module="core.stats.tobit", kind="by_table").to_dict()
    notes = {w["code"]: w["params"] for w in res["warnings"]}
    assert notes["censored_unread"] == {"n": 1, "examples": "3.l"} and notes["censored_dropped"] == {"n": 2}
    assert res["n"] == 32 and "missing_dropped" not in notes


def test_plots_and_qq_positions() -> None:
    res = censored_regression(_table(residue_columns()), **RESIDUES).to_dict()
    plots = summary_plots("censored_regression", res)
    last = plots["censored"]["groups"][-1]
    assert (len(last["seen"]), last["limits"]) == (4, [0.05] * 10) and plots["censored"]["log"]
    assert plots["qq"]["theoretical_quantiles"] == sorted(plots["qq"]["theoretical_quantiles"])
    full = _run({"y": [1, 2, 4, 8, 16, 33]})["parameters"]["residual_qq"]  # без цензуры — позиции (i − 0.5)/n
    assert full["theoretical"] == pytest.approx(stats.norm.ppf((np.arange(1, 7) - 0.5) / 6).tolist())


def test_map_and_file_check_name_the_cells() -> None:
    table = _table(residue_columns())
    fired = {f["id"]: f for f in recognize(table, {})["fired"]}
    assert fired["R2.17"]["message"]["params"] == {"c": "остаток", "x": "<0.05", "n": 12}
    assert "R2.5" not in fired  # «<0.05» — не метки
    assert {f["id"] for f in recognize(table, RESIDUES)["fired"]} == {"R2.17"}  # нормальность и разброс — не по обнаруженным
    issue = {i["code"]: i for i in table.profiles[1].issues}["censored_cells"]
    assert issue["params"] == {"n": 12, "example": "<0.05"}
    assert "R2.17" not in {f["id"] for f in recognize(_table({"y": [1.5, 2, 3], "g": ["a", "b", "< b"]}), {"value": "y"})["fired"]}
