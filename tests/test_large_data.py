"""Большие файлы и сотни групп: память и время, те же числа, что у прямого счёта."""

from __future__ import annotations

import builtins
import time

import numpy as np
import pytest

from core.runner import run_method
from core.stats import cld, hodges_lehmann, lowess
from core.stats.augmented import _upper_tails
from core.stats.kendall import kendall_correlation
from core.stats.lda import _loo
from core.stats.reml import _inverse_pd, _projection, reml_fit
from core.stats.serial import _dw_normal
from core.validation.parser import parse_file
from core.validation.recognizers_computed import _affordable
from tests import bridge_runner

RNG = np.random.default_rng(7)


# --- Память и время ------------------------------------------------------------------


@pytest.mark.parametrize("method", ["simple_linear_regression", "multiple_regression", "one_sample_wilcoxon",
                                    "mann_whitney", "wilcoxon", "kendall_correlation", "manova", "discriminant_analysis"])
def test_ten_thousand_rows_are_not_a_problem(method: str) -> None:
    """Графики регрессии ждали loess полминуты, остальные строили матрицу всех пар строк (гигабайты)."""
    import bench_methods

    cols = bridge_runner.table(method, 10_008)
    started = time.perf_counter()
    assert bridge_runner.errors(bridge_runner.run(method, cols)) == []
    bench_methods.exec_plots(method, bridge_runner.CASES[method][1])
    assert time.perf_counter() - started < 20
    builtins.__biostat_table = builtins.__biostat_last = None


def _table(levels: int, copies: int = 2):
    rows = [f"{RNG.normal():.3f};n{i % levels}" for i in range(levels * copies)]
    return parse_file(("y;code\n" + "\n".join(rows) + "\n").encode())


def test_a_column_of_numbers_instead_of_groups_is_refused_at_once() -> None:
    """2500 «групп» — три миллиона пар: сайт считал бы часами. Отказ называет колонку."""
    roles = {"value": "y", "group": "code"}
    started = time.perf_counter()
    res = run_method(_table(2500), "tukey_hsd", roles, {}, "core.stats.anova", "many_groups")
    assert time.perf_counter() - started < 2
    warning = next(w for w in res.warnings if w.code == "too_many_levels")
    assert warning.params == {"column": "code", "levels": 2500, "max": 300}
    fine = run_method(_table(40, 4), "tukey_hsd", roles, {}, "core.stats.anova", "many_groups")
    assert "too_many_levels" not in {w.code for w in fine.warnings}


def test_a_long_list_of_groups_does_not_fill_the_page() -> None:
    with pytest.raises(ValueError, match="найдено 2500") as caught:
        run_method(_table(2500), "two_sample_t", {"value": "y", "group": "code"}, {}, "core.stats.hypothesis", "two_groups")
    assert len(str(caught.value)) < 310


def test_the_map_does_not_fit_thousands_of_blocks() -> None:
    """Карта подгоняла модель при каждом выборе колонки: 5000 блоков — больше минуты."""
    ids = [f"b{i // 4}" for i in range(20_000)]
    assert not _affordable(len(ids), [ids]) and _affordable(240, [ids[:240], ["a", "b"] * 120])


# --- Те же числа -----------------------------------------------------------------------


@pytest.mark.parametrize("digits", [0, 1, 6])
def test_order_statistics_of_pairs_do_not_need_all_pairs(digits: int, monkeypatch: pytest.MonkeyPatch) -> None:
    a, b = RNG.normal(size=60).round(digits), RNG.normal(0.4, 1, 45).round(digits)
    full = hodges_lehmann.hl_two_sample(a, b), hodges_lehmann.hl_one_sample(a)
    monkeypatch.setattr(hodges_lehmann, "_MAX_LISTED", 20)
    assert (hodges_lehmann.hl_two_sample(a, b), hodges_lehmann.hl_one_sample(a)) == full


def test_smoothing_with_a_step_follows_the_full_curve() -> None:
    from statsmodels.nonparametric.smoothers_lowess import lowess as full

    x = np.sort(RNG.uniform(0, 10, 3000))
    y = np.sin(x) + RNG.normal(0, 0.3, x.size)
    assert lowess.smooth(x, y, 0.3, 1)[:, 1] == pytest.approx(full(y, x, frac=0.3, it=1)[:, 1], abs=0.005)
    few = slice(None, None, 10)  # 300 точек — подгонка в каждой, как прежде
    assert np.array_equal(lowess.smooth(x[few], y[few], 0.5, 3), full(y[few], x[few], frac=0.5, it=3))


def test_reml_in_the_reduced_basis_is_the_same_model() -> None:
    """θ, оценки и правдоподобие — те же, что по матрице n × n; V⁻¹ отдаётся по строкам данных."""
    n, farm = 60, RNG.integers(0, 6, 60)
    x, z = np.column_stack([np.ones(n), np.arange(n) % 3 == 1, np.arange(n) % 3 == 2]).astype(float), np.eye(6)[farm]
    y = x @ [5.0, 1.0, -1.0] + z @ RNG.normal(0, 2, 6) + RNG.normal(size=n)
    fit = reml_fit(y, x, [z])
    v = fit["theta"][0] * z @ z.T + fit["theta"][1] * np.eye(n)
    phi, p = _projection(_inverse_pd(v), x)
    assert fit["converged"] and fit["v_inv"] == pytest.approx(np.linalg.inv(v), abs=1e-10)
    assert fit["beta"] == pytest.approx(phi @ x.T @ np.linalg.inv(v) @ y)
    loglik = -0.5 * (np.linalg.slogdet(v)[1] + np.linalg.slogdet(x.T @ np.linalg.inv(v) @ x)[1] + y @ p @ y)
    assert fit["loglik"] == pytest.approx(loglik)
    for part in (z @ z.T, np.eye(n)):  # производная REML по каждой компоненте — ноль
        assert np.trace(p @ part) == pytest.approx(y @ p @ part @ p @ y, rel=1e-6)


def test_leave_one_out_equals_refitting_without_each_row() -> None:
    g = np.repeat(["a", "b", "c"], [7, 9, 6])
    y = RNG.normal(size=(22, 2)) + np.repeat([[0, 0], [1.5, 0], [0, 1.5]], [7, 9, 6], axis=0)
    levels, counts = ["a", "b", "c"], np.zeros((3, 3), int)
    for i in range(22):
        keep = np.arange(22) != i
        means = np.array([y[keep & (g == lv)].mean(axis=0) for lv in levels])
        resid = y[keep] - means[[levels.index(v) for v in g[keep]]]
        gap = means - y[i]
        score = -0.5 * np.einsum("kj,jl,kl->k", gap, np.linalg.inv(resid.T @ resid / 18), gap) + np.log([7 / 22, 9 / 22, 6 / 22])
        counts[levels.index(g[i]), np.argmax(score)] += 1
    assert _loo(y, g, levels)["confusion"]["counts"] == counts.tolist()


def test_letters_give_up_early_when_the_alphabet_is_too_short(monkeypatch: pytest.MonkeyPatch) -> None:
    """300 средних: расщепление столбцов шло 40 с, хотя букв всё равно не хватает."""
    means = np.sort(RNG.normal(size=300))
    pairs = [(i, j) for i in range(300) for j in range(i + 1, 300) if means[j] - means[i] > 0.5]
    started = time.perf_counter()
    assert not cld._letters_suffice(300, pairs) and time.perf_counter() - started < 5
    monkeypatch.setattr(cld, "LETTERS", "abc")
    for _ in range(200):
        n = int(RNG.integers(2, 9))
        some = [(i, j) for i in range(n) for j in range(i + 1, n) if RNG.random() < 0.4]
        assert cld._letters_suffice(n, some) == (len(cld._insert_absorb(n, some)) <= 3)


def test_dunnett_tails_by_interpolation() -> None:
    from scipy import stats

    t = RNG.uniform(0, 9, 300)
    assert _upper_tails(lambda q: float(stats.t.cdf(q, 12) ** 40), t) == pytest.approx(1 - stats.t.cdf(t, 12) ** 40, abs=1e-9)


def test_durbin_watson_traces_without_the_full_matrix() -> None:
    from scipy import stats

    n = 80
    q = np.linalg.qr(np.column_stack([np.ones(n), RNG.normal(size=n)]))[0]
    pairs = np.array([i for i in range(1, n) if i != 40])  # два ряда
    d = np.zeros((pairs.size, n))
    d[np.arange(pairs.size), pairs], d[np.arange(pairs.size), pairs - 1] = 1, -1
    m = (np.eye(n) - q @ q.T) @ d.T @ d @ (np.eye(n) - q @ q.T)
    mean = np.trace(m) / (n - 2)
    var = 2 * (np.sum(m * m) - np.trace(m) ** 2 / (n - 2)) / ((n - 2) * n)
    assert _dw_normal(1.7, q, pairs) == pytest.approx(stats.norm.cdf((1.7 - mean) / np.sqrt(var)))


def test_kendall_keeps_its_p_above_the_exact_limit() -> None:
    from scipy import stats

    x = RNG.normal(size=150)
    y = x + RNG.normal(0, 3, 150)
    assert kendall_correlation(x, y).p_value == pytest.approx(stats.kendalltau(x, y, method="asymptotic").pvalue)
