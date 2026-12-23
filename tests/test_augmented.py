"""Augmented RCBD (core/stats/augmented.py): МНК — statsmodels, SED — формулы Федерера, Даннетт —
Монте-Карло и обычный Даннетт, REML — прямая максимизация правдоподобия, карта — сигнал B1.11."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy import optimize

from core.runner import run_method
from core.stats import augmented as aug
from core.stats.multcomp import dunnett_cdf
from core.stats.plotsummary import summary_plots
from core.validation.parser import parse_file
from core.validation.recognize import recognize
from tests.augmented_data import augmented_columns

COLS = {"value": "урожай", "group": "сорт", "block": "блок"}


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return pd.DataFrame(augmented_columns())


def _run(df: pd.DataFrame, **kw) -> dict:
    return aug.augmented_rcbd(df["урожай"].tolist(), df["сорт"].tolist(), df["блок"].tolist(), **kw).to_dict()


@pytest.fixture(scope="module")
def result(data) -> dict:
    return _run(data)


def _codes(res: dict) -> list[str]:
    return [w["code"] for w in res["warnings"]]


def _table(df: pd.DataFrame):
    text = "\t".join(df.columns) + "\n" + "\n".join("\t".join(map(str, r)) for r in df.itertuples(index=False)) + "\n"
    return parse_file(text.encode())


def test_anova_matches_ols(data, result) -> None:
    def rss(formula: str, frame: pd.DataFrame = data) -> float:
        return smf.ols(formula, data=frame).fit().ssr

    merged = data.assign(new=data["сорт"].where(data["сорт"].str.startswith("St"), "new"),
                         chk=data["сорт"].where(data["сорт"].str.startswith("N"), "check"))
    rows = {r["term"]: r for r in result["parameters"]["anova_table"]}
    full = rss("урожай ~ блок + сорт")
    assert rows["Residual"]["ss"] == pytest.approx(full) and rows["Residual"]["df"] == 12
    assert rows["Genotypes (adjusted for blocks)"]["ss"] == pytest.approx(rss("урожай ~ блок") - full)
    assert rows["New entries"]["ss"] == pytest.approx(rss("урожай ~ блок + new", merged) - full)
    assert rows["Checks"]["ss"] == pytest.approx(rss("урожай ~ блок + chk", merged) - full)
    assert [rows[t]["df"] for t in ("Blocks", "Checks", "New entries", "New entries vs checks")] == [4, 3, 24, 1]


def test_adjusted_mean_is_value_minus_block_deviation_of_checks(data, result) -> None:
    checks = data[data["сорт"].str.startswith("St")]
    dev = checks.groupby("блок")["урожай"].mean() - checks["урожай"].mean()
    for r in result["parameters"]["new_entries"]:
        assert r["mean"] == pytest.approx(r["raw_mean"] - dev[r["block"]])
    assert result["parameters"]["checks"] == ["St1", "St2", "St3", "St4"]


def test_sed_kinds_follow_federer(result) -> None:
    """s²·2/b; 2s²; 2s²(1 + 1/c); s²(1 + 1/b + 1/c − 1/(bc)) при c = 4 и b = 5."""
    s2, c, b = result["statistics"]["ms_resid"], 4, 5
    want = {"check_check": 2 / b, "new_same": 2, "new_diff": 2 * (1 + 1 / c), "new_check": 1 + 1 / b + 1 / c - 1 / (b * c)}
    got = {r["kind"]: r["sed"] for r in result["parameters"]["augmented_sed"]}
    assert got == pytest.approx({k: np.sqrt(s2 * v) for k, v in want.items()})


@pytest.mark.parametrize("two_sided", [True, False])
def test_dunnett_probability_matches_monte_carlo(data, two_sided: bool) -> None:
    frame = aug._frame(data["урожай"], data["сорт"], data["блок"]).drop(index=[5, 6, 15])  # блоки неравны
    fit = aug._fixed_fit(frame, *aug.split_entries(frame))
    n, c = len(fit["new"]), len(fit["checks"])
    rows = np.hstack([np.zeros((n, c)), np.eye(n)])
    rows[:, 1] = -1
    cov = rows @ fit["unit_cov"] @ rows.T
    rng, size = np.random.default_rng(3), 200_000
    t = rng.standard_normal((size, n)) @ np.linalg.cholesky(cov).T / np.sqrt(np.diag(cov))
    t /= np.sqrt(rng.chisquare(fit["df"], size) / fit["df"])[:, None]
    cdf = aug.max_t_cdf(fit, 1, two_sided)
    for q in (2.0, 3.0, 4.0):
        assert cdf(q) == pytest.approx(np.mean((np.abs(t) if two_sided else t).max(axis=1) <= q), abs=0.004)


def test_dunnett_quadrature_reduces_to_classic(data) -> None:
    """Все новые в одном блоке: разности коррелируют одинаково — обычный Даннетт с n₀/n = 1/(d² − 1)."""
    keep = data["сорт"].str.startswith("St") | (data["блок"] == "B1")
    frame = aug._frame(*(data.loc[keep, c].tolist() for c in ("урожай", "сорт", "блок")))
    fit = aug._fixed_fit(frame, *aug.split_entries(frame))
    shared = 1 / 5 + 1 / 4 - 1 / 20
    for q in (1.5, 2.5, 3.5):
        assert aug.max_t_cdf(fit, 0, True)(q) == pytest.approx(dunnett_cdf(q, np.full(5, shared), 12), abs=1e-9)


def test_dunnett_rows(result) -> None:
    par = result["parameters"]
    assert par["control"] == "St2" and "augmented_control_default" in _codes(result) and len(par["comparisons"]) == 25
    means = {r["level"]: r["mean"] for r in par["check_means"] + par["new_entries"]}
    for r in par["comparisons"]:
        assert r["mean_diff"] == pytest.approx(means[r["group2"]] - means["St2"])  # знак — group2 − group1
        assert (r["p_adjusted"] < 0.05) == (r["ci_lower"] > 0 or r["ci_upper"] < 0)
        assert r["p_adjusted"] >= r["p_unadjusted"] - 1e-9


def test_one_sided_and_chosen_control(data, result) -> None:
    res = _run(data, control="st1", alternative="greater")
    par = res["parameters"]
    assert par["control"] == "St1" and "augmented_control_default" not in _codes(res)
    assert all(r["ci_upper"] is None for r in par["comparisons"])
    assert par["critical"] < result["parameters"]["critical"]
    with pytest.raises(ValueError, match="не найден"):
        _run(data, control="N01")


def test_reml_maximizes_the_likelihood(data, result) -> None:
    """σ²g и σ²e — максимум REML-правдоподобия, найденный независимо (Nelder–Mead)."""
    y = data["урожай"].to_numpy(float)
    new = data["сорт"].str.startswith("N").to_numpy()
    group = data["сорт"].where(~new, "new")
    x = np.column_stack([np.ones(len(y)), pd.get_dummies(data["блок"], drop_first=True).to_numpy(float),
                         pd.get_dummies(group).drop(columns="new").to_numpy(float)])

    def minus_loglik(log_theta: np.ndarray) -> float:
        v = np.exp(log_theta[0]) * new + np.exp(log_theta[1])  # новый сорт — одна делянка: V диагональна
        xvx = x.T @ (x / v[:, None])
        resid = y - x @ np.linalg.solve(xvx, x.T @ (y / v))
        return 0.5 * (np.log(v).sum() + np.linalg.slogdet(xvx)[1] + np.sum(resid ** 2 / v))

    best = np.exp(optimize.minimize(minus_loglik, [1.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12}).x)
    assert result["statistics"]["sigma2_g"] == pytest.approx(best[0], rel=1e-4)
    assert result["statistics"]["sigma2_e"] == pytest.approx(best[1], rel=1e-4)


def test_blups_are_shrunk_and_ranked(result) -> None:
    rows, mu = result["parameters"]["new_entries"], result["statistics"]["mean_new"]
    assert [r["rank"] for r in rows] == list(range(1, 26))
    assert all(a["blup"] >= b["blup"] for a, b in zip(rows, rows[1:]))
    assert np.std([r["blup"] for r in rows]) < np.std([r["mean"] for r in rows])
    assert np.mean([r["blup"] for r in rows]) == pytest.approx(mu, abs=0.05)
    assert 0 < result["statistics"]["h2_cullis"] < 1


def test_no_genetic_variance_ranks_by_adjusted_mean(data) -> None:
    df = data.copy()
    dev = df[df["сорт"].str.startswith("St")].groupby("блок")["урожай"].mean()
    new = df["сорт"].str.startswith("N")
    df.loc[new, "урожай"] = df.loc[new, "блок"].map(dev) + np.tile([0.1, -0.1, 0.0, 0.05, -0.05], 5)
    res = _run(df)
    assert "augmented_no_variance" in _codes(res) and "h2_cullis" not in res["statistics"]
    means = [r["mean"] for r in res["parameters"]["new_entries"]]
    assert means == sorted(means, reverse=True)


def test_checks_twice_per_block(data) -> None:
    """Стандарт дважды в каждом блоке — тоже стандарт; ошибка получает больше df."""
    extra = data[data["сорт"].str.startswith("St")].assign(урожай=lambda d: d["урожай"] + 0.3)
    res = _run(pd.concat([data, extra], ignore_index=True))
    assert res["statistics"]["df_resid"] == 32 and not [w for w in res["warnings"] if w["severity"] == "error"]


@pytest.mark.parametrize(("case", "code"), [
    ("one_check", "augmented_few_checks"), ("no_new", "augmented_no_new"),
    ("lost_check_plot", "augmented_partial"), ("uneven", "augmented_unequal_checks")])
def test_refusals(data, case: str, code: str) -> None:
    df = {"one_check": data[~data["сорт"].isin(["St2", "St3", "St4"])], "no_new": data[data["сорт"].str.startswith("St")],
          "lost_check_plot": data.drop(index=[0]), "uneven": pd.concat([data, data.iloc[[0]]])}[case]
    res = _run(df)
    assert code in _codes(res) and "anova_table" not in res["parameters"]


def test_few_error_df_is_reported(data) -> None:
    assert "augmented_few_df" in _codes(_run(data[~data["сорт"].isin(["St3", "St4"])]))


def test_runner_plot_and_map_signal(data) -> None:
    table = _table(data)
    res = run_method(table, "augmented_rcbd", COLS, {}, module="core.stats.augmented", kind="structured").to_dict()
    assert len(summary_plots("augmented_rcbd", res)["differences"]["items"]) == 25
    ids = [f["id"] for f in recognize(table, COLS)["fired"]]
    assert "B1.11" in ids and not {"B1.7", "B1.10", "B1.4", "B1.2"} & set(ids)


def test_rcbd_with_lost_plots_is_not_augmented() -> None:
    """Два блока и пара пропавших делянок: варианты с одной делянкой есть, но это не augmented."""
    rows = [(b, f"T{i}", 10 + i + 3 * b) for b in (1, 2) for i in range(8)]
    df = pd.DataFrame([r for r in rows if r[:2] not in ((1, "T0"), (2, "T5"))], columns=["блок", "сорт", "урожай"])
    ids = [f["id"] for f in recognize(_table(df), COLS)["fired"]]
    assert "B1.7" in ids and "B1.11" not in ids
