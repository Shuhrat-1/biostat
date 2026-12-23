"""Решётки и альфа-планы (core/stats/alpha_lattice.py).

Внутриблочный ANOVA сверяется с anova_lm (последовательные SS), REML — с statsmodels MixedLM
(reml=True), средние — с BLUE вариантов; эффективность против RCBD — с остатком y ~ повт. + вариант.
"""

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from core.runner import run_method
from core.stats.alpha_lattice import alpha_lattice_anova
from core.stats.plotsummary import summary_plots
from core.validation.parser import parse_file
from core.validation.recognize import recognize
from tests.lattice_data import lattice_columns

COLS = {"value": "урожай", "group": "сорт", "block": "блок", "stratum_1": "повторность"}


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return pd.DataFrame(lattice_columns())


@pytest.fixture(scope="module")
def result(data) -> dict:
    return alpha_lattice_anova(data["урожай"].tolist(), data["сорт"].tolist(), data["блок"].tolist(),
                               data["повторность"].tolist()).to_dict()


def test_intra_block_anova_is_sequential_ols(data, result) -> None:
    """SS — разности RSS вложенных моделей (anova_lm при вложенных блоках неверно считает df)."""
    def rss(formula: str) -> float:
        return smf.ols(formula, data=data).fit().ssr

    rows = {r["term"]: r for r in result["parameters"]["anova_table"]}
    rep, blk, full = (rss(f) for f in ("урожай ~ C(повторность)", "урожай ~ C(повторность) + C(блок)",
                                       "урожай ~ C(повторность) + C(блок) + C(сорт)"))
    total = float(((data["урожай"] - data["урожай"].mean()) ** 2).sum())
    assert rows["Replicate"]["ss"] == pytest.approx(total - rep)
    assert rows["Blocks within replicates"]["ss"] == pytest.approx(rep - blk)
    assert rows["Treatment (adjusted for blocks)"]["ss"] == pytest.approx(blk - full)
    assert rows["Residual"]["ss"] == pytest.approx(full)
    assert rows["Treatment (adjusted for blocks)"]["F"] == pytest.approx((blk - full) / 15 / (full / 21))
    assert [rows[t]["df"] for t in ("Replicate", "Blocks within replicates", "Treatment (adjusted for blocks)",
                                    "Residual")] == [2, 9, 15, 21]


def test_reml_matches_statsmodels_mixedlm(data, result) -> None:
    fit = smf.mixedlm("урожай ~ C(повторность) + C(сорт)", data, groups=data["блок"]).fit(reml=True, method="lbfgs")
    st = result["statistics"]
    assert st["sigma2"] == pytest.approx(fit.scale, rel=1e-4)
    assert st["sigma2_block"] == pytest.approx(float(fit.cov_re.iloc[0, 0]), rel=1e-3)
    means = {m["level"]: m["mean"] for m in result["parameters"]["means"]}
    fe = fit.fe_params
    base = fe["Intercept"] + (fe["C(повторность)[T.R2]"] + fe["C(повторность)[T.R3]"]) / 3
    assert means["S01"] == pytest.approx(base, rel=1e-5)
    assert means["S08"] == pytest.approx(base + fe["C(сорт)[T.S08]"], rel=1e-5)


def test_sed_lsd_and_tukey_letters(result) -> None:
    par = result["parameters"]
    sed = np.array([c["sed"] for c in par["comparisons"]])
    assert len(sed) == 16 * 15 / 2 and par["sed_mean"] == pytest.approx(np.sqrt(np.mean(sed ** 2)))
    assert par["sed_min"] <= par["sed_mean"] <= par["sed_max"]
    letters = par["letters"]
    top = max(par["means"], key=lambda m: m["mean"])["level"]
    assert set(letters) == {m["level"] for m in par["means"]} and letters[top].startswith("a")
    assert all(c["ci_lower"] < c["mean_diff"] < c["ci_upper"] for c in par["comparisons"])


def test_difference_is_group2_minus_group1(result) -> None:
    """Интерфейс и график подписывают пару «group2 − group1»: знак разности — такой же."""
    means = {m["level"]: m["mean"] for m in result["parameters"]["means"]}
    for c in result["parameters"]["comparisons"]:
        assert c["mean_diff"] == pytest.approx(means[c["group2"]] - means[c["group1"]])


def test_efficiency_relative_to_rcbd(data, result) -> None:
    rcbd = smf.ols("урожай ~ C(повторность) + C(сорт)", data=data).fit()
    sed2_rcbd = 2 * rcbd.mse_resid / 3
    eff = result["parameters"]["efficiency"]
    assert eff["sed_rcbd"] == pytest.approx(np.sqrt(sed2_rcbd))
    assert eff["vs_rcbd"] == pytest.approx(sed2_rcbd / result["parameters"]["sed_mean"] ** 2) and eff["vs_rcbd"] > 1


def test_scott_knott_letters_and_plot(data) -> None:
    res = alpha_lattice_anova(data["урожай"].tolist(), data["сорт"].tolist(), data["блок"].tolist(),
                              data["повторность"].tolist(), letters="scott_knott").to_dict()
    par = res["parameters"]
    assert par["letters_kind"] == "scott_knott" and par["sk_steps"]
    assert all(len(v) == 1 for v in par["letters"].values())
    plot = summary_plots("alpha_lattice_anova", res)["means_ci"]
    assert plot["letters"] == par["letters"] and plot.get("letters_kind") == "scott_knott"


def test_runner_and_map_signal(data) -> None:
    text = "\t".join(data.columns) + "\n" + "\n".join("\t".join(map(str, r)) for r in data.itertuples(index=False))
    table = parse_file((text + "\n").encode())
    res = run_method(table, "alpha_lattice_anova", COLS, {}, module="core.stats.alpha_lattice",
                     kind="structured").to_dict()
    assert res["statistics"]["efficiency_vs_rcbd"] > 1
    fired = recognize(table, {"value": "урожай", "group": "сорт", "block": "блок"})
    ids = [s["id"] if isinstance(s, dict) else s.id for s in (fired["fired"] if isinstance(fired, dict) else fired.fired)]
    assert "B1.10" in ids and "B1.7" not in ids and "B1.4" not in ids


def test_without_replicate_column_no_efficiency(data) -> None:
    res = alpha_lattice_anova(data["урожай"].tolist(), data["сорт"].tolist(), data["блок"].tolist()).to_dict()
    assert "efficiency" not in res["parameters"] and res["statistics"]["sigma2_block"] > 0


@pytest.mark.parametrize(("change", "code"), [
    ("complete", "alpha_complete_blocks"), ("repeat", "alpha_repeat_in_block")])
def test_refusals(data, change: str, code: str) -> None:
    df = data.copy()
    if change == "complete":
        df["блок"] = df["повторность"]
    else:
        df["блок"] = df["блок"].str[2:]  # метки B1…B4 повторяются в повторностях, колонки повторностей нет
    res = alpha_lattice_anova(df["урожай"].tolist(), df["сорт"].tolist(), df["блок"].tolist()).to_dict()
    assert code in [w["code"] for w in res["warnings"]]


def test_replicate_in_stratum_slot_is_not_a_mixed_model_hint(data) -> None:
    """Повторность в слоте stratum_1 формы метода — не «случайная группировка» B1.9: блоки уже случайные."""
    text = "\t".join(data.columns) + "\n" + "\n".join("\t".join(map(str, r)) for r in data.itertuples(index=False))
    out = recognize(parse_file((text + "\n").encode()), {"value": "урожай", "group": "сорт", "block": "блок",
                                                         "stratum_1": "повторность"})
    ids = [f["id"] for f in out["fired"]]
    assert "B1.10" in ids and "B1.9" not in ids


@pytest.mark.parametrize(("case", "f", "df", "sed12", "sed_mean"), [
    ("full", 11.886, 22.2057, 0.8907249, 0.9076309),
    ("norep", 12.075, 21.27039, 0.8925222, 0.9099959),
    ("missing", 12.101, 20.03966, 0.8051737, 0.8552609)])
def test_kenward_roger_matches_r(data, case: str, f: float, df: float, sed12: float, sed_mean: float) -> None:
    """F и df — lmerTest (ddf = "Kenward-Roger"), SED — emmeans: числа из r-check16 (21.12.2026)."""
    d = data.drop(index=[5, 6]) if case == "missing" else data
    rep = None if case == "norep" else d["повторность"].tolist()
    res = alpha_lattice_anova(d["урожай"].tolist(), d["сорт"].tolist(), d["блок"].tolist(), rep).to_dict()
    st, par = res["statistics"], res["parameters"]
    assert st["F_reml"] == pytest.approx(f, abs=6e-4) and st["df_reml"] == pytest.approx(df, rel=1e-5)
    assert par["comparisons"][0]["sed"] == pytest.approx(sed12, rel=1e-6)
    assert par["sed_mean"] == pytest.approx(sed_mean, rel=1e-6)


def test_no_block_variance_stays_finite(data) -> None:
    """Блоки без собственного разброса: оценка σ²блока ≤ 0 — предупреждение, числа конечны."""
    noise = pd.Series(np.random.default_rng(1).normal(50, 1, len(data)))
    y = noise - 0.9 * (noise.groupby(data["блок"]).transform("mean") - 50)  # блоки ровнее случайного
    res = alpha_lattice_anova(y.tolist(), data["сорт"].tolist(), data["блок"].tolist(),
                              data["повторность"].tolist()).to_dict()
    assert "alpha_no_block_variance" in [w["code"] for w in res["warnings"]]
    par = res["parameters"]
    assert np.isfinite([par["reml"]["F"], par["reml"]["df2"], par["sed_mean"]]).all() and par["sed_min"] > 0
    # как обещает предупреждение — анализ без блоков: до 23.12.2026 σ²блока < 0 завышала SED на 9–10 %
    assert par["reml"]["sigma2_block"] == 0 and par["efficiency"]["vs_rcbd"] == pytest.approx(1)
    assert par["sed_mean"] == pytest.approx(par["efficiency"]["sed_rcbd"])
    n, reps, lines = len(data), data["повторность"].nunique(), data["сорт"].nunique()
    assert par["reml"]["df2"] == pytest.approx(n - reps - lines + 1)
