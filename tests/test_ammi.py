"""AMMI: разложение взаимодействия, F Голлоба и F_R Корнелиуса, ASV и YSI, мост."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm

from core.stats.ammi import ammi_analysis

DATA = Path(__file__).parent / "data"


def _balanced(seed: int = 1, reps: int = 3, ge: float = 0.4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = [(f"g{i}", f"e{j}", f"r{k}", 10 + 0.5 * i + j + ge * (i - 2.5) * (j - 2) + rng.normal(0, 0.4))
            for i in range(6) for j in range(5) for k in range(reps)]
    return pd.DataFrame(rows, columns=["gen", "env", "rep", "y"])


def _run(df: pd.DataFrame, **kw):
    return ammi_analysis(df["y"].tolist(), df["gen"].tolist(), df["env"].tolist(), **kw)


@pytest.fixture(scope="module")
def wheat() -> pd.DataFrame:
    return pd.read_csv(DATA / "yan_winterwheat.csv").rename(columns={"yield": "y"})


def test_ipca_sum_to_interaction_ss_of_anova() -> None:
    df = _balanced()
    r = _run(df)
    ref = anova_lm(smf.ols("y ~ C(gen) * C(env)", df).fit(), typ=1)
    ss = sum(row["ss"] for row in r.parameters["ipca"])
    assert ss == pytest.approx(ref.loc["C(gen):C(env)", "sum_sq"])
    assert sum(row["pct"] for row in r.parameters["ipca"]) == pytest.approx(100)


def test_gollob_df_and_f_against_the_residual() -> None:
    """df_k = g + e − 1 − 2k (Gollob 1968); F_k = MS_k / MS остатка."""
    df = _balanced()
    r = _run(df)
    res = next(row for row in r.parameters["anova_table"] if row["term"] == "Residual")
    for k, row in enumerate(r.parameters["ipca"], start=1):
        assert row["df"] == 6 + 5 - 1 - 2 * k
        assert row["F"] == pytest.approx(row["ss"] / row["df"] / res["ms"])
        assert row["p"] == pytest.approx(stats.f.sf(row["F"], row["df"], res["df"]))


def test_cornelius_fr_tests_the_rest_after_k_components() -> None:
    """F_R после k компонент: (SS_GE − ΣSS_1..k) / ((g−1−k)(e−1−k)) / MS остатка."""
    df = _balanced()
    r = _run(df)
    ipca = r.parameters["ipca"]
    res = next(row for row in r.parameters["anova_table"] if row["term"] == "Residual")
    total = sum(row["ss"] for row in ipca)
    rest = total - ipca[0]["ss"]
    assert ipca[0]["df_R"] == (6 - 2) * (5 - 2)
    assert ipca[0]["F_R"] == pytest.approx(rest / 12 / res["ms"])
    assert r.statistics["n_ipca_cornelius"] == 1 and r.statistics["k_model"] == 1


def test_no_interaction_gives_an_additive_model() -> None:
    r = _run(_balanced(ge=0.0, seed=4))
    assert r.statistics["n_ipca_cornelius"] == 0 and r.statistics["k_model"] == 0


def test_components_rebuild_the_interaction(wheat: pd.DataFrame) -> None:
    """Σ λ_k ξ_ik η_jk по всем k = остатки y_ij − ȳ_i· − ȳ_·j + ȳ_··; AMMI-2 по координатам √λ."""
    r = _run(wheat)
    cells = wheat.pivot(index="gen", columns="env", values="y").loc[r.parameters["genotypes"],
                                                                   r.parameters["environments"]]
    y = cells.to_numpy()
    ge = y - y.mean(1)[:, None] - y.mean(0)[None, :] + y.mean()
    assert sum(row["ss"] for row in r.parameters["ipca"]) == pytest.approx((ge ** 2).sum())
    g, e = np.array(r.parameters["scores"]["genotypes"]), np.array(r.parameters["scores"]["environments"])
    resid = ((ge - g @ e.T) ** 2).sum() / (ge ** 2).sum()
    assert resid == pytest.approx(1 - r.statistics["pct_ipca12"] / 100)


def test_asv_and_ysi(wheat: pd.DataFrame) -> None:
    """ASV = √((SS₁/SS₂·IPCA1)² + IPCA2²) (Purchase 2000); YSI = ранг ASV + ранг среднего."""
    r = _run(wheat)
    ss1, ss2 = (row["ss"] for row in r.parameters["ipca"][:2])
    for row in r.parameters["stability"]:
        assert row["asv"] == pytest.approx(np.hypot(ss1 / ss2 * row["ipca1"], row["ipca2"]))
        assert row["ysi"] == row["rank_asv"] + row["rank_mean"]
    ysi = [row["ysi"] for row in r.parameters["stability"]]
    assert ysi == sorted(ysi)


def test_reference_winners_and_stability_on_the_page(wheat: pd.DataFrame) -> None:
    """Факты страницы метода: AMMI-2 — Fun 6 сред, Dia — BH93 и KE93, Zav — OA93; лучший по YSI — Cas."""
    r = _run(wheat)
    w = r.parameters["winners"]
    assert {e for e, g in w.items() if g == "Dia"} == {"BH93", "KE93"} and w["OA93"] == "Zav"
    assert sum(g == "Fun" for g in w.values()) == 6 and r.statistics["n_winners_agree"] == 5
    assert r.parameters["stability"][0]["genotype"] == "Cas"


def test_without_replicates_no_f(wheat: pd.DataFrame) -> None:
    r = _run(wheat)
    assert "ammi_no_reps" in [w.code for w in r.warnings]
    assert all("F" not in row for row in r.parameters["ipca"]) and r.statistics["k_model"] == 2
    assert "n_ipca_gollob" not in r.statistics
    assert r.statistics["pct_ipca1"] == pytest.approx(48.245, abs=0.01)


def test_ipca_rows_are_nested_under_interaction_in_anova() -> None:
    df = _balanced()
    r = _run(df, block=df["rep"].tolist())
    terms = [row["term"] for row in r.parameters["anova_table"]]
    at = terms.index("Genotype × Environment")
    assert terms[at + 1:at + 4] == ["IPCA1", "IPCA2", "IPCA3"]
    assert "Replicate(Environment)" in terms


def test_additive_table_without_interaction_is_refused_with_a_code() -> None:
    rows = [(f"g{i}", f"e{j}", 1.0 + i + 2 * j) for i in range(4) for j in range(3)]
    df = pd.DataFrame(rows, columns=["gen", "env", "y"])
    r = _run(df)
    assert [w.code for w in r.warnings] == ["ammi_no_interaction"] and r.estimates == []


def test_incomplete_table_is_an_error() -> None:
    df = _balanced()
    df = df[~((df["gen"] == "g0") & (df["env"] == "e1"))]
    with pytest.raises(ValueError, match="полная таблица"):
        _run(df)


def test_bridge_sends_ammi_plots() -> None:
    from tests.bridge_runner import plots, run, table

    run("ammi_analysis", table("ammi_analysis", 120))
    a = plots("ammi_analysis")["ammi"]
    assert len(a["pct"]) == 2 and len(a["scores"]["genotypes"]) == len(a["genotypes"])


@pytest.fixture(scope="module")
def plrv():
    df = pd.read_csv(DATA / "agricolae_plrv.csv", dtype={"Genotype": str, "Locality": str, "Rep": str})
    return ammi_analysis(df["Yield"].tolist(), df["Genotype"].tolist(), df["Locality"].tolist(),
                         block=df["Rep"].tolist())


def test_reference_agricolae_anova_plrv(plrv) -> None:
    """agricolae::AMMI(Locality, Genotype, Rep, Yield) на plrv (виньетка ammistability)."""
    rows = {r["term"]: r for r in plrv.parameters["anova_table"]}
    ref = {"Environment": (5, 122284, 257.0382), "Replicate(Environment)": (12, 1142, 2.5694),
           "Genotype": (27, 17533, 17.5359), "Genotype × Environment": (135, 23762, 4.7531)}
    for term, (df, ss, f) in ref.items():
        assert rows[term]["df"] == df and rows[term]["ss"] == pytest.approx(ss, abs=0.5)
        assert rows[term]["F"] == pytest.approx(f, abs=5e-5)
    assert rows["Residual"]["df"] == 324 and rows["Residual"]["ss"] == pytest.approx(11998, abs=0.5)


def test_reference_agricolae_ipca_plrv(plrv) -> None:
    """model$analysis: df 31…23, SS, F (agricolae округляет F до 0.01), доли 56.3/27.1/9.4/4.3/2.9."""
    ref = [(31, 13368.5954, 11.65, 56.3), (29, 6427.5799, 5.99, 27.1), (27, 2241.9398, 2.24, 9.4),
           (25, 1027.5785, 1.11, 4.3), (23, 696.1012, 0.82, 2.9)]
    for row, (df, ss, f, pct) in zip(plrv.parameters["ipca"], ref):
        assert row["df"] == df and row["ss"] == pytest.approx(ss, abs=1e-4)
        assert round(row["F"], 2) == f and round(row["pct"], 1) == pct
    assert plrv.statistics["n_ipca_gollob"] == 3 and plrv.statistics["n_ipca_cornelius"] == 3


def test_reference_ammistability_asv_and_ysi_plrv(plrv) -> None:
    """ammistability::AMMI.ASV / ASV_SSI на plrv."""
    asv = {"102.18": 3.3801820, "104.22": 1.4627695, "233.11": 1.0582263, "319.20": 6.7164864,
           "364.21": 0.7236998, "402.7": 0.2801470, "427.7": 1.1467970, "506.2": 0.7511331,
           "Desiree": 7.7833445}
    ysi = {"102.18": 43, "104.22": 19, "121.31": 25, "141.28": 26, "157.26": 22, "163.9": 51, "221.19": 34,
           "233.11": 21, "235.6": 25, "241.2": 29, "255.7": 33, "314.12": 30, "317.6": 18, "319.20": 30}
    rows = {r["genotype"]: r for r in plrv.parameters["stability"]}
    assert all(rows[g]["asv"] == pytest.approx(v, abs=1e-6) for g, v in asv.items())
    assert {g: rows[g]["ysi"] for g in ysi} == ysi
    best = [r["genotype"] for r in plrv.parameters["stability"] if r["ysi"] == plrv.parameters["stability"][0]["ysi"]]
    assert sorted(best) == ["364.21", "427.7"]


def test_page_example_is_a_copy_of_plrv() -> None:
    import json

    example = json.loads((Path(__file__).parents[1] / "content" / "examples" / "agricolae_plrv.json")
                         .read_text(encoding="utf-8"))
    df = pd.read_csv(DATA / "agricolae_plrv.csv", dtype=str)
    assert example["columns"] == list(df.columns) and example["rows"] == df.values.tolist()
