"""GGE-биплот: эталон Yan & Tinker 2006 (agridat::yan.winterwheat), ANOVA, мост."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

from core.stats.gge import gge_biplot

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="module")
def wheat() -> pd.DataFrame:
    return pd.read_csv(DATA / "yan_winterwheat.csv")


def _run(df: pd.DataFrame, **kw):
    return gge_biplot(df["yield"].tolist(), df["gen"].tolist(), df["env"].tolist(), **kw)


def test_reference_percentages_match_r_gge(wheat: pd.DataFrame) -> None:
    """R gge::gge(yield ~ gen * env): PC1 59%, PC2 19% от G + GE."""
    r = _run(wheat)
    assert r.statistics["pct_pc1"] == pytest.approx(58.898, abs=0.01)
    assert r.statistics["pct_pc2"] == pytest.approx(19.149, abs=0.01)
    assert r.statistics["n_genotypes"] == 18 and r.statistics["n_environments"] == 9


def test_reference_which_won_where(wheat: pd.DataFrame) -> None:
    """Yan & Tinker 2006, рис. 3: Fun — в семи средах, Zav — в KE93 и OA93."""
    r = _run(wheat)
    winners = r.parameters["which_won_where"]["winners"]
    assert {e for e, g in winners.items() if g == "Zav"} == {"KE93", "OA93"}
    assert sum(g == "Fun" for g in winners.values()) == 7
    assert r.statistics["n_winners_agree"] == 6
    assert "gge_winners_differ" in [w.code for w in r.warnings]


def test_ideal_ranking_and_sign(wheat: pd.DataFrame) -> None:
    r = _run(wheat)
    table = r.parameters["mean_stability"]["table"]
    assert [row["genotype"] for row in table[:3]] == ["Cas", "Har", "Ron"]
    pc1 = np.array(r.parameters["scores"]["genotype"]["genotypes"])[:, 0]
    means = [row["mean"] for row in r.parameters["genotype_means"]]
    assert np.corrcoef(pc1, means)[0, 1] > 0  # PC1 направлена к большему среднему


def test_scores_reproduce_centred_table(wheat: pd.DataFrame) -> None:
    """G·Eᵀ по всем компонентам = таблица, центрированная по средам, при любом SVP."""
    r = _run(wheat)
    cells = pd.DataFrame(r.parameters["cell_means"]).set_index("genotype")
    centred = cells - cells.mean()
    pct = np.array(r.parameters["pct"])
    assert pct.sum() == pytest.approx(100)
    for key in ("symmetric", "genotype", "environment"):
        sc = r.parameters["scores"][key]
        g, e = np.array(sc["genotypes"]), np.array(sc["environments"])
        approx = g @ e.T
        resid = ((centred.to_numpy() - approx) ** 2).sum() / (centred.to_numpy() ** 2).sum()
        assert resid == pytest.approx(1 - pct[:2].sum() / 100, abs=1e-9)


def _balanced(seed: int = 3, reps: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = [(f"g{i}", f"e{j}", f"r{k}", 5 + i * 0.3 + j + 0.4 * i * (j % 2) + rng.normal(0, 0.5))
            for i in range(5) for j in range(4) for k in range(reps)]
    return pd.DataFrame(rows, columns=["gen", "env", "rep", "yield"])


def test_anova_matches_statsmodels() -> None:
    df = _balanced()
    r = _run(df)
    ref = anova_lm(smf.ols("Q('yield') ~ C(gen) * C(env)", df).fit(), typ=1)
    rows = {row["term"]: row for row in r.parameters["anova_table"]}
    assert rows["Genotype"]["ss"] == pytest.approx(ref.loc["C(gen)", "sum_sq"])
    assert rows["Environment"]["ss"] == pytest.approx(ref.loc["C(env)", "sum_sq"])
    ge = rows["Genotype × Environment"]
    assert ge["F"] == pytest.approx(ref.loc["C(gen):C(env)", "F"])
    assert r.statistics["p_ge"] == pytest.approx(ref.loc["C(gen):C(env)", "PR(>F)"])


def test_blocks_within_environment_test_environment_against_reps() -> None:
    df = _balanced()
    r = gge_biplot(df["yield"].tolist(), df["gen"].tolist(), df["env"].tolist(), block=df["rep"].tolist())
    rows = {row["term"]: row for row in r.parameters["anova_table"]}
    rep = rows["Replicate(Environment)"]
    assert rep["df"] == 4 * 2
    assert rows["Environment"]["F"] == pytest.approx(rows["Environment"]["ms"] / rep["ms"])


def test_incomplete_table_is_an_error() -> None:
    df = _balanced()
    df = df[~((df["gen"] == "g0") & (df["env"] == "e1"))]
    with pytest.raises(ValueError, match="полная таблица"):
        _run(df)


def test_too_few_levels_is_an_error() -> None:
    df = _balanced()
    with pytest.raises(ValueError):
        _run(df[df["env"].isin(["e0", "e1"])])


def test_bridge_sends_four_views() -> None:
    from tests.bridge_runner import plots, run, table

    r = run("gge_biplot", table("gge_biplot", 120))
    assert r["statistics"]["n_environments"] >= 3
    g = plots("gge_biplot")["gge"]
    assert set(g["scores"]) == {"symmetric", "genotype", "environment"}
    assert len(g["pct"]) == 2 and g["which_won_where"]["hull"]


def test_page_example_is_a_copy_of_the_reference_data(wheat: pd.DataFrame) -> None:
    """content/examples/yan_winterwheat.json — те же строки, что tests/data/yan_winterwheat.csv."""
    import json

    example = json.loads((Path(__file__).parents[1] / "content" / "examples" / "yan_winterwheat.json")
                         .read_text(encoding="utf-8"))
    assert example["columns"] == list(wheat.columns)
    assert [[r[0], r[1], float(r[2])] for r in example["rows"]] == wheat.values.tolist()
