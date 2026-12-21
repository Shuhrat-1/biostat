"""Регрессия стабильности (core/stats/stability.py): Финли–Уилкинсон и Эберхарт–Расселл.

b, SE и R² сверяются с МНК по средним ячеек (np.polyfit / statsmodels), ошибка опыта —
с остатком двухфакторного ANOVA по повторностям, ANOVA — с разложением сумм квадратов.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from core.runner import run_method
from core.stats.plotsummary import summary_plots
from core.stats.stability import stability_regression
from core.validation.parser import parse_file

ROOT = Path(__file__).resolve().parents[1]
PLRV = {"value": "Yield", "factor_a": "Genotype", "factor_b": "Locality", "block": "Rep"}


def _table(name: str):
    d = json.loads((ROOT / "content" / "examples" / f"{name}.json").read_text(encoding="utf-8"))
    return d, parse_file(("\n".join(["\t".join(d["columns"])] + ["\t".join(r) for r in d["rows"]]) + "\n").encode())


@pytest.fixture(scope="module")
def plrv():
    d, table = _table("agricolae_plrv")
    res = run_method(table, "stability_regression", PLRV, {}, module="core.stats.stability", kind="structured").to_dict()
    frame = pd.DataFrame(d["rows"], columns=d["columns"]).astype({"Yield": float})
    return frame, res


def test_slopes_are_ols_of_cell_means_on_the_environment_index(plrv) -> None:
    frame, res = plrv
    m = frame.pivot_table(index="Genotype", columns="Locality", values="Yield", aggfunc="mean")
    index = m.mean(axis=0) - m.to_numpy().mean()
    rows = {r["genotype"]: r for r in res["parameters"]["stability_rows"]}
    assert np.mean([r["b"] for r in rows.values()]) == pytest.approx(1.0)
    for g in list(m.index)[:6]:
        fit = smf.ols("y ~ x", data=pd.DataFrame({"y": m.loc[g].to_numpy(), "x": index.to_numpy()})).fit()
        r = rows[str(g)]
        assert r["b"] == pytest.approx(fit.params["x"]) and r["se_b"] == pytest.approx(fit.bse["x"])
        assert r["ms_dev"] == pytest.approx(fit.mse_resid) and r["r2"] == pytest.approx(fit.rsquared)
        assert r["mean"] == pytest.approx(m.loc[g].mean())


def test_s2d_subtracts_the_trial_error_per_replicate(plrv) -> None:
    frame, res = plrv
    fit = smf.ols("Yield ~ C(Locality) + C(Locality):C(Rep) + C(Genotype) + C(Genotype):C(Locality)", data=frame).fit()
    err = res["parameters"]["pooled_error"]
    assert err["ms"] == pytest.approx(fit.mse_resid) and err["df"] == fit.df_resid and err["r"] == 3
    for r in res["parameters"]["stability_rows"]:
        assert r["s2d"] == pytest.approx(r["ms_dev"] - fit.mse_resid / 3)
        assert r["F_dev"] == pytest.approx(r["ms_dev"] / (fit.mse_resid / 3))


def test_anova_partitions_the_cell_means(plrv) -> None:
    _, res = plrv
    rows = {r["term"]: r for r in res["parameters"]["anova_table"]}
    total = rows["Total"]["ss"]
    assert rows["Genotype"]["ss"] + rows["Environment + G×E"]["ss"] == pytest.approx(total)
    assert (rows["Environment (linear)"]["ss"] + rows["G×E (linear)"]["ss"] + rows["Pooled deviation"]["ss"]
            == pytest.approx(rows["Environment + G×E"]["ss"]))
    devs = [r for t, r in rows.items() if t.startswith("Deviation: ")]
    assert len(devs) == 28 and sum(r["ss"] for r in devs) == pytest.approx(rows["Pooled deviation"]["ss"])
    assert rows["Pooled deviation"]["df"] == 28 * 4 and rows["G×E (linear)"]["df"] == 27
    assert rows["Genotype"]["F"] == pytest.approx(rows["Genotype"]["ms"] / rows["Pooled deviation"]["ms"])


def test_without_replicates_no_f_for_deviations() -> None:
    _, table = _table("yan_winterwheat")
    res = run_method(table, "stability_regression", {"value": "yield", "factor_a": "gen", "factor_b": "env"}, {},
                     module="core.stats.stability", kind="structured").to_dict()
    assert "stab_no_reps" in [w["code"] for w in res["warnings"]] and res["parameters"]["pooled_error"] is None
    assert all(r["s2d"] is None and r["ms_dev"] > 0 for r in res["parameters"]["stability_rows"])
    assert "Pooled error" not in [r["term"] for r in res["parameters"]["anova_table"]]


def test_equal_environments_are_refused() -> None:
    gens, envs = ["A", "B", "C"], ["E1", "E2", "E3"]
    y = [10.0, 11.0, 12.0, 11.0, 12.0, 10.0, 12.0, 10.0, 11.0]  # средние сред равны
    res = stability_regression(y, [g for g in gens for _ in envs], envs * 3).to_dict()
    assert "stab_no_index" in [w["code"] for w in res["warnings"]]


def test_plot_bundle(plrv) -> None:
    _, res = plrv
    st = summary_plots("stability_regression", res)["stability"]
    assert len(st["b"]) == len(st["genotypes"]) == 28 and len(st["index"]) == 6
    assert abs(sum(st["index"])) < 1e-9
