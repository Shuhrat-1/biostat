"""Мощность split-plot без пилотных данных (Welham, Example 10.2, Table 10.4, стр. 250–252)."""

import pytest

from core.stats.power import split_plot_power
from core.stats.power_plan import split_plot_plan

TABLE_10_4_TB4 = {  # Книга: Table 10.4 (стр. 252), t_A = 3, t_B = 4, s² = 0.25, σ²_W = 0.1·s², δ = 0.8
    6: (0.30, 48.89, 0.736, 0.17, 10, 0.987), 5: (0.33, 39.11, 0.653, 0.19, 8, 0.961),
    4: (0.37, 29.33, 0.550, 0.21, 6, 0.887), 3: (0.43, 19.56, 0.427, 0.24, 4, 0.701),
}


def _rows() -> dict[int, dict]:
    res = split_plot_plan(3, 4, "s2", 0.25, sigma2_w=0.025, delta=0.8, n_max=8)
    return {r["m"]: r for r in res.parameters["split_plot_table"]}


@pytest.mark.parametrize(("m", "row"), list(TABLE_10_4_TB4.items()))
def test_a_comparisons_match_table_10_4(m: int, row: tuple) -> None:
    """Книга: Table 10.4 (стр. 252) — A внутри уровня B и главный эффект A."""
    r = _rows()[m]
    assert (r["a_in_b_sed"], r["a_in_b_df"]) == pytest.approx(row[:2], abs=5e-3)
    assert r["a_in_b_power"] == pytest.approx(row[2], abs=5e-4)
    assert (r["a_sed"], r["a_df"]) == pytest.approx(row[3:5], abs=5e-3)
    assert r["a_power"] == pytest.approx(row[5], abs=5e-4)


def test_b_comparisons_use_the_subplot_residual() -> None:
    """B: SED = √(2s²/(t_A m)) и √(2s²/m), df = t_A(t_B − 1)(m − 1) — остаток субделянок."""
    r = _rows()[6]
    assert r["b_sed"] == pytest.approx((2 * 0.25 / 18) ** 0.5)
    assert r["b_in_a_sed"] == pytest.approx((2 * 0.25 / 6) ** 0.5)
    assert r["b_df"] == r["b_in_a_df"] == 3 * 3 * 5


def test_core_helper_is_reused_and_whole_plot_ms_reported() -> None:
    """MS делянок = s² + t_B·σ²_W (стр. 251): 0.25 + 4·0.025 = 0.35, как (0.1·4 + 1)·s²."""
    res = split_plot_plan(3, 4, "s2", 0.25, sigma2_w=0.025, delta=0.8, n_max=8)
    assert res.statistics["ms_whole_plot"] == pytest.approx(0.35)
    ref = split_plot_power(0.25, 0.35, 3, 4, 6, 0.8)["within_b"]["power"]
    assert _rows()[6]["a_in_b_power"] == pytest.approx(ref)
    assert res.statistics["m_a_in_b"] == 7 and res.statistics["m_a"] == 4


def test_sd_and_cv_give_the_same_s2() -> None:
    a = split_plot_plan(3, 4, "sd", 0.5, sigma2_w=0.025, delta=0.8).statistics
    b = split_plot_plan(3, 4, "cv", 10.0, mean=5.0, sigma2_w=0.025, delta=0.8).statistics
    assert a["s2_planning"] == pytest.approx(0.25) and b["s2_planning"] == pytest.approx(0.25)


@pytest.mark.parametrize("kwargs", [dict(n_a=1), dict(sigma2_w=-1.0), dict(delta=0.0),
                                    dict(variation=0.0), dict(variation_kind="x")])
def test_invalid_inputs_are_refused(kwargs: dict) -> None:
    base = dict(n_a=3, n_b=4, variation_kind="s2", variation=0.25, sigma2_w=0.025, delta=0.8)
    res = split_plot_plan(**(base | kwargs))
    assert res.warnings and res.warnings[-1].severity.name == "ERROR"
    assert "split_plot_table" not in res.parameters


def test_few_whole_plot_df_note_and_unreached_note() -> None:
    codes = [w.code for w in split_plot_plan(3, 4, "s2", 0.25, sigma2_w=0.025, delta=0.8).warnings]
    assert "split_few_wp_df" in codes  # m = 4: (3 − 1)(4 − 1) = 6 df < 10
    small = split_plot_plan(3, 4, "s2", 0.25, sigma2_w=0.025, delta=0.1, n_max=5)
    assert "split_power_not_reached" in [w.code for w in small.warnings]
