"""Скотт–Нотт (core/stats/scott_knott.py, процедура «Сравнений средних», буквы сводной таблицы)."""

import json
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from core.runner import run_method
from core.stats.plotsummary import summary_plots
from core.stats.scott_knott import _best_cut, scott_knott
from core.validation.parser import parse_file

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(31)


def _example(name: str):
    d = json.loads((ROOT / "content" / "examples" / f"{name}.json").read_text(encoding="utf-8"))
    return parse_file("\n".join(["\t".join(d["columns"])] + ["\t".join(r) for r in d["rows"]]).encode())


def _mc(table, cols: dict, **params) -> dict:
    return run_method(table, "mean_comparisons", cols, {"procedure": "scott_knott", **params},
                      module="core.stats.multcomp", kind="structured").to_dict()


def test_first_split_by_hand() -> None:
    """Средние 10, 9.8, 5, 4.9 (r = 4, s² = 0.5, ν = 12): разрез между 9.8 и 5, дальше не делится."""
    levels, means = ["A", "B", "C", "D"], np.array([10.0, 9.8, 5.0, 4.9])
    sk = scott_knott(levels, means, np.full(4, 4.0), 0.5, 12, 0.05)
    first = sk["steps"][0]
    b0 = 2 * (9.9 - 7.425) ** 2 + 2 * (4.95 - 7.425) ** 2
    sigma2 = (np.sum((means - means.mean()) ** 2) + 12 * 0.5 / 4) / (4 + 12)
    lam = np.pi / (2 * (np.pi - 2)) * b0 / sigma2
    assert first["cut_after"] == "B" and first["B0"] == pytest.approx(b0) and first["sigma2"] == pytest.approx(sigma2)
    assert first["lambda"] == pytest.approx(lam) and first["p"] == pytest.approx(stats.chi2.sf(lam, 4 / (np.pi - 2)))
    assert sk["letters"] == {"A": "a", "B": "a", "C": "b", "D": "b"}
    assert [s["split"] for s in sk["steps"]] == [True, False, False]


def test_best_cut_is_the_largest_between_group_ss() -> None:
    for _ in range(20):
        y = np.sort(RNG.normal(size=7))[::-1]
        b0, cut = _best_cut(y)
        brute = [j * (y[:j].mean() - y.mean()) ** 2 + (7 - j) * (y[j:].mean() - y.mean()) ** 2 for j in range(1, 7)]
        assert b0 == pytest.approx(max(brute)) and cut == int(np.argmax(brute)) + 1


def test_groups_do_not_overlap_and_a_is_the_largest() -> None:
    means = np.array([3.0, 8.0, 8.2, 1.0, 14.0, 13.7])
    sk = scott_knott(list("PQRSTU"), means, np.full(6, 5.0), 0.3, 24, 0.05)
    assert set(sk["letters"]) == set("PQRSTU") and all(len(v) == 1 for v in sk["letters"].values())
    assert sk["letters"]["T"] == "a" and sk["letters"]["S"] == sk["groups"][-1]["group"]
    flat = [lv for g in sk["groups"] for lv in g["levels"]]
    assert sorted(flat) == sorted("PQRSTU") and [g["mean"] for g in sk["groups"]] == sorted(
        [g["mean"] for g in sk["groups"]], reverse=True)


def test_no_difference_gives_one_group() -> None:
    sk = scott_knott(list("ABC"), np.array([5.0, 5.1, 4.9]), np.full(3, 4.0), 1.0, 9, 0.05)
    assert set(sk["letters"].values()) == {"a"} and len(sk["steps"]) == 1


def test_mean_comparisons_procedure_on_the_calcium_example() -> None:
    table = _example("welham_calcium")
    r = _mc(table, {"value": "длина", "group": "кальций"})
    par, st = r["parameters"], r["statistics"]
    assert par["comparisons"] == [] and par["letters_kind"] == "scott_knott" and par["letters_adjusted"]
    assert st["n_groups"] == len(par["sk_groups"]) and st["n_tests"] == len(par["sk_steps"])
    assert {m["level"]: m["letters"] for m in par["means"]} == par["letters"]
    s2 = r["statistics"]["ms_resid"]
    sk = scott_knott([m["level"] for m in par["means"]], np.array([m["mean"] for m in par["means"]]),
                     np.array([m["n"] for m in par["means"]], dtype=float), s2, st["df_resid"], 0.05)
    assert sk["letters"] == par["letters"] and "sk_unbalanced" not in [w["code"] for w in r["warnings"]]


def test_blocks_use_the_blocked_residual() -> None:
    table = _example("scenario_s13")
    r = _mc(table, {"value": "yield", "group": "treatment", "block": "block"})
    assert r["statistics"]["df_resid"] == 12 and r["parameters"]["letters"]["Control"] == "b"


def test_unequal_replication_uses_the_harmonic_mean_with_a_warning() -> None:
    rows = [(g, round(float(RNG.normal(10 + 3 * (g == "C"))), 3)) for g, k in (("A", 3), ("B", 5), ("C", 8))
            for _ in range(k)]
    table = parse_file(("g\ty\n" + "\n".join(f"{g}\t{y}" for g, y in rows) + "\n").encode())
    r = _mc(table, {"value": "y", "group": "g"})
    warn = next(w for w in r["warnings"] if w["code"] == "sk_unbalanced")
    assert r["parameters"]["sk_r"] == pytest.approx(3 / (1 / 3 + 1 / 5 + 1 / 8)) and warn["params"]["r"] > 0


@pytest.mark.parametrize("params", [{"control": "A"}, {"alternative": "greater", "control": ""}])
def test_control_and_one_sided_are_refused(params: dict) -> None:
    r = _mc(_example("welham_calcium"), {"value": "длина", "group": "кальций"}, **params)
    assert any(w["severity"] == "error" for w in r["warnings"]) and not r["parameters"].get("sk_steps")


def test_plot_letters_say_scott_knott() -> None:
    r = _mc(_example("welham_calcium"), {"value": "длина", "group": "кальций"})
    means = summary_plots("mean_comparisons", r).get("means_ci") or {}
    assert means.get("letters") == r["parameters"]["letters"] and means.get("letters_kind") == "scott_knott"


def test_batch_letters_by_scott_knott_match_the_manual_procedure() -> None:
    table = _example("field_trial")
    res = run_method(table, "batch_group_comparison", {"group": "сорт"},
                     {"responses": "урожай, высота", "test": "f", "grouping": "scott_knott"},
                     module="core.stats.batch", kind="batch").to_dict()
    assert res["parameters"]["grouping"] == "scott_knott"
    for row in res["parameters"]["rows"]:
        manual = _mc(table, {"value": row["response"], "group": "сорт"})
        assert row["letters"] == manual["parameters"]["letters"]
    welch = run_method(table, "batch_group_comparison", {"group": "сорт"},
                       {"responses": "урожай, высота", "test": "welch", "grouping": "scott_knott"},
                       module="core.stats.batch", kind="batch").to_dict()
    assert welch["parameters"]["grouping"] == "pairs" and "batch_sk_needs_f" in [w["code"] for w in welch["warnings"]]
