"""Буквы CLD (Piepho 2004) и естественный порядок уровней."""

from __future__ import annotations

import itertools

import pytest

from core.stats.cld import attach_letters, compact_letters
from core.stats.levels import natural_key
from tests import bridge_runner as br


def _c(a: str, b: str, differ: bool) -> dict:
    return {"group1": a, "group2": b, "reject": differ}


def test_overlapping_groups() -> None:
    """A > B > C, различается только A–C: A «a», B «ab», C «b»."""
    out = compact_letters(["A", "B", "C"], [10, 8, 6],
                          [_c("A", "B", False), _c("A", "C", True), _c("B", "C", False)])
    assert out == {"A": "a", "B": "ab", "C": "b"}


def test_letters_reproduce_every_decision() -> None:
    """Общая буква ⇔ пара не различается — для любых решений по парам из 4 средних."""
    labels = ["A", "B", "C", "D"]
    pairs = list(itertools.combinations(labels, 2))
    for mask in range(2 ** len(pairs)):
        comps = [_c(a, b, bool(mask >> k & 1)) for k, (a, b) in enumerate(pairs)]
        out = compact_letters(labels, [4, 3, 2, 1], comps)
        for c in comps:
            shared = bool(set(out[c["group1"]]) & set(out[c["group2"]]))
            assert shared != c["reject"], (mask, out)


def test_ci_decides_and_incomplete_pairs_give_none() -> None:
    comps = [{"group1": "x", "group2": "y", "ci_lower": 0.2, "ci_upper": 1.0}]
    assert compact_letters(["x", "y"], [1, 2], comps) == {"x": "b", "y": "a"}
    assert compact_letters(["x", "y", "z"], [1, 2, 3], comps) is None  # не все пары (Даннет)


@pytest.mark.parametrize("method", ["rcbd_anova", "tukey_hsd", "treatment_means", "bibd_anova"])
def test_letters_match_the_differences_plot(method: str) -> None:
    res = br.run(method, br.table(method, 60))
    letters = res["parameters"]["letters"]
    for c in res["parameters"]["comparisons"]:
        differ = c["ci_lower"] > 0 or c["ci_upper"] < 0
        assert bool(set(letters[str(c["group1"])]) & set(letters[str(c["group2"])])) != differ
    plots = br.plots(method)
    means = plots.get("means_ci") or plots.get("bar_means")
    assert means["letters"] == letters


def test_adjusted_flag() -> None:
    assert br.run("tukey_hsd", br.table("tukey_hsd", 60))["parameters"]["letters_adjusted"] is True
    assert br.run("rcbd_anova", br.table("rcbd_anova", 60))["parameters"]["letters_adjusted"] is False


def test_model_tables_get_a_letters_column() -> None:
    res = br.run("factorial_anova", br.table("factorial_anova", 60))
    rows = res["parameters"]["tables"][0]["rows"]
    assert all(isinstance(r["letters"], str) for r in rows)
    assert br.plots("factorial_anova")["means_ci"]["letters"]


def test_highest_mean_gets_a() -> None:
    params = {"comparisons": [{"group1": "lo", "group2": "hi", "mean_diff": 5.0,
                               "ci_lower": 3.0, "ci_upper": 7.0}]}
    attach_letters("rcbd_anova", params)
    assert params["letters"] == {"hi": "a", "lo": "b"} and params["letters_adjusted"] is False


def test_natural_order() -> None:
    labels = ["N120", "N0", "N40", "b", "10", "2", "A", "N80", "2,5"]
    assert sorted(labels, key=natural_key) == ["2", "2,5", "10", "A", "b", "N0", "N40", "N80", "N120"]


def test_rcbd_levels_in_natural_order() -> None:
    cols = {"y": [], "trt": [], "blk": []}
    for b in range(3):
        for k, t in enumerate(["N120", "N0", "N40", "N80"]):
            cols["y"].append(10 + k + b * 0.5 + (k * b) % 3 * 0.1)
            cols["trt"].append(t)
            cols["blk"].append(f"B{b}")
    res = br.run("rcbd_anova", cols, roles={"value": "y", "group": "trt", "block": "blk"})
    assert res["parameters"]["labels"] == ["N0", "N40", "N80", "N120"]


def test_grouped_methods_use_natural_order_not_file_order() -> None:
    from core.validation.parser import parse_file

    raw = b"g,y\nN120,5\nN0,1\nN40,2\nN80,3\nN0,1.5\nN120,5.5\n"
    t = parse_file(raw)
    assert list(t.groups_by("y", "g")) == ["N0", "N40", "N80", "N120"]
    assert list(t.group_rows("y", "g")) == ["N0", "N40", "N80", "N120"]
    assert t.group_rows("y", "g")["N0"] == [3, 6]
    cols = {"y": [5, 1, 2, 3, 1.5, 5.5, 2.4, 3.3, 4.9, 1.1, 2.2, 3.1],
            "g": ["N120", "N0", "N40", "N80", "N0", "N120", "N40", "N80", "N120", "N0", "N40", "N80"]}
    br.run("tukey_hsd", cols, roles={"value": "y", "group": "g"})
    assert br.plots("tukey_hsd", roles={"value": "y", "group": "g"})["boxplot"]["labels"] == \
        ["N0", "N40", "N80", "N120"]
