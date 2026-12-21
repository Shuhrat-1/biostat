"""Иерархический кластерный анализ (core/stats/cluster.py): Уорд, силуэт, cutree, Рэнд, метки."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.distance import pdist, squareform

from core.runner import run_method
from core.stats.cluster import _ari, _silhouette, cluster_analysis
from core.stats.plotsummary import summary_plots
from core.validation.parser import parse_file

RNG = np.random.default_rng(11)


def _text(header: list[str], rows: list[list]) -> bytes:
    return (";".join(header) + "\n" + "\n".join(";".join(str(v) for v in r) for r in rows) + "\n").encode()


def _groups(n: int = 8, shift: float = 6.0) -> tuple:
    """Три хорошо разделённых облака по трём колонкам; группы перемешаны по строкам."""
    rows = [[g, *np.round(RNG.normal(size=3) + gi * shift * np.array([1, -1, 0.5]), 3)]
            for gi, g in enumerate("ABC") for _ in range(n)]
    order = RNG.permutation(len(rows))
    rows = [rows[i] for i in order]
    return parse_file(_text(["g", "x1", "x2", "x3"], rows)), rows


def test_separated_groups_are_found_with_auto_k_and_ari_one() -> None:
    table, _ = _groups()
    res = cluster_analysis(table, group="g").to_dict()
    par, st = res["parameters"], res["statistics"]
    assert par["variables"] == ["x1", "x2", "x3"] and par["k_auto"] == 3 and st["k"] == 3
    assert st["ari"] == pytest.approx(1.0) and st["silhouette"] > 0.6
    assert sorted(par["sizes"].values()) == [8, 8, 8]
    counts = np.array(par["crosstab"]["counts"])
    assert (np.sort(counts, axis=1)[:, :-1] == 0).all()


def test_ward_heights_sum_to_total_sum_of_squares() -> None:
    """ward.D2: высота² = 2·ΔSS, поэтому Σh²/2 = полная SS стандартизованных колонок = (n − 1)·p."""
    table, _ = _groups()
    par = cluster_analysis(table).to_dict()["parameters"]
    h = np.array(par["heights"])
    assert np.all(np.diff(h) >= -1e-12)
    assert (h ** 2).sum() / 2 == pytest.approx(23 * 3)


def test_first_merge_of_singletons_is_their_distance() -> None:
    table, rows = _groups()
    x = np.array([r[1:] for r in rows], dtype=float)
    z = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
    for method in ("ward", "average", "complete"):
        h = cluster_analysis(table, linkage=method).to_dict()["parameters"]["heights"]
        assert h[0] == pytest.approx(pdist(z).min())


def test_cluster_numbers_follow_first_appearance_like_cutree() -> None:
    table, _ = _groups()
    members = cluster_analysis(table, k=4).to_dict()["parameters"]["membership"]
    seen = list(dict.fromkeys(m["cluster"] for m in members))
    assert seen == [1, 2, 3, 4] and members[0]["cluster"] == 1


def test_manual_k_keeps_auto_k_for_reference() -> None:
    table, _ = _groups()
    res = cluster_analysis(table, k="2").to_dict()
    assert res["parameters"]["k"] == 2 and res["parameters"]["k_auto"] == 3
    assert len(res["parameters"]["sizes"]) == 2 and len(res["parameters"]["means"]) == 2
    widths = {r["k"]: r["width"] for r in res["parameters"]["silhouette"]}
    assert set(widths) == set(range(2, 11)) and res["statistics"]["silhouette"] == widths[2]


def test_silhouette_by_hand_and_singleton_is_zero() -> None:
    pts = np.array([[0.0], [1.0], [10.0], [11.0], [30.0]])
    dm = squareform(pdist(pts))
    lab = np.array([1, 1, 2, 2, 3])
    s0 = (10.5 - 1) / 10.5          # объект 0: a = 1, b = среднее до {10, 11}
    s1 = (9.5 - 1) / 9.5            # объект 1
    s2 = (9.5 - 1) / 9.5            # объект 2: ближайший чужой — {0, 1}
    s3 = (10.5 - 1) / 10.5          # объект 3: {0, 1} (10.5) ближе, чем {30} (19)
    assert _silhouette(dm, lab) == pytest.approx((s0 + s1 + s2 + s3 + 0) / 5)


def test_adjusted_rand_index_known_values() -> None:
    lab = np.array([1, 1, 2, 2, 3, 3])
    assert _ari(["a", "a", "b", "b", "c", "c"], lab) == pytest.approx(1.0)
    assert _ari(["c", "c", "a", "a", "b", "b"], lab) == pytest.approx(1.0)
    # таблица [[2, 0], [1, 1], [0, 2]]: пар внутри клеток 2, по строкам 3, по столбцам 6, всего 15
    groups = ["a", "a", "b", "b", "c", "c"]
    two = np.array([1, 1, 1, 2, 2, 2])
    pairs, rows, cols, n = 2, 3, 6, 15
    expected = rows * cols / n
    assert _ari(groups, two) == pytest.approx((pairs - expected) / ((rows + cols) / 2 - expected))


def test_repeated_labels_are_averaged_and_group_carried() -> None:
    rows = [[f"s{i}", g, *np.round(RNG.normal(size=2) + (g == "B") * 5, 3)]
            for i, g in enumerate("AAABBB") for _ in range(3)]
    table = parse_file(_text(["sort", "g", "y1", "y2"], rows))
    res = cluster_analysis(table, label="sort", group="g").to_dict()
    assert res["n"] == 6 and res["parameters"]["objects"] == [f"s{i}" for i in range(6)]
    assert "cluster_means_by_label" in [w["code"] for w in res["warnings"]]
    assert res["parameters"]["crosstab"]["levels"] == ["A", "B"]
    raw = {r["cluster"]: r for r in res["parameters"]["means_raw"]}
    y1 = np.array([r[2] for r in rows], dtype=float).reshape(6, 3).mean(axis=1)
    members = res["parameters"]["membership"]
    for c, row in raw.items():
        assert row["y1"] == pytest.approx(np.mean([y1[i] for i, m in enumerate(members) if m["cluster"] == c]))


def test_group_varying_within_label_drops_comparison() -> None:
    rows = [[f"s{i % 4}", "AB"[i % 2 if i < 4 else (i + 1) % 2], *np.round(RNG.normal(size=2), 3)]
            for i in range(8)]
    table = parse_file(_text(["sort", "g", "y1", "y2"], rows))
    res = cluster_analysis(table, label="sort", group="g").to_dict()
    assert "cluster_group_varies" in [w["code"] for w in res["warnings"]]
    assert "crosstab" not in res["parameters"] and "ari" not in res["statistics"]


@pytest.mark.parametrize(("header", "rows", "code"), [
    (["g", "t"], [["A", "x"], ["B", "y"], ["C", "z"]], "cluster_no_columns"),
    (["y1", "y2"], [[1, 2], [3, 4]], "cluster_size"),
    (["y1", "y2"], [[1, 2], [1, 2], [1, 2], [1, 2]], "cluster_constant"),
])
def test_refusals(header: list[str], rows: list[list], code: str) -> None:
    res = cluster_analysis(parse_file(_text(header, rows))).to_dict()
    assert code in [w["code"] for w in res["warnings"]] and not res["parameters"].get("heights")


def test_column_constant_after_label_means_is_dropped() -> None:
    """Как в welham_brassica: число проростков постоянно в повторности, поэтому средние по изоляту
    равны (SD ~1e-15, не 0). Колонка исключается, а не портит стандартизацию."""
    rows = [[f"s{i}", r, round(float(RNG.normal()), 3), (23, 22, 23)[r], round(float(RNG.normal()), 3)]
            for r in range(3) for i in range(13)]
    table = parse_file(_text(["sort", "rep", "y1", "n", "y2"], rows))
    res = cluster_analysis(table, label="sort", variables="y1, n, y2").to_dict()
    drop = [w for w in res["warnings"] if w["code"] == "cluster_constant_dropped"]
    assert drop and drop[0]["params"]["columns"] == "n" and res["parameters"]["variables"] == ["y1", "y2"]
    x = np.array([[r[2], r[4]] for r in rows], dtype=float).reshape(3, 13, 2).mean(axis=0)
    z = (x - x.mean(axis=0)) / x.std(axis=0, ddof=1)
    assert res["parameters"]["heights"][0] == pytest.approx(pdist(z).min())


def test_bad_linkage_raises() -> None:
    table, _ = _groups()
    with pytest.raises(ValueError):
        cluster_analysis(table, linkage="centroid")


def test_covariance_scale_uses_raw_columns() -> None:
    table, rows = _groups()
    x = np.array([r[1:] for r in rows], dtype=float)
    h = cluster_analysis(table, scale="covariance").to_dict()["parameters"]["heights"]
    assert h[0] == pytest.approx(pdist(x).min())
    assert (np.array(h) ** 2).sum() / 2 == pytest.approx(((x - x.mean(axis=0)) ** 2).sum())


def test_runner_and_plot_bundle_cut_between_merges() -> None:
    table, _ = _groups()
    res = run_method(table, "cluster_analysis", {"group": "g"}, {"k": "3"}, module="core.stats.cluster",
                     kind="clusters")
    h = res.parameters["heights"]
    bundle = summary_plots("cluster_analysis", res.to_dict())["cluster"]
    assert h[-3] < bundle["cut"] < h[-2] and bundle["k"] == 3
    assert len(bundle["leaves"]) == 24 and len(bundle["icoord"]) == 23
    assert [s[0] for s in bundle["silhouette"]] == list(range(2, 11))
