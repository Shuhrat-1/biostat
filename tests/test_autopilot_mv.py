"""Автопилот, многомерные цели (core/autopilot_mv.py): MANOVA → LDA и сводная; PCA → кластеры.

Числа шагов — те же, что у ручного режима (run_method с теми же параметрами).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from core.autopilot import prepare, run
from core.runner import run_method
from core.validation.parser import parse_file

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(21)


def _example(name: str):
    d = json.loads((ROOT / "content" / "examples" / f"{name}.json").read_text(encoding="utf-8"))
    return parse_file("\n".join(["\t".join(d["columns"])] + ["\t".join(r) for r in d["rows"]]).encode())


def _codes(items: list[dict]) -> list[str]:
    return [x["code"] for x in items]


def _groups(shift: float, n: int = 12):
    """Три группы × три отклика; shift — сдвиг средних между группами."""
    rows = [[g, *np.round(RNG.normal(size=3) + gi * shift * np.array([1, -0.5, 0.3]), 3)]
            for gi, g in enumerate("ABC") for _ in range(n)]
    text = "g\ty1\ty2\ty3\n" + "\n".join("\t".join(str(v) for v in r) for r in rows) + "\n"
    return parse_file(text.encode())


def test_mcompare_runs_manova_then_lda_and_the_batch_table() -> None:
    table = _groups(2.0)
    r = run(table, "mcompare", {"group": "g"})
    assert [(s["method"], s["role"]) for s in r["steps"]] == [
        ("manova", "main"), ("discriminant_analysis", "companion"), ("batch_group_comparison", "companion")]
    assert _codes(r["decisions"]) == ["block_none", "levels", "mv_manova", "mv_lda", "batch_holm"]
    assert r["options"]["responses"] == ["y1", "y2", "y3"] and r["steps"][0]["leaf"] == "R2.manova"
    manual = run_method(table, "manova", {"group": "g"}, {"responses": "y1\ny2\ny3"}, module="core.stats.manova",
                        kind="batch").to_dict()
    assert r["steps"][0]["result"]["p_value"] == pytest.approx(manual["p_value"])
    concl = _codes(r["conclusions"])
    assert concl[:3] == ["mv_differ", "lda_ld1", "lda_loo"] and concl[3].startswith("batch_")
    loo = r["conclusions"][2]["params"]
    assert loo["chance"] == pytest.approx(100 / 3) and loo["acc"] > loo["chance"]
    assert _codes(r["checks"]) == ["box_m", "mv_sizes"] and r["checks"][1]["params"] == {"n_min": 12, "m": 3}
    assert "lda_same_data" in _codes(r["limitations"])
    json.dumps(r)


def test_no_joint_difference_skips_lda() -> None:
    r = run(_groups(0.0), "mcompare", {"group": "g"})
    assert [s["method"] for s in r["steps"]] == ["manova", "batch_group_comparison"]
    assert "mv_lda_skipped" in _codes(r["decisions"]) and r["conclusions"][0]["code"] == "mv_no_difference"
    assert "lda_same_data" not in _codes(r["limitations"])


def test_mcompare_with_found_blocks_passes_the_block_to_both_steps() -> None:
    d = json.loads((ROOT / "content" / "examples" / "field_trial.json").read_text(encoding="utf-8"))
    rows = [[*row, str(i % 6 + 1)] for i, row in enumerate(d["rows"])]
    table = parse_file("\n".join(["\t".join([*d["columns"], "блок"])] + ["\t".join(x) for x in rows]).encode())
    roles = {"group": "сорт", "block": "блок"}
    assert prepare(table, "mcompare", roles)["block"] == "блок"
    r = run(table, "mcompare", roles, {"responses": ["урожай", "высота", "блок"]})
    assert r["options"]["responses"] == ["урожай", "высота"]
    assert all(s["columns"].get("block") == "блок" for s in r["steps"])
    off = run(table, "mcompare", roles, {"responses": ["урожай", "высота"], "use_block": False})
    assert "block" not in off["steps"][0]["columns"] and off["decisions"][0]["code"] == "block_none"


def test_box_rejection_and_small_groups_become_limitations() -> None:
    rows = [[g, *np.round(RNG.normal(size=3) * (1 if g == "A" else 6) + (g == "B") * 4, 3)]
            for g in "AB" for _ in range(30)]
    table = parse_file(("g\ty1\ty2\ty3\n" + "\n".join("\t".join(map(str, r)) for r in rows) + "\n").encode())
    r = run(table, "mcompare", {"group": "g"})
    assert "box_rejected" in _codes(r["limitations"])
    small = run(_groups(2.0, n=3), "mcompare", {"group": "g"})
    assert "mv_small_groups" in _codes(small["limitations"])


def test_structure_runs_pca_then_clusters_on_the_same_columns() -> None:
    table = _groups(10.0)
    r = run(table, "structure", {"group": "g"})
    assert [(s["method"], s["role"]) for s in r["steps"]] == [
        ("principal_components", "main"), ("cluster_analysis", "companion")]
    assert r["steps"][0]["params"]["variables"] == r["steps"][1]["params"]["variables"] == "y1\ny2\ny3"
    assert _codes(r["decisions"]) == ["st_pca", "st_cluster", "st_group"]
    assert _codes(r["checks"]) == ["st_rules", "coph", "silhouette"]
    concl = _codes(r["conclusions"])
    assert concl[0] == "st_pca" and concl[1].startswith("st_clusters_") and concl[2] == "st_ari"
    assert r["conclusions"][2]["params"]["ari"] > 0.8
    assert _codes(r["limitations"])[0] == "st_description"


def test_structure_on_seeds_is_a_weak_cut_of_a_gradient() -> None:
    """Пример страницы кластеров: силуэт 0.31 — умеренно; PC1 несут масса, длина, диаметр."""
    r = run(_example("welham_triticum_traits"), "structure", {})
    pca = r["conclusions"][0]["params"]
    assert pca["kaiser"] == 2 and pca["vars"].startswith("диаметр") and "масса" in pca["vars"]
    assert r["conclusions"][1]["code"] == "st_clusters_moderate" and "st_ari" not in _codes(r["conclusions"])


def test_structure_with_labels_averages_in_clusters_only() -> None:
    rows = [[f"s{i}", *np.round(RNG.normal(size=2) + (i % 2) * 3, 3)] for i in range(8) for _ in range(3)]
    table = parse_file(("сорт\ta\tb\n" + "\n".join("\t".join(map(str, r)) for r in rows) + "\n").encode())
    r = run(table, "structure", {"label": "сорт"}, {"responses": ["a", "b"]})
    assert r["steps"][0]["result"]["n"] == 24 and r["steps"][1]["result"]["n"] == 8
    assert "st_label" in _codes(r["decisions"])


def test_fewer_than_two_columns_is_refused() -> None:
    with pytest.raises(ValueError):
        run(_groups(1.0), "mcompare", {"group": "g"}, {"responses": ["y1"]})


def test_every_multivariate_code_has_text_in_every_language() -> None:
    import re

    core = (ROOT / "core" / "autopilot_mv.py").read_text(encoding="utf-8")
    i18n = (ROOT / "web" / "src" / "i18n.tsx").read_text(encoding="utf-8")
    keys = {"ap.r.refused"} | {f"ap.r.st_clusters_{s}" for s in ("strong", "moderate", "weak")}
    for fn, prefix in (("plan_mcompare", "ap.d."), ("_run_mcompare", "ap.d."), ("plan_structure", "ap.d."),
                       ("mcompare_checks", "ap.c."), ("structure_checks", "ap.c."),
                       ("mcompare_conclusions", "ap.r."), ("_lda_notes", "ap.r."), ("structure_conclusions", "ap.r."),
                       ("mcompare_limitations", "ap.l."), ("structure_limitations", "ap.l.")):
        body = core[core.index(f"def {fn}("):]
        body = body[:body.find("\ndef ", 1)] if body.find("\ndef ", 1) > 0 else body
        keys |= {prefix + code for code in re.findall(r'_note\("(\w+)"', body)}
    keys |= {"goal.mcompare", "goal.mcompare.sub", "goal.structure", "goal.structure.sub", "ap.plan.mcompare",
             "ap.plan.structure", "ap.mv.responses", "ap.mv.selected", "ap.mv.needTwo", "ap.st.columns",
             "ap.st.selected", "ap.st.label", "ap.st.labelHint", "ap.st.group", "ap.st.groupHint", "ap.st.none"}
    assert len(keys) > 40
    for key in sorted(keys):
        assert i18n.count(f'"{key}":') == 3, key
