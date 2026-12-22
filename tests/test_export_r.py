"""R-скрипт журнала (core/export_r.py): независимая перепроверка средствами R.

Числа сверены прогоном в R 21.12.2026 (biofolder/r-check4: calcium, beetles, rcbd_s13, triticum,
wine). Здесь — то, что можно проверить без R: состав шаблонов, данные, вызовы и ошибки, найденные
тем прогоном (имя группы в emmeans, «two.sided» в t.test, P Геймса–Хауэлла без округления rstatix).
"""

import json
import re
from pathlib import Path

import pytest

from core.export_r import DEAD_ENDS, TEMPLATES, data_block, dead_end_script, r_script
from core.export_r_texts import RT
from core.runner import run_method
from core.validation.parser import parse_file

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = (ROOT / "web" / "src" / "pyodide" / "bridge.ts").read_text(encoding="utf-8")
TREE = json.loads((ROOT / "web" / "src" / "decisionTree.json").read_text(encoding="utf-8"))["nodes"]
KIND = {"one_way_anova": "many_groups", "welch_anova": "many_groups", "tukey_hsd": "many_groups",
        "two_sample_t": "two_groups", "rcbd_anova": "blocked", "factorial_anova": "structured",
        "mean_comparisons": "structured", "simple_linear_regression": "xy", "batch_group_comparison": "batch",
        "kruskal_wallis": "many_groups", "principal_components": "multivariate", "manova": "batch",
        "discriminant_analysis": "batch", "cluster_analysis": "clusters", "strip_plot_anova": "structured",
        "stability_regression": "structured", "heritability": "structured",
        "alpha_lattice_anova": "structured", "augmented_rcbd": "structured", "path_analysis": "path", "kaplan_meier": "categorical",
        "cox_regression": "by_table", "censored_regression": "by_table",
        "censored_km": "by_table"}


def _example(name: str):
    d = json.loads((ROOT / "content" / "examples" / f"{name}.json").read_text(encoding="utf-8"))
    raw = "\n".join(["\t".join(d["columns"])] + ["\t".join(r) for r in d["rows"]]).encode()
    return raw, parse_file(raw)


def _runs(table, specs) -> list[dict]:
    out = []
    for method, cols, params in specs:
        module = re.search(rf'\n  {method}: "([\w.]+)"', BRIDGE).group(1)
        res = run_method(table, method, cols, params, module=module, kind=KIND[method]).to_dict()
        out.append({"method": method, "columns": cols, "params": params, "result": res, "label": method})
    return out


def _script(name: str, specs, lang: str = "ru") -> str:
    raw, table = _example(name)
    return r_script(table, raw, _runs(table, specs), {"file": name, "rows": table.n_rows}, lang)


def _set(name: str) -> set[str]:
    block = re.search(rf"export const {name} = new Set\(\[([^\]]*)\]", BRIDGE).group(1)
    return set(re.findall(r'"([\w.]+)"', block))


def test_front_lists_match_the_core() -> None:
    assert _set("R_METHODS") == set(TEMPLATES)
    assert _set("R_DEAD_ENDS") == set(DEAD_ENDS)
    assert set(DEAD_ENDS) == {n["id"] for n in TREE if n.get("status") == "missing"}


def test_texts_have_the_same_keys_in_every_language() -> None:
    assert set(RT["ru"]) == set(RT["en"]) == set(RT["pt"])


CALCIUM = {"value": "длина", "group": "кальций"}


def test_one_way_and_welch_embed_biostat_numbers() -> None:
    raw, table = _example("welham_calcium")
    runs = _runs(table, [("one_way_anova", CALCIUM, {}), ("welch_anova", CALCIUM, {})])
    text = r_script(table, raw, runs, {"file": "calcium", "rows": 20}, "ru")
    assert f'check(1, "F", {runs[0]["result"]["statistics"]["F"]!r}' in text
    assert "oneway.test(`длина` ~ `кальций`, data = d, var.equal = FALSE)" in text
    # P Геймса–Хауэлла — по формуле в R, а не округлённый rstatix (прогон 21.12: C–D 0.0227 и 0.023)
    assert "gh_p <- function" in text and 'gh_p(d, "длина", "кальций", "C", "D")' in text
    assert "gh$p.adj" not in text


def test_emmeans_gets_the_group_name_as_a_string() -> None:
    """Прогон в R 21.12: emmeans(fit, `кальций`) искал объект кальций — нужно имя строкой."""
    text = _script("welham_calcium", [("mean_comparisons", CALCIUM, {"procedure": "holm"})])
    assert 'emmeans::emmeans(fit, "кальций")' in text and 'adjust = "holm"' in text


def test_t_test_uses_r_spelling_of_two_sided() -> None:
    """Прогон в R 21.12: t.test(alternative = "two-sided") — ошибка match.arg; в R «two.sided»."""
    b = {"value": "яйца", "group": "вид"}
    text = _script("welham_beetles", [("two_sample_t", b, {"variant": "welch"}),
                                      ("two_sample_t", b, {"alternative": "less"})])
    assert 'var.equal = FALSE, alternative = "two.sided"' in text and 'alternative = "less"' in text
    assert "two-sided" not in text.split("## 1.")[1]
    assert text.count("tt$conf.int[1]") == 1  # односторонний ДИ не сверяется


def test_unsupported_settings_and_methods_are_skipped_with_a_comment() -> None:
    raw, table = _example("welham_beetles")
    runs = _runs(table, [("factorial_anova", {"value": "яйца", "factor_a": "вид", "factor_b": "скрещивание"},
                          {"transform_kind": "log10"})])
    runs.append({"method": "mann_whitney", "columns": {}, "params": {}, "result": {"statistics": {}},
                 "label": "MW"})
    text = r_script(table, raw, runs, {}, "en")
    assert RT["en"]["unsupported"] in text and RT["en"]["no_template"] in text
    assert "aov(" not in text


def test_data_block_keeps_labels_and_natural_level_order() -> None:
    raw = "доза\tу\nN120\t1,5\nN40\t2,0\nN0\t\nN40\t3,25\n".encode()
    table = parse_file(raw)
    text, classes, levels = data_block(table, [{"columns": {"group": "доза", "value": "у"}}])
    assert classes == {"доза": "character", "у": "numeric"}
    assert levels == {"доза": ["N0", "N40", "N120"]}
    assert text.splitlines()[1:] == ["N120\t1.5", "N40\t2.0", "N0\tNA", "N40\t3.25"]


@pytest.mark.parametrize("leaf", DEAD_ENDS)
def test_dead_end_scripts_name_the_map_columns(leaf: str) -> None:
    raw, table = _example("welham_calcium")
    text = dead_end_script(table, raw, leaf, CALCIUM, {"file": "calcium", "rows": 20}, "ru")
    assert RT["ru"]["dead_about"][0] in text and "sessionInfo()" in text
    assert 'RESPONSE <- "длина"' in text


@pytest.mark.parametrize("test, call", [("welch", "oneway.test("), ("f", "summary(aov("),
                                        ("kw", "kruskal.test(")])
def test_batch_checks_every_response_and_the_holm_adjustment(test: str, call: str) -> None:
    """Пакетный режим: тест каждого отклика, η² (ε²) и p.adjust с методом поправки сайта."""
    text = _script("field_trial", [("batch_group_comparison", {"group": "сорт"},
                                    {"test": test, "correction": "holm"})])
    assert text.count(call) == 3 and 'p.adjust(ps, method = "holm")' in text
    for name in ("урожай", "высота", "площадь"):
        assert f'padj["{name}"]' in text and f'"{name}: P"' in text
    assert ("ε²" in text) == (test == "kw")
    assert RT["ru"]["no_template"] not in text and RT["ru"]["unsupported"] not in text


def test_batch_with_blocks_uses_the_rcbd_model_and_fdr_is_bh() -> None:
    d = json.loads((ROOT / "content" / "examples" / "field_trial.json").read_text(encoding="utf-8"))
    rows = [[*r, str(i % 6 + 1)] for i, r in enumerate(d["rows"])]  # 6 блоков: каждый сорт по разу
    raw = "\n".join(["\t".join([*d["columns"], "блок"])] + ["\t".join(r) for r in rows]).encode()
    table = parse_file(raw)
    res = run_method(table, "batch_group_comparison", {"group": "сорт", "block": "блок"},
                     {"correction": "fdr", "responses": "урожай, высота"}, module="core.stats.batch",
                     kind="batch").to_dict()
    run = {"method": "batch_group_comparison", "columns": {"group": "сорт", "block": "блок"},
           "params": {}, "result": res, "label": "batch"}
    text = r_script(table, raw, [run], {"file": "f", "rows": 18}, "en")
    assert "aov(`урожай` ~ `блок` + `сорт`" in text and 'method = "BH"' in text
    assert res["parameters"]["test"] == "rcbd" and text.count("summary(aov(") == 2
    assert "TukeyHSD(aov(`урожай` ~ `блок` + `сорт`, data = d), which = G)" in text


@pytest.mark.parametrize("test, pairs", [("welch", "gh_p(d, Y, G, a, b)"), ("f", "TukeyHSD(aov(")])
def test_batch_checks_letters_against_pairwise_p(test: str, pairs: str) -> None:
    """Буквы каждой строки сверяются с попарными P из R."""
    text = _script("field_trial", [("batch_group_comparison", {"group": "сорт"}, {"test": test})])
    assert "cld_mismatch <- function" in text and text.count("cld_mismatch(p_of,") == 3 and pairs in text


@pytest.mark.parametrize("procedure", ["holm", "bonferroni"])
def test_kruskal_checks_h_dunn_pairs_and_letters(procedure: str) -> None:
    """Краскел–Уоллис: H, df, P; каждая пара Данна — разность рангов, z, P, P с поправкой; буквы."""
    cols = {"value": "урожай", "group": "сорт"}
    text = _script("field_trial", [("kruskal_wallis", cols, {"procedure": procedure})])
    assert "kruskal.test(`урожай` ~ `сорт`" in text and f'dunn_all(d, Y, G, prs, "{procedure}")' in text
    assert text.count('dn[') >= 12 and "cld_mismatch(p_of," in text and "FSA::dunnTest" in text


def test_kruskal_with_two_groups_has_no_dunn_block() -> None:
    cols = {"value": "яйца", "group": "вид"}
    text = _script("welham_beetles", [("kruskal_wallis", cols, {})])
    assert "kruskal.test(" in text and "dunn_pair" not in text


def test_batch_kruskal_letters_come_from_dunn() -> None:
    text = _script("field_trial", [("batch_group_comparison", {"group": "сорт"}, {"test": "kw"})])
    assert "dunn_pair <- function" in text and text.count("cld_mismatch(p_of,") == 3


def test_pca_checks_spectrum_vectors_loadings_and_scores_with_sign_alignment() -> None:
    text = _script("welham_triticum_traits", [("principal_components", {}, {})])
    assert "prcomp(X, scale. = TRUE)" in text and "sgn <- function(k)" in text
    assert 'op <- options(width = max(getOption("width"), 250L))' in text and "options(op)" in text
    assert "sum(ev > sum(ev) / ncol(X))" in text and "100 * ev[1] / sum(ev)" in text and "apply(X" not in text
    assert text.count("sgn(1) * pc$rotation[") == 5 and text.count("sgn(3) * pc$x[") == 3
    cov = _script("welham_triticum_traits", [("principal_components", {}, {"scale": "covariance"})])
    assert "prcomp(X, scale. = FALSE)" in cov


def test_manova_checks_four_statistics_and_box_with_optional_block() -> None:
    text = _script("field_trial", [("manova", {"group": "сорт"}, {"responses": "урожай, высота"})])
    assert "fit <- manova(Ym ~ `сорт`, data = dd)" in text and text.count("summary(fit, test =") == 4
    assert "box_m <- function" in text and 'bx["chi2"]' in text and "heplots::boxM" in text


def test_lda_checks_functions_coefficients_centroids_and_loo() -> None:
    text = _script("field_trial", [("discriminant_analysis", {"group": "сорт"}, {"responses": "урожай, высота"})])
    assert "MASS::lda(Ym, grouping = g)" in text and "lda(Ym, grouping = g, CV = TRUE)" in text
    assert text.count("fit$svd[") == 2 and text.count("sgn(2) * cor(Ym") == 2 and "sum(cv$class == g)" in text


def test_cluster_checks_heights_silhouette_sizes_and_rand() -> None:
    text = _script("field_trial", [("cluster_analysis", {"group": "сорт"}, {"variables": "урожай, высота"})])
    assert 'h <- hclust(D, method = "ward.D2")' in text and "cor(cophenetic(h), D)" in text
    assert "cluster::silhouette(cutree(h, 2), D)" in text and "ari(g, cl)" in text
    assert 'need <- c("cluster")' in text


def test_cluster_with_label_averages_in_r() -> None:
    text = _script("welham_triticum_traits", [("cluster_analysis", {}, {"linkage": "average"})])
    assert 'method = "average"' in text and "grp_of <- function(v) v" in text and "ari(" not in text


def test_scott_knott_checks_steps_and_groups_by_the_formula() -> None:
    text = _script("field_trial", [("mean_comparisons", {"value": "урожай", "group": "сорт"},
                                    {"procedure": "scott_knott"})])
    assert "sk_groups <- function" in text and "ScottKnott::SK(fit" in text and "emmeans" not in text
    assert text.count("sk$lambda[") == text.count("sk$p[") >= 1 and text.count("sk$group[[") == 3
    batch = _script("field_trial", [("batch_group_comparison", {"group": "сорт"},
                                     {"responses": "урожай, высота", "test": "f", "grouping": "scott_knott"})])
    assert batch.count("sk_groups <- function") == 1 and batch.count("sk$group[[") == 6 and "cld_mismatch" not in batch
