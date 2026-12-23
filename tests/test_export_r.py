"""R-скрипт журнала (core/export_r.py): независимая перепроверка средствами R.

Числа сверены прогоном в R 21.12.2026 (biofolder/r-check4: calcium, beetles, rcbd_s13, triticum,
wine). Здесь — то, что можно проверить без R: состав шаблонов, данные, вызовы и ошибки, найденные
тем прогоном (имя группы в emmeans, «two.sided» в t.test, P Геймса–Хауэлла без округления rstatix).
"""

import json
import re
from pathlib import Path

import pytest

from core.export_r import TEMPLATES, data_block, r_script
from core.export_r_texts import RT
from core.runner import run_method
from core.validation.parser import parse_file

ROOT = Path(__file__).resolve().parents[1]
BRIDGE = (ROOT / "web" / "src" / "pyodide" / "bridge.ts").read_text(encoding="utf-8")
KIND = {"one_way_anova": "many_groups", "welch_anova": "many_groups", "tukey_hsd": "many_groups",
        "two_sample_t": "two_groups", "rcbd_anova": "blocked", "factorial_anova": "structured",
        "mean_comparisons": "structured", "simple_linear_regression": "xy", "batch_group_comparison": "batch",
        "kruskal_wallis": "many_groups", "principal_components": "multivariate", "manova": "batch",
        "discriminant_analysis": "batch", "cluster_analysis": "clusters", "strip_plot_anova": "structured",
        "stability_regression": "structured", "heritability": "structured",
        "alpha_lattice_anova": "structured", "augmented_rcbd": "structured", "path_analysis": "path", "kaplan_meier": "categorical",
        "cox_regression": "by_table", "censored_regression": "by_table",
        "censored_km": "by_table", "serial_regression": "by_table", "cohen_kappa": "by_table", "icc": "by_table", "bland_altman": "by_table", "cochran_q": "by_table", "partial_correlation": "by_table", "kendall_correlation": "xy"}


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
    assert "two-sided" not in text.split("CHECKS <- list()")[1]
    assert text.count("tt$conf.int[1]") == 1  # односторонний ДИ не сверяется


def test_refused_runs_and_unknown_methods_are_skipped_with_a_comment() -> None:
    raw, table = _example("welham_beetles")
    runs = _runs(table, [("factorial_anova", {"value": "яйца", "factor_a": "вид", "factor_b": "скрещивание"},
                          {"transform_kind": "logit"})])  # счёты вне (0, 1): метод отказывает
    runs.append({"method": "future_method", "columns": {}, "params": {}, "result": {"statistics": {}},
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


# --- Простые методы (core/export_r_basic.py) -------------------------------------------------------

BASIC_KIND = {"describe_all": "summary", "describe_by_group": "structured", "mean_ci": "single", "normality_test": "single",
              "one_sample_t": "single", "one_sample_wilcoxon": "single", "paired_t": "paired", "wilcoxon": "paired",
              "mann_whitney": "two_groups", "pearson_correlation": "xy", "spearman_correlation": "xy",
              "bartlett_test": "many_groups", "rm_anova": "structured", "friedman": "structured",
              **{m: "categorical" for m in ("one_proportion", "two_proportions", "mcnemar_test", "chi2_goodness_of_fit",
                                            "contingency_test", "frequency_table")}}


def _balanced_brackets(text: str) -> bool:
    """Скобки кода закрыты в своём порядке (строки и комментарии не считаются)."""
    code = re.sub(r'r"---\(.*?\)---"', '""', text, flags=re.S)
    code = "\n".join(re.sub(r"#.*", "", re.sub(r'"(?:\\.|[^"\\])*"|`[^`]*`', "S", line)) for line in code.splitlines())
    stack, pairs = [], {")": "(", "]": "[", "}": "{"}
    for char in code:
        if char in "([{":
            stack.append(char)
        elif char in pairs and (not stack or stack.pop() != pairs[char]):
            return False
    return not stack


DESIGN_KIND = {**{m: "many_groups" for m in ("treatment_means", "scheffe_test", "anova_permutation_test", "anova_residuals", "transformed_means")},
               **{m: "structured" for m in ("treatment_contrasts", "polynomial_contrasts", "equivalence_test", "simple_effects", "nested_anova",
                                            "latin_square_anova", "split_plot_anova", "bibd_anova", "unbalanced_anova", "replication_power")},
               **{m: "planning" for m in ("replication_plan", "split_plot_plan", "sampling_scheme_power")}, "rcbd_subsampling_anova": "blocked"}
REGRESSION_KIND = {**{m: "xy" for m in ("regression_details", "inverse_prediction", "regression_diagnostics", "regression_cross_validation", "x_transform_regression",
                                       "polynomial_regression", "trigonometric_regression", "nonlinear_regression", "smooth_curve", "curve_comparison")},
                   **{m: "multi" for m in ("multiple_regression", "regression_subsets", "stepwise_selection", "model_cross_validation", "response_surface")},
                   "regression_with_groups": "multi_group", "blocked_regression": "structured", "ancova": "structured"}
MODEL_KIND = {**{m: "structured" for m in ("glm_analysis", "count_regression", "beta_regression", "glmm_analysis")}, "ordinal_regression": "categorical"}
MIXED_KIND = {m: "structured" for m in ("mixed_model", "curve_in_blocks", "nonlinear_in_blocks", "gge_biplot", "ammi_analysis")}
KINDS = {**BASIC_KIND, **DESIGN_KIND, **REGRESSION_KIND, **MODEL_KIND, **MIXED_KIND}
EXTRA = {"chi2_goodness_of_fit": {"proportions": ""}, "response_surface": {"error_ms": 1.0, "error_df": 30}}  # в таблице замеров повторов нет


def _basic_run(method: str, params: dict | None = None, cols: dict | None = None, table=None) -> tuple:
    from tests.bridge_runner import CASES, table as bench, to_csv
    _, roles, kwargs = CASES.get(method, ("main", {}, {"variation": 4.0, "sigma2_w": 1.0, "delta": 3.0}))  # split_plot_plan
    parsed = None if KINDS[method] == "planning" else table or parse_file(to_csv(bench(method, 120 if method in MIXED_KIND else 24)))
    roles, kwargs = cols or roles, {**kwargs, **(params or {})}
    module = re.search(rf'\n  {method}: "([\w.]+)"', BRIDGE).group(1)
    res = run_method(parsed, method, roles, kwargs, module=module, kind=KINDS[method]).to_dict()
    return parsed, {"method": method, "columns": roles, "params": kwargs, "result": res, "label": method}


@pytest.mark.parametrize("lang", ["ru", "en", "pt"])
@pytest.mark.parametrize("method", sorted(KINDS))
def test_templates_check_the_main_numbers(method: str, lang: str) -> None:
    table, run = _basic_run(method, EXTRA.get(method))
    text = r_script(table, None, [run], {}, lang)
    assert RT[lang]["no_template"] not in text and RT[lang]["unsupported"] not in text
    assert _balanced_brackets(text) and "two-sided" not in text.split("CHECKS <- list()")[1]
    assert len(re.findall(r"check(?:_p|_all)?\(1, ", text)) >= 3
    if run["result"]["p_value"] is not None and method not in ("anova_permutation_test", "rcbd_subsampling_anova"):
        assert repr(run["result"]["p_value"]) in text
    assert not re.search(r"\bnan\b", re.sub(r'"[^"]*"', "", text.split("prelude")[-1].split("CHECKS <- list()")[1]))


def test_basic_module_has_a_kind_for_every_method() -> None:
    from core.export_r_basic import BASIC
    from core.export_r_designs import DESIGNS
    from core.export_r_mixed import MIXED
    from core.export_r_models import MODELS
    from core.export_r_regression import REGRESSION
    assert set(BASIC) == set(BASIC_KIND) and set(DESIGNS) == set(DESIGN_KIND) and set(REGRESSION) == set(REGRESSION_KIND)
    assert set(MODELS) == set(MODEL_KIND) and set(MIXED) == set(MIXED_KIND)


def test_a_dose_is_a_factor_in_anova_and_a_number_in_regression() -> None:
    """Одна колонка в двух ролях: до 22.12.2026 регрессия по дозе в R шла по фактору — ложные расхождения."""
    raw = "доза\tу\n0\t1\n0\t2\n2,5\t3\n2,5\t5\n10\t9\n10\t7\n".encode()
    table = parse_file(raw)
    runs = _runs(table, [("one_way_anova", {"value": "у", "group": "доза"}, {}),
                         ("simple_linear_regression", {"x": "доза", "y": "у"}, {})])
    first, second = r_script(table, raw, runs, {}, "ru").split("## Прогон 2")
    assert 'levels = c("0", "2,5", "10")' in first and "d_all" not in first
    assert 'd[["доза"]] <- c(0.0, 2.5, 10.0)[d[["доза"]]]' in second and "d <- d_all" in second


def test_binary_codes_stay_labels_for_proportions() -> None:
    """Отклик 0/1 — числовая колонка, но доля считается по меткам."""
    table = parse_file("группа\tисход\nа\t1\nа\t0\nа\t1\nб\t0\nб\t0\nб\t1\n".encode())
    _, run = _basic_run("two_proportions", {"success": "1"}, {"response": "исход", "group": "группа"}, table)
    text = r_script(table, None, [run], {}, "en")
    assert '"исход" = "character"' in text and 'k$r == "1"' in text


def test_exact_rank_p_is_recomputed_by_convolution_and_confirmed_without_ties() -> None:
    for method, name in (("wilcoxon", "signed_p"), ("mann_whitney", "ranksum_p")):
        table, run = _basic_run(method)
        text = r_script(table, None, [run], {}, "en")
        assert f"{name} <- function" in text and "anyDuplicated" in text and "wilcox.test(" in text


def test_planning_script_has_no_data_block() -> None:
    _, run = _basic_run("replication_plan", {"alternative": "less"})
    text = r_script(None, None, [run], {}, "ru")
    assert "read.delim" not in text and "power <- function" in text and "power(-10.0, e, v" in text


def test_transformed_response_is_repeated_in_r() -> None:
    for kind, code in (("ln", "y = log((d"), ("sqrt", "y = sqrt((d"), ("log10", "y = log10((d")):
        table, run = _basic_run("latin_square_anova", {"transform_kind": kind, "offset": 0.5})
        assert code in r_script(table, None, [run], {}, "en")


def test_split_plot_uses_the_error_of_its_stratum() -> None:
    table, run = _basic_run("split_plot_anova")
    text = r_script(table, None, [run], {}, "en")
    assert 'fv("a", "wp")' in text and 'fv("b", "Residuals")' in text and "Error(wp)" in text


def test_type_two_ss_puts_the_term_after_its_peers() -> None:
    table, run = _basic_run("unbalanced_anova")
    text = r_script(table, None, [run], {}, "en")
    assert "h <- dev(y ~ b) - dev(y ~ b + a)" in text and "expand.grid(a = levels(k$a), b = levels(k$b))" in text


def test_planning_without_a_file_has_the_r_button_and_no_empty_n() -> None:
    app = (ROOT / "web" / "src" / "App.tsx").read_text(encoding="utf-8")
    assert "onRScript={exportRScript}" in app  # и без таблицы: у планирования свой шаблон
    assert "result.n != null" in (ROOT / "web" / "src" / "components.tsx").read_text(encoding="utf-8")


def _xy_table(text: str):
    return parse_file(("x\ty\n" + text).encode())


def test_nls_starts_from_rounded_estimates_and_refits() -> None:
    _, run = _basic_run("nonlinear_regression")
    table, run = _basic_run("nonlinear_regression", {"model": "logistic"}, {"x": "x", "y": "ycurve"})
    text = r_script(table, None, [run], {}, "en")
    start = re.search(r"start = list\(([^)]*)\)", text).group(1)
    assert "nls(y ~ al + be / (1 + exp(-ga * (x - de)))" in text and all(len(v.split("=")[1].strip(" -").replace(".", "").lstrip("0").split("e")[0].rstrip("0")) <= 3 for v in start.split(","))


def test_groups_with_parallel_lines_compare_intercepts() -> None:
    rows = [f"{x}\t{2 + 3 * (g == 'b') + 0.5 * x + 0.1 * ((x * 7) % 3 - 1)}\t{g}" for g in "ab" for x in range(8)]
    table = parse_file(("x\ty\tg\n" + "\n".join(rows)).encode())
    _, run = _basic_run("regression_with_groups", {"variables": "x"}, {"y": "y", "group": "g"}, table)
    assert run["result"]["parameters"]["model_type"] == "parallel_lines"
    text = r_script(table, None, [run], {}, "ru")
    assert "0 + g + x1" in text and 'names(coef(fit)) == "gb"' in text and '"b − a"' in text


def test_folds_of_the_site_are_used_in_r() -> None:
    """Перекрёстная проверка моделей: части — из генератора NumPy; каждая строка попадает в проверку один раз."""
    table, run = _basic_run("model_cross_validation", {"models": "x | x, x2", "k_folds": 3})
    text = r_script(table, None, [run], {}, "en")
    rows = [int(v) for part in re.findall(r"c\(([\d, ]+)\)", re.search(r"folds <- list\((.*?)\); test", text).group(1)) for v in part.split(",")]
    assert sorted(rows) == list(range(1, run["result"]["n"] + 1))


def test_aic_selection_is_compared_with_step() -> None:
    table, run = _basic_run("stepwise_selection", {"criterion": "AIC", "strategy": "backward"})
    text = r_script(table, None, [run], {}, "en")
    assert 'direction = "backward"' in text and "setequal(attr(terms(s)" in text


def test_factor_lines_follow_the_file_columns() -> None:
    """Порядок строк factor() не зависит от хеша множества — иначе скрипт менялся от запуска к запуску."""
    table, run = _basic_run("latin_square_anova")
    text = r_script(table, None, [run], {}, "en")
    lines = re.findall(r'^d\[\["(\w+)"\]\] <- factor', text, flags=re.M)
    assert len(lines) >= 3 and lines == [n for n in table.header if n in lines]


@pytest.mark.parametrize("method", sorted(KINDS))
def test_no_assignment_inside_call_arguments(method: str) -> None:
    """R вычисляет аргументы лениво: f(o <- lm(…), g(o)) может обратиться к o раньше присваивания."""
    params = {**EXTRA.get(method, {}), **({"scheme": "loo"} if method == "regression_cross_validation" else {})}
    table, run = _basic_run(method, params)
    code = re.sub(r'"(?:[^"\\]|\\.)*"', '""', r_script(table, None, [run], {}, "en").split("CHECKS <- list()")[1])
    assert not re.findall(r"[\w.]+\(\w+ <- ", code)


def _model_table():
    rows = [f"{a}\t{b}\t{x}\t{round(20 / (1 + 2.718 ** (1.2 - 0.3 * x - 0.6 * (a == 'n1') + 0.2 * (i % 3 - 1))))}\t{'да' if (i * 7 + x) % 5 > 1 else 'нет'}\t{(i * x) % 4 + (a == 'n1') * 2}"
            for i, (a, b, x) in enumerate((a, b, x) for a in ("n0", "n1", "n2") for b in ("сухо", "полив") for x in range(1, 7))]
    return parse_file(("сорт\tвода\tдоза\tпогибло\tисход\tсчёт\n" + "\n".join(rows)).encode())


def test_model_coefficients_are_matched_by_r_names() -> None:
    """A × B: в R первый фактор меняется быстрее, на сайте — второй; по месту SE встали бы не к тем оценкам."""
    table, run = _basic_run("glm_analysis", {"n_trials": 20}, {"value": "погибло", "factor_a": "сорт", "factor_b": "вода"}, _model_table())
    text = r_script(table, None, [run], {}, "ru")
    assert '"сорт n1.вода сухо" = "an1:bсухо"' in text and '"сорт n2" = "an2"' in text


def test_label_outcome_of_a_glm_stays_text() -> None:
    table, run = _basic_run("glm_analysis", {"success": "да"}, {"value": "исход", "covariate": "доза"}, _model_table())
    text = r_script(table, None, [run], {}, "en")
    assert '"исход" = "character"' in text and 'as.numeric(d[["исход"]] == "да")' in text and "k$m <- 1" in text


def test_doses_and_lack_of_fit_of_a_glm() -> None:
    cols = {"value": "погибло", "factor_a": "сорт", "covariate": "доза"}
    table, run = _basic_run("glm_analysis", {"n_trials": 20, "dose_for_p": "0.5", "interactions": "no", "covariate_transform": "ln"}, cols, _model_table())
    text = r_script(table, None, [run], {}, "en")
    assert "back <- function(w) exp(w)" in text and '"n0, p = 0.5"' in text
    table, run = _basic_run("glm_analysis", {"n_trials": 20, "lack_of_fit": "yes"}, cols, _model_table())
    text = r_script(table, None, [run], {}, "en")
    assert "k$lof <- factor(" in text and "levels_at(~" not in text  # уровни lof зависят от x — средних нет


def test_negative_component_is_not_compared_with_lme4() -> None:
    table, run = _basic_run("mixed_model")
    assert min(r["estimate"] for r in run["result"]["parameters"]["variance_components"]) < 0
    text = r_script(table, None, [run], {}, "en")
    assert "lme4::lmer(" not in text and RT["en"]["no_lme4"] in text and "reml <- function" in text


def test_every_method_of_the_site_has_an_r_template() -> None:
    from core.export_r import TEMPLATES
    methods = re.findall(r'^  (\w+): "core\.stats', BRIDGE, flags=re.M)
    assert len(TEMPLATES) == 98 and set(methods) - set(TEMPLATES) == {"diagnose"}  # диагностика — не метод анализа


def _golden_script(name: str) -> str:
    from tools import r_check
    return r_check.script(name, r_check.load(name))


def test_pairs_are_found_whatever_r_calls_them() -> None:
    """Дозы 0, 40: emmeans пишет «доза0 - доза40»; N40 и N120: порядок уровней в TukeyHSD не тот, что на сайте."""
    names = 'pr$contrast <- combn(as.character(as.data.frame(em)[[1]]), 2, paste, collapse = " - ")'
    assert names in _golden_script("h_rcbd")
    assert "gr[[1]] == A2 & gr[[2]] == B1" in _golden_script("h_strip")
    tukey = _golden_script("h_groups")
    assert 'tk_of("N120", "N40", "diff")' in tukey and 'tk["' not in tukey


def test_polynomial_predictions_use_the_orthogonal_basis() -> None:
    """predict() по степеням «года» останавливался: «singular matrix»; VIF — без обращения матрицы корреляций."""
    text = _golden_script("g_years")
    assert text.index("fit <- o") < text.index("pr <- pred(fit") and "solve(cor(outer" not in text


def test_reml_in_r_does_not_depend_on_the_units_of_the_response() -> None:
    text = _golden_script("g_units")
    assert "inv_sc(crossprod(X, Vi %*% X))" in text and "max(1, abs(th))" not in text and "= 1e-06, \"2\" = 1e-06" not in text


def test_a_lattice_without_block_variance_is_checked_against_lm() -> None:
    text = _golden_script("h_lattice_gaps")
    assert "lme4::lmer" not in text and "σ² блока = 0" in text
