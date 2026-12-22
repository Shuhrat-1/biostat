"""Тесты каталога методов: применимость и метаданные."""

from __future__ import annotations

from core.validation.catalog import CATALOG, GROUPS, available_methods
from core.validation.parser import parse_file


def _profiles(data: bytes):
    return parse_file(data).profiles


NUMERIC_ONLY = b"x,y\n1,2\n3,4\n5,6\n7,8\n"
NUM_AND_CAT = (
    "sort,yield\n" + "\n".join(f"{'ab'[i % 2]},{i}" for i in range(20)) + "\n"
).encode("utf-8")
# Блочный дизайн: блоки и делянки закодированы числами, как в файлах книги.
BLOCKED = (
    "block,plot,sort,yield\n"
    + "\n".join(f"{b},{p},{'abcde'[p - 1]},{b * 10 + p}" for b in range(1, 5) for p in range(1, 6))
    + "\n"
).encode("utf-8")


def test_numeric_only_methods():
    """Без категориальной колонки — нет групповых методов."""
    methods = {m["method"] for m in available_methods(_profiles(NUMERIC_ONLY))}
    assert "describe_all" in methods
    assert "mean_ci" in methods
    assert "one_sample_t" in methods
    assert "simple_linear_regression" in methods  # две числовые
    assert {"regression_details", "inverse_prediction"} <= methods  # гл. 12
    assert {"regression_diagnostics", "regression_cross_validation"} <= methods  # гл. 13
    assert "one_way_anova" not in methods
    assert "two_sample_t" not in methods


def test_grouped_methods_appear():
    """С категориальной колонкой появляются сравнения групп."""
    methods = {m["method"] for m in available_methods(_profiles(NUM_AND_CAT))}
    assert "two_sample_t" in methods
    assert "mann_whitney" in methods
    assert "one_way_anova" in methods
    assert "kruskal_wallis" in methods
    assert "tukey_hsd" in methods


def test_multiple_regression_needs_three_numeric():
    """Множественная регрессия — отклик и минимум две x (гл. 14)."""
    two = {m["method"] for m in available_methods(_profiles(NUMERIC_ONLY))}
    three = {m["method"] for m in available_methods(_profiles(b"a,b,c\n1,2,3\n4,5,7\n7,9,8\n"))}
    assert "multiple_regression" not in two
    assert {"multiple_regression", "stepwise_selection"} <= three
    assert "regression_with_groups" in three  # группы числовыми кодами
    assert "regression_with_groups" not in two


def test_single_numeric_no_regression():
    """Одна числовая колонка — регрессия недоступна (нужно две)."""
    methods = {m["method"] for m in available_methods(_profiles(b"x\n1\n2\n3\n"))}
    assert "describe_all" in methods
    assert "simple_linear_regression" not in methods
    assert "regression_details" not in methods


def test_all_catalog_methods_covered():
    """Каждый метод каталога попадает хоть в какой-то состав данных."""
    num = {m["method"] for m in available_methods(_profiles(NUMERIC_ONLY))}
    cat = {m["method"] for m in available_methods(_profiles(NUM_AND_CAT))}
    blocked = {m["method"] for m in available_methods(_profiles(BLOCKED))}
    covered = num | cat | blocked
    all_methods = {spec.method for spec in CATALOG}
    assert all_methods == covered


def test_params_present():
    """Методы с параметрами отдают их описание."""
    methods = {m["method"]: m for m in available_methods(_profiles(NUMERIC_ONLY))}
    one_sample = methods["one_sample_t"]
    param_names = {p["name"] for p in one_sample["params"]}
    assert "popmean" in param_names
    assert "alternative" in param_names


def test_n_groups_constraint():
    """Двухгрупповые методы помечены n_groups=2."""
    methods = {m["method"]: m for m in available_methods(_profiles(NUM_AND_CAT))}
    assert methods["two_sample_t"]["n_groups"] == 2
    assert methods["mann_whitney"]["n_groups"] == 2
    assert methods["one_way_anova"]["n_groups"] is None


def test_catalog_translations():
    """Метки, группы и описания переводятся на en и pt."""
    profiles = _profiles(NUM_AND_CAT)
    en = {m["method"]: m for m in available_methods(profiles, "en")}
    pt = {m["method"]: m for m in available_methods(profiles, "pt")}
    assert en["one_way_anova"]["label"] == "One-way ANOVA"
    assert en["one_way_anova"]["group"] == "Multi-group comparison"
    assert pt["one_way_anova"]["label"] == "ANOVA a um fator"
    # Русский по умолчанию.
    ru = {m["method"]: m for m in available_methods(profiles)}
    assert ru["one_way_anova"]["label"] == "Однофакторный ANOVA"


def test_catalog_translation_fallback():
    """Неизвестный язык откатывается к русскому ключу без падения."""
    methods = available_methods(_profiles(NUMERIC_ONLY), "xx")
    assert methods  # не пусто, не упало


def test_grouped_by_known_groups():
    """Все группы методов входят в объявленный список GROUPS."""
    for spec in CATALOG:
        assert spec.group in GROUPS


def test_needs_populated():
    """Слоты заполнены реальными именами колонок."""
    methods = {m["method"]: m for m in available_methods(_profiles(NUM_AND_CAT))}
    anova = methods["one_way_anova"]
    assert "sort" in anova["needs"]["group"]
    assert "yield" in anova["needs"]["value"]


def test_catalog_params_match_function_signatures():
    """Каждый параметр каталога существует в сигнатуре своей функции.

    Ловит рассинхрон имён (баг: каталог слал 'level', а регрессия
    принимает 'ci_level').
    """
    import importlib
    import inspect

    # Метод -> модуль ядра (соответствует METHOD_MODULES в мосте).
    modules = {
        "describe_all": "core.stats.descriptive",
        "mean_ci": "core.stats.descriptive",
        "normality_test": "core.stats.diagnostics",
        "one_sample_t": "core.stats.hypothesis",
        "two_sample_t": "core.stats.hypothesis",
        "mann_whitney": "core.stats.hypothesis",
        "paired_t": "core.stats.hypothesis",
        "wilcoxon": "core.stats.hypothesis",
        "one_way_anova": "core.stats.anova",
        "tukey_hsd": "core.stats.anova",
        "kruskal_wallis": "core.stats.anova",
        "treatment_means": "core.stats.anova",
        "anova_permutation_test": "core.stats.anova_checks",
        "bartlett_test": "core.stats.anova_checks",
        "anova_residuals": "core.stats.anova_checks",
        "transformed_means": "core.stats.transforms",
        "rcbd_anova": "core.stats.blocking",
        "rcbd_subsampling_anova": "core.stats.blocking",
        "factorial_anova": "core.stats.factorial",
        "nested_anova": "core.stats.factorial",
        "treatment_contrasts": "core.stats.contrasts",
        "polynomial_contrasts": "core.stats.contrasts",
        "mean_comparisons": "core.stats.multcomp",
        "batch_group_comparison": "core.stats.batch",
        "principal_components": "core.stats.pca",
        "manova": "core.stats.manova",
        "discriminant_analysis": "core.stats.lda",
        "cluster_analysis": "core.stats.cluster",
        "latin_square_anova": "core.stats.designs",
        "split_plot_anova": "core.stats.designs",
        "strip_plot_anova": "core.stats.strip_plot",
        "stability_regression": "core.stats.stability",
        "heritability": "core.stats.heritability",
        "alpha_lattice_anova": "core.stats.alpha_lattice",
        "augmented_rcbd": "core.stats.augmented",
        "path_analysis": "core.stats.path_analysis",
        "kaplan_meier": "core.stats.survival",
        "cox_regression": "core.stats.cox",
        "censored_regression": "core.stats.tobit",
        "censored_km": "core.stats.censored_km",
        "serial_regression": "core.stats.serial",
        "cohen_kappa": "core.stats.kappa",
        "icc": "core.stats.icc",
        "bland_altman": "core.stats.bland_altman",
        "cochran_q": "core.stats.cochran",
        "partial_correlation": "core.stats.partial",
        "kendall_correlation": "core.stats.kendall",
        "bibd_anova": "core.stats.designs",
        "replication_power": "core.stats.power",
        "equivalence_test": "core.stats.power",
        "unbalanced_anova": "core.stats.unbalanced",
        "simple_linear_regression": "core.stats.regression",
        "regression_details": "core.stats.linear_regression",
        "inverse_prediction": "core.stats.linear_regression",
        "regression_diagnostics": "core.stats.regression_checks",
        "regression_cross_validation": "core.stats.regression_checks",
        "multiple_regression": "core.stats.multiple_regression",
        "x_transform_regression": "core.stats.curves",
        "polynomial_regression": "core.stats.curves",
        "trigonometric_regression": "core.stats.curves",
        "nonlinear_regression": "core.stats.nonlinear",
        "curve_comparison": "core.stats.nonlinear",
        "smooth_curve": "core.stats.smoothing",
        "response_surface": "core.stats.response_surface",
        "glm_analysis": "core.stats.glm",
        "beta_regression": "core.stats.beta_regression",
        "count_regression": "core.stats.counts",
        "glmm_analysis": "core.stats.glmm",
        "ordinal_regression": "core.stats.categorical",
        "contingency_test": "core.stats.categorical",
        "frequency_table": "core.stats.frequency",
        "describe_by_group": "core.stats.group_summary",
        "welch_anova": "core.stats.oneway",
        "rm_anova": "core.stats.repeated",
        "spearman_correlation": "core.stats.correlation",
        "one_sample_wilcoxon": "core.stats.hypothesis",
        "friedman": "core.stats.friedman",
        "mcnemar_test": "core.stats.proportions",
        "two_proportions": "core.stats.proportions",
        "one_proportion": "core.stats.proportions",
        "simple_effects": "core.stats.simple_effects",
        "chi2_goodness_of_fit": "core.stats.goodness_of_fit",
        "scheffe_test": "core.stats.oneway",
        "sampling_scheme_power": "core.stats.sampling",
        "curve_in_blocks": "core.stats.curve_designs",
        "nonlinear_in_blocks": "core.stats.curve_designs",
        "regression_subsets": "core.stats.multiple_regression",
        "stepwise_selection": "core.stats.multiple_regression",
        "model_cross_validation": "core.stats.multiple_regression",
        "regression_with_groups": "core.stats.regression_groups",
        "blocked_regression": "core.stats.ancova",
        "ancova": "core.stats.ancova",
        "mixed_model": "core.stats.mixed",
        "pearson_correlation": "core.stats.correlation",
        "gge_biplot": "core.stats.gge",
        "ammi_analysis": "core.stats.ammi",
        "replication_plan": "core.stats.power_plan",
        "split_plot_plan": "core.stats.power_plan",
    }
    for spec in CATALOG:
        if not spec.params:
            continue
        fn = getattr(importlib.import_module(modules[spec.method]), spec.method)
        sig = set(inspect.signature(fn).parameters)
        for param in spec.params:
            assert param.name in sig, (
                f"{spec.method}: параметр '{param.name}' отсутствует "
                f"в сигнатуре {sorted(sig)}"
            )


def test_blocked_methods_accept_numeric_block_codes():
    """Блоки 1…4 типизируются как числа — слот блока должен их предлагать."""
    methods = {m["method"]: m for m in available_methods(_profiles(BLOCKED))}
    rcbd = methods["rcbd_anova"]
    assert "block" in rcbd["needs"]["block"]
    assert rcbd["needs"]["group"] == ["sort"]
    assert "rcbd_subsampling_anova" in methods


def test_blocked_methods_hidden_without_enough_columns():
    """Двух колонок мало для блочного анализа (нужны отклик, варианты, блоки)."""
    methods = {m["method"] for m in available_methods(_profiles(NUM_AND_CAT))}
    assert "rcbd_anova" not in methods


def test_structured_methods_optional_slots():
    """Третий фактор и блок необязательны: отклик + 2 фактора достаточно."""
    data = b"a,b,y\n" + b"".join(f"{i % 2},{i % 3},{i}\n".encode() for i in range(12))
    methods = {m["method"]: m for m in available_methods(_profiles(data))}
    fac = methods["factorial_anova"]
    # + колонки расположения на поле (только для карты остатков, патч 217).
    assert fac["optional_slots"] == ["factor_c", "block", "field_row", "field_col"]
    assert set(fac["needs"]) == {"value", "factor_a", "factor_b", "factor_c", "block",
                                 "field_row", "field_col"}
    assert methods["nested_anova"]["optional_slots"] == ["block"]
    assert methods["mean_ci"]["optional_slots"] == []


def test_structured_methods_hidden_with_two_columns():
    methods = {m["method"] for m in available_methods(_profiles(NUM_AND_CAT))}
    assert "factorial_anova" not in methods
    assert "nested_anova" not in methods


def test_contrast_methods_available_with_two_columns():
    """Контрасты и сравнения средних: отклик + варианты, блок необязателен."""
    methods = {m["method"]: m for m in available_methods(_profiles(NUM_AND_CAT))}
    for name in ("treatment_contrasts", "polynomial_contrasts", "mean_comparisons"):
        assert methods[name]["optional_slots"] == ["block"]
    params = {p["name"]: p for p in methods["mean_comparisons"]["params"]}
    assert params["control"]["kind"] == "text"
    assert "dunnett" in params["procedure"]["options"]


def test_design_methods_need_structure_columns():
    """Латинский квадрат и split-plot: ≥ 4 и ≥ 3 колонок; BIBD — отклик, варианты, блоки."""
    two = {m["method"] for m in available_methods(_profiles(NUM_AND_CAT))}
    assert not {"latin_square_anova", "split_plot_anova", "bibd_anova"} & two
    blocked = {m["method"]: m for m in available_methods(_profiles(BLOCKED))}
    assert blocked["split_plot_anova"]["optional_slots"] == ["block", "whole_plot",
                                                             "field_row", "field_col"]
    assert blocked["latin_square_anova"]["optional_slots"] == ["factor_b"]
    assert "bibd_anova" in blocked


def test_power_and_equivalence_available_with_two_columns():
    methods = {m["method"]: m for m in available_methods(_profiles(NUM_AND_CAT))}
    assert methods["replication_power"]["optional_slots"] == ["block"]
    assert methods["equivalence_test"]["optional_slots"] == ["factor_b", "factor_c", "block"]


def test_unbalanced_anova_needs_only_value_and_factor():
    methods = {m["method"]: m for m in available_methods(_profiles(NUM_AND_CAT))}
    assert methods["unbalanced_anova"]["optional_slots"] == [
        "factor_b", "factor_c", "block", "extraneous"]


def test_methods_that_pick_columns_themselves_need_numeric_ones() -> None:
    """Без файла — только планирование: раньше первым открывался кластерный анализ, хотя данных нет."""
    from core.validation.parser import parse_file, suggest_methods
    assert {m["method"] for m in suggest_methods([])} == {"replication_plan", "split_plot_plan", "sampling_scheme_power"}
    labels = {m["method"] for m in suggest_methods(parse_file(b"a\tb\nx\tq\ny\tw\nx\tq\n").profiles)}
    assert not labels & {"cluster_analysis", "principal_components", "icc", "manova", "discriminant_analysis", "batch_group_comparison"}
    one = {m["method"] for m in suggest_methods(parse_file(b"g\ty\na\t1.5\nb\t2.5\na\t3.7\nb\t4.1\n").profiles)}
    assert {"cluster_analysis", "batch_group_comparison"} <= one and not one & {"principal_components", "icc", "manova"}
