"""Числа примера для страниц методов — расчётом ядра, не вручную.

Данные — content/examples/<name>.json (копия ROWS из web/src/exampleData.ts; тест
сверяет копию). Для каждого метода — свой расчёт в RUNNERS: какие функции ядра
вызвать и какие величины отдать странице (⟦имя⟧ в тексте и TeX).
"""

from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXAMPLES = ROOT / "content" / "examples"


def load_example(name: str) -> dict:
    return json.loads((EXAMPLES / f"{name}.json").read_text(encoding="utf-8"))


def column(example: dict, name: str) -> list[str]:
    i = example["columns"].index(name)
    return [row[i] for row in example["rows"]]


def numbers(values: list[str]) -> list[float]:
    """Числа с десятичной запятой, как в примере сайта («5,2»)."""
    return [float(v.replace(",", ".")) for v in values]


def groups_of(example: dict, response: str, factor: str) -> list[tuple[str, list[float]]]:
    """(уровень фактора, значения отклика) в порядке первого появления — как в ядре."""
    out: dict[str, list[float]] = {}
    for level, y in zip(column(example, factor), numbers(column(example, response))):
        out.setdefault(level, []).append(y)
    return list(out.items())


def _one_way(cfg: dict) -> dict:
    """one_way_anova + SED и LSD из treatment_means (в one_way_anova их нет)."""
    from core.stats.anova import one_way_anova, treatment_means

    groups = groups_of(load_example(cfg["data"]), cfg["response"], cfg["factor"])
    labels, samples = [g for g, _ in groups], [y for _, y in groups]
    result = one_way_anova(*samples, labels=labels)
    means = treatment_means(*samples, labels=labels)
    values = {k: v for k, v in result.statistics.items() if isinstance(v, (int, float))}
    values |= {"p": result.p_value, "eta2": values["eta_squared"], "omega2": values["omega_squared"],
               "sed": means.statistics["sed"], "lsd": means.statistics["lsd"],
               "t": len(samples), "N": sum(len(s) for s in samples),
               "anova_table": result.parameters["anova_table"], "groups": groups}
    for est in result.estimates:
        label = est.name.removeprefix("mean_")
        values[f"mean_{label}"], values[f"se_{label}"] = est.value, est.std_error
    sizes = {len(s) for s in samples}
    if len(sizes) == 1:
        values["n_group"] = sizes.pop()
    return values


def _levels(cfg: dict) -> list[tuple[str, list[float]]]:
    """Группы примера; levels в cfg — взять только эти уровни (в их порядке)."""
    groups = dict(groups_of(load_example(cfg["data"]), cfg["response"], cfg["factor"]))
    return [(lv, groups[lv]) for lv in cfg.get("levels", groups)]


def _scalars(stats: dict) -> dict:
    return {k: v for k, v in stats.items() if isinstance(v, (int, float))}


def _two_sample(cfg: dict) -> dict:
    """two_sample_t на двух уровнях примера (cfg["levels"])."""
    from core.stats.hypothesis import two_sample_t

    groups = _levels(cfg)
    (_, a), (_, b) = groups
    result = two_sample_t(a, b)
    return _scalars(result.statistics) | {"p": result.p_value, "variant": result.parameters["variant"],
                                          "groups": groups, "n_a": len(a), "n_b": len(b)}


def _welch(cfg: dict) -> dict:
    """welch_anova; для сравнения — обычный F и Бартлетт (variance_rule) на тех же данных."""
    from core.stats.anova import one_way_anova
    from core.stats.oneway import welch_anova
    import numpy as np

    from core.stats.variance_rule import bartlett, spreads_of

    groups = _levels(cfg)
    labels, samples = [g for g, _ in groups], [y for _, y in groups]
    result, classic = welch_anova(*samples, labels=labels), one_way_anova(*samples, labels=labels)
    x2, crit = bartlett(spreads_of([np.asarray(y) for y in samples]))
    values = _scalars(result.statistics) | {
        "p": result.p_value, "F_classic": classic.statistics["F"], "p_classic": classic.p_value,
        "df_classic_between": classic.statistics["df_between"], "df_classic_within": classic.statistics["df_within"],
        "bartlett_x2": x2, "bartlett_crit": crit, "groups": groups}
    return values | _sizes(samples)


def _permutation(cfg: dict) -> dict:
    """anova_permutation_test с фиксированным seed (страница воспроизводима)."""
    import numpy as np

    from core.stats.anova_checks import _n_arrangements, anova_permutation_test

    groups = _levels(cfg)
    result = anova_permutation_test(*[y for _, y in groups], labels=[g for g, _ in groups],
                                    n_permutations=cfg.get("n_permutations", 999), seed=cfg["seed"])
    samples = [np.asarray(y, dtype=float) for _, y in groups]
    return _scalars(result.statistics) | {"p": result.p_value, "seed": result.seed,
                                          "n_permutations": result.parameters["n_permutations"],
                                          "exact": result.parameters["exact"],
                                          "arrangements": _n_arrangements(samples),
                                          "groups": groups} | _sizes([y for _, y in groups])


def _sizes(samples: list[list[float]]) -> dict:
    sizes = {len(s) for s in samples}
    return {"t": len(samples), "N": sum(len(s) for s in samples)} | ({"n_group": sizes.pop()} if len(sizes) == 1 else {})


def _estimates(result, prefix: str = "") -> dict:
    """Оценки результата: <name> — значение, <name>_lo / _hi — границы ДИ (если есть)."""
    out = {}
    for est in result.estimates:
        out[prefix + est.name] = est.value
        if est.ci_lower is not None:
            out[f"{prefix}{est.name}_lo"], out[f"{prefix}{est.name}_hi"] = est.ci_lower, est.ci_upper
    return out


def _kruskal(cfg: dict) -> dict:
    """kruskal_wallis: H, поправка на совпадения, суммы рангов, медианы групп."""
    from core.stats.anova import kruskal_wallis

    groups = _levels(cfg)
    result = kruskal_wallis(*[y for _, y in groups], labels=[g for g, _ in groups])
    dunn = {}  # тест Данна: rd_/z_/p_/padj_<g1>_<g2> и se_dunn (у равных n один на все пары)
    for c in result.parameters.get("comparisons", []):
        pair = f"{c['group1']}_{c['group2']}"
        dunn |= {f"rd_{pair}": c["rank_diff"], f"z_{pair}": c["z"], f"p_{pair}": c["p"],
                 f"padj_{pair}": c["p_adj"], "se_dunn": c["se"]}
    return (_scalars(result.statistics) | _estimates(result) | {"p": result.p_value, "groups": groups}
            | _sizes([y for _, y in groups]) | dunn)


# Предупреждения о дисперсиях one_way_anova (_check_variances, _warn_two_groups) — их же
# выдаёт transformed_means на шкале анализа; тест сверяет набор с исходником ядра.
VARIANCE_WARNINGS = {"variance_heterogeneity", "variance_grows_with_mean", "variance_grows_with_mean_three",
                     "variance_two_groups", "unequal_variance_small_n"}


def _transformed(cfg: dict) -> dict:
    """transformed_means (log10 и т. п.) + арифметические средние treatment_means на исходной шкале."""
    from core.stats.anova import treatment_means
    from core.stats.transforms import transformed_means

    groups = _levels(cfg)
    labels, samples = [g for g, _ in groups], [y for _, y in groups]
    result = transformed_means(*samples, labels=labels, transform_kind=cfg.get("transform", "log10"))
    raw = treatment_means(*samples, labels=labels)
    log = result.parameters["transformed"]
    values = (_scalars(result.statistics) | _estimates(result) | _estimates(raw, "arith_")
              | {f"log_{k}": v for k, v in log["means"].items()}
              | {f"log_{k}": v for k, v in _scalars(log["statistics"]).items()})
    for r in result.parameters.get("ratios", []):
        key = f"ratio_{r['group2']}_{r['group1']}"
        values |= {key: r["ratio"], f"{key}_lo": r["ci_lower"], f"{key}_hi": r["ci_upper"]}
    n_var = sum(w.code in VARIANCE_WARNINGS for w in result.warnings)
    return values | {"p": result.p_value, "anova_table": result.parameters["anova_table"],
                     "n_variance_warnings": n_var, "groups": groups} | _sizes(samples)


def _rcbd(cfg: dict) -> dict:
    """rcbd_anova: отклик, вариант и блок из колонок примера."""
    from core.stats.blocking import rcbd_anova

    example = load_example(cfg["data"])
    result = rcbd_anova(numbers(column(example, cfg["response"])), column(example, cfg["factor"]),
                        column(example, cfg["block"]))
    labels, blocks = result.parameters["labels"], result.parameters["blocks"]
    return (_scalars(result.statistics) | _estimates(result)
            | {"p": result.p_value, "anova_table": result.parameters["anova_table"],
               "t": len(labels), "n_blocks": len(blocks), "N": len(labels) * len(blocks)})


def _treatment_means(cfg: dict) -> dict:
    """treatment_means: средние с SEM и ДИ, SED, LSD и пары без поправки (p_<g1>_<g2>)."""
    from core.stats.anova import treatment_means

    groups = _levels(cfg)
    result = treatment_means(*[y for _, y in groups], labels=[g for g, _ in groups])
    values = _scalars(result.statistics) | _estimates(result)
    values |= {f"se_{e.name.removeprefix('mean_')}": e.std_error for e in result.estimates if e.std_error}
    for c in result.parameters["comparisons"]:
        key = f"{c['group1']}_{c['group2']}"
        values |= {f"diff_{key}": c["mean_diff"], f"p_{key}": c["p_unadjusted"],
                   f"lo_{key}": c["ci_lower"], f"hi_{key}": c["ci_upper"]}
    return values | {"groups": groups} | _sizes([y for _, y in groups])


def _tukey(cfg: dict) -> dict:
    """tukey_hsd: пары с поправленным P, ДИ и d; рядом — treatment_means (LSD без поправки).

    hsd — полуширина интервала Тьюки из mean_comparisons(procedure="tukey") при равной повторности.
    """
    from core.stats.anova import tukey_hsd
    from core.stats.multcomp import mean_comparisons

    groups = _levels(cfg)
    result = tukey_hsd(*[y for _, y in groups], labels=[g for g, _ in groups])
    tk = mean_comparisons([v for _, ys in groups for v in ys], [g for g, ys in groups for _ in ys])
    values = _scalars(result.statistics) | {f"lsd_{k}": v for k, v in _treatment_means(cfg).items()
                                             if not isinstance(v, list)}
    values["hsd"] = tk.parameters["comparisons"][0]["half_width"]
    for c in result.parameters["comparisons"]:
        key = f"{c['group1']}_{c['group2']}"
        values |= {f"diff_{key}": c["mean_diff"], f"p_{key}": c["p_adj"], f"lo_{key}": c["ci_lower"],
                   f"hi_{key}": c["ci_upper"], f"d_{key}": c["cohens_d"]}
    return values | {"groups": groups} | _sizes([y for _, y in groups])


def _mean_comparisons(cfg: dict) -> dict:
    """mean_comparisons (с блоком) всеми процедурами против контроля: число отличий у каждой.

    d_crit — квантиль Даннета ядра (dunnett_quantile) при равной повторности.
    """
    import numpy as np

    from core.stats.multcomp import dunnett_quantile, mean_comparisons

    example = load_example(cfg["data"])
    y, g = numbers(column(example, cfg["response"])), column(example, cfg["factor"])
    block = column(example, cfg["block"]) if "block" in cfg else None
    values: dict = {"control": cfg["control"], "t": len(set(g)), "n_blocks": len(set(block or []))}
    for proc in ("lsd", "holm", "bonferroni", "fdr", "tukey", "dunnett"):
        result = mean_comparisons(y, g, block=block, procedure=proc, control=cfg["control"])
        rows = result.parameters["comparisons"]
        values |= {f"n_sig_{proc}": result.statistics["n_significant"], f"half_{proc}": rows[0]["half_width"]}
        if proc == "dunnett":
            values |= (_scalars(result.statistics) | _estimates(result, "mean_")
                       | {"sed": rows[0]["sed"], "m": len(rows), "p": min(r["p_adjusted"] for r in rows),
                          "sig_dunnett": ", ".join(r["group2"] for r in rows if r["significant"])})
    values["d_crit"] = dunnett_quantile(0.05, np.ones(values["m"]), values["df_resid"])
    return values


def _key(label: str) -> str:
    """Метка уровня → часть имени подстановки: «S × 50 × 60» → «S_50_60»."""
    return "_".join(label.replace("×", " ").replace("-", " ").replace("/", " ").split())


def _equivalence(cfg: dict) -> dict:
    """equivalence_test против стандарта cfg["control"] с границей cfg["margin"]."""
    from core.stats.power import equivalence_test

    example = load_example(cfg["data"])
    result = equivalence_test(numbers(column(example, cfg["response"])), column(example, cfg["factor"]),
                              control=cfg["control"], margin=cfg["margin"])
    values = _scalars(result.statistics) | {"c": result.parameters["margin"], "control": cfg["control"],
                                            "ci_level": result.parameters["ci_level"]}
    for r in result.parameters["equivalence"]:
        k = _key(r["level"])
        values |= {f"d_{k}": r["difference"], f"lo_{k}": r["ci_lower"], f"hi_{k}": r["ci_upper"],
                   f"p_{k}": r["p_tost"], "sed": r["sed"]}
    values["equivalent"] = ", ".join(r["level"] for r in result.parameters["equivalence"] if r["equivalent"])
    return values | {"t": len(result.parameters["equivalence"]) + 1}


def _bartlett(cfg: dict) -> dict:
    """bartlett_test + критическое χ² того же правила, что у карты (variance_rule.bartlett)."""
    import numpy as np

    from core.stats.anova_checks import bartlett_test
    from core.stats.variance_rule import bartlett, spreads_of

    groups = _levels(cfg)
    result = bartlett_test(*[y for _, y in groups], labels=[g for g, _ in groups])
    _, crit = bartlett(spreads_of([np.asarray(y, dtype=float) for _, y in groups]))
    variances = {f"var_{_key(k)}": v for k, v in result.parameters["group_variances"].items()}
    return (_scalars(result.statistics) | variances
            | {"p": result.p_value, "crit": crit, "n_warnings": len(result.warnings)}
            | _sizes([y for _, y in groups]))


def _num_list(values: list[float]) -> str:
    """Числа через запятую для текста страницы; минус — «−» (U+2212), как в fmt_value."""
    return ", ".join(f"{v:g}".replace("-", "\u2212") for v in values)


def _pair_columns(cfg: dict) -> tuple[list[float], list[float]]:
    """Колонки «до» и «после» примера: cfg["before"], cfg["after"]."""
    example = load_example(cfg["data"])
    return numbers(column(example, cfg["before"])), numbers(column(example, cfg["after"]))


def _paired(cfg: dict) -> dict:
    """paired_t (D = «до» − «после»); те же числа как две независимые группы — two_sample_t."""
    from core.stats.hypothesis import paired_t, two_sample_t

    a, b = _pair_columns(cfg)
    result, indep = paired_t(a, b), two_sample_t(a, b)
    return _scalars(result.statistics) | {
        "p": result.p_value, "n": result.n, "mean_a": sum(a) / len(a), "mean_b": sum(b) / len(b),
        "t_indep": indep.statistics["t"], "p_indep": indep.p_value, "df_indep": indep.statistics["df"],
        "se_indep": indep.statistics["se_diff"], "lo_indep": indep.statistics["ci_lower"],
        "hi_indep": indep.statistics["ci_upper"], "se_ratio": indep.statistics["se_diff"] / result.statistics["se_diff"],
        "diffs": _num_list([x - y for x, y in zip(a, b)])}


def _wilcoxon(cfg: dict) -> dict:
    """wilcoxon (D = «до» − «после») и парный t на тех же парах — для сравнения."""
    from core.stats.hypothesis import paired_t, wilcoxon

    a, b = _pair_columns(cfg)
    result, t = wilcoxon(a, b), paired_t(a, b)
    n_pos = sum(x > y for x, y in zip(a, b))
    return _scalars(result.statistics) | {
        "p": result.p_value, "n": result.n, "n_pos": n_pos, "n_neg": result.statistics["n_nonzero"] - n_pos,
        "p_exact": result.parameters["p_method"] == "exact", "t_paired": t.statistics["t"],
        "p_paired": t.p_value, "shapiro_p": t.statistics["shapiro_p_differences"],
        "n_t_warnings": len(t.warnings)}


def _mann_whitney(cfg: dict) -> dict:
    """mann_whitney на двух уровнях примера (cfg["levels"]); P — точный или нормальный."""
    from core.stats.hypothesis import mann_whitney

    groups = _levels(cfg)
    (_, a), (_, b) = groups
    result = mann_whitney(a, b)
    return _scalars(result.statistics) | {
        "p": result.p_value, "p_exact": result.parameters["p_method"] == "exact",
        "hl_exact": result.parameters["hl_ci_method"] == "exact", "n_a": len(a), "n_b": len(b),
        "nn": len(a) * len(b), "groups": groups}


def _sample(cfg: dict) -> list[float]:
    """Одна числовая колонка примера: cfg["column"]."""
    return numbers(column(load_example(cfg["data"]), cfg["column"]))


def _one_sample(cfg: dict) -> dict:
    """one_sample_t против cfg["mu0"]."""
    from core.stats.hypothesis import one_sample_t

    y = _sample(cfg)
    result = one_sample_t(y, cfg["mu0"])
    return _scalars(result.statistics) | {"p": result.p_value, "n": result.n, "mu0": cfg["mu0"],
                                          "values": _num_list(y)}


def _one_sample_w(cfg: dict) -> dict:
    """one_sample_wilcoxon против cfg["mu0"] и t на тех же числах — для сравнения."""
    from core.stats.hypothesis import one_sample_t, one_sample_wilcoxon

    y = _sample(cfg)
    with warnings.catch_warnings():  # scipy: нули → нормальное приближение; P ядра — точный
        warnings.simplefilter("ignore", UserWarning)
        result = one_sample_wilcoxon(y, cfg["mu0"])
    t = one_sample_t(y, cfg["mu0"])
    zeros = sum(v == cfg["mu0"] for v in y)
    return _scalars(result.statistics) | {
        "p": result.p_value, "n": result.n, "mu0": cfg["mu0"], "zeros": zeros,
        "p_exact": result.parameters["p_method"] == "exact",
        "hl_exact": result.parameters["hl_ci_method"] == "exact",
        "p_min": 2 / 2 ** result.statistics["n_nonzero"], "t": t.statistics["t"], "p_t": t.p_value,
        "diffs": _num_list([v - cfg["mu0"] for v in y])}


def _mean_ci(cfg: dict) -> dict:
    """mean_ci на уровнях 95 % и 99 %; полуширина и t-квантиль."""
    from scipy import stats

    from core.stats.descriptive import mean_ci

    y = _sample(cfg)
    est95, est99 = mean_ci(y).estimates[0], mean_ci(y, 0.99).estimates[0]
    n = len(y)
    return {"mean": est95.value, "se": est95.std_error, "n": n, "df": n - 1,
            "sd": est95.std_error * n ** 0.5, "t975": float(stats.t.ppf(0.975, n - 1)),
            "lo": float(est95.ci_lower), "hi": float(est95.ci_upper), "half": float(est95.ci_upper) - est95.value,
            "lo99": float(est99.ci_lower), "hi99": float(est99.ci_upper),
            "lo_z": est95.value - 1.96 * est95.std_error, "hi_z": est95.value + 1.96 * est95.std_error}


def expanded(cfg: dict, names: list[str]) -> list[list[str]]:
    """Колонки names таблицы частот (cfg["count"]), развёрнутые в строки наблюдений."""
    example = load_example(cfg["data"])
    cols = [column(example, n) for n in names]
    counts = [int(float(c)) for c in column(example, cfg["count"])]
    return [[c[i] for c in cols] for i, k in enumerate(counts) for _ in range(k)]


def _one_prop(cfg: dict) -> dict:
    """one_proportion по таблице частот; p₀ и «успех» — из cfg."""
    from core.stats.proportions import one_proportion

    example = load_example(cfg["data"])
    result = one_proportion(column(example, cfg["response"]), numbers(column(example, cfg["count"])),
                            success=cfg["success"], p0=cfg["p0"])
    return _scalars(result.statistics) | {"p": result.p_value, "n": result.n,
                                          "failures": result.n - result.statistics["successes"],
                                          "z2": result.statistics["z"] ** 2}


def _two_prop(cfg: dict) -> dict:
    """two_proportions по таблице частот; группы — в естественном порядке ядра."""
    from core.stats.proportions import two_proportions

    example = load_example(cfg["data"])
    result = two_proportions(column(example, cfg["response"]), column(example, cfg["group"]),
                             numbers(column(example, cfg["count"])), success=cfg["success"])
    st = result.statistics
    return _scalars(st) | {"p": result.p_value, "n": result.n, "abs_diff": abs(st["diff"]),
                           "groups": result.parameters["groups"]}


def _mcnemar(cfg: dict) -> dict:
    """mcnemar_test по таблице 2 × 2 частот пар (первое, второе измерение)."""
    from core.stats.proportions import mcnemar_test

    rows = expanded(cfg, [cfg["first"], cfg["second"]])
    result = mcnemar_test([r[0] for r in rows], [r[1] for r in rows], success=cfg["success"])
    st = result.statistics
    concordant = st["n_pairs"] - st["discordant_10"] - st["discordant_01"]
    (a, _), (_, d) = result.parameters["table"]["counts"]
    return _scalars(st) | {"p": result.p_value, "concordant": concordant, "a": a, "d": d,
                           "discordant": st["discordant_10"] + st["discordant_01"]}


def _xy_columns(cfg: dict) -> tuple[list[float], list[float]]:
    """Колонки x и y примера регрессии: cfg["x"], cfg["y"]."""
    example = load_example(cfg["data"])
    return numbers(column(example, cfg["x"])), numbers(column(example, cfg["y"]))


def _sums(x: list[float], y: list[float]) -> dict:
    """x̄, ȳ, SSxx, SSxy, SSyy — суммы, из которых строится прямая (Welham, стр. 296)."""
    ax, ay = np.asarray(x), np.asarray(y)
    dx, dy = ax - ax.mean(), ay - ay.mean()
    sums = {"x_mean": ax.mean(), "y_mean": ay.mean(), "sxx": dx @ dx, "sxy": dx @ dy, "syy": dy @ dy,
            "x_min": ax.min(), "x_max": ax.max()}
    return {k: float(v) for k, v in sums.items()}


def _slr(cfg: dict) -> dict:
    """simple_linear_regression: оценки с ДИ, R², F; суммы квадратов — для формул."""
    from core.stats.regression import simple_linear_regression

    from scipy import stats

    x, y = _xy_columns(cfg)
    result = simple_linear_regression(x, y)
    sums, se = _sums(x, y), {f"{e.name}_se": e.std_error for e in result.estimates}
    df = result.statistics["df_resid"]
    return (_scalars(result.statistics) | _estimates(result) | sums | se
            | {"n": result.n, "p": result.p_value, "s2": result.statistics["residual_std_error"] ** 2,
               "res_ss": sums["syy"] - sums["sxy"] ** 2 / sums["sxx"], "mod_ss": sums["sxy"] ** 2 / sums["sxx"],
               "t_crit": float(stats.t.ppf(0.975, df))})


def _details(cfg: dict) -> dict:
    """regression_details: прямая с α и через начало (β против cfg["slope_null"]), предсказание."""
    from core.stats.linear_regression import regression_details

    x, y = _xy_columns(cfg)
    full = regression_details(x, y, x_predict=cfg["x_predict"], lack_of_fit="yes")
    origin = regression_details(x, y, through_origin="yes", slope_null=cfg["slope_null"])
    icept, slope = full.parameters["parameter_tests"]
    (o_slope,) = origin.parameters["parameter_tests"]
    (pred,) = full.parameters["predictions"]
    rows = {r["term"]: r for r in origin.parameters["anova_table"]}
    lof = {r["term"]: r["df"] for r in full.parameters["anova_table"]}
    return (_sums(x, y) | {f"a_{k}": v for k, v in icept.items() if k != "parameter"}
            | {f"b_{k}": v for k, v in slope.items() if k != "parameter"}
            | {f"o_{k}": v for k, v in o_slope.items() if k != "parameter"}
            | {f"pr_{k}": v for k, v in pred.items()} | _scalars(full.statistics)
            | {"uss_xx": float(np.dot(x, x)), "uss_xy": float(np.dot(x, y)),
               "o_r2_emp": origin.statistics["r_squared_emp"], "o_ms": rows["Residual"]["ms"],
               "o_F": rows["Model"]["F"], "o_df": rows["Residual"]["df"], "n": full.n,
               "lof_df": lof["Lack of fit"], "pe_df": lof["Pure error"],
               "slope_null": cfg["slope_null"], "anova_table": origin.parameters["anova_table"]})


def _inverse(cfg: dict) -> dict:
    """inverse_prediction: x̂ и пределы Филлера для новых y при r = 1 и r = cfg["r"]."""
    from core.stats.linear_regression import inverse_prediction

    x, y = _xy_columns(cfg)
    one = inverse_prediction(x, y, y_new=cfg["y_new"])
    many = inverse_prediction(x, y, y_new=cfg["y_new"], replicates=cfg["r"])
    from scipy import stats

    out = _sums(x, y) | _scalars(one.statistics) | {"n": one.n, "r": cfg["r"]}
    out |= {"t_crit": float(stats.t.ppf(0.975, out["df_resid"])), "s": out["ms_resid"] ** 0.5,
            "se_beta": (out["ms_resid"] / out["sxx"]) ** 0.5}
    for i, (a, b) in enumerate(zip(one.parameters["calibration"], many.parameters["calibration"]), 1):
        out |= {f"y{i}": a["y_new"], f"x{i}": a["x_hat"], f"lo{i}": a["lower"], f"hi{i}": a["upper"],
                f"lo{i}r": b["lower"], f"hi{i}r": b["upper"]}
    return out


def _diagnostics(cfg: dict) -> dict:
    """regression_diagnostics: пороги книги, отмеченные точки, перерасчёт без влиятельных."""
    from core.stats.regression_checks import regression_diagnostics

    x, y = _xy_columns(cfg)
    result = regression_diagnostics(x, y)
    obs, refit = result.parameters["observations"], result.parameters["refit_without_influential"]
    worst = max(obs, key=lambda o: abs(o["deletion_residual"]))
    change = {f"{r['parameter']}_change": r["change"] for r in refit["parameters"]}
    full = {f"{r['parameter']}_full": r["full"] for r in refit["parameters"]}
    return (_scalars(result.statistics) | change | full
            | {f"lim_{k}": v for k, v in result.parameters["thresholds"].items()}
            | {"n": result.n, "n_params": result.parameters["p"], "n_omitted": refit["n_omitted"],
               "worst_row": worst["row"], "worst_fitted": worst["fitted"],
               "worst_r": worst["deletion_residual"],
               "influential_rows": ", ".join(str(o["row"]) for o in obs if o["influential"])})


def _cross_validation(cfg: dict) -> dict:
    """regression_cross_validation: разбиение пополам (seed) и leave-1-out для сравнения."""
    from core.stats.regression_checks import regression_cross_validation

    x, y = _xy_columns(cfg)
    split = regression_cross_validation(x, y, scheme="split", train_fraction=0.5, seed=cfg["seed"])
    loo = regression_cross_validation(x, y, scheme="loo")
    train = split.parameters["training"]
    slope = train["parameters"][-1]
    return (_scalars(split.statistics) | {f"loo_{k}": v for k, v in _scalars(loo.statistics).items()}
            | {"n": split.n, "seed": cfg["seed"], "train_n": train["n"], "train_s": train["s"],
               "train_adj_r2": train["adj_r_squared"], "train_slope": slope["estimate"],
               "train_intercept": train["parameters"][0]["estimate"],
               "s_full": split.statistics["ms_resid_full"] ** 0.5})


def _pearson(cfg: dict) -> dict:
    """pearson_correlation: r, t, ДИ Фишера; SD и ковариация — для формулы; ρ Спирмена рядом."""
    from core.stats.correlation import pearson_correlation, spearman_correlation

    x, y = _xy_columns(cfg)
    result = pearson_correlation(x, y)
    rho = spearman_correlation(x, y).statistics["rho"]
    row = cfg["check_row"] - 1  # строка, которую отмечает карта: r без неё — для сравнения
    without = pearson_correlation(x[:row] + x[row + 1:], y[:row] + y[row + 1:]).statistics["r"]
    marked = {"r_without": without, "check_row": cfg["check_row"], "x_row": x[row], "y_row": y[row]}
    return (_scalars(result.statistics) | _estimates(result) | marked
            | {"n": result.n, "p": result.p_value, "sx": float(np.std(x, ddof=1)),
               "sy": float(np.std(y, ddof=1)), "rho": rho})


def _spearman(cfg: dict) -> dict:
    """spearman_correlation (при n ≤ 9 P точный); t-приближение scipy и r Пирсона — для сравнения."""
    from scipy import stats

    from core.stats.correlation import pearson_correlation, spearman_correlation

    x, y = _xy_columns(cfg)
    result = spearman_correlation(x, y)
    pear = pearson_correlation(x, y)
    return (_scalars(result.statistics) | {
        "n": result.n, "p": result.p_value, "p_exact": result.parameters.get("p_method") == "exact",
        "p_t": float(stats.spearmanr(x, y).pvalue), "n_perm": math.factorial(result.n),
        "n_extreme": round(result.p_value * math.factorial(result.n)),
        "r": pear.statistics["r"], "p_r": pear.p_value, "rx": _num_list(result.parameters["x"]),
        "ry": _num_list(result.parameters["y"]), "xs": _num_list(x), "ys": _num_list(y)})


def _describe_all(cfg: dict) -> dict:
    """describe_all по колонкам cfg["columns"] {ключ: колонка}: метрики как <ключ>_<метрика>."""
    from core.stats.descriptive import describe_all

    example = load_example(cfg["data"])
    cols = {name: numbers(column(example, name)) for name in cfg["columns"].values()}
    summary = describe_all(cols).parameters["summary"]
    return {f"{key}_{m}": v for key, name in cfg["columns"].items() for m, v in summary[name].items()}


def _by_group(cfg: dict) -> dict:
    """describe_by_group: метрики групп и «Итого» как <группа>_<метрика>, all_<метрика>."""
    from core.stats.group_summary import describe_by_group

    example = load_example(cfg["data"])
    result = describe_by_group(numbers(column(example, cfg["response"])), column(example, cfg["factor"]))
    p = result.parameters
    out = {f"{g}_{m}": v for g in p["groups"] for m, v in p["summary"][g].items()}
    out |= {f"all_{m}": v for m, v in p["summary"][p["total_label"]].items()}
    return out | {"n": result.n, "k": len(p["groups"])}


def _frequency(cfg: dict) -> dict:
    """frequency_table одной колонки: классы, частоты, мода, медианный класс."""
    from core.stats.frequency import frequency_table

    result = frequency_table(column(load_example(cfg["data"]), cfg["column"]))
    p, rows = result.parameters, result.parameters["table"]
    peak = max(rows, key=lambda r: r["f"])
    return {"n": result.n, "width": p["class_width"], "unit": p["unit"], "n_classes": len(rows),
            "first": rows[0]["class"], "last": rows[-1]["class"], "f_list": ", ".join(f"{r['f']:g}" for r in rows),
            "mode": ", ".join(p["mode"]), "mode_f": p["mode_f"], "mode_pct": peak["percent"],
            "median_class": p["median_class"], "empty": sum(r["f"] == 0 for r in rows),
            "real_lower": rows[1]["real_lower"], "real_upper": rows[1]["real_upper"], "class2": rows[1]["class"]}


def _normality(cfg: dict) -> dict:
    """normality_test колонки примера и, для сравнения, колонки cfg["contrast"] другого набора."""
    from core.stats.diagnostics import normality_test

    y = _sample(cfg)
    other = numbers(column(load_example(cfg["contrast"]["data"]), cfg["contrast"]["column"]))
    result, second = normality_test(y), normality_test(other)
    return (_scalars(result.statistics) | {"p": result.p_value, "n": result.n}
            | {f"c_{k}": v for k, v in _scalars(second.statistics).items()}
            | {"c_p": second.p_value, "c_n": second.n})


def _gof(cfg: dict) -> dict:
    """chi2_goodness_of_fit по таблице частот; f_o, f_e и остатки категорий как <кат>_obs/_exp/_res."""
    from scipy import stats

    from core.stats.goodness_of_fit import chi2_goodness_of_fit

    example = load_example(cfg["data"])
    result = chi2_goodness_of_fit(column(example, cfg["response"]), numbers(column(example, cfg["count"])),
                                  proportions=cfg["proportions"])
    out = _scalars(result.statistics) | {"n": result.n}
    for c in result.parameters["cells"]:
        k = c["category"]
        out |= {f"{k}_obs": c["observed"], f"{k}_exp": c["expected"], f"{k}_p0": c["p_h0"],
                f"{k}_res": c["std_residual"], f"{k}_part": (c["observed"] - c["expected"]) ** 2 / c["expected"]}
    return out | {"chi2_crit": float(stats.chi2.ppf(0.95, result.statistics["df"]))}


def _contingency(cfg: dict) -> dict:
    """contingency_test по таблице частот: χ², G², V Крамера, ячейка с наибольшим |остатком|."""
    from core.stats.categorical import contingency_test

    example = load_example(cfg["data"])
    result = contingency_test(column(example, cfg["factor_a"]), column(example, cfg["factor_b"]),
                              count=numbers(column(example, cfg["count"])))
    cells = result.parameters["cells"]
    top = max(cells, key=lambda c: abs(c["adjusted_residual"]))
    return (_scalars(result.statistics) | {"n": result.n, "min_expected": min(c["expected"] for c in cells),
                                           "top_row": top["row"], "top_col": top["column"],
                                           "top_obs": top["observed"], "top_exp": top["expected"],
                                           "top_res": top["adjusted_residual"],
                                           "rows_k": len(result.parameters["table"]["rows"]),
                                           "cols_k": len(result.parameters["table"]["columns"])})


def _residuals(cfg: dict) -> dict:
    """anova_residuals: ResMS, наибольший |r| и отмеченное наблюдение (группа, значение, среднее)."""
    from core.stats.anova_checks import anova_residuals

    groups = groups_of(load_example(cfg["data"]), cfg["response"], cfg["factor"])
    result = anova_residuals(*[g for _, g in groups], labels=[k for k, _ in groups])
    rows = result.parameters["residuals"]
    top = max(rows, key=lambda r: abs(r["std_residual"]))
    n_j = sum(1 for r in rows if r["group"] == top["group"])
    return (_scalars(result.statistics) | {"n": result.n, "t": len(groups), "n_j": n_j,
                                           "top_group": top["group"], "top_value": top["value"],
                                           "top_fitted": top["fitted"], "top_resid": top["residual"],
                                           "top_r": top["std_residual"]})


def _rows_by_term(rows: list[dict], prefix: str) -> dict:
    """Таблица параметров: {prefix}{i}_{estimate|se|t|...} по порядку строк."""
    return {f"{prefix}{i}_{k}": v for i, r in enumerate(rows) for k, v in r.items()
            if isinstance(v, (int, float))}


def _x_transform(cfg: dict) -> dict:
    """x_transform_regression: прямая по f(x), предсказание, сравнение преобразований (Example 17.1A)."""
    from core.stats.curves import x_transform_regression

    x, y = _xy_columns(cfg)
    result = x_transform_regression(x, y, cfg["x_transform_kind"], x_predict=cfg["x_predict"])
    (pred,) = result.parameters["predictions"]
    alt = {f"{r['x_transform']}_{k}": r[k] for r in result.parameters["alternatives"]
           for k in ("adj_r_squared", "aic", "sbc")}
    lof = result.parameters["lack_of_fit"]
    return (_scalars(result.statistics) | _rows_by_term(result.parameters["parameter_tests"], "b")
            | alt | {f"pr_{k}": v for k, v in pred.items()} | {"n": result.n, "p": result.p_value,
            "w_pred": float(np.log10(pred["x"])), "pe_df": lof["pure_error_df"],
            "x_min": min(x), "x_max": max(x)})


def _polynomial(cfg: dict) -> dict:
    """polynomial_regression: кубическая последовательная ANOVA, квадратичная модель, порядок 8
    (Example 17.1B, Tables 17.3, 17.4, 17.12); предсказания квадратичной в cfg["x_predict"]."""
    from core.stats.curves import polynomial_regression

    x, y = _xy_columns(cfg)
    cubic = polynomial_regression(x, y, 3)
    quad = polynomial_regression(x, y, 2, x_predict=cfg["x_predict"])
    eighth = polynomial_regression(x, y, 8, "orthogonal")
    seq = {f"{name}_{k}": r[k] for name, r in zip(("lin", "quad", "cub", "res", "tot"),
                                                     cubic.parameters["anova_table"])
           for k in ("df", "ss", "ms", "F", "p") if r.get(k) is not None}
    preds = {f"pr{i}_{k}": v for i, r in enumerate(quad.parameters["predictions"], 1)
             for k, v in r.items()}
    return (seq | preds | _rows_by_term(quad.parameters["raw_parameters"], "q")
            | {f"c_{k}": v for k, v in _scalars(cubic.statistics).items()}
            | {f"o8_{k}": v for k, v in _scalars(eighth.statistics).items()}
            | _scalars(quad.statistics) | {"n": quad.n, "p": seq["cub_p"],
            "vif_quad": quad.parameters["vif"][0]["vif"],
            "vif_cubic_min": min(v["vif"] for v in cubic.parameters["vif"]),
            "x_max": max(x), "x_min": min(x), "anova_table": cubic.parameters["anova_table"]})


def _smooth(cfg: dict) -> dict:
    """smooth_curve: B-сплайн (F против прямой), сглаживающий сплайн (GCV), loess; рядом log-прямая."""
    from core.stats.curves import x_transform_regression
    from core.stats.smoothing import bspline_knots, smooth_curve

    x, y = _xy_columns(cfg)
    at = cfg["x_predict"]
    fits = {m: smooth_curve(x, y, m, n_knots=cfg["n_knots"], x_predict=at)
            for m in ("bspline", "smoothing_spline", "loess")}
    log = x_transform_regression(x, y, "log10", x_predict=at)
    out = {"n": fits["bspline"].n, "p": fits["bspline"].statistics["p_vs_line"],
           "n_knots": cfg["n_knots"], "log_adj_r_squared": log.statistics["adj_r_squared"],
           "log_aic": log.statistics["aic"], "log_pred": log.parameters["predictions"][0]["fitted"],
           "knots": _num_list([round(k, 2) for k in bspline_knots(np.asarray(x), cfg["n_knots"], 3)[4:-4]])}
    for tag, res in zip(("bs", "ss", "lo"), fits.values()):
        out |= {f"{tag}_{k}": v for k, v in _scalars(res.statistics).items()}
        out |= {f"{tag}_pred_{k}": v for k, v in res.parameters["predictions"][0].items()}
    return out


def _nonlinear(cfg: dict) -> dict:
    """nonlinear_regression: кривая cfg["model"] и обратная линейная рядом (Example 17.1C);
    логистическая — проверка вырождения; квадратичный полином — для сравнения за краем x."""
    from core.stats.curves import polynomial_regression
    from core.stats.nonlinear import nonlinear_regression

    x, y = _xy_columns(cfg)
    res = nonlinear_regression(x, y, cfg["model"], x_predict=cfg["x_predict"])
    inv = nonlinear_regression(x, y, "inverse_linear")
    logi = nonlinear_regression(x, y, "logistic")
    far = float(cfg["x_predict"].split(";")[-1])
    quad = polynomial_regression(x, y, 2, x_predict=str(far))
    preds = {f"pr{i}_{k}": v for i, r in enumerate(res.parameters["predictions"], 1)
             for k, v in r.items()}
    derived = {r["quantity"]: r for r in res.parameters["derived"]}
    return (_scalars(res.statistics) | _rows_by_term(res.parameters["parameter_tests"], "b") | preds
            | {f"il_{k}": v for k, v in _scalars(inv.statistics).items()}
            | _rows_by_term(inv.parameters["parameter_tests"], "il")
            | {"n": res.n, "p": res.p_value, "x_min": min(x), "x_max": max(x),
               "phi": derived["phi"]["estimate"], "y0": derived["value_at_0"]["estimate"],
               "lo_degenerate": float(any(w.code == "nonlinear_degenerate" for w in logi.warnings)),
               "quad_far": quad.parameters["predictions"][0]["fitted"],
               "anova_table": res.parameters["anova_table"]})


def _comparison(cfg: dict) -> dict:
    """curve_comparison: ResMS, R²adj, AIC, SBC и число параметров каждой модели (Table 17.12)."""
    from core.stats.nonlinear import curve_comparison

    x, y = _xy_columns(cfg)
    res = curve_comparison(x, y, cfg["models"])
    out = {"n": res.n, "x_min": min(x), "x_max": max(x)}
    for row in res.parameters["models_table"]:
        out |= {f"{row['model']}_{'k' if k == 'p' else k}": v for k, v in row.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool)}  # p — число параметров
    return out


def _trigonometric(cfg: dict) -> dict:
    """trigonometric_regression: одна гармоника (Example 17.2), вторая гармоника, свободный период."""
    from core.stats.curves import trigonometric_regression

    x, y = _xy_columns(cfg)
    one = trigonometric_regression(x, y, cfg["period"])
    two = trigonometric_regression(x, y, cfg["period"], harmonics=2)
    free1 = trigonometric_regression(x, y, cfg["period"], estimate_period="yes")
    free2 = trigonometric_regression(x, y, cfg["period"], harmonics=2, estimate_period="yes")
    harm = one.parameters["harmonics_table"][0]
    h2 = two.parameters["anova_table"][1]
    return (_scalars(one.statistics) | _rows_by_term(one.parameters["parameter_tests"], "b")
            | {f"h_{k}": v for k, v in harm.items()}
            | {f"ext_{k}": v for k, v in one.parameters["extremes"].items() if v is not None}
            | {f"ext2_{k}": v for k, v in two.parameters["extremes"].items() if v is not None}
            | {f"t2_{k}": v for k, v in _scalars(two.statistics).items()}
            | {"h2_F": h2["F"], "h2_p": h2["p"], "h2_amplitude": two.parameters["harmonics_table"][1]["amplitude"]}
            | {f"w1_{k}": v for k, v in free1.parameters["period_estimate"].items()}
            | {f"w2_{k}": v for k, v in free2.parameters["period_estimate"].items()}
            | {"n": one.n, "p": one.p_value, "period": cfg["period"],
               "anova_table": one.parameters["anova_table"]})


def _columns_of(cfg: dict) -> dict[str, list[float]]:
    """Все числовые колонки примера множественной регрессии: {имя: значения}."""
    example = load_example(cfg["data"])
    return {name: numbers(column(example, name)) for name in example["columns"]}


def _mlr(cfg: dict) -> dict:
    """multiple_regression: две x (Examples 14.1C–G, Tables 14.3–14.8), обратный порядок
    (Table 14.5), одна x для сравнения и четыре x с коллинеарностью (Tables 14.9–14.10)."""
    from core.stats.multiple_regression import multiple_regression

    cols, y = _columns_of(cfg), cfg["y"]
    res = multiple_regression(cols[y], cols, y, variables=cfg["variables"], x_predict=cfg["x_predict"])
    names = [n.strip() for n in cfg["variables"].split(",")]
    rev = multiple_regression(cols[y], cols, y, variables=", ".join(reversed(names)))
    one = multiple_regression(cols[y], cols, y, variables=names[0])
    big = multiple_regression(cols[y], cols, y, variables=cfg["collinear"])
    corr = {(c["var1"], c["var2"]): c["r"] for c in big.parameters["correlations"]}
    (pred,) = res.parameters["predictions"]
    tables = (_rows_by_term(res.parameters["parameter_tests"], "b") | _rows_by_term(res.parameters["anova_table"], "a")
              | _rows_by_term(res.parameters["sequential"], "seq") | _rows_by_term(rev.parameters["sequential"], "rseq")
              | _rows_by_term(res.parameters["marginal"], "marg") | _rows_by_term(big.parameters["parameter_tests"], "c"))
    se = [r["se"] for r in (big.parameters["parameter_tests"][1], res.parameters["parameter_tests"][1])]
    return (_scalars(res.statistics) | tables | {f"c_{k}": v for k, v in _scalars(big.statistics).items()}
            | {f"c_vif{i}": v["vif"] for i, v in enumerate(big.parameters["vif"], 1)}
            | {f"pr_{k}": v for k, v in pred.items() if isinstance(v, float)}
            | {f"pr_x{i}": v for i, v in enumerate(pred["point"].values(), 1)}
            | {"n": res.n, "p": res.statistics["p_model"], "s": float(np.sqrt(res.statistics["ms_resid"])),
               "slr_slope": one.parameters["parameter_tests"][1]["estimate"], "r12": corr[(names[0], names[1])],
               "r_collinear": max(abs(r) for r in corr.values()), "se_ratio": se[0] / se[1],
               "anova_table": res.parameters["anova_table"]})


def _subsets(cfg: dict) -> dict:
    """regression_subsets: все подмножества (Table 14.12) — ключи m<номера кандидатов>_…;
    приращение последней x к лучшей по SBC модели (Example 14.1J)."""
    from core.stats.multiple_regression import multiple_regression, regression_subsets

    cols, y = _columns_of(cfg), cfg["y"]
    res = regression_subsets(cols[y], cols, y, variables=cfg["variables"])
    names = res.parameters["candidates"]
    tag = lambda terms: "m" + ("".join(str(names.index(t) + 1) for t in terms) or "0")  # noqa: E731
    out = {"n": res.n, "n_models": res.statistics["n_models"], "k": len(names),
           "s_full": float(np.sqrt(res.statistics["ms_resid_full"]))}
    for row in res.parameters["subsets"]:
        out |= {f"{tag(row['terms'])}_{k}": v for k, v in row.items() if k in ("p", "r_squared",
                "adj_r_squared", "aic", "sbc", "cp")}
        out |= {f"{tag(row['terms'])}_p{names.index(k[2:]) + 1}": v for k, v in row.items()
                if k.startswith("p_")}
    out |= {f"best_{k}": tag(v) for k, v in res.parameters["best"].items()}
    full = multiple_regression(cols[y], cols, y, variables=", ".join(names))
    last = full.parameters["sequential"][-1]
    return out | {"inc_F": last["F"], "inc_p": last["p"], "inc_df": full.statistics["df_resid"]}


def _selection_fit(cols: dict, y: str, selected: list[str]) -> np.ndarray:
    """Подогнанные значения итоговой модели отбора."""
    from core.stats.multiple_regression import multiple_regression

    res = multiple_regression(cols[y], cols, y, variables=", ".join(selected))
    return np.asarray(res.parameters["plots"]["observed_vs_fitted"]["fitted"])


def _stepwise(cfg: dict) -> dict:
    """stepwise_selection: прямой и обратный пошаговый отбор (Example 14.2, Table 14.14),
    затем перебор спорных x поверх общих (Table 14.16)."""
    from core.stats.multiple_regression import regression_subsets, stepwise_selection

    cols, y = _columns_of(cfg), cfg["y"]
    out = {"n": len(cols[y]), "k": len(cols) - 1, "f_in": cfg["f_in"], "f_out": cfg["f_out"]}
    runs = {}
    for tag, strategy in (("fw", "forward_stepwise"), ("bw", "backward_stepwise"), ("pf", "forward")):
        res = stepwise_selection(cols[y], cols, y, strategy=strategy, f_in=cfg["f_in"], f_out=cfg["f_out"])
        runs[tag] = res.parameters["selected"]
        cyc = [s for s in res.parameters["steps"] if s["variable"] in res.parameters["cycling"]]
        out |= {f"{tag}_{k}": v for k, v in _scalars(res.statistics).items()}
        out |= {f"{tag}_selected": ", ".join(res.parameters["selected"]),
                f"{tag}_cycling": ", ".join(res.parameters["cycling"]),
                f"{tag}_cycle_F": cyc[0]["F"] if cyc else 0.0, f"{tag}_first_F": res.parameters["steps"][0]["F"]}
        out |= _rows_by_term(res.parameters["parameter_tests"], f"{tag}_b")
    common = [v for v in runs["fw"] if v in runs["bw"]]
    disputed = [v for v in runs["fw"] + runs["bw"] if v not in common]
    sub = regression_subsets(cols[y], cols, y, variables=", ".join(common + disputed),
                             always_include=", ".join(common))
    rows = {tuple(r["terms"][len(common):]): r for r in sub.parameters["subsets"]}
    best = {k: v[len(common):] for k, v in sub.parameters["best"].items()}
    out |= {f"sub_{tag}_{k}": rows[terms][k] for tag, terms in (("base", ()), ("fw", tuple(
            v for v in runs["fw"] if v in disputed)), ("bw", tuple(v for v in disputed if v in runs["bw"])))
            for k in ("adj_r_squared", "aic", "sbc")}
    return out | {"n_common": len(common), "common": ", ".join(common), "disputed": ", ".join(disputed), "disputed_n": len(disputed),
                  "sub_models": len(rows), "sub_best": ", ".join(best["aic"]),
                  "fit_r": float(np.corrcoef(_selection_fit(cols, y, runs["fw"]),
                                             _selection_fit(cols, y, runs["bw"]))[0, 1])}


def _model_cv(cfg: dict) -> dict:
    """model_cross_validation: leave-1-out (детерминирован) и k-fold с seed, s каждой модели
    по всем данным — для сравнения с RMSE (стр. 377)."""
    from core.stats.multiple_regression import model_cross_validation, multiple_regression, parse_models

    cols, y = _columns_of(cfg), cfg["y"]
    loo = model_cross_validation(cols[y], cols, y, models=cfg["models"], scheme="loo")
    kf = model_cross_validation(cols[y], cols, y, models=cfg["models"], scheme="kfold",
                                k_folds=cfg["k_folds"], seed=cfg["seed"])
    out = {"n": loo.n, "k_folds": cfg["k_folds"], "seed": cfg["seed"], "n_models": len(loo.parameters["models"])}
    for i, (a, b) in enumerate(zip(loo.parameters["models"], kf.parameters["models"]), 1):
        full = multiple_regression(cols[y], cols, y, variables=", ".join(a["terms"]))
        out |= {f"m{i}_{k}": v for k, v in a.items() if isinstance(v, float)}
        out |= {f"m{i}_kf_{k}": v for k, v in b.items() if isinstance(v, float)}
        out |= {f"m{i}_s": float(np.sqrt(full.statistics["ms_resid"])), f"m{i}_k": len(a["terms"])}
    first = multiple_regression(cols[y], cols, y, variables=cfg["models"].split("|")[0].replace("+", ","))
    out["inc_p"] = first.parameters["sequential"][-1]["p"]  # последняя x первой модели (Example 14.1J)
    models, best = parse_models(cfg["models"]), loo.statistics["best_msep"]
    out |= {f"m{i}_excess_pct": 100 * (out[f"m{i}_msep"] / best - 1) for i in range(1, len(models) + 1)}
    return out | {"best": models.index(loo.parameters["best"]) + 1,
                  "kf_best": models.index(kf.parameters["best"]) + 1}



def _groups(cfg: dict) -> dict:
    """regression_with_groups: линии по группам (Examples 15.1A–J, Tables 15.2, 15.5, 15.6)."""
    from core.stats.regression_groups import regression_with_groups

    example = load_example(cfg["data"])
    xs, ys = (numbers(column(example, cfg[k])) for k in ("x", "y"))
    groups = column(example, cfg["group"])
    res = regression_with_groups(ys, {cfg["y"]: ys, cfg["x"]: xs}, groups, cfg["y"], variables=cfg["x"],
                                 column_names={"group": cfg["group"]})
    levels = list(dict.fromkeys(groups))
    models = {m["model"]: m for m in res.parameters["standard_models"]}
    out = (_rows_by_term(res.parameters["sequential"], "s") | _rows_by_term(res.parameters["sequential_reverse"], "r")
           | _rows_by_term(res.parameters["parameter_tests"], "b")
           | _rows_by_term(res.parameters["intercept_differences"], "d")
           | {f"d{i}_pct": 100 * (1 - np.exp(r["difference"])) for i, r in enumerate(res.parameters["intercept_differences"])}
           | {f"m_{k}_{f}": v[f] for k, v in models.items() for f in ("adj_r_squared", "model_ss")}
           | _scalars(res.statistics) | {"n": res.n, "k": len(levels)})
    for i, g in enumerate(levels, 1):
        gx = [v for v, lab in zip(xs, groups) if lab == g]
        out |= {f"n{i}": len(gx), f"x{i}_min": min(gx), f"x{i}_max": max(gx)}
    return out | {"anova_table": res.parameters["sequential"]}


def _blocked(cfg: dict) -> dict:
    """blocked_regression: прямая по дозе внутри блоков RCBD (Example 15.3, Tables 15.13–15.14)."""
    from core.stats.ancova import blocked_regression

    example = load_example(cfg["data"])
    ys, xs = numbers(column(example, cfg["y"])), numbers(column(example, cfg["x"]))
    res = blocked_regression(ys, xs, column(example, cfg["block"]),
                             column_names={"x": cfg["x"], "block": cfg["block"]})
    line = res.parameters["line"]
    top = max(xs)
    return (_rows_by_term(res.parameters["sequential"], "s") | _rows_by_term(res.parameters["parameter_tests"], "b")
            | {f"line_{k}": v for k, v in line.items()} | _scalars(res.statistics)
            | {"n": res.n, "x_max": top, "mu_0": line["intercept"], "mu_max": line["intercept"] + line["slope"] * top,
               "anova_table": res.parameters["sequential"]})


def _surface_fit(cfg: dict, order: str, selection: str, replicates: int):
    """Поверхность отклика по средним вариантов с заданной чистой ошибкой."""
    from core.stats.response_surface import response_surface

    example = load_example(cfg["data"])
    cols = {c: numbers(column(example, c)) for c in example["columns"]}
    return response_surface(cols[cfg["y"]], cols, cfg["y"], cfg["variables"], order, "mean", selection,
                            cfg["error_ms"], cfg["error_df"], replicates=replicates)


def _surface(cfg: dict) -> dict:
    """response_surface: хлопок (Example 17.3) — взаимодействие, второй порядок, третий с отбором;
    с повторами r и, для сравнения, как в книге (r = 1, Tables 17.8–17.11)."""
    from scipy import stats as st

    r = cfg["replicates"]
    inter, quad = _surface_fit(cfg, "interaction", "none", r), _surface_fit(cfg, "quadratic", "none", r)
    final = _surface_fit(cfg, cfg["order"], "backward", r)
    book = {k: _surface_fit(cfg, o, s, 1) for k, o, s in (("bi", "interaction", "none"),
                                                            ("bf", cfg["order"], "backward"))}
    out = {"n_cells": final.n, "r": r, "e_ms": cfg["error_ms"], "e_df": cfg["error_df"],
           "n_selected": len(final.parameters["selected_terms"])}
    for tag, res in (("i", inter), ("q", quad), ("f", final), *book.items()):
        out |= {f"{tag}_{k}": v for k, v in _scalars(res.statistics).items()}
        out[f"{tag}_tve_pct"] = 100 * res.statistics["treatment_variation_explained"]
        out |= _rows_by_term([r for r in res.parameters["sequential"] if r["term"] == "Remainder"], f"{tag}_rem")
    out["bf_n_selected"] = len(book["bf"].parameters["selected_terms"])
    out |= _rows_by_term(final.parameters["sequential"], "s") | _rows_by_term(final.parameters["parameter_tests"], "b")
    out |= _rows_by_term(final.parameters["selection_steps"], "st")
    out |= _rows_by_term(final.parameters["raw_parameters"], "raw")
    df = out["f_model_df"] - out["i_model_df"]
    f = (out["f_model_ss"] - out["i_model_ss"]) / df / cfg["error_ms"]
    bf = (out["bf_model_ss"] - out["bi_model_ss"]) / (out["bf_model_df"] - out["bi_model_df"]) / cfg["error_ms"]
    out |= {"inc_df": df, "inc_F": f, "inc_p": float(st.f.sf(f, df, cfg["error_df"])), "binc_F": bf,
            "binc_p": float(st.f.sf(bf, out["bf_model_df"] - out["bi_model_df"], cfg["error_df"]))}
    return out | {"anova_table": final.parameters["sequential"]}



def _factor_columns(cfg: dict) -> tuple[list[float], list[str], list[str]]:
    """Отклик и два фактора примера: cfg["response"], cfg["factor_a"], cfg["factor_b"]."""
    example = load_example(cfg["data"])
    return (numbers(column(example, cfg["response"])), column(example, cfg["factor_a"]),
            column(example, cfg["factor_b"]))


def _table_values(tables: list[dict]) -> dict:
    """Таблицы средних по порядку: m_<уровни>_{mean|se|back_mean|…}; t<i>_{sed|lsd|…}; первая пара — c<i>_{…}."""
    out = {}
    for i, t in enumerate(tables):
        for row in t["rows"]:
            key = _key(" ".join(part.split("=")[-1] for part in row["label"].split(" × ")))
            out |= {f"m_{key}_{k}": v for k, v in _scalars(row).items()}
        out |= {f"t{i}_{k}": v for k, v in _scalars(t).items()}
        if t.get("comparisons"):
            out |= {f"c{i}_{k}": v for k, v in _scalars(t["comparisons"][0]).items()}
    return out


def _factorial(cfg: dict) -> dict:
    """factorial_anova: два фактора (Example 8.1: Tables 8.2, 8.4, 8.5) на шкале cfg["transform"]
    и, для сравнения, на исходной шкале; средние ячеек — для таблицы 8.2a."""
    from core.stats.factorial import factorial_anova

    y, a, b = _factor_columns(cfg)
    names = {"factor_a": cfg["factor_a"], "factor_b": cfg["factor_b"]}
    res = factorial_anova(y, a, b, transform_kind=cfg.get("transform", "none"), column_names=names)
    raw = factorial_anova(y, a, b, column_names=names)
    out = (_rows_by_term(res.parameters["anova_table"], "a") | _rows_by_term(raw.parameters["anova_table"], "raw")
           | _table_values(res.parameters["tables"]) | _scalars(res.statistics))
    z = np.log10(y) if cfg.get("transform") == "log10" else np.asarray(y, float)
    cells: dict[tuple[str, str], list[float]] = {}
    for v, la, lb in zip(z, a, b):
        cells.setdefault((la, lb), []).append(float(v))
    out |= {f"cell_{_key(la)}_{_key(lb)}": float(np.mean(v)) for (la, lb), v in cells.items()}
    for i, effects in enumerate(res.parameters["effects"].values()):
        out |= {f"e{i}_{_key(lv)}": v for lv, v in effects.items()}
    out |= {"grand": float(np.mean(z)), "n_cell": len(next(iter(cells.values()))), "N": len(y),
            "n_terms": len(res.parameters["prediction_terms"]),
            "borderline": any(w.code == "interaction_borderline" for w in res.warnings),
            "trt_ss": sum(r["ss"] for r in res.parameters["anova_table"] if r["term"] != "Residual")}
    return out | {"anova_table": res.parameters["anova_table"]}


def _simple(cfg: dict) -> dict:
    """simple_effects (Witte 18.9): F_se по уровням другого фактора, пары ячеек; рядом — двухфакторный
    ANOVA тех же данных (Table 18.6). Строки таблицы примера — простые эффекты и остаток."""
    from core.stats.factorial import factorial_anova
    from core.stats.simple_effects import simple_effects

    y, a, b = _factor_columns(cfg)
    names = {"factor_a": cfg["factor_a"], "factor_b": cfg["factor_b"]}
    res, two = simple_effects(y, a, b, column_names=names), factorial_anova(y, a, b, column_names=names)
    rows = [{"term": f"{r['effect_of']} | {r['level']}", **{k: r[k] for k in ("df", "ss", "ms", "F", "p")}}
            for r in res.parameters["simple_effects"]]
    side = {cfg["factor_a"]: "a", cfg["factor_b"]: "b"}  # чей эффект: a — фактора A при уровне B
    out = {f"se_{side[r['effect_of']]}_{_key(r['level'])}_{k}": r[k]
           for r in res.parameters["simple_effects"] for k in ("ss", "df", "ms", "F", "p", "p_bonferroni")}
    for c in res.parameters["comparisons"]:
        key = "_".join(_key(g.replace(" @ ", " ")) for g in (c["group1"], c["group2"]))
        out |= {f"pair_{key}_{k}": v for k, v in c.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    for m in res.parameters["cell_means"]:
        out[f"cell_{_key(m['a'])}_{_key(m['b'])}"] = m["mean"]
        out[f"sum_{_key(m['a'])}_{_key(m['b'])}"] = m["mean"] * m["n"]
        out[f"G_{_key(m['b'])}"] = out.get(f"G_{_key(m['b'])}", 0.0) + m["mean"] * m["n"]
        out[f"N_{_key(m['b'])}"] = out.get(f"N_{_key(m['b'])}", 0) + m["n"]
    out |= _rows_by_term(two.parameters["anova_table"], "a") | _scalars(res.statistics)
    out |= {"n_cell": len(y) // len(res.parameters["cell_means"]), "N": len(y),
            "sd_within": res.statistics["ms_within"] ** 0.5}
    residual = {"term": "Residual", "df": res.statistics["df_within"],
                "ss": res.statistics["ms_within"] * res.statistics["df_within"], "ms": res.statistics["ms_within"]}
    return out | {"anova_table": rows + [residual]}


def _unbalanced(cfg: dict) -> dict:
    """unbalanced_anova (Example 11.2): последовательные таблицы в двух порядках (Table 11.13), Type II,
    отбор модели и предсказания аддитивной модели (Table 11.15); число повторов в ячейках (Table 11.3)."""
    from core.stats.unbalanced import unbalanced_anova

    y, a, b = _factor_columns(cfg)
    res = unbalanced_anova(y, a, b, column_names={"factor_a": cfg["factor_a"], "factor_b": cfg["factor_b"]})
    p = res.parameters
    out = (_rows_by_term(p["anova_table"], "s") | _rows_by_term(p["sequential_reverse"], "r")
           | _rows_by_term(p["type2"], "t2") | _rows_by_term(p["selection_steps"][-1]["tests"], "d")
           | _table_values(p["tables"]) | _scalars(res.statistics))
    counts = p["orthogonality"][0]["counts"]
    out |= {f"n_{_key(la)}_{_key(lb)}": n for la, row in counts.items() for lb, n in row.items()}
    totals_a = {la: sum(row.values()) for la, row in counts.items()}
    totals_b: dict[str, int] = {}
    for row in counts.values():
        for lb, n in row.items():
            totals_b[lb] = totals_b.get(lb, 0) + n
    first_a, first_b = next(iter(counts)), next(iter(totals_b))
    out |= {"n_a1": totals_a[first_a], "n_b1": totals_b[first_b], "N": len(y),
            "n_a1b1_orth": totals_a[first_a] * totals_b[first_b] / len(y),
            "n_final_terms": len(p["final_terms"]),
            "raw_diff_b": float(np.mean([v for v, lb in zip(y, b) if lb != first_b])
                                - np.mean([v for v, lb in zip(y, b) if lb == first_b])),
            "modss_a": p["anova_table"][0]["ss"], "modss_b": p["sequential_reverse"][0]["ss"],
            "modss_ab": p["anova_table"][0]["ss"] + p["anova_table"][1]["ss"]}
    g1, g2 = (f"{cfg['factor_a']}={lv}" for lv in cfg["pair"])  # пара уровней A для текста
    pair = next(c for t in p["tables"] for c in t["comparisons"] if (c["group1"], c["group2"]) == (g1, g2))
    out |= {f"pair_{k}": v for k, v in _scalars(pair).items()}
    return out | {"anova_table": p["anova_table"]}



def _nested(cfg: dict) -> dict:
    """nested_anova: группа/член в блоках (Example 8.3: Tables 8.11, 8.12, 8.14) на шкале cfg["transform"];
    разбиение суммы квадратов членов по группам, средние групп со SED."""
    from core.stats.factorial import nested_anova

    example = load_example(cfg["data"])
    y, g, m = numbers(column(example, cfg["response"])), column(example, cfg["group"]), column(example, cfg["member"])
    block = column(example, cfg["block"]) if "block" in cfg else None
    res = nested_anova(y, g, m, block=block, transform_kind=cfg.get("transform", "none"),
                       column_names={"group": cfg["group"], "member": cfg["member"]})
    out = _rows_by_term(res.parameters["anova_table"], "a") | _table_values(res.parameters["tables"]) | _scalars(res.statistics)
    for i, effects in enumerate(res.parameters["effects"].values()):
        out |= {f"e{i}_{_key(lv)}": v for lv, v in effects.items()}
    sizes: dict[str, set] = {}
    for gg, mm in zip(g, m):
        sizes.setdefault(gg, set()).add(mm)
    out |= {f"k_{_key(gg)}": len(ms) for gg, ms in sizes.items()}
    out |= {"N": len(y), "n_groups": len(sizes), "n_members": sum(len(ms) for ms in sizes.values()),
            "n_blocks": len(set(block)) if block else 1}
    return out | {"anova_table": res.parameters["anova_table"]}


def _subsampling(cfg: dict) -> dict:
    """rcbd_subsampling_anova (Example 7.2B, Table 7.7) и, для сравнения, неверная таблица без страты
    делянок (Table 7.8): блок + вариант против разброса всех строк."""
    from core.stats.blocking import rcbd_subsampling_anova

    example = load_example(cfg["data"])
    y, trt, blk = numbers(column(example, cfg["response"])), column(example, cfg["factor"]), column(example, cfg["block"])
    res = rcbd_subsampling_anova(y, trt, blk, column(example, cfg["unit"]))
    st = res.statistics
    naive_df = len(y) - 1 - st["df_block"] - st["df_treatment"]
    naive_ms = (st["ss_total"] - st["ss_block"] - st["ss_treatment"]) / naive_df
    out = _scalars(st) | _rows_by_term(res.parameters["anova_table"], "a")
    out |= {k.removeprefix("mean_"): v for k, v in _estimates(res).items() if k.startswith("mean_")}
    out |= {"se_mean": res.estimates[0].std_error, "k": res.parameters["subsamples_per_unit"],
            "t": len(res.parameters["labels"]), "n_blocks": len(res.parameters["blocks"]), "N": len(y),
            "naive_df": naive_df, "naive_ms": naive_ms, "naive_F": st["ms_treatment"] / naive_ms,
            "naive_F_block": st["ms_block"] / naive_ms,
            "plot_ms": st["ms_resid"] / res.parameters["subsamples_per_unit"]}
    return out | {"anova_table": res.parameters["anova_table"]}


def _latin(cfg: dict) -> dict:
    """latin_square_anova: один фактор вариантов (Table 9.4) и два фактора cfg["factors"] (Tables 9.2,
    9.5, 9.6): страты рядов и колонок, эффекты рядов и колонок, таблица средних."""
    from core.stats.designs import latin_square_anova

    example = load_example(cfg["data"])
    y, rows, cols = numbers(column(example, cfg["response"])), column(example, cfg["row"]), column(example, cfg["col"])
    one = latin_square_anova(y, column(example, cfg["factor"]), rows, cols, column_names={"factor_a": cfg["factor"]})
    fa, fb = cfg["factors"]
    two = latin_square_anova(y, column(example, fa), rows, cols, factor_b=column(example, fb),
                             column_names={"factor_a": fa, "factor_b": fb})
    out = (_rows_by_term(one.parameters["anova_table"], "s") | _rows_by_term(two.parameters["anova_table"], "a")
           | _table_values(two.parameters["tables"]) | _scalars(two.statistics))
    for name in ("Row", "Column"):
        out |= {f"e_{_key(lv)}": v for lv, v in two.parameters["effects"][name].items()}
    out |= {"grand": float(np.mean(y)), "t": len(set(rows)), "N": len(y)}
    return out | {"anova_table": two.parameters["anova_table"]}



def _heritability(cfg: dict) -> dict:
    """heritability: компоненты (sg, sge, se и их SE), H² стандартная и по Каллису, LRT и P (p_lrt),
    e, r; лучший и второй по BLUP сорт (g1, blup1, mean1, g2 …), N, число сортов."""
    from core.stats.heritability import heritability

    example = load_example(cfg["data"])
    y = numbers(column(example, cfg["response"]))
    env = column(example, cfg["factor_b"]) if cfg.get("factor_b") else None
    block = column(example, cfg["block"]) if cfg.get("block") else None
    res = heritability(y, column(example, cfg["factor_a"]), env, block)
    st, par = res.statistics, res.parameters
    comp = {c["component"]: c for c in par["components"]}
    out = {"N": len(y), "n_g": st["n_genotypes"], "sg": st["sigma2_g"], "se": st["sigma2_e"],
           "sg_se": comp["genotype"]["se"], "h2s": st["h2_standard"], "h2c": st["h2_cullis"],
           "lrt": st["lrt"], "p_lrt": st["p_value"], "e": par["h2_standard"]["e"], "r": par["h2_standard"]["r"]}
    if "ge" in comp:
        out |= {"sge": comp["ge"]["variance"], "n_e": st["n_environments"]}
    for i, row in enumerate(par["blups"][:2], start=1):
        out |= {f"g{i}": row["genotype"], f"blup{i}": row["blup"], f"mean{i}": row["mean"], f"sep{i}": row["se_pred"]}
    return out


def _stability(cfg: dict) -> dict:
    """stability_regression: N, сорта, среды, повторности; F и P строк ANOVA (Genotype, GxE_lin, dev);
    сорта с наименьшим и наибольшим b (b_lo, g_lo, b_hi, g_hi); число сортов с b ≠ 1 и S²d > 0 при α."""
    from core.stats.stability import stability_regression

    example = load_example(cfg["data"])
    y = numbers(column(example, cfg["response"]))
    cols = [column(example, cfg[k]) for k in ("factor_a", "factor_b")]
    block = column(example, cfg["block"]) if cfg.get("block") else None
    res = stability_regression(y, *cols, block=block)
    rows = res.parameters["stability_rows"]
    anova = {r["term"]: r for r in res.parameters["anova_table"]}
    lo, hi = min(rows, key=lambda r: r["b"]), max(rows, key=lambda r: r["b"])
    err = res.parameters["pooled_error"] or {}
    return {"N": len(y), "n_g": len(rows), "n_e": len(res.parameters["environments"]), "reps": err.get("r", 1),
            "F_gelin": anova["G×E (linear)"]["F"], "p_gelin": anova["G×E (linear)"]["p"],
            "F_dev": anova["Pooled deviation"].get("F"), "p_dev": anova["Pooled deviation"].get("p"),
            "b_lo": lo["b"], "g_lo": lo["genotype"], "m_lo": lo["mean"], "b_hi": hi["b"], "g_hi": hi["genotype"],
            "m_hi": hi["mean"], "n_b": sum(1 for r in rows if r["p_b1"] < 0.05),
            "n_s2d": sum(1 for r in rows if r["p_dev"] is not None and r["p_dev"] < 0.05)}


def _strip(cfg: dict) -> dict:
    """strip_plot_anova: таблица ANOVA (anova_table), F и P по члену (a<i>_*), SED и df пяти видов
    сравнения (sed_<вид>, sdf_<вид>), r, a, b, N; средние сочетаний m_<A>_<B> по уровням."""
    from core.stats.strip_plot import strip_plot_anova

    example = load_example(cfg["data"])
    y = numbers(column(example, cfg["response"]))
    a, b, blk = (column(example, cfg[k]) for k in ("factor_a", "factor_b", "block"))
    names = {"value": cfg["response"], "factor_a": cfg["factor_a"], "factor_b": cfg["factor_b"], "block": cfg["block"]}
    res = strip_plot_anova(y, a, b, blk, column_names=names)
    out = {"N": len(y), "r": len(set(blk)), "tA": len(set(a)), "tB": len(set(b))}
    out |= _rows_by_term(res.parameters["anova_table"], "a")
    out |= {f"sed_{s['comparison']}": s["sed"] for s in res.parameters["strip_sed"]}
    out |= {f"sdf_{s['comparison']}": s["df"] for s in res.parameters["strip_sed"]}
    for t in res.parameters["tables"]:
        for row in t["rows"]:
            key = "_".join(part.split("=", 1)[1] for part in row["label"].split(" × "))
            out[f"m_{key}"] = round(row["mean"], 4)
    return out | {"anova_table": res.parameters["anova_table"]}


def _split(cfg: dict) -> dict:
    """split_plot_anova (Example 9.5, Tables 9.12, 9.14): средние сочетаний m<i>_<j>_* по порядку уровней
    cfg["order_a"] × cfg["order_b"]; SED внутри и между уровнями A; разности A по уровням B (d<j>); LSD с
    поправкой Бонферрони на cfg["tests"] сравнений (Example 9.5C); для сравнения — неверный анализ как
    факторного опыта в блоках, без страты целых делянок."""
    from scipy import stats as sps

    from core.stats.designs import split_plot_anova
    from core.stats.factorial import factorial_anova

    example = load_example(cfg["data"])
    y = numbers(column(example, cfg["response"]))
    a, b, blk = (column(example, cfg[k]) for k in ("factor_a", "factor_b", "block"))
    names = {"factor_a": cfg["factor_a"], "factor_b": cfg["factor_b"]}
    res = split_plot_anova(y, a, b, block=blk, whole_plot=column(example, cfg["whole_plot"]), column_names=names)
    table = res.parameters["tables"][0]
    out = _scalars(res.statistics) | _rows_by_term(res.parameters["anova_table"], "a") | {"t0_se_df": table["se_df"]}
    cell = {tuple(part.split("=", 1)[1] for part in r["label"].split(" × ")): r for r in table["rows"]}
    for i, la in enumerate(cfg["order_a"]):
        for j, lb in enumerate(cfg["order_b"]):
            out |= {f"m{i}_{j}_{k}": v for k, v in _scalars(cell[(la, lb)]).items()}
            # средняя 4 значений с двумя знаками точна в 4-м знаке (8.1175): округление до 4 знаков
            # даёт одно и то же число при любых версиях numpy, и формат .3f не зависит от них
            out[f"m{i}_{j}_mean"] = round(out[f"m{i}_{j}_mean"], 4)
    for j in range(len(cfg["order_b"])):
        out[f"d{j}"] = round(out[f"m0_{j}_mean"] - out[f"m1_{j}_mean"], 4)
    pairs = {(c["group1"].split(" × ")[0] == c["group2"].split(" × ")[0]): c for c in table["comparisons"]}
    out |= {f"within_{k}": v for k, v in _scalars(pairs[True]).items()}
    out |= {f"across_{k}": v for k, v in _scalars(pairs[False]).items()}
    q = 1 - 0.05 / cfg["tests"] / 2
    out |= {"t_within": float(sps.t.ppf(q, out["within_df"])), "t_across": float(sps.t.ppf(q, out["across_df"]))}
    out |= {"lsd_within": out["t_within"] * out["within_sed"], "lsd_across": out["t_across"] * out["across_sed"]}
    naive = factorial_anova(y, a, b, block=blk, column_names=names)
    out |= _rows_by_term(naive.parameters["anova_table"], "n")
    out |= {"N": len(y), "m": len(set(blk)), "tA": len(set(a)), "tB": len(set(b))}
    return out | {"anova_table": res.parameters["anova_table"]}


def _alpha(cfg: dict) -> dict:
    """alpha_lattice_anova: внутриблочная таблица (a<i>_*), статистики REML и SED, план (t, k, r, N),
    эффективность против RCBD (eff, sed_rcbd)."""
    from core.stats.alpha_lattice import alpha_lattice_anova

    example = load_example(cfg["data"])
    y = numbers(column(example, cfg["response"]))
    g, blk, rep = (column(example, cfg[k]) for k in ("factor", "block", "replicate"))
    res = alpha_lattice_anova(y, g, blk, rep)
    par = res.parameters
    out = _scalars(res.statistics) | _rows_by_term(par["anova_table"], "a")
    out |= {"N": len(y), "t": len(set(g)), "r": len(set(rep)), "k": len(y) // len(set(zip(rep, blk))),
            "sed_min": par["sed_min"], "sed_max": par["sed_max"],
            "eff": par["efficiency"]["vs_rcbd"], "sed_rcbd": par["efficiency"]["sed_rcbd"]}
    return out | {"anova_table": par["anova_table"]}


def _augmented(cfg: dict) -> dict:
    """augmented_rcbd: таблица ANOVA (a<i>_*), статистики, SED четырёх видов (sed_<вид>), лучший новый
    сорт (best_*), его сравнение со стандартом (cmp_*), число значимых сравнений (n_sig), план (b, c, n, N)."""
    from core.stats.augmented import augmented_rcbd

    example = load_example(cfg["data"])
    y = numbers(column(example, cfg["response"]))
    blk = column(example, cfg["block"])
    res = augmented_rcbd(y, column(example, cfg["factor"]), blk)
    par = res.parameters
    best = par["new_entries"][0]
    cmp = next(r for r in par["comparisons"] if r["group2"] == best["level"])
    out = _scalars(res.statistics) | _rows_by_term(par["anova_table"], "a")
    out |= {f"sed_{r['kind']}": r["sed"] for r in par["augmented_sed"]}
    out |= {f"best_{k}": v for k, v in best.items() if k != "rank"} | {f"cmp_{k}": v for k, v in _scalars(cmp).items()}
    out |= {"b": len(set(blk)), "c": len(par["checks"]), "n": par["n_new"], "N": len(y), "control": par["control"],
            "n_sig": sum(r["p_adjusted"] < par["alpha"] for r in par["comparisons"])}
    # точные половины (70.235): округление до 4 знаков — одно и то же число при любых версиях numpy
    out |= {k: round(out[k], 4) for k in ("best_mean", "best_raw_mean", "cmp_mean_diff")}
    return out | {"anova_table": par["anova_table"]}


def _bibd(cfg: dict) -> dict:
    """bibd_anova: внутриблочный анализ (Table 9.21), параметры плана и коэффициент SED/s (Example 9.9B);
    скорректированные и простые средние adj_<уровень>, raw_<уровень>; план (a) книги — формулой по
    cfg["plan_a"] = [λ, n] при том же t."""
    from core.stats.designs import bibd_anova

    example = load_example(cfg["data"])
    y = numbers(column(example, cfg["response"]))
    res = bibd_anova(y, column(example, cfg["factor"]), column(example, cfg["block"]))
    info = res.parameters["design"]
    out = _scalars(res.statistics) | _rows_by_term(res.parameters["anova_table"], "a")
    out |= {f"d_{k}": v for k, v in _scalars(info).items()}
    out |= {f"adj_{_key(k)}": v for k, v in res.parameters["adjusted_means"].items()}
    out |= {f"raw_{_key(k)}": v for k, v in res.parameters["unadjusted_means"].items()}
    out |= {"sed_factor": res.statistics["sed"] / np.sqrt(res.statistics["ms_resid"])}
    lam, n = cfg["plan_a"]
    ef_a = lam * info["t"] / (n * n)
    out |= {"a_ef": ef_a, "a_factor": float(np.sqrt(2 / (n * ef_a))), "a_N": info["t"] * n,
            "a_df": info["t"] * n - 2 * info["t"] + 1}
    return out | {"anova_table": res.parameters["anova_table"]}


def _ancova(cfg: dict) -> dict:
    """ancova (Example 15.4A, Tables 15.16, 15.17): проверка ковариаты cc*, последовательная таблица q*,
    отбор sel<шаг>_*, параметры e*; средние adj<i>_*, raw<i>_* по порядку cfg["order"]. С двумя факторами
    cfg["factors"] (Example 15.4B, Table 15.18): шаги f<шаг>_<терм>_p, линии сортов line<i>_*."""
    from core.stats.ancova import ancova

    example = load_example(cfg["data"])
    y, cov = numbers(column(example, cfg["response"])), numbers(column(example, cfg["covariate"]))
    names = {"group": cfg["factor"], "covariate": cfg["covariate"]}
    res = ancova(y, column(example, cfg["factor"]), cov, column_names=names)
    par = res.parameters
    out = _scalars(res.statistics) | _rows_by_term(par["covariate_check"], "cc") | _rows_by_term(par["sequential"], "q")
    out |= _rows_by_term(par["parameter_tests"], "e")
    for step, sel in enumerate(par["selection"]):
        out |= _rows_by_term(sel["tests"], f"sel{step}_")
    for prefix, key in (("adj", "adjusted_means"), ("raw", "unadjusted_means")):
        by = {m["group"]: m for m in par[key]}
        for i, g in enumerate(cfg["order"]):
            out |= {f"{prefix}{i}_{k}": v for k, v in _scalars(by[g]).items()}
    fa, fb = cfg["factors"]
    two = ancova(y, column(example, fa), cov, factor_b=column(example, fb),
                 column_names={"group": fa, "factor_b": fb, "covariate": cfg["covariate"]})
    out |= _rows_by_term(two.parameters["covariate_check"], "fcc")
    for step, sel in enumerate(two.parameters["selection"]):
        out |= _rows_by_term(sel["tests"], f"f{step}_")
    for i, line in enumerate(two.parameters["group_lines"]):
        out |= {f"line{i}_{k}": v for k, v in _scalars(line).items()} | {f"line{i}_drop10": -10 * line["slope"]}
    out |= _rows_by_term(two.parameters["parameter_tests"], "fe")
    from scipy import stats as sps

    resid = par["plots"]["residual_vs_fitted"]["residuals"]  # R2.7 смотрит на отклик, а не на остатки
    out |= {"N": len(y), "n_groups": len(cfg["order"]), "y_skew": float(sps.skew(y)),
            "resid_skew": float(sps.skew(resid))}
    return out | {"anova_table": par["sequential"]}



def _subject_columns(cfg: dict) -> tuple[list[float], list[str], list[str]]:
    """Отклик, условие и субъект примера повторных измерений (cfg: response, condition, subject)."""
    example = load_example(cfg["data"])
    return (numbers(column(example, cfg["response"])), column(example, cfg["condition"]),
            column(example, cfg["subject"]))


def _rm(cfg: dict) -> dict:
    """rm_anova (Witte, гл. 17): таблица a*, средние m<i>_mean, Тьюки tk<i>_*, парные t pp<i>_* по
    порядку условий; F однофакторного ANOVA на тех же числах — как будто субъекты разные (Table 17.6)."""
    from core.stats.anova import one_way_anova
    from core.stats.repeated import rm_anova

    y, cond, subj = _subject_columns(cfg)
    res = rm_anova(y, cond, subj)
    par = res.parameters
    out = _scalars(res.statistics) | _rows_by_term(par["anova_table"], "a") | {"rm_p": res.p_value}
    out |= {f"m{i}_mean": m["mean"] for i, m in enumerate(par["means"])}
    out |= _rows_by_term(par["comparisons"], "tk") | _rows_by_term(par["paired_comparisons"], "pp")
    out["hsd"] = par["comparisons"][0]["mean_diff"] - par["comparisons"][0]["ci_lower"]
    one = one_way_anova(*[[v for v, c in zip(y, cond) if c == lv] for lv in par["labels"]])
    out |= {"one_F": one.statistics["F"], "one_p": one.p_value, "one_df": len(y) - len(par["labels"]),
            "k": len(par["labels"])}
    return out | {"anova_table": par["anova_table"]}


def _friedman(cfg: dict) -> dict:
    """friedman: суммы и средние рангов r<i>_*, пары Уилкоксона с Холмом c<i>_* по порядку условий;
    для сравнения — ANOVA повторных измерений на тех же баллах."""
    from core.stats.friedman import friedman
    from core.stats.repeated import rm_anova

    y, cond, subj = _subject_columns(cfg)
    res = friedman(y, cond, subj)
    out = _scalars(res.statistics) | {"fr_p": res.p_value}
    out |= _rows_by_term(res.parameters["ranks"], "r") | _rows_by_term(res.parameters["comparisons"], "c")
    n, k = res.statistics["n_subjects"], res.statistics["n_conditions"]
    out |= {"n_pairs": len(res.parameters["comparisons"]), "rank_total": n * k * (k + 1) / 2}
    rm = rm_anova(y, cond, subj)
    return out | {"rm_F": rm.statistics["F"], "rm_p": rm.p_value, "rm_p_gg": rm.statistics["p_gg"]}


def _mixed_fit(cfg: dict, covariate: bool):
    """mixed_model на примере: факторы, вложенная структура, трансформация; с ковариатой — отбор."""
    from core.stats.mixed import mixed_model

    ex = load_example(cfg["data"])
    col = lambda k: column(ex, cfg[k]) if k in cfg else None  # noqa: E731
    names = {k: cfg[k] for k in ("factor_a", "factor_b", "stratum_1", "stratum_2") if k in cfg}
    extra = {}
    if covariate:
        names["covariate"] = cfg["covariate"]
        extra = {"covariate": numbers(col("covariate")), "selection": "backward",
                 "covariate_transform": cfg.get("covariate_transform", "none")}
    return mixed_model(numbers(column(ex, cfg["response"])), col("factor_a"), col("stratum_1"),
                       factor_b=col("factor_b"), stratum_2=col("stratum_2"),
                       transform_kind=cfg.get("transform", "none"), column_names=names, **extra)


def _mixed(cfg: dict) -> dict:
    """mixed_model (Example 16.2): без ковариаты — компоненты vc*, F инкрементные inc*, разность
    уровней фактора B dB_*; с ковариатой и отбором — шаги s<шаг>_*, параметры fe*, компоненты cvc*,
    разность cdB_*, доля дисперсии, учтённая фиксированной моделью."""
    base, cov = _mixed_fit(cfg, False), _mixed_fit(cfg, True)
    out = _rows_by_term(base.parameters["variance_components"], "vc") | _rows_by_term(base.parameters["incremental"], "inc")
    out |= {f"vc_null{i}": v for i, v in enumerate(base.parameters["variance_components_null"])}
    out |= _scalars(base.statistics)
    means = {m["factor"]: m for m in base.parameters["factor_means"]}
    out |= {f"dB_{k}": v for k, v in _scalars(means[cfg["factor_b"]]["differences"][0]).items()}
    for step, sel in enumerate(cov.parameters["selection_steps"]):
        out |= _rows_by_term(sel["tests"], f"s{step}_")
    out |= _rows_by_term(cov.parameters["fixed_effects"], "fe") | _rows_by_term(cov.parameters["variance_components"], "cvc")
    cmeans = {m["factor"]: m for m in cov.parameters["factor_means"]}
    out |= {f"cdB_{k}": v for k, v in _scalars(cmeans[cfg["factor_b"]]["differences"][0]).items()}
    if cfg.get("transform") == "log10":  # разность на log10-шкале → отношение на исходной [BioStat]
        out |= {"dB_ratio": 10 ** out["dB_difference"], "cdB_ratio": 10 ** out["cdB_difference"]}
    out |= {"cov_" + k: v for k, v in _scalars(cov.statistics).items()}
    ex = load_example(cfg["data"])
    out |= {"N": len(column(ex, cfg["response"])), "n_s1": len(set(column(ex, cfg["stratum_1"]))),
            "n_s2": len(set(column(ex, cfg["stratum_2"]))), "n_steps": len(cov.parameters["selection_steps"])}
    return out



def _factor_block(cfg: dict) -> tuple[list[float], list[str], list[str] | None]:
    """Отклик, фактор и (если есть) блок примера."""
    ex = load_example(cfg["data"])
    block = column(ex, cfg["block"]) if "block" in cfg else None
    return numbers(column(ex, cfg["response"])), column(ex, cfg["factor"]), block


def _contrasts(cfg: dict) -> dict:
    """treatment_contrasts (Examples 8.4D–E): набор cfg["contrasts"] — таблица a*, контрасты k<i>_*;
    один контраст cfg["single"] с остатком — таблица s*; средние m<i>_mean по порядку уровней."""
    from core.stats.contrasts import treatment_contrasts

    y, g, blk = _factor_block(cfg)
    names = {"group": cfg["factor"]}
    res = treatment_contrasts(y, g, blk, contrasts=cfg["contrasts"], column_names=names)
    out = _scalars(res.statistics) | _rows_by_term(res.parameters["anova_table"], "a")
    out |= _rows_by_term(res.parameters["contrasts"], "k")
    out |= {f"m{i}_mean": m["mean"] for i, m in enumerate(res.parameters["means"])}
    one = treatment_contrasts(y, g, blk, contrasts=cfg["single"], column_names=names)
    out |= _rows_by_term(one.parameters["anova_table"], "s") | _rows_by_term(one.parameters["contrasts"], "sk")
    return out | {"se_mean": res.parameters["means"][0]["se"], "anova_table": res.parameters["anova_table"]}


def _poly(cfg: dict) -> dict:
    """polynomial_contrasts (Example 8.6, Tables 8.24–8.25): таблица a*, контрасты k<i>_* (сырые и
    стандартизованные), линейный тренд lin_a + lin_b·x и квадратичный quad_*."""
    from core.stats.contrasts import polynomial_contrasts

    y, g, blk = _factor_block(cfg)
    res = polynomial_contrasts(y, g, blk, degree=cfg.get("degree", 2), transform_kind=cfg.get("transform", "none"),
                               column_names={"group": cfg["factor"]})
    par = res.parameters
    out = _scalars(res.statistics) | _rows_by_term(par["anova_table"], "a") | _rows_by_term(par["contrasts"], "k")
    lin, quad = par["trend_fits"][0]["coefficients"], par["trend_fits"][1]["coefficients"]
    out |= {"lin_a": lin[0], "lin_b": lin[1], "quad_a": quad[0], "quad_b": quad[1], "quad_c": quad[2],
            "ratio20": float(np.exp(20 * lin[1]))}  # шаг 20 мВ на ln-шкале → множитель [BioStat]
    out |= {"lin_coef0": par["contrasts"][0]["coefficients"][g[0]], "n_levels": len(par["x"]),
            "x_min": min(par["x"]), "x_max": max(par["x"])}
    return out | {"anova_table": par["anova_table"]}


def _scheffe(cfg: dict) -> dict:
    """scheffe_test (Witte, стр. 314): пары sc<i>_*, контраст cfg["contrasts"] c<i>_*; для сравнения —
    Тьюки tk<i>_* и однофакторный ANOVA на тех же группах (по порядку cfg["order"])."""
    from core.stats.anova import one_way_anova, tukey_hsd
    from core.stats.oneway import scheffe_test

    y, g, _ = _factor_block(cfg)
    groups = [[v for v, x in zip(y, g) if x == lv] for lv in cfg["order"]]
    res = scheffe_test(*groups, labels=cfg["order"], contrasts=cfg["contrasts"])
    out = _scalars(res.statistics) | _rows_by_term(res.parameters["comparisons"], "sc")
    out |= _rows_by_term(res.parameters["contrasts"], "c")
    tk = tukey_hsd(*groups, labels=cfg["order"])
    out |= _rows_by_term(tk.parameters["comparisons"], "tk") | _scalars({f"tk_{k}": v for k, v in tk.statistics.items()})
    one = one_way_anova(*groups)
    out |= {"one_F": one.statistics["F"], "one_p": one.p_value, "n_per": len(groups[0])}
    first = tk.parameters["comparisons"][0]
    out |= {"tk_hsd": first["mean_diff"] - first["ci_lower"], "sc_crit": res.statistics["critical_S"] * out["sc0_se"]}
    out |= {f"m{i}_mean": sum(gr) / len(gr) for i, gr in enumerate(groups)}
    return out


def _glm(cfg: dict) -> dict:
    """glm_analysis (Example 18.2): полная модель — таблица девианса d<i>_*, φ, последовательные
    таблицы q<i>_* и r<i>_*; обратный отбор — шаги st<k>_<j>_*, итоговая модель (statistics),
    средние уровней fp<i>_* и сравнение c<i>_* (отношение шансов)."""
    from core.stats.glm import glm_analysis

    ex = load_example(cfg["data"])
    col = lambda k: column(ex, cfg[k]) if k in cfg else None  # noqa: E731
    names = {k: cfg[k] for k in ("factor_a", "factor_b", "block") if k in cfg}
    res = glm_analysis(numbers(column(ex, cfg["response"])), factor_a=col("factor_a"), factor_b=col("factor_b"),
                       block=col("block"), trials=col("trials"), selection=cfg.get("selection", "none"),
                       column_names=names)
    par = res.parameters
    out = _scalars(res.statistics) | _rows_by_term(par["anodev"], "d")
    out |= {"phi_full": par["dispersion"]["phi"], "p_over": par["dispersion"]["p_overdispersion"],
            "phi_pearson": par["dispersion"]["pearson_estimate"]}
    from scipy import stats  # критическое χ² остаточного девианса (проверка сверхдисперсии, стр. 488)

    out["chi_crit"] = float(stats.chi2.ppf(0.95, out["d1_df"]))
    out |= _rows_by_term(par["sequential"], "q") | _rows_by_term(par["sequential_reverse"], "r")
    for step in par.get("selection_steps", []):
        out |= _rows_by_term(step["tests"], f"st{step['step']}_")
        out[f"st{step['step']}_phi"] = step["phi"]
    out |= _rows_by_term(par["factor_predictions"], "fp") | _rows_by_term(par["comparisons"], "c")
    blocks = col("block")
    return out | {"n_units": len(blocks or []), "n_blocks": len(set(blocks or [])),
                  "m_trials": numbers(col("trials"))[0] if "trials" in cfg else 0}


def _counts(cfg: dict) -> dict:
    """count_regression: одни и те же счёты и фактор в моделях Пуассона (p_), NB (nb_), ZIP (zip_)
    — log L, AIC, нули, LR против Пуассона, α и π; средние уровней <m>_fp<i>_* по порядку
    cfg["order"]; ZINB — zinb_failed = 1, если подгонка вырождена."""
    from core.stats.counts import count_regression

    y, g, _ = _factor_block(cfg)
    out = {"n": len(y), "zeros": sum(v == 0 for v in y), "ratio_var_mean": float(np.var(y, ddof=1) / np.mean(y))}
    for model, key in (("poisson", "p"), ("negbin", "nb"), ("zip", "zip")):
        res = count_regression(y, factor_a=g, model=model, column_names={"factor_a": cfg["factor"]})
        out |= {f"{key}_{k}": v for k, v in _scalars(res.statistics).items()}
        preds = {p["level"]: p for p in res.parameters["factor_predictions"]}
        out |= _rows_by_term([preds[lv] for lv in cfg["order"]], f"{key}_fp")
        out |= _rows_by_term(res.parameters["term_tests"], f"{key}_t")
        extra = res.parameters.get("nb_alpha") or {}
        out |= {f"{key}_alpha": extra["estimate"], f"{key}_alpha_se": extra["se"]} if extra else {}
        zi = res.parameters.get("zero_inflation")
        out |= {f"{key}_pi": zi["pi"], f"{key}_pi_lower": zi["lower"], f"{key}_pi_upper": zi["upper"]} if zi else {}
    out["aic_gap"] = out["zip_aic"] - out["nb_aic"]
    zinb = count_regression(y, factor_a=g, model="zinb")
    out["zinb_failed"] = int(any(w.code == "count_fit_failed" for w in zinb.warnings))
    groups = [[v for v, x in zip(y, g) if x == lv] for lv in cfg["order"]]
    out |= {f"g{i}_mean": float(np.mean(gr)) for i, gr in enumerate(groups)}
    return out | {f"g{i}_zeros": sum(v == 0 for v in gr) for i, gr in enumerate(groups)}


def _beta(cfg: dict) -> dict:
    """beta_regression: модель с взаимодействием — LR-тест взаимодействия i0_*; аддитивная модель
    (statistics, φ с ДИ, LR членов t<i>_*), предсказанные доли fp<i>_* по cfg["order"] первого
    фактора и отношения шансов c<i>_* — к первому уровню порядка; доли ячеек — средние cm<i>."""
    from core.stats.beta_regression import beta_regression

    ex = load_example(cfg["data"])
    y, a, b = (column(ex, cfg[k]) for k in ("response", "factor_a", "factor_b"))
    kw = {"factor_a": a, "factor_b": b, "block": column(ex, cfg["block"]),
          "column_names": {k: cfg[k] for k in ("factor_a", "factor_b", "block")}}
    full = beta_regression(numbers(y), interactions="yes", **kw)
    res = beta_regression(numbers(y), interactions="no", **kw)
    par = res.parameters
    out = _scalars(res.statistics) | _rows_by_term(full.parameters["term_tests"], "i")
    out |= _rows_by_term(par["term_tests"], "t") | {f"prec_{k}": v for k, v in par["precision"].items()}
    preds = {p["level"]: p for p in par["factor_predictions"] if p["factor"] == cfg["factor_a"]}
    out |= _rows_by_term([preds[lv] for lv in cfg["order"]], "fp")
    pairs = {c["pair"]: c for c in par["comparisons"]}
    base = cfg["order"][0]
    rows = [pairs.get(f"{base} − {lv}") or pairs[f"{lv} − {base}"] for lv in cfg["order"][1:]]
    out |= _rows_by_term(rows, "c") | {"full_aic": full.statistics["aic"], "n": len(y)}
    vals = numbers(y)
    out |= {f"cm{i}": float(np.mean([v for v, g in zip(vals, a) if g == lv])) for i, lv in enumerate(cfg["order"])}
    return out


def _ordinal(cfg: dict) -> dict:
    """ordinal_regression (пропорциональные шансы): коэффициенты co<i>_*, пороги th<i>_*,
    вероятности категорий pr<i>_<j> и наблюдённые доли obs<i>_<j> по уровням фактора (i) и
    категориям cfg["categories"] (j), наклоны по порогам sl<c>_<i>."""
    from core.stats.categorical import ordinal_regression

    ex = load_example(cfg["data"])
    resp, fac = column(ex, cfg["response"]), column(ex, cfg["factor_a"])
    cats = [c.strip() for c in cfg["categories"].split(",")]
    res = ordinal_regression(resp, factor_a=fac, levels=cfg["categories"],
                             column_names={"factor_a": cfg["factor_a"]})
    par = res.parameters
    out = _scalars(res.statistics) | {"ord_p": res.p_value}
    out |= _rows_by_term(par["coefficients"], "co") | _rows_by_term(par["thresholds"], "th")
    levels = sorted(set(fac))
    probs = {p["level"]: p["probabilities"] for p in par["category_probabilities"]}
    for i, lv in enumerate(levels):
        sub = [r for r, f in zip(resp, fac) if f == lv]
        out |= {f"pr{i}_{j}": probs[lv][c] for j, c in enumerate(cats)}
        out |= {f"obs{i}_{j}": sub.count(c) / len(sub) for j, c in enumerate(cats)}
        out[f"n{i}"] = len(sub)
    for c, cut in enumerate(par["proportionality"]):
        out |= {f"sl{c}_{i}": v for i, v in enumerate(cut["slopes"].values())}
    return out | {"n_levels": len(levels), "n_categories": len(cats)}


def _block_curve_data(cfg: dict) -> tuple[list[float], list[float], list[str], dict]:
    """Отклик, доза и блоки примера кривой в блоках; имена колонок для таблиц."""
    ex = load_example(cfg["data"])
    names = {"x": cfg["x"], "block": cfg["block"]}
    return numbers(column(ex, cfg["y"])), numbers(column(ex, cfg["x"])), column(ex, cfg["block"]), names


def _curve_blocks(cfg: dict) -> dict:
    """curve_in_blocks: полином cfg["degree"] в RCBD — последовательная таблица s<i>_*, параметры b<i>_*,
    предсказания pr<i>_* (cfg["x_predict"]), вершина параболы x_top; прямая в блоках — l<i>_*."""
    from core.stats.curve_designs import curve_in_blocks

    y, x, blk, names = _block_curve_data(cfg)
    res = curve_in_blocks(y, x, block=blk, degree=cfg.get("degree", 2), x_predict=cfg.get("x_predict", ""),
                          column_names=names)
    par = res.parameters
    out = _scalars(res.statistics) | _rows_by_term(par["sequential"], "s") | _rows_by_term(par["parameter_tests"], "b")
    out |= _rows_by_term(par["predictions"], "pr")
    line = curve_in_blocks(y, x, block=blk, degree=1, column_names=names)
    out |= _rows_by_term(line.parameters["sequential"], "l") | {"l_p_lof": line.statistics["p_lack_of_fit"]}
    est = [r["estimate"] for r in par["parameter_tests"]]
    centre = float(np.mean(x))
    shifts = [0.0] + [r["estimate"] for r in par["parameter_tests"] if r["term"].startswith(cfg["block"] + " ")]
    out["alpha_avg"] = est[0] + float(np.mean(shifts))  # уровень параболы в x̄ для среднего блока
    out |= {"x_center": centre, "x_top": centre - est[-2] / (2 * est[-1]), "beta2_1e4": est[-1] * 1e4,
            "n": len(y), "n_blocks": len(set(blk)),
            "n_doses": len(set(x)), "x_max": max(x)}
    return out | {"anova_table": par["sequential"]}


def _nonlinear_blocks(cfg: dict) -> dict:
    """nonlinear_in_blocks: экспонента α + β·exp(−γx) со сдвигами блоков — параметры b<i>_* (α, блоки, β, γ),
    неадекватность lof_*, предсказания pr<i>_*; α* для среднего блока, доза половины отклика x50;
    для сравнения — неадекватность квадратичной кривой в блоках q_*."""
    from core.stats.curve_designs import curve_in_blocks, nonlinear_in_blocks

    y, x, blk, names = _block_curve_data(cfg)
    res = nonlinear_in_blocks(y, x, block=blk, model=cfg.get("model", "exponential"),
                              x_predict=cfg.get("x_predict", ""), column_names=names)
    par = res.parameters
    rows = par["parameter_tests"]
    out = _scalars(res.statistics) | _rows_by_term(rows, "b") | _rows_by_term(par["predictions"], "pr")
    out |= {f"lof_{k}": v for k, v in par["lack_of_fit"].items()}
    shifts = [0.0] + [r["estimate"] for r in rows if r["term"].startswith(cfg["block"] + " ")]
    gamma = rows[-1]["estimate"]
    out |= {"alpha_avg": rows[0]["estimate"] + float(np.mean(shifts)), "x50": float(np.log(2) / gamma),
            "n": len(y), "n_blocks": len(set(blk)), "n_doses": len(set(x))}
    quad = curve_in_blocks(y, x, block=blk, degree=2, column_names=names)
    return out | {"q_F_lof": quad.statistics["F_lack_of_fit"], "q_p_lof": quad.statistics["p_lack_of_fit"],
                  "q_ms_resid": quad.statistics["ms_resid"]}


def _glmm(cfg: dict) -> dict:
    """glmm_analysis: биномиальная GLMM со случайным стадом — дисперсия vc_*, параметры b<i>_*, Вальд w<i>_*,
    вероятности уровней fp<i>_*, отношения шансов c<i>_*, −2ℓ GLM без стада (glm_m2ll)."""
    from core.stats.glmm import glmm_analysis

    ex = load_example(cfg["data"])
    res = glmm_analysis(numbers(column(ex, cfg["response"])), column(ex, cfg["stratum_1"]),
                        factor_a=column(ex, cfg["factor_a"]), trials=numbers(column(ex, cfg["trials"])),
                        column_names={"factor_a": cfg["factor_a"], "stratum_1": cfg["stratum_1"]})
    par = res.parameters
    out = _scalars(res.statistics) | {f"vc_{k}": v for k, v in par["variance_components"][0].items()
                                      if isinstance(v, (int, float))}
    out |= _rows_by_term(par["parameter_tests"], "b") | _rows_by_term(par["wald_terms"], "w")
    out |= _rows_by_term(par["factor_predictions"], "fp") | _rows_by_term(par["comparisons"], "c")
    out |= {"glm_m2ll": par["glm_m2ll"], "od_chi2": par["overdispersion"]["chi2"],
            "od_df": par["overdispersion"]["df"], "od_p": par["overdispersion"]["p"]}
    m = numbers(column(ex, cfg["trials"]))
    return out | {"n": len(m), "n_groups": len(set(column(ex, cfg["stratum_1"]))), "m_total": sum(m),
                  "y_total": sum(numbers(column(ex, cfg["response"])))}


def _replication(cfg: dict) -> dict:
    """replication_power: таблица повторностей r<n>_* (n = 2…n_max) при s² = cfg["s2"]; то же по s² пилота
    (pilot_*); при n = cfg["n_check"] — LSD и мощность для s² из cfg["s2_range"] (lo_*, hi_*) и LSD в долях
    средней при %CV из cfg["cv_check"] (cv<k>_lsd_frac)."""
    from core.stats.power import replication_power, replication_table

    ex = load_example(cfg["data"])
    y, g = numbers(column(ex, cfg["response"])), column(ex, cfg["factor"])
    kw = {"delta": cfg["delta"], "n_max": cfg.get("n_max", 15)}
    res = replication_power(y, g, s2_override=cfg["s2"], **kw)
    pilot = replication_power(y, g, **kw)
    out = _scalars(res.statistics) | {f"pilot_{k}": v for k, v in _scalars(pilot.statistics).items()}
    for row in res.parameters["replication_table"]:
        out |= {f"r{row['n']}_{k}": v for k, v in row.items() if isinstance(v, (int, float))}
    t, n = len(set(g)), cfg["n_check"]
    for tag, s2 in zip(("lo", "hi"), cfg["s2_range"]):
        row = replication_table(s2, t, cfg["delta"], n_max=n)[-1]
        out |= {f"{tag}_s2": s2, f"{tag}_sed": row["sed"], f"{tag}_lsd": row["lsd"], f"{tag}_power": row["power"]}
    for cv in cfg.get("cv_check", []):  # LSD в долях средней при %CV = cv (Example 10.1B): s² = (cv/100)² при ȳ = 1
        out[f"cv{cv}_lsd_frac"] = replication_table((cv / 100) ** 2, t, cfg["delta"], n_max=n)[-1]["lsd"]
    return out | {"t": t, "n_pilot": len(y) // t, "delta": cfg["delta"], "s2": cfg["s2"], "n_check": n}


def _sampling(cfg: dict) -> dict:
    """sampling_scheme_power: схемы s<i>_* (s²_U, df, SE, SED, мощность, число измерений) и страты
    s<i>_<страта>_var, s<i>_<страта>_df; без данных — компоненты дисперсии и схемы из cfg.

    s<i>_book_*: арифметика Welham (стр. 535) для схем cfg["book_schemes"] — σ²_U с множителем n_R·n_P
    вместо n_B·n_P (у схемы 1 книга считает верно); мощность — той же power_t ядра."""
    from core.stats.power import power_t
    from core.stats.sampling import sampling_scheme_power

    res = sampling_scheme_power(cfg["components"], cfg["schemes"], delta=cfg["delta"])
    out = _scalars(res.statistics) | {"delta": cfg["delta"]}
    sigma = [c["variance"] for c in res.parameters["components"]]
    out |= {f"sigma_{c['term']}": c["variance"] for c in res.parameters["components"]}
    for i, s in enumerate(res.parameters["schemes"], start=1):
        if i in cfg.get("book_schemes", []):
            (n_b, n_p), n_r = s["subsamples"], s["n_blocks"]
            book = n_r * n_p * sigma[1] + n_p * sigma[2] + sigma[3]
            sed = float(np.sqrt(2 * book / (n_r * n_b * n_p)))
            out |= {f"s{i}_book_s2": book, f"s{i}_book_se": sed / float(np.sqrt(2)), f"s{i}_book_sed": sed,
                    f"s{i}_book_power": power_t(cfg["delta"], sed, s["df_unit"])}
        out |= {f"s{i}_{k}": v for k, v in s.items() if isinstance(v, (int, float))}
        out |= {f"s{i}_n{j}": v for j, v in enumerate(s["subsamples"], start=1)}
        out |= {f"s{i}_per_line": s["n_blocks"] * int(np.prod(s["subsamples"]))}
        for st in s["strata"]:
            out |= {f"s{i}_{st['stratum']}_var": st["variance"], f"s{i}_{st['stratum']}_df": st["df"]}
    return out


def _gge(cfg: dict) -> dict:
    """gge_biplot: доли PC1 и PC2, число сред у победителей сектора, совпадения с таблицей."""
    from core.stats.gge import gge_biplot

    example = load_example(cfg["data"])
    result = gge_biplot(numbers(column(example, cfg["response"])), column(example, cfg["factor_a"]),
                        column(example, cfg["factor_b"]))
    winners = list(result.parameters["which_won_where"]["winners"].values())
    stats = _scalars(result.statistics)
    return stats | {f"wins_{g}": winners.count(g) for g in set(winners)} | {
        "N": len(column(example, cfg["response"])), "pct_rest": 100 - stats["pct_pc12"],
        "n_differ": stats["n_environments"] - stats["n_winners_agree"]}


def _ammi(cfg: dict) -> dict:
    """ammi_analysis: таблица ANOVA с IPCA, F Голлоба и F_R, лучшие по ASV и YSI."""
    from core.stats.ammi import ammi_analysis

    example = load_example(cfg["data"])
    block = column(example, cfg["block"]) if "block" in cfg else None
    result = ammi_analysis(numbers(column(example, cfg["response"])), column(example, cfg["factor_a"]),
                           column(example, cfg["factor_b"]), block=block)
    ipca, stab = result.parameters["ipca"], result.parameters["stability"]
    values = _scalars(result.statistics) | {"anova_table": result.parameters["anova_table"],
                                            "N": len(column(example, cfg["response"])),
                                            "asv_min": min(r["asv"] for r in stab), "ysi_min": stab[0]["ysi"]}
    for k, row in enumerate(ipca, start=1):
        values |= {f"df_ipca{k}": row["df"], f"F_ipca{k}": row.get("F"), f"p_ipca{k}": row.get("p"),
                   f"F_R{k}": row.get("F_R"), f"p_R{k}": row.get("p_R")}
    return {k: v for k, v in values.items() if v is not None}


def _replan(cfg: dict) -> dict:
    """replication_plan: таблица r<n>_* при s² из cfg; неблагоприятная s² (worst); лучший случай lo_*;
    %CV со средним cfg["cv"] (cv_*)."""
    from core.stats.power_plan import replication_plan

    kw = {"n_treatments": cfg["t"], "delta": cfg["delta"], "n_max": cfg.get("n_max", 20)}
    res = replication_plan(variation=cfg["s2"], variation_worst=cfg["s2_worst"], **kw)
    out = _scalars(res.statistics) | {"t": cfg["t"], "delta": cfg["delta"], "s2": cfg["s2"]}
    for row in res.parameters["replication_table"]:
        out |= {f"r{row['n']}_{k}": v for k, v in row.items() if isinstance(v, (int, float))}
    lo = replication_plan(variation=cfg["s2_best"], **kw).statistics
    cv_pct, mean = cfg["cv"]
    cv = replication_plan(variation_kind="cv", variation=cv_pct, mean=mean, **kw).statistics
    return out | {"s2_best": cfg["s2_best"], "lo_n_recommended": lo["n_recommended"], "cv_pct_in": cv_pct,
                  "cv_mean": mean, "cv_s2": cv["s2_planning"], "cv_n_recommended": cv["n_recommended"]}


def _splitplan(cfg: dict) -> dict:
    """split_plot_plan: строки r<m>_* при t_A, t_B, s², σ²_W = ratio·s² и δ из cfg (Table 10.4)."""
    from core.stats.power_plan import split_plot_plan

    s2 = cfg["s2"]
    res = split_plot_plan(cfg["t_a"], cfg["t_b"], "s2", s2, sigma2_w=cfg["ratio"] * s2,
                          delta=cfg["delta"], n_max=cfg.get("n_max", 8))
    out = _scalars(res.statistics) | {k: cfg[k] for k in ("t_a", "t_b", "s2", "ratio", "delta")}
    out["sigma2_w"] = cfg["ratio"] * s2
    for row in res.parameters["split_plot_table"]:
        out |= {f"r{row['m']}_{k}": v for k, v in row.items() if isinstance(v, (int, float))}
    return out


def _batch(cfg: dict) -> dict:
    """batch_group_comparison: строки откликов cfg["responses"] (по порядку: _1, _2, …) и Бонферрони."""
    from core.stats.batch import batch_group_comparison
    from core.validation.parser import parse_file

    ex = load_example(cfg["data"])
    text = "\n".join(";".join(r) for r in [ex["columns"], *ex["rows"]]) + "\n"
    table = parse_file(text.encode("utf-8"))
    res = batch_group_comparison(table, cfg["factor"], responses=cfg["responses"])
    bonf = batch_group_comparison(table, cfg["factor"], responses=cfg["responses"], correction="bonferroni")
    rows = {r["response"]: r for r in res.parameters["rows"]}
    out = _scalars(res.statistics) | {"m": len(rows), "t": len(res.parameters["levels"]),
                                      "N": table.n_rows}
    for k, name in enumerate(x.strip() for x in cfg["responses"].split(",")):
        r = rows[name]
        out |= {f"{key}_{k + 1}": r[key] for key in ("stat", "df1", "df2", "p", "p_adj", "effect")}
        out[f"letters_{k + 1}"] = len(set(r["letters"].values()))
        out[f"p_bonf_{k + 1}"] = next(b["p_adj"] for b in bonf.parameters["rows"] if b["response"] == name)
    return out


def _pca(cfg: dict) -> dict:
    """principal_components: λ, %, трость (lam_k, pct_k, cum_k, stick_k), нагрузки load_<j>_<k>."""
    from core.stats.pca import principal_components
    from core.validation.parser import parse_file

    ex = load_example(cfg["data"])
    text = "\n".join(";".join(r) for r in [ex["columns"], *ex["rows"]]) + "\n"
    res = principal_components(parse_file(text.encode("utf-8")), variables=cfg.get("variables", ""))
    out = _scalars(res.statistics) | {"N": res.n, "n_cols": len(res.parameters["variables"])}
    for k, e in enumerate(res.parameters["eigen"], start=1):
        out |= {f"lam_{k}": e["eigenvalue"], f"pct_{k}": e["percent"], f"cum_{k}": e["cumulative"],
                f"stick_{k}": e["broken_stick"]}
    for j, row in enumerate(res.parameters["loadings"], start=1):
        out |= {f"load_{j}_{k}": row[f"PC{k}"] for k in (1, 2)}
    return out


def _manova(cfg: dict) -> dict:
    """manova: четыре статистики (<test>, <test>_F, _df1, _df2, _p), η², Бокс (box_*)."""
    from core.stats.manova import manova
    from core.validation.parser import parse_file

    ex = load_example(cfg["data"])
    text = "\n".join(";".join(r) for r in [ex["columns"], *ex["rows"]]) + "\n"
    res = manova(parse_file(text.encode("utf-8")), cfg["factor"], responses=cfg["responses"])
    out = {"N": res.n, "m": len(res.parameters["variables"]), "t": len(res.parameters["levels"]),
           "eta2_mult": res.statistics["eta2_mult"], "s": res.statistics["s"],
           "df_error": res.statistics["df_error"]}
    for row in res.parameters["tests"]:
        k = row["test"]
        out |= {k: row["value"], f"{k}_F": row["F"], f"{k}_df1": row["df1"], f"{k}_df2": row["df2"],
                f"p_{k}": row["p"]}
    if box := res.parameters["box"]:
        out |= {"box_M": box["M"], "box_chi2": box["chi2"], "box_df": box["df"], "p_box": box["p"]}
    return out


def _lda(cfg: dict) -> dict:
    """discriminant_analysis: функции (ell_k, pct_k, r_k, chi2_k, df_k, p_k), коэффициенты
    std_<j>_<k> и str_<j>_<k>, центроиды cen_<группа>_<k>, ЛОО (loo_correct, loo_pct)."""
    from core.stats.lda import discriminant_analysis
    from core.validation.parser import parse_file

    ex = load_example(cfg["data"])
    text = "\n".join(";".join(r) for r in [ex["columns"], *ex["rows"]]) + "\n"
    res = discriminant_analysis(parse_file(text.encode("utf-8")), cfg["factor"], responses=cfg["responses"])
    par = res.parameters
    out = {"N": res.n, "m": len(par["variables"]), "t": len(par["levels"]), "loo_correct": par["loo_correct"],
           "loo_pct": 100 * par["loo_accuracy"]}
    for k, f in enumerate(par["functions"], start=1):
        out |= {f"ell_{k}": f["eigenvalue"], f"pct_{k}": f["percent"], f"r_{k}": f["cancor"],
                f"chi2_{k}": f["chi2"], f"df_{k}": f["df"], f"p_{k}": f["p"]}
        for j, (st, sr) in enumerate(zip(par["standardized"], par["structure"]), start=1):
            out |= {f"std_{j}_{k}": st[f"LD{k}"], f"str_{j}_{k}": sr[f"LD{k}"]}
        for i, c in enumerate(par["centroids"], start=1):
            out[f"cen_{i}_{k}"] = c[f"LD{k}"]
    return out


def _cluster(cfg: dict) -> dict:
    """cluster_analysis: k, силуэт по k (sil_<k>), кофенетическая r, размеры (size_<c>), средние z
    (mz_<c>_<j>) по колонкам."""
    from core.stats.cluster import cluster_analysis
    from core.validation.parser import parse_file

    ex = load_example(cfg["data"])
    text = "\n".join(";".join(r) for r in [ex["columns"], *ex["rows"]]) + "\n"
    res = cluster_analysis(parse_file(text.encode("utf-8")), variables=cfg.get("variables", ""))
    par = res.parameters
    out = {"N": res.n, "n_cols": len(par["variables"]), "k": par["k"], "w": res.statistics["silhouette"],
           "coph": res.statistics["cophenetic"]}
    out |= {f"sil_{r['k']}": r["width"] for r in par["silhouette"]}
    out |= {f"size_{c}": n for c, n in par["sizes"].items()}
    for row in par["means"]:
        out |= {f"mz_{row['cluster']}_{j}": row[nm] for j, nm in enumerate(par["variables"], start=1)}
    return out


def _path(cfg: dict) -> dict:
    """path_analysis: по признакам (в порядке cfg) r_<i>, dir_<i>, ind_<i>, p_<i>, vif_<i>; R², остаточный
    эффект, число обусловленности; то же с приставкой c_ для набора cfg["collinear"]."""
    from core.stats.path_analysis import path_analysis
    from core.validation.parser import parse_file

    ex = load_example(cfg["data"])
    table = parse_file(("\n".join(";".join(r) for r in [ex["columns"], *ex["rows"]]) + "\n").encode("utf-8"))
    out: dict = {}
    for prefix, variables in (("", cfg["variables"]), ("c_", cfg["collinear"])):
        res = path_analysis(table, cfg["y"], variables=variables)
        st = res.statistics
        out |= {f"{prefix}n": res.n, f"{prefix}r2": st["r_squared"], f"{prefix}u": st["residual_effect"],
                f"{prefix}cn": st["condition_number"]}
        for i, e in enumerate(res.parameters["effects"], start=1):
            out |= {f"{prefix}r_{i}": e["r"], f"{prefix}dir_{i}": e["direct"], f"{prefix}ind_{i}": e["indirect"],
                    f"{prefix}p_{i}": e["p"], f"{prefix}vif_{i}": e["vif"]}
        out |= {f"{prefix}via_{i}_{j}": v for i, row in enumerate(res.parameters["paths"], start=1)
                for j, v in enumerate(row, start=1) if i != j}
    return out


def _survival(cfg: dict) -> dict:
    """kaplan_meier: по группам (порядок уровней) n_<i>, ev_<i>, med_<i>, lo_<i>, hi_<i>, rm_<i>, exp_<i>; χ², P, τ;
    S(t) группы i в момент cfg["at"] — s_<i>; naive_<i> — среднее время, если забыть о цензуре."""
    from core.stats.survival import kaplan_meier

    ex = load_example(cfg["data"])
    cols = {k: column(ex, cfg[k]) for k in ("value", "event", "group")}
    res = kaplan_meier(**cols, column_names={k: cfg[k] for k in cols}, times=str(cfg["at"]))
    par, st = res.parameters, res.statistics
    out = {"n": res.n, "events": st["n_events"], "censored": st["n_censored"], "chi2": st["chi2"], "df": st["df"],
           "p": res.p_value, "tau": par["tau"], "at": cfg["at"]}
    for i, (g, oe, at) in enumerate(zip(par["groups"], par["observed_expected"], par["at_times"]), start=1):
        times = [t for t, k in zip(numbers(cols["value"]), cols["group"]) if k == g["group"]]
        out |= {f"n_{i}": g["n"], f"ev_{i}": g["events"], f"cens_{i}": g["censored"], f"med_{i}": g["median"],
                f"lo_{i}": g["median_lower"], f"hi_{i}": g["median_upper"], f"rm_{i}": g["rmst"],
                f"exp_{i}": oe["expected"], f"ratio_{i}": oe["ratio"], f"s_{i}": at["survival"],
                f"naive_{i}": sum(times) / len(times)}
    return out


def _cox(cfg: dict) -> dict:
    """cox_regression: без кластеров (приставка a_) и с ними; hr_<i>, lo_<i>, hi_<i>, p_<i>, se_<i> по строкам HR,
    zp — P общего теста постоянства рисков, n_1…n_4 — строки, события, цензура, кластеры."""
    from core.stats.cox import cox_regression

    table = _example_table(cfg)
    out: dict = {}
    for prefix, unit in (("a_", None), ("", cfg["unit"])):
        res = cox_regression(table, cfg["value"], cfg["event"], cfg["group"], unit=unit, covariates=cfg["covariates"])
        par, st = res.parameters, res.statistics
        out |= {f"{prefix}chi2": st["chi2"], f"{prefix}df": st["df"], f"{prefix}p": res.p_value}
        for i, r in enumerate(par["hazard_ratios"], start=1):
            out |= {f"{prefix}hr_{i}": r["hr"], f"{prefix}lo_{i}": r["ci_lower"], f"{prefix}hi_{i}": r["ci_upper"],
                    f"{prefix}p_{i}": r["p"], f"{prefix}se_{i}": r["se"]}
    out |= {"n": res.n, "events": st["n_events"], "censored": st["n_censored"], "clusters": par["n_clusters"],
            "c": st["concordance"], "zp": par["proportional_hazards"][-1]["p"]}
    return out | {"hr_ab": par["pairwise"][-1]["hr"], "p_ab": par["pairwise"][-1]["p_adjusted"]}


def _example_table(cfg: dict):
    """Пример страницы как разобранная таблица — для методов, читающих колонки сами."""
    from core.validation.parser import parse_file

    ex = load_example(cfg["data"])
    return parse_file(("\n".join(";".join(r) for r in [ex["columns"], *ex["rows"]]) + "\n").encode("utf-8"))


def _residues(cfg: dict) -> dict:
    """censored_regression: n_<i>, b_<i>, gm_<i> по группам (порядок уровней); fold — первая / последняя;
    drop — последняя группа без ненайденных; half, full, tenth — вместо них 1/2, 1 и 1/10 предела."""
    import numpy as np

    from core.stats.tobit import censored_regression

    res = censored_regression(_example_table(cfg), cfg["value"], group=cfg["group"])
    par, st = res.parameters, res.statistics
    out = {"lod": cfg["limit"], "chi2": st["chi2"], "df": st["df"], "p": res.p_value}
    for i, g in enumerate(par["groups"], start=1):
        out |= {f"n_{i}": g["n"], f"b_{i}": g["below"], f"gm_{i}": g["estimate"]}
    last = [r for r in par["values"] if r["group"] == par["groups"][-1]["group"]]
    seen = np.log([r["value"] for r in last if not r["below_limit"]])

    def filled(share: float) -> float:
        return float(np.exp(np.mean(np.log([r["value"] * (share if r["below_limit"] else 1) for r in last]))))

    return out | {"fold": par["groups"][0]["estimate"] / par["groups"][-1]["estimate"], "drop": float(np.exp(seen.mean())),
                  "half": filled(0.5), "full": filled(1), "tenth": filled(0.1)}


def _residues_km(cfg: dict) -> dict:
    """censored_km: n_<i>, b_<i>, med_<i>, ml_<i>, mh_<i> (границы среднего), ab_<i>, al_<i>, ah_<i> — % выше порога."""
    from core.stats.censored_km import censored_km

    res = censored_km(_example_table(cfg), cfg["value"], group=cfg["group"], thresholds=str(cfg["threshold"]))
    par, st = res.parameters, res.statistics
    out = {"lod": cfg["limit"], "thr": cfg["threshold"], "chi2": st["chi2"], "df": st["df"], "p": res.p_value}
    for i, (g, a) in enumerate(zip(par["groups"], par["above"]), start=1):
        out |= {f"n_{i}": g["n"], f"b_{i}": g["below"], f"med_{i}": g["median"], f"ml_{i}": g["mean_low"],
                f"mh_{i}": g["mean_high"], f"ab_{i}": 100 * a["share_above"]}
        if a["ci_lower"] is not None:
            out |= {f"al_{i}": 100 * a["ci_lower"], f"ah_{i}": 100 * a["ci_upper"]}
    return out



def _yearly(cfg: dict) -> dict:
    """serial_regression: b, lo, hi, p — тренд за 10 лет с учётом ρ; b0a, p0 — падение и P обычной регрессии; rho, rlo, rhi, dw, pdw, neff."""
    from core.stats.serial import serial_regression

    res = serial_regression(_example_table(cfg), cfg["y"], time=cfg["x"])
    auto, r = res.parameters["autocorrelation"], res.parameters["coefficients_table"][1]
    return {"n": res.n, "neff": res.statistics["n_effective"], "rho": auto["rho"], "rlo": auto["ci_lower"], "rhi": auto["ci_upper"],
            "prho": auto["p"], "dw": auto["dw"], "pdw": auto["dw_p"], "b": 10 * r["estimate"], "lo": 10 * r["ci_lower"],
            "hi": 10 * r["ci_upper"], "p": r["p"], "b0a": -10 * r["ols_estimate"], "p0": r["ols_p"], "ratio": r["se"] / r["ols_se"]}



def _raters(cfg: dict) -> dict:
    """cohen_kappa: k, lo, hi, share, chance — простая; kw, lw, hw — квадратичные веса; ag_<i>, a_<i>, b_<i> по категориям."""
    from core.stats.kappa import cohen_kappa

    plain, weighted = (cohen_kappa(_example_table(cfg), cfg["rater_a"], cfg["rater_b"], weights=w, levels=cfg["levels"])
                       for w in ("none", "quadratic"))
    a, w = plain.parameters["agreement"], weighted.parameters["agreement"]
    out = {"n": plain.n, "m": a["matches"], "share": 100 * a["match_share"], "chance": 100 * plain.statistics["expected_agreement"],
           "k": a["kappa"], "lo": a["ci_lower"], "hi": a["ci_upper"], "kw": w["kappa"], "lw": w["ci_lower"], "hw": w["ci_upper"],
           "top": plain.statistics["kappa_max"], "pbias": plain.parameters["marginal_test"]["p"]}
    for i, r in enumerate(plain.parameters["categories"], start=1):
        out |= {f"ag_{i}": 100 * r["agreement"], f"a_{i}": r["n_first"], f"b_{i}": r["n_second"]}
    return out



def _firmness(cfg: dict) -> dict:
    """icc: a, alo, ahi — ICC(A); c, clo, chi — ICC(C); am — ICC(A) среднего; sem, d; n90, c90 — измерений до 0.9; shift, vs, vr, ve."""
    from core.stats.icc import icc, needed

    res = icc(_example_table(cfg), measures=cfg["measures"])
    par, st = res.parameters, res.statistics
    a, c = par["types"]
    means = [r["mean"] for r in par["rater_means"]]
    parts = {p["source"]: 100 * p["share"] for p in par["components"]}
    return {"n": res.n, "k": par["k"], "a": a["icc"], "alo": a["ci_lower"], "ahi": a["ci_upper"], "c": c["icc"], "clo": c["ci_lower"],
            "chi": c["ci_upper"], "am": a["icc_mean"], "sem": st["measurement_error"], "d": st["smallest_change"],
            "n90": needed(a["icc"], 0.9), "c90": needed(c["icc"], 0.9), "shift": max(means) - min(means),
            "vs": parts["object"], "vr": parts["rater"], "ve": parts["error"]}



def _moisture(cfg: dict) -> dict:
    """bland_altman: b, blo, bhi — сдвиг; l, llo, lhi и u, ulo, uhi — пределы; sd, r, k — внутри пределов; p; half — полуширина."""
    from core.stats.bland_altman import bland_altman

    res = bland_altman(_example_table(cfg), cfg["rater_a"], cfg["rater_b"], limit=cfg["limit"])
    out = {"n": res.n, "sd": res.statistics["sd_difference"], "r": res.parameters["correlation"], "k": res.parameters["inside"],
           "p": res.p_value, "limit": res.parameters["limit"], "half": 1.96 * res.statistics["sd_difference"]}
    for key, row in zip("blu", res.parameters["limits"]):
        out |= {key: row["estimate"], f"{key}lo": row["ci_lower"], f"{key}hi": row["ci_upper"]}
    return out



def _buy(cfg: dict) -> dict:
    """cochran_q: s1…sk — доли в %, m — менявших ответ, q, p; d, dlo, dhi, pd — последняя пара с первой; pind — обычный χ²."""
    from scipy import stats

    from core.stats.cochran import cochran_q

    res = cochran_q(_example_table(cfg), cfg["response"], cfg["condition"], cfg["subject"])
    shares, k = res.parameters["shares"], len(res.parameters["conditions"])
    yes, pair = [r["n_yes"] for r in shares], res.parameters["pairwise"][k - 2]
    out = {"n": res.n, "m": res.statistics["n_informative"], "q": res.statistics["Q"], "p": res.p_value,
           "d": 100 * pair["difference"], "dlo": 100 * pair["ci_lower"], "dhi": 100 * pair["ci_upper"], "pd": pair["p_adj"],
           "pind": float(stats.chi2_contingency([yes, [res.n - v for v in yes]]).pvalue)}
    return out | {f"s{i}": 100 * r["proportion"] for i, r in enumerate(shares, start=1)}



def _worms(cfg: dict) -> dict:
    """partial_correlation: r, p — простая; rp, pp, lo, hi — частная; rx, ry — связь x и y с учтённой переменной."""
    from core.stats.partial import partial_correlation

    res = partial_correlation(_example_table(cfg), cfg["x"], cfg["y"], covariates=cfg["covariates"])
    simple, part = res.parameters["comparison"]
    link = res.parameters["controls"][0]
    return {"n": res.n, "r": simple["r"], "p": simple["p"], "rp": part["r"], "pp": part["p"], "lo": part["ci_lower"],
            "hi": part["ci_upper"], "rx": link["link_x"], "ry": link["link_y"]}



def _bloom(cfg: dict) -> dict:
    """kendall_correlation: c, d — пары, tau с lo и hi, b с blo и bhi — Тейл–Сен; ols, pols — обычная регрессия."""
    from scipy import stats

    from core.stats.kendall import kendall_correlation

    example = load_example(cfg["data"])
    x, y = (numbers(column(example, cfg[k])) for k in ("x", "y"))
    res = kendall_correlation(x, y)
    st, tau, line, ols = res.statistics, res.parameters["tau"], res.parameters["line"], stats.linregress(x, y)
    return {"n": res.n, "c": st["n_concordant"], "d": st["n_discordant"], "tau": st["tau_b"], "lo": tau["ci_lower"], "hi": tau["ci_upper"],
            "p": res.p_value, "b": line["slope"], "blo": line["ci_lower"], "bhi": line["ci_upper"], "ols": float(ols.slope), "pols": float(ols.pvalue)}


RUNNERS = {"one_way_anova": _one_way, "two_sample_t": _two_sample, "welch_anova": _welch,
           "anova_permutation_test": _permutation, "kruskal_wallis": _kruskal,
           "transformed_means": _transformed, "rcbd_anova": _rcbd, "treatment_means": _treatment_means,
           "tukey_hsd": _tukey, "mean_comparisons": _mean_comparisons, "equivalence_test": _equivalence,
           "bartlett_test": _bartlett, "paired_t": _paired, "wilcoxon": _wilcoxon,
           "mann_whitney": _mann_whitney, "one_sample_t": _one_sample,
           "one_sample_wilcoxon": _one_sample_w, "mean_ci": _mean_ci,
           "one_proportion": _one_prop, "two_proportions": _two_prop, "mcnemar_test": _mcnemar,
           "simple_linear_regression": _slr, "regression_details": _details,
           "inverse_prediction": _inverse, "regression_diagnostics": _diagnostics,
           "regression_cross_validation": _cross_validation, "pearson_correlation": _pearson,
           "spearman_correlation": _spearman, "describe_all": _describe_all,
           "describe_by_group": _by_group, "frequency_table": _frequency, "normality_test": _normality,
           "chi2_goodness_of_fit": _gof, "contingency_test": _contingency, "anova_residuals": _residuals,
           "x_transform_regression": _x_transform, "polynomial_regression": _polynomial,
           "smooth_curve": _smooth, "nonlinear_regression": _nonlinear,
           "curve_comparison": _comparison, "trigonometric_regression": _trigonometric,
           "multiple_regression": _mlr, "regression_subsets": _subsets,
           "stepwise_selection": _stepwise, "model_cross_validation": _model_cv,
           "regression_with_groups": _groups, "blocked_regression": _blocked, "response_surface": _surface,
           "factorial_anova": _factorial, "simple_effects": _simple, "unbalanced_anova": _unbalanced,
           "nested_anova": _nested, "rcbd_subsampling_anova": _subsampling, "latin_square_anova": _latin,
           "split_plot_anova": _split, "strip_plot_anova": _strip, "stability_regression": _stability, "heritability": _heritability, "alpha_lattice_anova": _alpha, "augmented_rcbd": _augmented, "bibd_anova": _bibd, "ancova": _ancova,
           "rm_anova": _rm, "friedman": _friedman, "mixed_model": _mixed,
           "treatment_contrasts": _contrasts, "polynomial_contrasts": _poly, "scheffe_test": _scheffe,
           "glm_analysis": _glm, "count_regression": _counts, "beta_regression": _beta, "ordinal_regression": _ordinal,
           "curve_in_blocks": _curve_blocks, "nonlinear_in_blocks": _nonlinear_blocks, "glmm_analysis": _glmm,
           "replication_power": _replication, "sampling_scheme_power": _sampling,
           "gge_biplot": _gge, "ammi_analysis": _ammi, "replication_plan": _replan,
           "split_plot_plan": _splitplan, "batch_group_comparison": _batch,
           "principal_components": _pca, "manova": _manova,
           "discriminant_analysis": _lda, "cluster_analysis": _cluster, "path_analysis": _path,
           "kaplan_meier": _survival, "cox_regression": _cox,
           "censored_regression": _residues, "censored_km": _residues_km,
           "serial_regression": _yearly, "cohen_kappa": _raters, "icc": _firmness, "bland_altman": _moisture, "cochran_q": _buy, "partial_correlation": _worms, "kendall_correlation": _bloom}


def example_values(method: str, cfg: dict) -> dict:
    """Величины примера для страницы метода method."""
    if method not in RUNNERS:
        raise KeyError(f"{method}: нет расчёта примера в tools/method_examples.py (RUNNERS)")
    return RUNNERS[method](cfg)
