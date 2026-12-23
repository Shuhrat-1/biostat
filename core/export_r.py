"""Журнал анализа как R-скрипт: независимая перепроверка средствами R (не ядром BioStat).

Скрипт несёт данные в виде, в каком их прочитал BioStat (числа уже разобраны, метки — как в
файле), повторяет прогоны журнала вызовами R и сверяет числа с сайтом: таблица «прогон ·
величина · BioStat · R · совпадает · примечание». Известные законные расхождения (P ниже
1e-15, округление p.adj в rstatix) помечаются примечанием, а не ошибкой.

Шаблоны есть не для всех методов: прогон без шаблона (или с настройками, которых шаблон не
повторяет) остаётся в скрипте строкой-комментарием.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from core.export import sha256
from core.export_r_base import Ctx, _col, _num, _str, _vec
from core.export_r_basic import BASIC
from core.export_r_designs import DESIGNS
from core.export_r_mixed import MIXED
from core.export_r_models import MODELS
from core.export_r_regression import REGRESSION
from core.export_r_texts import RT
from core.stats.levels import natural_key
from core.stats.linear_regression import parse_numbers
from core.validation.parser import is_missing, parse_number

LIMIT_METHODS = ("censored_regression", "censored_km")  # отклик с ячейками «<0.05»: в R разбирается текст
FACTOR_SLOTS = ("group", "block", "factor_a", "factor_b", "stratum_1")
LABEL_SLOTS = {"rm_anova": ("condition", "subject"), "friedman": ("condition", "subject"), "one_proportion": ("response",),
               "two_proportions": ("response",), "chi2_goodness_of_fit": ("response",), "mcnemar_test": ("first", "second"),
               "rcbd_subsampling_anova": ("unit",), "nested_anova": ("member",), "latin_square_anova": ("row", "column"), "split_plot_anova": ("whole_plot",),
               "equivalence_test": ("factor_c",), "unbalanced_anova": ("factor_c", "extraneous"),
               "ordinal_regression": ("response",), "glmm_analysis": ("stratum_2", "stratum_3"), "mixed_model": ("factor_c", "stratum_2", "stratum_3")}
NUMBER_SLOTS = ("value", "before", "after", "x", "y", "count", "covariate", "trials", "exposure")
Template = Callable[[dict, Ctx], list[str] | None]


# --- Шаблоны методов -----------------------------------------------------------------------------


def _one_way(run: dict, ctx: Ctx) -> list[str] | None:
    st, c = run["result"]["statistics"], run["columns"]
    if "F" not in st:
        return None
    return [f"fit <- aov({_col(c['value'])} ~ {_col(c['group'])}, data = d)",
            "tab <- summary(fit)[[1]]", "print(tab)",
            ctx.check("F", st["F"], "tab$`F value`[1]"),
            ctx.check(ctx.t["df_between"], st["df_between"], "tab$Df[1]"),
            ctx.check(ctx.t["df_within"], st["df_within"], "tab$Df[2]"),
            ctx.check_p("P", run["result"].get("p_value"), "tab$`Pr(>F)`[1]"),
            ctx.check("η²", st["eta_squared"], "tab$`Sum Sq`[1] / sum(tab$`Sum Sq`)")]


def _welch(run: dict, ctx: Ctx) -> list[str] | None:
    res, c = run["result"], run["columns"]
    st = res["statistics"]
    if "F" not in st:
        return None
    ctx.packages.add("rstatix")
    lines = [f"w <- oneway.test({_col(c['value'])} ~ {_col(c['group'])}, data = d, var.equal = FALSE)",
             "print(w)",
             ctx.check(ctx.t["welch_f"], st["F"], "w$statistic"),
             ctx.check(ctx.t["df_den"], st["df_within"], "w$parameter[2]"),
             ctx.check_p("P", res.get("p_value"), "w$p.value"),
             f"gh <- as.data.frame(rstatix::games_howell_test(d, {_col(c['value'])} ~ {_col(c['group'])}))",
             f"# {ctx.t['gh_sign']}", "print(gh)", f"# {ctx.t['gh_p']}", GH_P]
    for row in res["parameters"].get("comparisons") or []:
        pick = f'gh$group1 == {_str(row["group1"])} & gh$group2 == {_str(row["group2"])}'
        pair = f"{row['group1']}–{row['group2']}"
        exact = f"gh_p(d, {_str(c['value'])}, {_str(c['group'])}, {_str(row['group1'])}, {_str(row['group2'])})"
        lines += [ctx.check(f"{pair}: {ctx.t['diff']}", row["mean_diff"], f"gh$estimate[{pick}]"),
                  ctx.check_p(f"{pair}: P", row["p_adj"], exact, tol=1e-4, note=ctx.t["gh_exact"])]
    return lines


GH_P = """gh_p <- function(d, y, g, a, b) {
  xa <- d[[y]][d[[g]] == a & !is.na(d[[y]])]; xb <- d[[y]][d[[g]] == b & !is.na(d[[y]])]
  va <- var(xa) / length(xa); vb <- var(xb) / length(xb)
  df <- (va + vb)^2 / (va^2 / (length(xa) - 1) + vb^2 / (length(xb) - 1))
  k <- length(unique(na.omit(d[[g]][!is.na(d[[y]])])))
  ptukey(abs(mean(xb) - mean(xa)) / sqrt(va + vb) * sqrt(2), k, df, lower.tail = FALSE)
}"""


def _t_test(run: dict, ctx: Ctx) -> list[str] | None:
    res, c, p = run["result"], run["columns"], run.get("params") or {}
    st = res["statistics"]
    if "t" not in st:
        return None
    alt = p.get("alternative", "two-sided")
    r_alt = {"two-sided": "two.sided"}.get(alt, alt)
    equal = "TRUE" if p.get("variant", "student") == "student" else "FALSE"
    lines = [f"tt <- t.test({_col(c['value'])} ~ {_col(c['group'])}, data = d, var.equal = {equal},"
             f" alternative = {_str(r_alt)}, conf.level = {float(st.get('ci_level', 0.95)):g})", "print(tt)",
             ctx.check("t", st["t"], "tt$statistic"), ctx.check("df", st["df"], "tt$parameter"),
             ctx.check_p("P", res.get("p_value"), "tt$p.value"),
             ctx.check(ctx.t["diff"], st["mean_diff"], "unname(tt$estimate[1] - tt$estimate[2])")]
    if alt == "two-sided":
        lines += [ctx.check(ctx.t["ci_lower"], st["ci_lower"], "tt$conf.int[1]"),
                  ctx.check(ctx.t["ci_upper"], st["ci_upper"], "tt$conf.int[2]")]
    return lines


def _anova_rows(res: dict) -> dict[str, dict]:
    return {r["term"]: r for r in res["parameters"].get("anova_table") or [] if "F" in r}


def _aov_terms(run: dict, ctx: Ctx, formula: str, terms: dict[str, str]) -> list[str] | None:
    """aov по формуле; terms: член BioStat → член R (имя строки summary)."""
    rows = _anova_rows(run["result"])
    if not rows or any(t not in rows for t in terms):
        return None
    lines = [f"fit <- aov({formula}, data = d)", "tab <- summary(fit)[[1]]",
             "rownames(tab) <- trimws(rownames(tab))", "print(tab)"]
    for term, r_term in terms.items():
        row, pick = rows[term], f"[{_str(r_term)}, ]"
        lines += [ctx.check(f"{term}: F", row["F"], f"tab{pick}$`F value`"),
                  ctx.check(f"{term}: df", row["df"], f"tab{pick}$Df"),
                  ctx.check_p(f"{term}: P", row["p"], f"tab{pick}$`Pr(>F)`")]
    return lines


def _plain(run: dict) -> bool:
    """Шаблоны повторяют расчёт без трансформации отклика и без заданных контрастов."""
    p = run.get("params") or {}
    return p.get("transform_kind", "none") == "none" and not p.get("contrasts")


def _rcbd(run: dict, ctx: Ctx) -> list[str] | None:
    c = run["columns"]
    if not _plain(run):
        return None
    formula = f"{_col(c['value'])} ~ {_col(c['block'])} + {_col(c['group'])}"
    return _aov_terms(run, ctx, formula, {"Treatment": c["group"], "Block": c["block"]})


def _factorial(run: dict, ctx: Ctx) -> list[str] | None:
    c = run["columns"]
    if not _plain(run) or c.get("factor_c") or not run.get("balanced"):
        return None
    a, b = c["factor_a"], c["factor_b"]
    block = f"{_col(c['block'])} + " if c.get("block") else ""
    terms = {a: a, b: b, f"{a}.{b}": f"{a}:{b}"}
    return _aov_terms(run, ctx, f"{_col(c['value'])} ~ {block}{_col(a)} * {_col(b)}", terms)


def _strip(run: dict, ctx: Ctx) -> list[str] | None:
    """Полосы: SS трёх страт по lm (члены упорядочены R: K, A, B, K:A, K:B, A:B, остаток),
    F и P против своих ошибок; печать aov(… + Error(K/(A*B))); SED и df Саттертуэйта —
    по lmerTest + emmeans (блок × A и блок × B случайные), если пакеты установлены."""
    res, c = run["result"], run["columns"]
    rows = {r["term"]: r for r in res["parameters"].get("anova_table") or []}
    if not rows or not _plain(run):
        return None
    y, a, b, k = (_col(c[s]) for s in ("value", "factor_a", "factor_b", "block"))
    an, bn = c["factor_a"], c["factor_b"]
    lines = [f"print(summary(aov({y} ~ {a} * {b} + Error({k} / ({a} * {b})), data = d)))",
             f"tab <- anova(lm({y} ~ {k} + {a} + {k}:{a} + {b} + {k}:{b} + {a}:{b}, data = d))", "print(tab)",
             "ms <- tab$`Mean Sq`; dfs <- tab$Df"]
    pos = {"Block": 1, an: 2, bn: 3, "StripA residual": 4, "StripB residual": 5, f"{an}.{bn}": 6, "Residual": 7}
    for term, i in pos.items():
        lines.append(ctx.check(f"{term}: SS", rows[term]["ss"], f"tab$`Sum Sq`[{i}]"))
    for term, (i, e) in {an: (2, 4), bn: (3, 5), f"{an}.{bn}": (6, 7)}.items():
        lines += [ctx.check(f"{term}: F", rows[term]["F"], f"ms[{i}] / ms[{e}]"),
                  ctx.check_p(f"{term}: P", rows[term]["p"], f"pf(ms[{i}] / ms[{e}], dfs[{i}], dfs[{e}], lower.tail = FALSE)")]
    return lines + _strip_sed(res, c, ctx)


def _strip_sed(res: dict, c: dict, ctx: Ctx) -> list[str]:
    """SED пар первых двух уровней A и B через emmeans: при одном A, при одном B, разные оба."""
    sed = {s["comparison"]: s for s in res["parameters"].get("strip_sed") or []}
    levels = {s: [] for s in ("factor_a", "factor_b")}
    for row in next((t["rows"] for t in res["parameters"].get("tables") or [] if " × " in t["rows"][0]["label"]), []):
        for part, slot in zip(row["label"].split(" × "), levels):
            lv = part.split("=", 1)[1]
            if lv not in levels[slot]:
                levels[slot].append(lv)
    if not sed or any(len(v) < 2 for v in levels.values()):
        return []
    (a1, a2), (b1, b2) = levels["factor_a"][:2], levels["factor_b"][:2]
    pairs = {"b_same_a": f"{a1} {b1} - {a1} {b2}", "a_same_b": f"{a1} {b1} - {a2} {b1}",
             "both": f"{a1} {b1} - {a2} {b2}"}
    y, a, b, k = (_col(c[s]) for s in ("value", "factor_a", "factor_b", "block"))
    out = ['if (requireNamespace("lmerTest", quietly = TRUE) && requireNamespace("emmeans", quietly = TRUE)) {',
           f"  m <- lmerTest::lmer({y} ~ {k} + {a} * {b} + (1 | {k}:{a}) + (1 | {k}:{b}), data = d)",
           f"  pr <- as.data.frame(pairs(emmeans::emmeans(m, ~ {a} * {b}, lmer.df = \"satterthwaite\"), adjust = \"none\"))",
           f"  gr <- as.data.frame(emmeans::emmeans(m, ~ {a} * {b}, lmer.df = \"satterthwaite\")); " + _pair_names("paste(gr[[1]], gr[[2]])"),
           "  print(pr[1:6, ])"]
    for kind, contrast in pairs.items():
        row = f"pr$contrast == {_str(contrast)}"
        out += [f"  {ctx.check(f'SED, {ctx.t[f'strip_{kind}']}', sed[kind]['sed'], f'pr$SE[{row}]')}",
                f"  {ctx.check(f'df, {ctx.t[f'strip_{kind}']}', sed[kind]['df'], f'pr$df[{row}]', tol=1e-3)}"]
    return out + [f"}} else cat({_str(ctx.t['strip_no_lmer'])}, \"\\n\")"]


def _stability(run: dict, ctx: Ctx) -> list[str] | None:
    """Регрессия стабильности: средние ячеек и индекс среды в R, lm(средние ~ индекс) по сортам —
    b, SE, P (b = 1), MS отклонений; s² — остаток aov по повторностям; S²d и F; ANOVA по средним.
    При установленном metan — печать metan::ge_reg."""
    res, c = run["result"], run["columns"]
    par = res["parameters"]
    rows = par.get("stability_rows") or []
    if not rows:
        return None
    y, g, e = (_col(c[s]) for s in ("value", "factor_a", "factor_b"))
    lines = [f"m <- tapply(d[[{_str(c['value'])}]], list(d[[{_str(c['factor_a'])}]], d[[{_str(c['factor_b'])}]]), mean)",
             "I <- colMeans(m) - mean(m); ne <- ncol(m)",
             "fw <- function(k) summary(lm(m[k, ] ~ I))", ctx.check(ctx.t["stab_index"], par["environment_index"][0], "I[1]")]
    err = par.get("pooled_error")
    if err:
        block = f" + {_col(c['block'])} %in% {e}" if c.get("block") else ""
        lines += [f"fit <- aov({y} ~ {e}{block} + {g} + {g}:{e}, data = d)",
                  "s2r <- deviance(fit) / df.residual(fit) / " + str(err["r"]),
                  ctx.check(ctx.t["stab_error"], err["ms"], "deviance(fit) / df.residual(fit)")]
    for row in rows[:5]:
        k, gname = _str(row["genotype"]), row["genotype"]
        lines += [f"s <- fw({k}); msd <- s$sigma^2",
                  ctx.check(f"{gname}: b", row["b"], "s$coefficients[2, 1]"),
                  ctx.check(f"{gname}: SE b", row["se_b"], "s$coefficients[2, 2]"),
                  ctx.check_p(f"{gname}: P (b = 1)", row["p_b1"],
                              "2 * pt(-abs((s$coefficients[2, 1] - 1) / s$coefficients[2, 2]), ne - 2)"),
                  ctx.check(f"{gname}: R²", row["r2"], "s$r.squared")]
        if err:
            lines += [ctx.check(f"{gname}: S²d", row["s2d"], "msd - s2r"),
                      ctx.check_p(f"{gname}: P (S²d)", row["p_dev"], "pf(msd / s2r, ne - 2, df.residual(fit), lower.tail = FALSE)")]
        else:
            lines.append(ctx.check(f"{gname}: MS {ctx.t['stab_dev']}", row["ms_dev"], "msd"))
    anova = {r["term"]: r for r in par["anova_table"]}
    lines += ["ssd <- sum(sapply(rownames(m), function(k) deviance(lm(m[k, ] ~ I))))",
              ctx.check(f"{ctx.t['stab_pooled']}: SS", anova["Pooled deviation"]["ss"], "ssd"),
              ctx.check(f"{ctx.t['stab_gelin']}: SS", anova["G×E (linear)"]["ss"],
                        "sum(sapply(rownames(m), function(k) sum(m[k, ] * I)^2 / sum(I^2))) - nrow(m) * sum(I^2)"),
              ctx.check(f"{ctx.t['stab_gen']}: SS", anova["Genotype"]["ss"], "ne * sum((rowMeans(m) - mean(m))^2)")]
    if c.get("block"):  # metan::ge_reg требует повторностей
        lines.append(f'if (requireNamespace("metan", quietly = TRUE)) try(print(metan::ge_reg(d, {e}, {g}, '
                     f'{_col(c["block"])}, {y})))')
    return lines


def _heritability(run: dict, ctx: Ctx) -> list[str] | None:
    """lme4::lmer (REML) с теми же членами: компоненты, BLUP (ranef) пяти лучших сортов, H² стандартная
    по формуле; PEV разностей BLUP — из уравнений смешанной модели с компонентами lmer; LRT без сорта."""
    res, c = run["result"], run["columns"]
    par, st = res["parameters"], res["statistics"]
    if not par.get("blups") or st.get("h2_cullis") is None:
        return None
    ctx.packages.add("lme4")
    y, g = _col(c["value"]), _col(c["factor_a"])
    met = bool(par.get("multi_environment"))
    e = _col(c["factor_b"]) if met else None
    fixed = (f"{e}" if met else "1") + (f" + {e}:{_col(c['block'])}" if met and c.get("block")
                                        else f" + {_col(c['block'])}" if c.get("block") else "")
    rand = f"(1 | {g})" + (f" + (1 | {g}:{e})" if met else "")
    gname, gename = c["factor_a"], f"{c['factor_a']}:{c['factor_b']}" if met else None
    lines = [f"m <- lme4::lmer({y} ~ {fixed} + {rand}, data = d, REML = TRUE)", "print(summary(m))",
             "vc <- as.data.frame(lme4::VarCorr(m))",
             f"sg <- vc$vcov[vc$grp == {_str(gname)}]; se2 <- vc$vcov[vc$grp == \"Residual\"]",
             ctx.check("σ²g", st["sigma2_g"], "sg", tol=1e-4), ctx.check("σ²e", st["sigma2_e"], "se2", tol=1e-4)]
    std = par["h2_standard"]
    if met:
        lines += [f"sge <- vc$vcov[vc$grp == {_str(gename)}]", ctx.check("σ²ge", st["sigma2_ge"], "sge", tol=1e-4),
                  ctx.check(ctx.t["h2_std"], st["h2_standard"], f"sg / (sg + sge / {std['e']!r} + se2 / ({std['r']!r} * {std['e']!r}))", tol=1e-4)]
    else:
        lines.append(ctx.check(ctx.t["h2_std"], st["h2_standard"], f"sg / (sg + se2 / {std['r']!r})", tol=1e-4))
    lines += [f"u <- lme4::ranef(m)[[{_str(gname)}]]"]
    lines += [ctx.check(f"BLUP {r['genotype']}", r["blup"], f"u[{_str(r['genotype'])}, 1]", tol=1e-4)
              for r in par["blups"][:5]]
    zge = f"Zge <- model.matrix(~ 0 + interaction(d[[{_str(c['factor_a'])}]], d[[{_str(c['factor_b'])}]], drop = TRUE))" if met else ""
    lines += [f"Zg <- model.matrix(~ 0 + d[[{_str(c['factor_a'])}]])", *( [zge] if met else [] ),
              "X <- lme4::getME(m, \"X\")",
              "V <- sg * Zg %*% t(Zg) + " + ("sge * Zge %*% t(Zge) + " if met else "") + "se2 * diag(nrow(d))",
              "Vi <- solve(V); P <- Vi - Vi %*% X %*% solve(t(X) %*% Vi %*% X) %*% t(X) %*% Vi",
              "C <- sg * diag(ncol(Zg)) - sg^2 * t(Zg) %*% P %*% Zg",
              "pd <- outer(diag(C), diag(C), \"+\") - 2 * C",
              ctx.check(ctx.t["h2_cullis"], st["h2_cullis"], "1 - mean(pd[upper.tri(pd)]) / (2 * sg)", tol=1e-4)]
    reduced = (f"m0 <- lme4::lmer({y} ~ {fixed} + (1 | {g}:{e}), data = d, REML = TRUE)" if met
               else f"m0 <- lm({y} ~ {fixed}, data = d)")
    lines += [reduced, "lrt <- 2 * (as.numeric(logLik(m)) - as.numeric(logLik(m0, REML = TRUE)))",
              ctx.check("LRT", st["lrt"], "lrt", tol=1e-4),
              ctx.check_p("P (½χ²₀ + ½χ²₁)", st["p_value"], "0.5 * pchisq(lrt, 1, lower.tail = FALSE)", tol=1e-3)]
    return lines


def _pair_names(levels: str) -> str:
    """Подписи пар emmeans заново: у числовых уровней он пишет «доза0 - доза40», а не «0 - 40»."""
    return f"pr$contrast <- combn(as.character({levels}), 2, paste, collapse = \" - \")"


def _alpha_model(st: dict, ctx: Ctx, y: str, fixed: str, blk: str) -> list[str]:
    """REML с блоком случайным; если дисперсия блоков не больше нуля — модель без блоков, как на сайте."""
    if st["sigma2_block"] <= 0:
        return [f"# {ctx.t['alpha_no_blocks']}", f"m <- lm({y} ~ {fixed}, data = d)", "print(anova(m))",
                ctx.check("σ²", st["sigma2"], "sigma(m)^2")]
    return [f"m <- lme4::lmer({y} ~ {fixed} + (1 | {blk}), data = d, REML = TRUE)",
            "print(summary(m))", "vc <- as.data.frame(lme4::VarCorr(m))",
            ctx.check("σ²block", st["sigma2_block"], "vc$vcov[1]", tol=1e-4),
            ctx.check("σ²", st["sigma2"], "vc$vcov[2]", tol=1e-4)]


def _alpha(run: dict, ctx: Ctx) -> list[str] | None:
    """Решётка / альфа-план: внутриблочный ANOVA — последовательные SS lm (повторность, блок в
    повторности, вариант, остаток); REML — lme4::lmer с блоком случайным: компоненты; средние и SED —
    emmeans, F и df Кенварда–Роджера — lmerTest (оба через pbkrtest); эффективность — RCBD lm."""
    res, c = run["result"], run["columns"]
    par, st = res["parameters"], res["statistics"]
    rows = {r["term"]: r for r in par.get("anova_table") or []}
    if not rows or not par.get("means") or not _plain(run):
        return None
    ctx.packages.update(("lme4", "emmeans", "lmerTest", "pbkrtest"))
    y, g, b = (_col(c[s]) for s in ("value", "group", "block"))
    rep = _col(c["stratum_1"]) if c.get("stratum_1") else None
    blk = f"{rep}:{b}" if rep else b
    # keep.order: иначе R ставит главный эффект варианта раньше повторность:блок
    lines = [f"tab <- anova(lm(terms({y} ~ {rep + ' + ' if rep else ''}{blk} + {g}, keep.order = TRUE), data = d))",
             "print(tab)"]
    terms = (["Replicate", "Blocks within replicates"] if rep else ["Blocks"]) + [
        "Treatment (adjusted for blocks)", "Residual"]
    lines += [ctx.check(f"{t}: SS", rows[t]["ss"], f"tab$`Sum Sq`[{i}]") for i, t in enumerate(terms, 1)]
    k = len(terms) - 1
    lines += [ctx.check("F", st["F_intra"], f"tab$`F value`[{k}]"),
              ctx.check_p("P", st["p_intra"], f"tab$`Pr(>F)`[{k}]"),
              *_alpha_model(st, ctx, y, f"{rep + ' + ' if rep else ''}{g}", blk)]
    mixed = st["sigma2_block"] > 0
    em = [f"  em <- as.data.frame(emmeans::emmeans(m, ~ {g}))",
          f"  pr <- as.data.frame(pairs(emmeans::emmeans(m, ~ {g}), adjust = \"none\"))",
          "  " + _pair_names(f"em[[{_str(c['group'])}]]"), "  print(em)"]
    for r in par["means"][:4]:
        em.append("  " + ctx.check(f"{r['level']}: {ctx.t['alpha_mean']}", r["mean"],
                                   f"em$emmean[em[[{_str(c['group'])}]] == {_str(r['level'])}]", tol=1e-4))
    first = par["comparisons"][0]
    em += ["  " + ctx.check(f"{first['group2']} − {first['group1']}: {ctx.t['diff']}", first["mean_diff"],
                            f"-pr$estimate[pr$contrast == {_str(first['group1'] + ' - ' + first['group2'])}]", tol=1e-4),
           "  " + ctx.check(f"SED {first['group1']}–{first['group2']}", first["sed"],
                            f"pr$SE[pr$contrast == {_str(first['group1'] + ' - ' + first['group2'])}]", tol=1e-4),
           "  " + ctx.check(ctx.t["alpha_sed"], st["sed_mean"], "sqrt(mean(pr$SE^2))", tol=1e-4)]
    lines += ['if (requireNamespace("emmeans", quietly = TRUE) && requireNamespace("pbkrtest", quietly = TRUE)) {', *em,
              f"}} else cat({_str(ctx.t['alpha_no_emmeans'])}, \"\\n\")"]
    if mixed:
        lines += ['if (requireNamespace("lmerTest", quietly = TRUE) && requireNamespace("pbkrtest", quietly = TRUE)) {',
              "  kr <- anova(lmerTest::as_lmerModLmerTest(m), ddf = \"Kenward-Roger\")", "  print(kr)",
              "  " + ctx.check("df (Kenward–Roger)", st["df_reml"], f"kr[{_str(c['group'])}, \"DenDF\"]", tol=1e-4),
              "  " + ctx.check("F (Kenward–Roger)", st["F_reml"], f"kr[{_str(c['group'])}, \"F value\"]", tol=1e-4),
              "}"]
    else:
        lines += [ctx.check("df", st["df_reml"], "df.residual(m)"),
                  ctx.check("F", st["F_reml"], "tail(na.omit(anova(m)$`F value`), 1)")]
    eff = par.get("efficiency")
    if eff and rep:
        lines += [f"rc <- lm({y} ~ {rep} + {g}, data = d)",
                  f"sed_rc <- sqrt(2 * sigma(rc)^2 / nlevels(factor(d[[{_str(c['stratum_1'])}]])))",
                  ctx.check(ctx.t["alpha_sed_rcbd"], eff["sed_rcbd"], "sed_rc"),
                  ctx.check(ctx.t["alpha_eff"], eff["vs_rcbd"], f"sed_rc^2 / {st['sed_mean']!r}^2")]
    return lines


def _augmented(run: dict, ctx: Ctx) -> list[str] | None:
    """Augmented RCBD: SS — lm и модели, где новые (или стандарты) слиты в один уровень; средние и SED —
    emmeans; Даннетт — mvtnorm::pmvt с корреляцией разностей; REML — lme4::lmer, новые сорта случайные."""
    res, c = run["result"], run["columns"]
    par, st = res["parameters"], res["statistics"]
    if not par.get("new_entries"):
        return None
    ctx.packages.update(("emmeans", "mvtnorm", "lme4"))
    rows = {r["term"]: r for r in par["anova_table"]}
    y, g, b = (_col(c[s]) for s in ("value", "group", "block"))
    gs, checks = f"d[[{_str(c['group'])}]]", _vec(par["checks"])
    lines = [f"tab <- anova(lm({y} ~ {b} + {g}, data = d))", "print(tab)", f"fit <- lm({y} ~ {b} + {g}, data = d)",
             ctx.check("Blocks: SS", rows["Blocks"]["ss"], "tab$`Sum Sq`[1]")]
    main = rows["Genotypes (adjusted for blocks)"]
    lines += [ctx.check("Genotypes (adjusted for blocks): SS", main["ss"], "tab$`Sum Sq`[2]"),
              ctx.check("F", main["F"], "tab$`F value`[2]"), ctx.check_p("P", main["p"], "tab$`Pr(>F)`[2]"),
              ctx.check("Residual: SS", rows["Residual"]["ss"], "deviance(fit)"),
              f"d$is_check <- {gs} %in% {checks}",
              f"d$new_merged <- factor(ifelse(d$is_check, as.character({gs}), \"*new*\"))",
              f"d$checks_merged <- factor(ifelse(d$is_check, \"*check*\", as.character({gs})))",
              ctx.check("Checks: SS", rows["Checks"]["ss"], f"deviance(lm({y} ~ {b} + checks_merged, data = d)) - deviance(fit)")]
    if "New entries" in rows:
        lines.append(ctx.check("New entries: SS", rows["New entries"]["ss"],
                               f"deviance(lm({y} ~ {b} + new_merged, data = d)) - deviance(fit)"))
    lines += [f"em <- emmeans::emmeans(fit, ~ {g})", f"lv <- as.character(as.data.frame(em)[[{_str(c['group'])}]])",
              "est <- setNames(as.data.frame(em)$emmean, lv); V <- vcov(em); dimnames(V) <- list(lv, lv)",
              "sed <- function(a, b) sqrt(V[a, a] + V[b, b] - 2 * V[a, b])",
              f"chk <- lv %in% {checks}; w <- ifelse(chk, -1 / sum(chk), 1 / sum(!chk))",
              ctx.check("New entries vs checks: F", rows["New entries vs checks"]["F"],
                        "sum(w * est)^2 / drop(t(w) %*% V %*% w)")]
    lines += [ctx.check(f"{r['level']}: {ctx.t['alpha_mean']}", r["mean"], f"est[{_str(r['level'])}]")
              for r in par["check_means"][:2] + par["new_entries"][:3]]
    lines += _augmented_sed(par, ctx) + _augmented_dunnett(par, ctx)
    return lines + (_augmented_reml(par, st, c, ctx) if st.get("h2_cullis") is not None else [])


def _augmented_sed(par: dict, ctx: Ctx) -> list[str]:
    """По одной паре каждого вида: стандарты, новые в одном и в разных блоках, новый и стандарт."""
    new, checks = par["new_entries"], par["checks"]
    same = next(((a, b) for a in new for b in new if a is not b and a["block"] == b["block"]), None)
    diff = next(((a, b) for a in new for b in new if a["block"] != b["block"]), None)
    pairs = {"check_check": tuple(checks[:2]), "new_check": (new[0]["level"], checks[0]),
             **{k: (p[0]["level"], p[1]["level"]) for k, p in (("new_same", same), ("new_diff", diff)) if p}}
    return [ctx.check(f"SED, {ctx.t['aug_' + r['kind']]}", r["sed"], "sed({}, {})".format(*map(_str, pairs[r["kind"]])))
            for r in par["augmented_sed"]]


def _augmented_dunnett(par: dict, ctx: Ctx) -> list[str]:
    """P = 1 − P(все T в границах): многомерное t с корреляцией разностей «новый − стандарт»."""
    two = par["alternative"] == "two-sided"
    sign = "-" if par["alternative"] == "less" else ""
    lines = [f"ctl <- {_str(par['control'])}; nw <- lv[!chk]",
             "K <- diag(length(lv))[!chk, , drop = FALSE]; K[, match(ctl, lv)] <- -1",
             "S <- K %*% V %*% t(K); Rho <- cov2cor(S)",
             f"tt <- setNames({sign}(est[nw] - est[ctl]) / sqrt(diag(S)), nw)",
             "dun <- function(q) { set.seed(1); 1 - mvtnorm::pmvt(rep(" + ("-q" if two else "-Inf")
             + ", length(nw)), rep(q, length(nw)), df = df.residual(fit), corr = Rho,",
             "  algorithm = mvtnorm::GenzBretz(maxpts = 2e6, abseps = 1e-5)) }"]
    ranked = sorted(par["comparisons"], key=lambda r: r["p_adjusted"])
    for r in [r for r in ranked if r["p_adjusted"] > 1e-3][:3]:
        name = _str(r["group2"])
        lines += [ctx.check(f"{r['group2']} − {r['group1']}: {ctx.t['diff']}", r["mean_diff"], f"est[{name}] - est[ctl]"),
                  ctx.check_p(f"{r['group2']} − {r['group1']}: P", r["p_adjusted"],
                              f"dun(abs(tt[{name}]))" if two else f"dun(tt[{name}])", tol=1e-2, note=ctx.t["aug_mvt"])]
    return lines + [ctx.check(ctx.t["aug_critical"], par["alpha"], f"dun({par['critical']!r})", tol=1e-2,
                              note=ctx.t["aug_mvt"])]


def _augmented_reml(par: dict, st: dict, c: dict, ctx: Ctx) -> list[str]:
    """lmer: блоки, стандарты и среднее новых фиксированные, (0 + is_new | сорт); PEV — уравнения модели."""
    y, g, b = (_col(c[s]) for s in ("value", "group", "block"))
    gs = _str(c["group"])
    lines = ["d$is_new <- as.numeric(!d$is_check); d$new_merged <- relevel(d$new_merged, ref = \"*new*\")",
             f"m <- lme4::lmer({y} ~ {b} + new_merged + (0 + is_new | {g}), data = d, REML = TRUE)", "print(summary(m))",
             "vc <- as.data.frame(lme4::VarCorr(m)); sg <- vc$vcov[1]; se2 <- vc$vcov[2]",
             ctx.check("σ²g", st["sigma2_g"], "sg", tol=1e-4), ctx.check("σ²e", st["sigma2_e"], "se2", tol=1e-4),
             "fe <- lme4::fixef(m); mu <- fe[1] + sum(fe[2:nlevels(factor(d[[" + _str(c["block"]) + "]]))]) / nlevels(factor(d[["
             + _str(c["block"]) + "]]))", f"u <- lme4::ranef(m)[[{gs}]]",
             ctx.check(ctx.t["aug_mean_new"], st["mean_new"], "mu", tol=1e-4)]
    lines += [ctx.check(f"BLUP {r['level']}", r["blup"], f"mu + u[{_str(r['level'])}, 1]", tol=1e-4)
              for r in par["new_entries"][:4]]
    best = _str(par["new_entries"][0]["level"])
    return lines + [
        f"dn <- droplevels(factor(d[[{gs}]][!d$is_check])); Z <- matrix(0, nrow(d), nlevels(dn), dimnames = list(NULL, levels(dn)))",
        "Z[cbind(which(!d$is_check), as.integer(dn))] <- 1; X <- lme4::getME(m, \"X\")",
        "Vi <- solve(sg * Z %*% t(Z) + se2 * diag(nrow(d)))",
        "P <- Vi - Vi %*% X %*% solve(t(X) %*% Vi %*% X) %*% t(X) %*% Vi",
        "C <- sg * diag(ncol(Z)) - sg^2 * t(Z) %*% P %*% Z; dimnames(C) <- list(levels(dn), levels(dn))",
        "pd <- outer(diag(C), diag(C), \"+\") - 2 * C",
        ctx.check(f"√PEV {par['new_entries'][0]['level']}", par["new_entries"][0]["se_pred"], f"sqrt(C[{best}, {best}])", tol=1e-4),
        ctx.check(ctx.t["h2_cullis"], st["h2_cullis"], "1 - mean(pd[upper.tri(pd)]) / (2 * sg)", tol=1e-4),
        f"m0 <- lm({y} ~ {b} + new_merged, data = d)",
        "lrt <- 2 * (as.numeric(logLik(m)) - as.numeric(logLik(m0, REML = TRUE)))",
        ctx.check("LRT", st["lrt"], "lrt", tol=1e-4),
        ctx.check_p("P (½χ²₀ + ½χ²₁)", st["p_lrt"], "0.5 * pchisq(lrt, 1, lower.tail = FALSE)", tol=1e-3)]


def _regression(run: dict, ctx: Ctx) -> list[str] | None:
    res, c = run["result"], run["columns"]
    st, est = res["statistics"], {e["name"]: e for e in res.get("estimates") or []}
    if "slope" not in est:
        return None
    level = float(est["slope"].get("ci_level") or 0.95)
    lines = [f"fit <- lm({_col(c['y'])} ~ {_col(c['x'])}, data = d)", "s <- summary(fit)", "print(s)",
             f"ci <- confint(fit, level = {level:g})"]
    for name, i in (("intercept", 1), ("slope", 2)):
        e = est[name]
        lines += [ctx.check(f"{ctx.t[name]}", e["value"], f"coef(fit)[{i}]"),
                  ctx.check(f"{ctx.t[name]}: SE", e["std_error"], f"s$coefficients[{i}, 2]"),
                  ctx.check(f"{ctx.t[name]}: {ctx.t['ci_lower']}", e["ci_lower"], f"ci[{i}, 1]"),
                  ctx.check(f"{ctx.t[name]}: {ctx.t['ci_upper']}", e["ci_upper"], f"ci[{i}, 2]")]
    return lines + [ctx.check("R²", st["r_squared"], "s$r.squared"),
                    ctx.check_p("P", st["f_p_value"], "anova(fit)$`Pr(>F)`[1]")]


def _tukey(run: dict, ctx: Ctx) -> list[str] | None:
    res, c = run["result"], run["columns"]
    alpha = float((run.get("params") or {}).get("alpha", 0.05))
    lines = [f"fit <- aov({_col(c['value'])} ~ {_col(c['group'])}, data = d)",
             f"tk <- TukeyHSD(fit, conf.level = {1 - alpha:g})[[1]]", f"# {ctx.t['tukey_rows']}", "print(tk)",
             f"tk_of <- function(a, b, what) {{  # {ctx.t['tukey_either']}",
             "  r <- match(c(paste0(b, \"-\", a), paste0(a, \"-\", b)), rownames(tk)); if (what == \"P\") return(tk[na.omit(r), \"p adj\"])",
             "  if (is.na(r[1])) -tk[r[2], \"diff\"] else tk[r[1], \"diff\"]", "}"]
    for row in res["parameters"].get("comparisons") or []:
        pair, of = f"{row['group1']}–{row['group2']}", f"tk_of({_str(row['group1'])}, {_str(row['group2'])}, "
        lines += [ctx.check(f"{pair}: {ctx.t['diff']}", row["mean_diff"], f"{of}\"diff\")"),
                  ctx.check_p(f"{pair}: P", row["p_adj"], f"{of}\"P\")", tol=1e-4,
                              note=ctx.t["ptukey"])]
    return lines if len(lines) > 8 else None


_ADJUST = {"tukey": "tukey", "holm": "holm", "bonferroni": "bonferroni", "fdr": "BH", "lsd": "none"}


SK_R = """sk_groups <- function(m, s2y, df, alpha) {
  out <- list(); lam <- c(); pv <- c()
  rec <- function(y) {
    k <- length(y)
    if (k < 2) { out[[length(out) + 1]] <<- names(y); return(invisible()) }
    tot <- sum(y)
    b <- sapply(1:(k - 1), function(j) sum(y[1:j])^2 / j + (tot - sum(y[1:j]))^2 / (k - j) - tot^2 / k)
    j <- which.max(b)
    s0 <- (sum((y - mean(y))^2) + df * s2y) / (k + df)
    l <- pi / (2 * (pi - 2)) * b[j] / s0; p <- pchisq(l, k / (pi - 2), lower.tail = FALSE)
    lam <<- c(lam, l); pv <<- c(pv, p)
    if (p < alpha) { rec(y[1:j]); rec(y[(j + 1):k]) } else out[[length(out) + 1]] <<- names(y)
  }
  rec(sort(m, decreasing = TRUE))
  list(group = setNames(rep(seq_along(out), lengths(out)), unlist(out)), lambda = lam, p = pv)
}"""


def _scott_knott(run: dict, ctx: Ctx) -> list[str] | None:
    """Скотт–Нотт по формулам статьи на s² модели; при наличии пакета — печать ScottKnott::SK."""
    res, c, p = run["result"], run["columns"], run.get("params") or {}
    par = res["parameters"]
    if not par.get("sk_steps") or not _plain(run):
        return None
    y, g = _col(c["value"]), _col(c["group"])
    block = f"{_col(c['block'])} + " if c.get("block") else ""
    alpha = float(p.get("alpha", 0.05))
    lines = [f"fit <- aov({y} ~ {block}{g}, data = d)", "s2 <- deviance(fit) / df.residual(fit)",
             f"m <- tapply(d[[{_str(c['value'])}]], d[[{_str(c['group'])}]], mean)",
             f"n <- tapply(d[[{_str(c['value'])}]], d[[{_str(c['group'])}]], length)",
             f"# {ctx.t['sk_how']}", SK_R,
             f"sk <- sk_groups(m, s2 / (length(n) / sum(1 / n)), df.residual(fit), {alpha:g})", "print(sk)",
             f'if (requireNamespace("ScottKnott", quietly = TRUE)) try(print(summary(ScottKnott::SK(fit, '
             f"which = {_str(c['group'])}, sig.level = {alpha:g}))))",
             ctx.check("s²", res["statistics"].get("ms_resid"), "s2")]
    for i, st in enumerate(par["sk_steps"], start=1):
        lines += [ctx.check(f"{ctx.t['sk_step']} {i}: λ", st["lambda"], f"sk$lambda[{i}]"),
                  ctx.check_p(f"{ctx.t['sk_step']} {i}: P", st["p"], f"sk$p[{i}]")]
    order = {g["group"]: k for k, g in enumerate(par["sk_groups"], start=1)}
    lines += [ctx.check(f"{lv}: {ctx.t['sk_group']}", order[letter], f"sk$group[[{_str(lv)}]]")
              for lv, letter in par["letters"].items()]
    return lines


def _comparisons(run: dict, ctx: Ctx) -> list[str] | None:
    res, c, p = run["result"], run["columns"], run.get("params") or {}
    if p.get("procedure") == "scott_knott":
        return _scott_knott(run, ctx)
    adjust = _ADJUST.get(p.get("procedure", "tukey"))
    if adjust is None or p.get("alternative", "two-sided") != "two-sided" or not _plain(run):
        return None
    ctx.packages.add("emmeans")
    block = f"{_col(c['block'])} + " if c.get("block") else ""
    lines = [f"fit <- aov({_col(c['value'])} ~ {block}{_col(c['group'])}, data = d)",
             f"em <- emmeans::emmeans(fit, {_str(c['group'])})",
             f"pr <- as.data.frame(pairs(em, adjust = {_str(adjust)}))",
             _pair_names("as.data.frame(em)[[1]]"), f"# {ctx.t['emm_sign']}", "print(pr)"]
    for row in res["parameters"].get("comparisons") or []:
        pick = f'pr$contrast == {_str(row["group1"] + " - " + row["group2"])}'
        pair = f"{row['group1']}–{row['group2']}"
        lines += [ctx.check(f"{pair}: {ctx.t['diff']}", row["mean_diff"], f"-pr$estimate[{pick}]"),
                  ctx.check(f"{pair}: SED", row["sed"], f"pr$SE[{pick}]"),
                  ctx.check_p(f"{pair}: P", row["p_adjusted"], f"pr$p.value[{pick}]", tol=1e-4,
                              note=ctx.t["ptukey"] if adjust == "tukey" else "")]
    return lines if len(lines) > 6 else None


_P_ADJUST = {"holm": "holm", "bonferroni": "bonferroni", "fdr": "BH"}


def _batch_test(test: str, y: str, g: str, block: str | None) -> list[str]:
    """R-вызов одного отклика: статистика s, df знаменателя df2, P p и η² (ε²) e."""
    if test == "kw":
        return [f"k <- kruskal.test({y} ~ {g}, data = d)", "n <- sum(!is.na(d[[Y]]) & !is.na(d[[G]]))",
                "s <- k$statistic; df2 <- NA; p <- k$p.value; e <- s * (n + 1) / (n^2 - 1)"]
    if test == "rcbd":
        return [f"tab <- summary(aov({y} ~ {block} + {g}, data = d))[[1]]",
                "rownames(tab) <- trimws(rownames(tab))", "s <- tab[G, \"F value\"]; df2 <- tab[\"Residuals\", \"Df\"]",
                "p <- tab[G, \"Pr(>F)\"]; e <- tab[G, \"Sum Sq\"] / sum(tab$`Sum Sq`)"]
    aov_lines = [f"tab <- summary(aov({y} ~ {g}, data = d))[[1]]", "e <- tab$`Sum Sq`[1] / sum(tab$`Sum Sq`)"]
    if test == "f":
        return aov_lines + ["s <- tab$`F value`[1]; df2 <- tab$Df[2]; p <- tab$`Pr(>F)`[1]"]
    return aov_lines + [f"w <- oneway.test({y} ~ {g}, data = d, var.equal = FALSE)",
                        "s <- w$statistic; df2 <- w$parameter[2]; p <- w$p.value"]


CLD_MISMATCH = """cld_mismatch <- function(p_of, lets, alpha) {
  lv <- names(lets); bad <- 0
  for (i in seq_along(lv)) for (j in seq_along(lv)) if (i < j) {
    share <- length(intersect(strsplit(lets[[lv[i]]], "")[[1]], strsplit(lets[[lv[j]]], "")[[1]])) > 0
    if (share == (p_of(lv[i], lv[j]) < alpha)) bad <- bad + 1
  }
  bad
}"""


DUNN_R = """dunn_pair <- function(d, y, g, a, b) {
  ok <- !is.na(d[[y]]) & !is.na(d[[g]]); x <- d[[y]][ok]; gr <- as.character(d[[g]][ok])
  r <- rank(x); N <- length(x); tt <- table(x)
  s2 <- N * (N + 1) / 12 - sum(tt^3 - tt) / (12 * (N - 1))
  dr <- mean(r[gr == b]) - mean(r[gr == a])
  z <- dr / sqrt(s2 * (1 / sum(gr == a) + 1 / sum(gr == b)))
  c(diff = dr, z = z, p = 2 * pnorm(-abs(z)))
}
dunn_all <- function(d, y, g, prs, method) {
  dn <- t(sapply(prs, function(p) dunn_pair(d, y, g, p[1], p[2])))
  cbind(dn, p_adj = p.adjust(dn[, "p"], method = method))
}
p_pair <- function(prs, padj) function(a, b) padj[sapply(prs, function(p) setequal(p, c(a, b)))]"""


def _pairs_vec(pairs: list[tuple[str, str]]) -> str:
    return "list(" + ", ".join(f"c({_str(a)}, {_str(b)})" for a, b in pairs) + ")"


def _batch_pairs(test: str, y: str, g: str, block: str | None, levels: list[str] | None = None) -> str:
    """R-функция P пары (a, b) для букв строки: Геймс–Хауэлл, Тьюки (с блоками — по модели) или Данн."""
    if test == "welch":
        return "p_of <- function(a, b) gh_p(d, Y, G, a, b)"
    if test == "kw":
        prs = _pairs_vec([(a, b) for i, a in enumerate(levels or []) for b in (levels or [])[i + 1:]])
        return (f"prs <- {prs}; dn <- dunn_all(d, Y, G, prs, \"holm\")\n"
                "p_of <- p_pair(prs, dn[, \"p_adj\"])")
    model = f"{y} ~ {block} + {g}" if test == "rcbd" else f"{y} ~ {g}"
    return (f"tk <- TukeyHSD(aov({model}, data = d), which = G)[[G]]\n"
            "p_of <- function(a, b) { r <- c(paste0(b, \"-\", a), paste0(a, \"-\", b)); "
            "tk[r[r %in% rownames(tk)][1], \"p adj\"] }")


def _letters_check(r: dict, test: str, ctx: Ctx, cols: tuple[str, str, str | None], alpha: float) -> list[str]:
    """Буквы BioStat против попарных P из R: общая буква ⇔ P ≥ α; ждём 0 пар с расхождением."""
    if not r.get("letters"):
        return []
    lets = "list(" + ", ".join(f"{_str(k)} = {_str(v)}" for k, v in r["letters"].items()) + ")"
    return [_batch_pairs(test, *cols, levels=list(r["letters"])),
            ctx.check(f"{r['response']}: {ctx.t['batch_letters']}", 0, f"cld_mismatch(p_of, {lets}, {alpha:g})")]


def _sk_check(r: dict, ctx: Ctx, cols: tuple[str, str, str | None], alpha: float) -> list[str]:
    """Буквы Скотта–Нотта отклика: номер группы каждого уровня («a» — 1) против sk_groups в R."""
    if not r.get("letters"):
        return []
    y, g, block = cols
    lines = [f"fit <- aov({y} ~ {block + ' + ' if block else ''}{g}, data = d)",
             "n <- tapply(d[[Y]], d[[G]], length)",
             f"sk <- sk_groups(tapply(d[[Y]], d[[G]], mean), deviance(fit) / df.residual(fit) / "
             f"(length(n) / sum(1 / n)), df.residual(fit), {alpha:g})"]
    return lines + [ctx.check(f"{r['response']}, {lv}: {ctx.t['sk_group']}", ord(letter) - ord("a") + 1,
                              f"sk$group[[{_str(lv)}]]") for lv, letter in r["letters"].items()]


def _batch(run: dict, ctx: Ctx) -> list[str] | None:
    """Пакетный режим: тест каждого отклика, η² (ε²) и P с поправкой p.adjust на число откликов."""
    par, c = run["result"]["parameters"], run["columns"]
    rows = [r for r in par.get("rows") or [] if r.get("p") is not None]
    if not rows or par.get("correction") not in _P_ADJUST:
        return None
    test, g, block = par.get("test"), _col(c["group"]), _col(c["block"]) if c.get("block") else None
    lines, stat = ["ps <- c()"], {"kw": "H", "rcbd": "F", "f": "F", "welch": ctx.t["welch_f"]}[test]
    alpha = float(par.get("alpha", 0.05))
    sk = par.get("grouping") == "scott_knott"
    if sk and any(r.get("letters") for r in rows):
        lines += [f"# {ctx.t['sk_how']}", SK_R]
    elif any(r.get("letters") for r in rows):
        lines += [f"# {ctx.t['batch_letters_how']}", CLD_MISMATCH] + (
            [GH_P] if test == "welch" else [DUNN_R] if test == "kw" else [])
    for r in rows:
        name = r["response"]
        lines += [f"# {name}", f"Y <- {_str(name)}; G <- {_str(c['group'])}",
                  *_batch_test(test, _col(name), g, block), "ps[Y] <- p",
                  ctx.check(f"{name}: {stat}", r["stat"], "s")]
        if r.get("df2") is not None:
            lines.append(ctx.check(f"{name}: {ctx.t['df_den']}", r["df2"], "df2"))
        lines += [ctx.check_p(f"{name}: P", r["p"], "p"),
                  ctx.check(f"{name}: {'ε²' if test == 'kw' else 'η²'}", r["effect"], "e"),
                  *(_sk_check(r, ctx, (_col(name), g, block), alpha) if sk
                    else _letters_check(r, test, ctx, (_col(name), g, block), alpha))]
    lines += [f"padj <- p.adjust(ps, method = {_str(_P_ADJUST[par['correction']])})", f"# {ctx.t['batch_adj']}"]
    lines += [ctx.check_p(f"{r['response']}: P {ctx.t['adjusted']}", r["p_adj"], f"padj[{_str(r['response'])}]")
              for r in rows]
    return lines


def _kruskal(run: dict, ctx: Ctx) -> list[str] | None:
    """Краскел–Уоллис: H, df, P (kruskal.test); пары Данна — по формуле на rank() и p.adjust; буквы."""
    res, c = run["result"], run["columns"]
    st, par = res["statistics"], res["parameters"]
    if "H" not in st:
        return None
    y, g = _col(c["value"]), _col(c["group"])
    lines = [f"k <- kruskal.test({y} ~ {g}, data = d)", "print(k)",
             ctx.check("H", st["H"], "k$statistic"), ctx.check("df", st["df"], "k$parameter"),
             ctx.check_p("P", res.get("p_value"), "k$p.value")]
    comps = par.get("comparisons") or []
    if not comps:
        return lines
    method = {"holm": "holm", "bonferroni": "bonferroni"}[par.get("procedure", "holm")]
    prs = _pairs_vec([(x["group1"], x["group2"]) for x in comps])
    lines += [f"# {ctx.t['dunn_how']}", DUNN_R, f"Y <- {_str(c['value'])}; G <- {_str(c['group'])}",
              f"prs <- {prs}", f"dn <- dunn_all(d, Y, G, prs, {_str(method)})", "print(dn)"]
    for i, x in enumerate(comps, start=1):
        pair = f"{x['group1']}–{x['group2']}"
        lines += [ctx.check(f"{pair}: {ctx.t['rank_diff']}", x["rank_diff"], f"dn[{i}, \"diff\"]"),
                  ctx.check(f"{pair}: z", x["z"], f"dn[{i}, \"z\"]"),
                  ctx.check_p(f"{pair}: P", x["p"], f"dn[{i}, \"p\"]"),
                  ctx.check_p(f"{pair}: P {ctx.t['adjusted']}", x["p_adj"], f"dn[{i}, \"p_adj\"]")]
    if letters := par.get("letters"):
        lets = "list(" + ", ".join(f"{_str(k)} = {_str(v)}" for k, v in letters.items()) + ")"
        alpha = float(par.get("alpha", 0.05))
        lines += [CLD_MISMATCH, "p_of <- p_pair(prs, dn[, \"p_adj\"])",
                  ctx.check(ctx.t["batch_letters"], 0, f"cld_mismatch(p_of, {lets}, {alpha:g})")]
    lines += [f"# {ctx.t['dunn_fsa']}", "if (requireNamespace(\"FSA\", quietly = TRUE)) "
              f"print(FSA::dunnTest({y} ~ factor({g}), data = d, method = {_str(method)})$res)"]
    return lines


def _pca(run: dict, ctx: Ctx) -> list[str] | None:
    """prcomp: λ, доля, нагрузки и собственные векторы первых компонент, счета первых строк;
    знак — по правилу BioStat (наибольшая по модулю координата вектора положительна)."""
    res, c = run["result"], run["columns"]
    par = res["parameters"]
    if not par.get("eigen"):
        return None
    names, group = par["variables"], c.get("group")
    keep = "complete.cases(X)" + (f" & !is.na(d[[{_str(group)}]])" if group else "")
    scale = "TRUE" if par["scale"] == "correlation" else "FALSE"
    lines = [f"X <- d[{_vec(names)}]", f"X <- X[{keep}, , drop = FALSE]",
             f"pc <- prcomp(X, scale. = {scale})", "print(summary(pc))", "ev <- pc$sdev^2",
             f"# {ctx.t['pca_sign']}",
             "sgn <- function(k) sign(pc$rotation[which.max(abs(pc$rotation[, k])), k])",
             ctx.check("n", res["n"], "nrow(X)"),
             ctx.check(ctx.t["pca_kaiser"], res["statistics"]["n_kaiser"], "sum(ev > sum(ev) / ncol(X))")]
    for k, e in enumerate(par["eigen"][:3], start=1):
        lines += [ctx.check(f"λ{k}", e["eigenvalue"], f"ev[{k}]"),
                  ctx.check(f"PC{k} %", e["percent"], f"100 * ev[{k}] / sum(ev)"),
                  ctx.check(f"PC{k} {ctx.t['pca_stick']}", e["broken_stick"],
                            f"100 * sum(1 / ({k}:ncol(X))) / ncol(X)")]
        for row, vec in zip(par["loadings"], par["eigenvectors"]):
            v = _str(row["variable"])
            lines += [ctx.check(f"PC{k} {ctx.t['pca_vector']}: {row['variable']}", vec[f"PC{k}"],
                                f"sgn({k}) * pc$rotation[{v}, {k}]"),
                      ctx.check(f"PC{k} {ctx.t['pca_loading']}: {row['variable']}", row[f"PC{k}"],
                                f"sgn({k}) * cor(X[[{v}]], pc$x[, {k}])")]
        for i, sc in enumerate(par["scores"][:3], start=1):
            lines.append(ctx.check(f"PC{k} {ctx.t['pca_score']} {i}", sc[f"PC{k}"], f"sgn({k}) * pc$x[{i}, {k}]"))
    return lines


BOX_M_R = """box_m <- function(Y, g) {
  g <- factor(g); k <- nlevels(g); p <- ncol(Y); n <- as.vector(table(g)); N <- sum(n)
  S <- lapply(levels(g), function(l) cov(Y[g == l, , drop = FALSE]))
  Sp <- Reduce(`+`, Map(function(s, ni) (ni - 1) * s, S, n)) / (N - k)
  M <- (N - k) * log(det(Sp)) - sum(mapply(function(s, ni) (ni - 1) * log(det(s)), S, n))
  c1 <- (sum(1 / (n - 1)) - 1 / (N - k)) * (2 * p^2 + 3 * p - 1) / (6 * (p + 1) * (k - 1))
  chi <- M * (1 - c1); df <- p * (p + 1) * (k - 1) / 2
  c(M = M, chi2 = chi, df = df, p = pchisq(chi, df, lower.tail = FALSE))
}"""
_MANOVA_R = {"pillai": "Pillai", "wilks": "Wilks", "hotelling_lawley": "Hotelling-Lawley", "roy": "Roy"}


def _manova(run: dict, ctx: Ctx) -> list[str] | None:
    """manova(): четыре статистики группы (после блока) — значение, F, df, P; тест Бокса."""
    res, c = run["result"], run["columns"]
    par = res["parameters"]
    if not par.get("tests"):
        return None
    g, block = c["group"], c.get("block")
    keep = " & ".join(["complete.cases(Y)", f"!is.na(d[[{_str(g)}]])"]
                      + ([f"!is.na(d[[{_str(block)}]])"] if block else []))
    rhs = (f"{_col(block)} + " if block else "") + _col(g)
    lines = [f"Y <- as.matrix(d[{_vec(par['variables'])}])", f"keep <- {keep}",
             "dd <- d[keep, ]; Ym <- Y[keep, , drop = FALSE]", f"fit <- manova(Ym ~ {rhs}, data = dd)",
             ctx.check("n", res["n"], "nrow(Ym)"), f"# {ctx.t['manova_row']}"]
    for row in par["tests"]:
        name = _MANOVA_R[row["test"]]
        lines += [f"st <- summary(fit, test = {_str(name)})$stats; i <- nrow(st) - 1", "print(st)",
                  ctx.check(name, row["value"], "st[i, 2]"), ctx.check(f"{name}: F", row["F"], "st[i, 3]"),
                  ctx.check(f"{name}: df1", row["df1"], "st[i, 4]"),
                  ctx.check(f"{name}: df2", row["df2"], "st[i, 5]"),
                  ctx.check_p(f"{name}: P", row["p"], "st[i, 6]")]
    if box := par.get("box"):
        lines += [f"# {ctx.t['box_how']}", BOX_M_R, f"bx <- box_m(Ym, dd[[{_str(g)}]])", "print(bx)",
                  ctx.check(ctx.t["box_m"], box["M"], 'bx["M"]'), ctx.check("χ²", box["chi2"], 'bx["chi2"]'),
                  ctx.check("df", box["df"], 'bx["df"]'), ctx.check_p(f"{ctx.t['box_m']}: P", box["p"], 'bx["p"]'),
                  f"if (requireNamespace(\"heplots\", quietly = TRUE)) print(heplots::boxM(Ym, dd[[{_str(g)}]]))"]
    return lines


SSCP_R = """sscp <- function(Y, g) {
  m <- colMeans(Y)
  H <- Reduce(`+`, lapply(levels(g), function(l) nrow(Y[g == l, , drop = FALSE]) *
    tcrossprod(colMeans(Y[g == l, , drop = FALSE]) - m)))
  E <- Reduce(`+`, lapply(levels(g), function(l) crossprod(scale(Y[g == l, , drop = FALSE], scale = FALSE))))
  list(H = H, E = E)
}"""


def _lda(run: dict, ctx: Ctx) -> list[str] | None:
    """MASS::lda: доля следа, коэффициенты (знак — по правилу BioStat), центроиды, ЛОО;
    λ, каноническая r и χ² Бартлетта — из матриц H и E."""
    res, c = run["result"], run["columns"]
    par = res["parameters"]
    if not par.get("functions"):
        return None
    ctx.packages.add("MASS")
    g = c["group"]
    n_fn = len(par["functions"])
    lines = [f"Y <- as.matrix(d[{_vec(par['variables'])}])", f"keep <- complete.cases(Y) & !is.na(d[[{_str(g)}]])",
             "Ym <- Y[keep, , drop = FALSE]", f"g <- droplevels(factor(d[[{_str(g)}]][keep]))",
             "fit <- MASS::lda(Ym, grouping = g)", "print(fit)", "x <- predict(fit)$x",
             SSCP_R, "m2 <- sscp(Ym, g); N <- nrow(Ym); t <- nlevels(g); p <- ncol(Ym)",
             f"ell <- sort(Re(eigen(solve(m2$E) %*% m2$H)$values), decreasing = TRUE)[1:{n_fn}]",
             "sw <- sqrt(diag(m2$E / (N - t)))", f"# {ctx.t['lda_sign']}",
             "sgn <- function(k) { b <- fit$scaling[, k] * sw; sign(b[which.max(abs(b))]) }",
             ctx.check("n", res["n"], "N")]
    for k, f in enumerate(par["functions"], start=1):
        lines += [ctx.check(f"LD{k}: ℓ", f["eigenvalue"], f"ell[{k}]"),
                  ctx.check(f"LD{k}: % {ctx.t['lda_trace']}", f["percent"], f"100 * fit$svd[{k}]^2 / sum(fit$svd^2)"),
                  ctx.check(f"LD{k}: {ctx.t['lda_cancor']}", f["cancor"], f"sqrt(ell[{k}] / (1 + ell[{k}]))"),
                  ctx.check(f"LD{k}: χ²", f["chi2"], f"-(N - 1 - (p + t) / 2) * log(prod(1 / (1 + ell[{k}:{n_fn}])))"),
                  ctx.check_p(f"LD{k}: P", f["p"], f"pchisq(-(N - 1 - (p + t) / 2) * log(prod(1 / (1 + ell[{k}:{n_fn}]))),"
                              f" (p - {k - 1}) * (t - {k}), lower.tail = FALSE)")]
        if k > 2:
            continue
        for st, sr in zip(par["standardized"], par["structure"]):
            v = _str(st["variable"])
            lines += [ctx.check(f"LD{k} {ctx.t['lda_std']}: {st['variable']}", st[f"LD{k}"],
                                f"sgn({k}) * fit$scaling[{v}, {k}] * sw[{v}]"),
                      ctx.check(f"LD{k} {ctx.t['lda_struct']}: {sr['variable']}", sr[f"LD{k}"],
                                f"sgn({k}) * cor(Ym[, {v}], x[, {k}])")]
        for cen in par["centroids"]:
            lines.append(ctx.check(f"LD{k} {ctx.t['lda_centroid']} {cen['group']}", cen[f"LD{k}"],
                                   f"sgn({k}) * mean(x[g == {_str(cen['group'])}, {k}])"))
    lines += [f"# {ctx.t['lda_loo']}", "cv <- MASS::lda(Ym, grouping = g, CV = TRUE)", "print(table(g, cv$class))",
              ctx.check(ctx.t["lda_correct"], par["loo_correct"], "sum(cv$class == g)")]
    return lines


ARI_R = """ari <- function(a, b) {
  tab <- table(a, b); ch <- function(x) sum(choose(x, 2))
  pairs <- ch(tab); rows <- ch(rowSums(tab)); cols <- ch(colSums(tab)); e <- rows * cols / choose(sum(tab), 2)
  (pairs - e) / ((rows + cols) / 2 - e)
}"""
_HCLUST = {"ward": "ward.D2", "average": "average", "complete": "complete"}


def _cluster(run: dict, ctx: Ctx) -> list[str] | None:
    """hclust: высоты слияний, размеры кластеров (cutree), силуэт по k, кофенетическая r, Рэнд."""
    res, c = run["result"], run["columns"]
    par, st = res["parameters"], res["statistics"]
    if not par.get("heights"):
        return None
    ctx.packages.add("cluster")
    label, group = c.get("label"), c.get("group")
    keep = " & ".join(["complete.cases(X)"] + [f"!is.na(d[[{_str(col)}]])" for col in (label, group) if col])
    lines = [f"X <- d[{_vec(par['variables'])}]", f"keep <- {keep}", "X <- X[keep, , drop = FALSE]"]
    if label:
        lines += [f"lab <- as.character(d[[{_str(label)}]][keep])",
                  "if (anyDuplicated(lab)) { u <- unique(lab)",
                  "  X <- do.call(rbind, lapply(u, function(l) colMeans(X[lab == l, , drop = FALSE])))",
                  "  grp_of <- function(v) sapply(u, function(l) unique(v[lab == l])[1]) } else grp_of <- function(v) v"]
    else:
        lines.append("grp_of <- function(v) v")
    lines += [f"Z <- {'scale(X)' if par['scale'] == 'correlation' else 'as.matrix(X)'}", "D <- dist(Z)",
              f"h <- hclust(D, method = {_str(_HCLUST[par['method']])})", "print(h)",
              ctx.check("n", st["n_objects"], "nrow(Z)")]
    heights = par["heights"]
    for i in sorted({0, len(heights) // 2, len(heights) - 2, len(heights) - 1}):
        lines.append(ctx.check(f"{ctx.t['cl_height']} {i + 1}", heights[i], f"sort(h$height)[{i + 1}]"))
    lines.append(ctx.check(ctx.t["cl_coph"], st["cophenetic"], "cor(cophenetic(h), D)"))
    for row in par["silhouette"]:
        lines.append(ctx.check(f"{ctx.t['cl_sil']} k = {row['k']}", row["width"],
                               f"summary(cluster::silhouette(cutree(h, {row['k']}), D))$avg.width"))
    lines += [f"cl <- cutree(h, {par['k']})", "print(table(cl))"]
    lines += [ctx.check(f"{ctx.t['cl_size']} {cl}", n, f"sum(cl == {cl})") for cl, n in par["sizes"].items()]
    if cross := par.get("crosstab"):
        lines += [f"g <- grp_of(as.character(d[[{_str(group)}]][keep]))", "print(table(g, cl))", ARI_R,
                  ctx.check(ctx.t["cl_ari"], st["ari"], "ari(g, cl)")]
        for lv, row in zip(cross["levels"], cross["counts"]):
            lines += [ctx.check(f"{lv} × {cl}", v, f"sum(g == {_str(lv)} & cl == {cl})")
                      for cl, v in zip(cross["clusters"], row) if v]
    return lines


def _path(run: dict, ctx: Ctx) -> list[str] | None:
    """Путевой анализ: solve(R, r), разложение R·diag(p), ДИ и P — lm на scale(); VIF — диагональ R⁻¹."""
    res, c = run["result"], run["columns"]
    par, st = res["parameters"], res["statistics"]
    if not par.get("effects"):
        return None
    y, group = par["response"], c.get("group")
    keep = "complete.cases(X)" + (f" & !is.na(d[[{_str(group)}]])" if group else "")
    lines = [f"X <- d[{_vec([y, *par['variables']])}]", f"keep <- {keep}", "X <- X[keep, , drop = FALSE]"]
    if par.get("averaged"):
        lines.append(f"X <- aggregate(X, list(factor(d[[{_str(group)}]][keep])), mean)[, -1]")
    lines += ["R <- cor(X); rxx <- R[-1, -1]; ry <- R[-1, 1]", "p <- solve(rxx, ry); paths <- sweep(rxx, 2, p, `*`)",
              "print(round(cbind(paths, r = ry), 4))", "Z <- as.data.frame(scale(X)); names(Z) <- c(\"y\", paste0(\"x\", seq_along(p)))",
              "fit <- lm(y ~ ., data = Z); cf <- summary(fit)$coefficients[-1, , drop = FALSE]",
              f"ci <- confint(fit, level = {1 - par['alpha']!r})[-1, , drop = FALSE]", ctx.check("n", res["n"], "nrow(X)")]
    for i, e in enumerate(par["effects"], start=1):
        nm = e["variable"]
        lines += [ctx.check(f"r: {nm}", e["r"], f"ry[{i}]"), ctx.check(f"{ctx.t['path_direct']}: {nm}", e["direct"], f"p[{i}]"),
                  ctx.check(f"{ctx.t['path_direct']} (lm): {nm}", e["direct"], f"cf[{i}, 1]"),
                  ctx.check(f"{ctx.t['path_low']}: {nm}", e["ci_lower"], f"ci[{i}, 1]"),
                  ctx.check_p(f"P: {nm}", e["p"], f"cf[{i}, 4]"), ctx.check(f"VIF: {nm}", e["vif"], f"solve(rxx)[{i}, {i}]"),
                  ctx.check(f"{ctx.t['path_indirect']}: {nm}", e["indirect"], f"sum(paths[{i}, -{i}])")]
    return lines + [ctx.check("R²", st["r_squared"], "summary(fit)$r.squared"),
                    ctx.check(ctx.t["path_residual"], st["residual_effect"], "sqrt(1 - sum(p * ry))"),
                    ctx.check("F", st["F"], "summary(fit)$fstatistic[1]"),
                    ctx.check(ctx.t["path_cn"], st["condition_number"], "{ ev <- eigen(rxx, symmetric = TRUE)$values; max(ev) / min(ev) }"),
                    "if (requireNamespace(\"agricolae\", quietly = TRUE)) try(agricolae::path.analysis(rxx, as.matrix(ry)))"]


def _survival(run: dict, ctx: Ctx) -> list[str] | None:
    """Каплан–Мейер: survfit(conf.type = "log-log") по группам, RMST — summary(rmean = τ), тест — survdiff."""
    res, c = run["result"], run["columns"]
    par = res["parameters"]
    if not par.get("groups"):
        return None
    ctx.packages.add("survival")
    used = [c[s] for s in ("value", "event", "group", "block") if c.get(s)]
    group = f"droplevels(k[[{_str(c['group'])}]])" if c.get("group") else 'factor(rep("", nrow(k)))'
    lines = ["library(survival)", f"k <- d[complete.cases(d[{_vec(used)}]), ]",
             f"k <- data.frame(time = k[[{_str(c['value'])}]], {_event_column(c['event'], par['event_value'])}, g = {group}"
             + (f", b = k[[{_str(c['block'])}]]" if c.get("block") else "") + ")",
             f"km <- function(g) survfit(Surv(time, ev) ~ 1, data = k[k$g == g, ], conf.type = \"log-log\", conf.int = {1 - par['alpha']!r})",
             f"tb <- function(g) unname(summary(km(g), rmean = {par['tau']!r})$table)", ctx.check("n", res["n"], "nrow(k)")]
    for g in par["groups"]:
        lines += _survival_group(g, par, ctx)
    return lines + (_survival_tests(res, bool(c.get("block")), ctx) if par.get("observed_expected") else [])


def _survival_group(g: dict, par: dict, ctx: Ctx) -> list[str]:
    """Медиана с ДИ, RMST и три точки кривой одной группы."""
    name, head = _str(g["group"]), f"{g['group']}: " if g["group"] else ""
    lines = [f"print(km({name}))", ctx.check(f"{head}{ctx.t['km_events']}", g["events"], f"tb({name})[4]")]
    for key, i in (("median", 7), ("median_lower", 8), ("median_upper", 9)):
        what, value = f"{head}{ctx.t['km_' + key]}", f"tb({name})[{i}]"
        lines.append(ctx.check(what, g[key], value) if g[key] is not None
                     else ctx.check(f"{what} — {ctx.t['km_not_reached']}", 1, f"is.na({value})"))
    lines += [ctx.check(f"{head}{ctx.t['km_rmst']}", g["rmst"], f"tb({name})[5]"),
              ctx.check(f"{head}{ctx.t['km_rmst']}: SE", g["rmst_se"], f"tb({name})[6]")]
    rows = [r for r in par["survival_table"] if r.get("group", "") == g["group"] and r["events"] and r["ci_lower"] is not None]
    for r in rows[::max(1, len(rows) // 3)][:3]:
        at = f"summary(km({name}), times = {r['time']!r})"
        lines += [ctx.check(f"{head}S({r['time']:g})", r["survival"], f"{at}$surv"),
                  ctx.check(f"{head}S({r['time']:g}): {ctx.t['ci_lower']}", r["ci_lower"], f"{at}$lower"),
                  ctx.check(f"{head}S({r['time']:g}): {ctx.t['ci_upper']}", r["ci_upper"], f"{at}$upper")]
    return lines


def _rank_pairs(par: dict, ctx: Ctx) -> list[str]:
    """Пары групп: тот же тест lr() на строках двух групп и p.adjust."""
    pairs = [r for r in par.get("pairwise") or [] if r["p"] is not None]
    if not pairs:
        return []
    method = {"holm": "holm", "bonferroni": "bonferroni", "fdr": "BH"}[par["correction"]]
    lines = [f"pairs <- list({', '.join(_vec([r['group1'], r['group2']]) for r in pairs)})",
              "raw <- vapply(pairs, function(z) p_of(lr(k[k$g %in% z, ])), numeric(1))",
              f"adj <- p.adjust(raw, {_str(method)})"]
    return lines + [ctx.check_p(f"{r['group1']} – {r['group2']}: P ({method})", r["p_adjusted"], f"adj[{i}]")
                    for i, r in enumerate(pairs, start=1)]


def _survival_tests(res: dict, strata: bool, ctx: Ctx) -> list[str]:
    """survdiff: ρ = 0 — лог-ранг, 1 — Пето–Пето; пары — на строках двух групп, p.adjust."""
    par, st = res["parameters"], res["statistics"]
    rho = 1 if par["test"] == "peto" else 0
    formula = "Surv(time, ev) ~ g" + (" + strata(b)" if strata else "")
    lines = [f"lr <- function(x) survdiff({formula}, data = droplevels(x), rho = {rho})", "s <- lr(k); print(s)",
             "total <- function(v) if (is.matrix(v)) rowSums(v) else v",
             "p_of <- function(s) pchisq(s$chisq, sum(total(s$exp) > 0) - 1, lower.tail = FALSE)",
             ctx.check("χ²", st["chi2"], "s$chisq"), ctx.check_p("P", res["p_value"], "p_of(s)")]
    lines += [ctx.check(f"{r['group']}: {ctx.t['km_expected']}", r["expected"], f"total(s$exp)[{i}]")
              for i, r in enumerate(par["observed_expected"], start=1)]
    return lines + _rank_pairs(par, ctx)


def _cox(run: dict, ctx: Ctx) -> list[str] | None:
    """Кокс: coxph (Эфрон) со strata() и cluster; пропорциональность — cox.zph, вклад переменной — без неё."""
    res, c = run["result"], run["columns"]
    par, st = res["parameters"], res["statistics"]
    if not par.get("hazard_ratios"):
        return None
    ctx.packages.add("survival")
    xs, unit = par["variables"], bool(c.get("unit"))
    used = [c[s] for s in ("value", "event", "group", "block", "unit") if c.get(s)] + xs
    parts = [f"time = k[[{_str(c['value'])}]]", _event_column(c["event"], par["event_value"])]
    if c.get("group"):
        parts.append(f"g = relevel(droplevels(factor(k[[{_str(c['group'])}]])), ref = {_str(par['reference'])})")
    parts += [f"x{i} = k[[{_str(x)}]]" for i, x in enumerate(xs, start=1)]
    parts += [f"{v} = as.character(k[[{_str(c[s])}]])" for s, v in (("block", "b"), ("unit", "u")) if c.get(s)]
    terms = (["g"] if c.get("group") else []) + [f"x{i}" for i in range(1, len(xs) + 1)]
    formula = "Surv(time, ev) ~ " + " + ".join(terms + (["strata(b)"] if c.get("block") else []))
    lines = ["library(survival)", f"k <- d[complete.cases(d[{_vec(used)}]), ]", f"k <- data.frame({', '.join(parts)})",
             f"fit <- coxph({formula}, data = k{', cluster = u' if unit else ''}, control = coxph.control(eps = 1e-11, iter.max = 50))",
             "print(summary(fit))", f"cf <- coef(fit); V <- vcov(fit); ci <- exp(confint(fit, level = {1 - par['alpha']!r}))",
             ctx.check("n", res["n"], "fit$n"), ctx.check(ctx.t["km_events"], st["n_events"], "fit$nevent"),
             ctx.check("log L", st["loglik"], "fit$loglik[2]"),
             ctx.check(ctx.t["cox_c"], st["concordance"], "summary(fit)$concordance[1]")]
    test = "fit$wald.test" if unit else "summary(fit)$logtest[1]"
    if any(h["hr"] is None for h in par["hazard_ratios"]):
        return lines
    lines += [ctx.check("χ² (Wald)" if unit else "χ² (LR)", st["chi2"], test),
              *(line for i, h in enumerate(par["hazard_ratios"], start=1) for line in _cox_ratio(h, i, ctx))]
    return lines + _cox_tests(par, terms, unit, ctx) + _cox_pairs(par, ctx)


def _event_column(column: str, level: str) -> str:
    """ev = 1/0: числовой код сравнивается числом, метка — строкой."""
    number = parse_number(level, "," if "," in level else ".")
    return f"ev = as.integer(k[[{_str(column)}]] == {_str(level) if number is None else repr(float(number))})"


def _cox_ratio(h: dict, i: int, ctx: Ctx) -> list[str]:
    nm = h["term"]
    return [ctx.check(f"HR {nm}", h["hr"], f"exp(cf[{i}])"), ctx.check(f"SE(β) {nm}", h["se"], f"sqrt(V[{i}, {i}])"),
            ctx.check(f"HR {nm}: {ctx.t['ci_lower']}", h["ci_lower"], f"ci[{i}, 1]"),
            ctx.check(f"HR {nm}: {ctx.t['ci_upper']}", h["ci_upper"], f"ci[{i}, 2]"),
            ctx.check_p(f"P {nm}", h["p"], f"2 * pnorm(-abs(cf[{i}]) / sqrt(V[{i}, {i}]))")]


def _cox_tests(par: dict, terms: list[str], unit: bool, ctx: Ctx) -> list[str]:
    """Вклад переменной — разность 2·log L моделей; cox.zph — только без кластеров."""
    if unit:
        return []
    lines = []
    if len(terms) > 1:
        lines.append("without <- function(x) { m <- update(fit, paste(\". ~ . -\", x)); 2 * (fit$loglik[2] - m$loglik[length(m$loglik)]) }")
        lines += [ctx.check(f"χ² (LR) {r['term']}", r["chi2"], f"without({_str(v)})") for r, v in zip(par["term_tests"], terms)]
    lines += ["zp <- cox.zph(fit)$table", "print(zp)"]
    return lines + [ctx.check(f"cox.zph χ² {r['term'] or 'GLOBAL'}", r["chi2"], f"zp[{_str(v)}, 1]", tol=1e-5)
                    for r, v in zip(par["proportional_hazards"], [*terms, "GLOBAL"])]


def _cox_pairs(par: dict, ctx: Ctx) -> list[str]:
    """HR пар групп — контрасты коэффициентов, P — p.adjust."""
    pairs = par.get("pairwise") or []
    if not pairs:
        return []
    levels = [par["reference"], *(r["group2"] for r in pairs if r["group1"] == par["reference"])]
    at = [(levels.index(r["group1"]) + 1, levels.index(r["group2"]) + 1) for r in pairs]
    m, method = len(levels), {"holm": "holm", "bonferroni": "bonferroni", "fdr": "BH"}[par["correction"]]
    lines = [f"b0 <- c(0, cf[1:{m - 1}]); V0 <- matrix(0, {m}, {m}); V0[-1, -1] <- V[1:{m - 1}, 1:{m - 1}]",
             f"i1 <- c({', '.join(str(a) for a, _ in at)}); i2 <- c({', '.join(str(b) for _, b in at)})",
             "dif <- b0[i2] - b0[i1]; sed <- sqrt(diag(V0)[i1] + diag(V0)[i2] - 2 * V0[cbind(i1, i2)])",
             f"adj <- p.adjust(2 * pnorm(-abs(dif / sed)), {_str(method)})"]
    for i, r in enumerate(pairs, start=1):
        what = f"{r['group2']} / {r['group1']}"
        lines += [ctx.check(f"HR {what}", r["hr"], f"exp(dif[{i}])"), ctx.check_p(f"{what}: P ({method})", r["p_adjusted"], f"adj[{i}]")]
    return lines


def _limit_lines(run: dict) -> list[str]:
    """R: разбор отклика — ячейки «<L», колонка-признак и предел LOD; y — число или предел, seen — обнаружено."""
    res, c, params = run["result"], run["columns"], run.get("params") or {}
    lod = parse_numbers(str(params.get("lod") or ""))
    lines = [f"raw <- trimws(as.character(d[[{_str(c['value'])}]]))", 'under <- !is.na(raw) & grepl("^(<|\\u2264)", raw)',
             'y <- suppressWarnings(as.numeric(gsub(",", ".", sub("^(<|\\u2264) *=? *", "", raw))))']
    if c.get("below"):
        lines.append(f"flag <- as.character(d[[{_str(c['below'])}]]); flag <- !is.na(flag) & "
                     f"trimws(flag) == {_str(res['parameters']['below_value'])}")
        lines.append("under <- under | flag")
    if lod:
        lines += [f"LOD <- {lod[0]!r}", "low <- !under & !is.na(raw) & (is.na(y) | y <= LOD)",
                  "y[low | (under & is.na(y))] <- LOD; under <- under | low"]
    return [*lines, "seen <- !under"]


def _tobit(run: dict, ctx: Ctx) -> list[str] | None:
    """Тобит: survreg(Surv(type = "left")); средние групп — контрасты модельной матрицы, тесты — разность 2·log L."""
    res, c = run["result"], run["columns"]
    par, st = res["parameters"], res["statistics"]
    if not par.get("groups"):
        return None
    ctx.packages.add("survival")
    logs, xs = par["distribution"] == "lognormal", par["variables"]
    terms = (["g"] if c.get("group") else []) + (["b"] if c.get("block") else []) + [f"x{i}" for i in range(1, len(xs) + 1)]
    parts = ["y = y", "seen = seen", *(f"{v} = d[[{_str(c[s])}]]" for s, v in (("group", "g"), ("block", "b")) if c.get(s)),
             *(f"x{i} = d[[{_str(x)}]]" for i, x in enumerate(xs, start=1))]
    lines = ["library(survival)", *_limit_lines(run), f"k <- na.omit(data.frame({', '.join(parts)}))",
             ctx.check("n", res["n"], "nrow(k)"), ctx.check(ctx.t["below_n"], st["n_below"], "sum(!k$seen)")]
    lines += [f"k <- droplevels(k[ave(k$seen, k${v}, FUN = any) == 1, ])  # {ctx.t['below_drop']}" for v in ("g", "b") if v in terms]
    dist = "lognormal" if logs else "gaussian"
    lines += [f"form <- Surv(y, seen, type = \"left\") ~ {' + '.join(terms) or '1'}",
              "tight <- survreg.control(rel.tolerance = 1e-12, maxiter = 200)",
              f"fit <- survreg(form, data = k, dist = \"{dist}\", control = tight)", "print(summary(fit))",
              ctx.check("σ", st["sigma"], "fit$scale", tol=1e-5), ctx.check("log L", st["loglik"], "fit$loglik[2]")]
    return lines + _tobit_means(par, terms, logs, ctx) + _tobit_tests(res, terms, dist, ctx)


def _tobit_means(par: dict, terms: list[str], logs: bool, ctx: Ctx) -> list[str]:
    """Средние групп, пары и наклоны: L %*% coef, блоки с равными весами, числовые — на среднем."""
    back, half = ("exp" if logs else "identity"), f"qnorm({1 - par['alpha'] / 2!r})"
    lines = ["cf <- coef(fit); V <- vcov(fit)[seq_along(cf), seq_along(cf), drop = FALSE]",
             f"est <- function(L) {{ e <- sum(L * cf); s <- sqrt(c(L %*% V %*% L)); c({back}(e), {back}(e - {half} * s), "
             f"{back}(e + {half} * s), 2 * pnorm(-abs(e / s))) }}"]
    grid = [f"{v} = levels(k${v})" for v in ("g", "b") if v in terms]
    lines.append(f"nd <- expand.grid({', '.join(grid)}, stringsAsFactors = TRUE)" if grid else "nd <- data.frame(one = 1)")
    lines += [f"nd${v} <- mean(k${v})" for v in terms if v.startswith("x")]
    lines.append("X <- model.matrix(delete.response(terms(fit)), nd)")
    shown = [g for g in par["groups"] if g["estimate"] is not None]
    pick = (lambda g: f"colMeans(X[nd$g == {_str(g)}, , drop = FALSE])") if "g" in terms else (lambda g: "colMeans(X)")
    for g in shown:
        head = f"{g['group']}: " if g["group"] else ""
        lines += [ctx.check(f"{head}{ctx.t['below_mean']}{suffix}", g[key], f"est({pick(g['group'])})[{i}]", tol=1e-5)
                  for i, (key, suffix) in enumerate((("estimate", ""), ("ci_lower", f", {ctx.t['ci_lower']}"),
                                                     ("ci_upper", f", {ctx.t['ci_upper']}")), start=1)]
    pairs = [r for r in par.get("pairwise") or [] if r["p"] is not None]
    if pairs:
        method = {"holm": "holm", "bonferroni": "bonferroni", "fdr": "BH"}[par["correction"]]
        diffs = ", ".join(f"est({pick(r['group2'])} - {pick(r['group1'])})" for r in pairs)
        lines.append(f"pw <- rbind({diffs}); adj <- p.adjust(pw[, 4], {_str(method)})")
        for i, r in enumerate(pairs, start=1):
            what = f"{r['group2']} {'/' if logs else '−'} {r['group1']}"
            lines += [ctx.check(what, r["estimate"], f"pw[{i}, 1]", tol=1e-5), ctx.check_p(f"{what}: P ({method})", r["p_adjusted"], f"adj[{i}]", tol=1e-4)]
    for i, r in enumerate(par.get("effects") or [], start=1):
        row = f"est(as.numeric(names(cf) == \"x{i}\"))"
        lines += [ctx.check(r["term"], r["estimate"], f"{row}[1]", tol=1e-5), ctx.check_p(f"{r['term']}: P", r["p"], f"{row}[4]", tol=1e-4)]
    return lines


def _tobit_tests(res: dict, terms: list[str], dist: str, ctx: Ctx) -> list[str]:
    """Отношение правдоподобия; если группа целиком ниже предела, survreg не сходится — без этих проверок."""
    par, st = res["parameters"], res["statistics"]
    if any(g["estimate"] is None for g in par["groups"]) or not terms:
        return []
    lines = [f"ll <- function(rhs) tail(survreg(as.formula(paste('Surv(y, seen, type = \"left\") ~', rhs)), data = k, dist = \"{dist}\", "
             "control = tight)$loglik, 1)"]
    if "chi2" in st:
        lines.append(ctx.check("χ² (LR)", st["chi2"], f"2 * (ll({_str(' + '.join(terms))}) - ll({_str('b' if 'b' in terms else '1')}))", tol=1e-5))
    main = [v for v in terms if v != "b"]
    for r, v in zip(par.get("term_tests") or [], main):
        rest = " + ".join(t for t in terms if t != v) or "1"
        lines.append(ctx.check(f"χ² (LR) {r['term']}", r["chi2"], f"2 * (ll({_str(' + '.join(terms))}) - ll({_str(rest)}))", tol=1e-5))
    if par.get("equal_spread"):
        lines.append(ctx.check(ctx.t["below_spread"], par["equal_spread"]["chi2"], '2 * (ll("g + strata(g)") - ll("g"))', tol=1e-4))
    return lines


def _censored_km(run: dict, ctx: Ctx) -> list[str] | None:
    """Перевёрнутая шкала t = M − y: survfit(conf.type = "log-log") по группам и survdiff, как NADA::cendiff."""
    res, c = run["result"], run["columns"]
    par = res["parameters"]
    if not par.get("groups"):
        return None
    ctx.packages.add("survival")
    parts = ["y = y", "seen = seen", f"g = {'d[[' + _str(c['group']) + ']]' if c.get('group') else 'factor(rep(' + _str('') + ', nrow(d)))'}"]
    parts += [f"b = d[[{_str(c['block'])}]]"] if c.get("block") else []
    lines = ["library(survival)", *_limit_lines(run), f"k <- droplevels(na.omit(data.frame({', '.join(parts)})))",
             f"M <- max(k$y) + 1; k$t <- M - k$y  # {ctx.t['flip']}",
             f"km <- function(g) survfit(Surv(t, seen) ~ 1, data = k[k$g == g, ], conf.type = \"log-log\", conf.int = {1 - par['alpha']!r})",
             "qu <- function(g, p) M - unname(quantile(km(g), probs = 1 - p)$quantile)",
             ctx.check("n", res["n"], "nrow(k)"), ctx.check(ctx.t["below_n"], res["statistics"]["n_below"], "sum(!k$seen)")]
    for g in par["groups"]:
        lines += _censored_group(g, par, ctx)
    if res["p_value"] is None:
        return lines
    st, rho = res["statistics"], 1 if par["rank_test"] == "peto" else 0
    lines += [f"lr <- function(x) survdiff(Surv(t, seen) ~ g{' + strata(b)' if c.get('block') else ''}, data = droplevels(x), rho = {rho})",
              "s <- lr(k); print(s)", "total <- function(v) if (is.matrix(v)) rowSums(v) else v",
              "p_of <- function(s) pchisq(s$chisq, sum(total(s$exp) > 0) - 1, lower.tail = FALSE)",
              ctx.check("χ²", st["chi2"], "s$chisq"), ctx.check_p("P", res["p_value"], "p_of(s)")]
    return lines + _rank_pairs(par, ctx)


def _censored_group(g: dict, par: dict, ctx: Ctx) -> list[str]:
    """Квантили, ДИ медианы и доли проб выше порогов одной группы."""
    name, head = _str(g["group"]), f"{g['group']}: " if g["group"] else ""
    lines = [f"print(km({name}))"]
    ends = {"ci_lower": f"M - unname(quantile(km({name}), probs = 0.5)$upper)", "ci_upper": f"M - unname(quantile(km({name}), probs = 0.5)$lower)"}
    labels = {"q25": "25%", "median": ctx.t["km_median"], "q75": "75%", "ci_lower": ctx.t["km_median_lower"], "ci_upper": ctx.t["km_median_upper"]}
    for key, label in labels.items():
        expr = ends.get(key) or f"qu({name}, {dict(q25=0.25, median=0.5, q75=0.75)[key]})"
        lines.append(ctx.check(head + label, g[key], expr) if g[key] is not None
                     else ctx.check(f"{head}{label} — {ctx.t['below_n']}", 1, f"as.numeric(is.na({expr}))"))
    for r in par.get("above") or []:
        if r["group"] != g["group"] or r["ci_lower"] is None:
            continue
        at = f"summary(km({name}), times = M - {r['threshold']!r} - 1e-9, extend = TRUE)"
        what = f"{head}> {r['threshold']:g}"
        lines += [ctx.check(what, r["share_above"], f"1 - {at}$surv"),
                  ctx.check(f"{what}: {ctx.t['ci_lower']}", r["ci_lower"], f"1 - {at}$upper"),
                  ctx.check(f"{what}: {ctx.t['ci_upper']}", r["ci_upper"], f"1 - {at}$lower")]
    return lines


def _serial(run: dict, ctx: Ctx) -> list[str] | None:
    """AR(1): nlme::gls(corAR1 или corCAR1, REML); ρ = 0 — разность 2·log L; Дарбин–Уотсон — lmtest, если есть."""
    res, c = run["result"], run["columns"]
    par, st = res["parameters"], res["statistics"]
    if not par.get("autocorrelation"):
        return None
    ctx.packages.add("nlme")
    auto, xs = par["autocorrelation"], par["variables"]
    terms = (["g"] if c.get("group") else []) + (["t"] if par["trend"] == "linear" else []) + [f"x{i}" for i in range(1, len(xs) + 1)]
    parts = [f"y = d[[{_str(c['value'])}]]", _time_column(c.get("time"), par),
             f"s = {'as.character(d[[' + _str(c['unit']) + ']])' if c.get('unit') else _str('')}"]
    if c.get("group"):
        parts.append(f"g = relevel(droplevels(factor(d[[{_str(c['group'])}]])), ref = {_str(par['reference'])})")
    parts += [f"x{i} = d[[{_str(x)}]]" for i, x in enumerate(xs, start=1)]
    kind = "corAR1" if par["regular"] else "corCAR1"
    lines = ["library(nlme)", f"k <- na.omit(data.frame({', '.join(parts)})); k <- k[order(k$s, k$t), ]",
             "step <- min(unlist(tapply(k$t, k$s, diff))); k$pos <- (k$t - min(k$t)) / step"
             + ("; k$pos <- as.integer(round(k$pos - ave(k$pos, k$s, FUN = min)))" if par["regular"] else ""),
             f"form <- y ~ {' + '.join(terms) or '1'}",
             "ctl <- glsControl(tolerance = 1e-10, msTol = 1e-12, msMaxIter = 500, maxIter = 500)",
             f"ar <- gls(form, data = k, correlation = {kind}(form = ~ pos | s), method = \"REML\", control = ctl)",
             "ols <- gls(form, data = k, method = \"REML\")", "print(summary(ar))",
             "rho <- unname(coef(ar$modelStruct$corStruct, unconstrained = FALSE))",
             ctx.check("n", res["n"], "nrow(k)"), ctx.check("ρ", auto["rho"], "rho", tol=1e-3),
             ctx.check("log L (REML)", st["loglik"], "as.numeric(logLik(ar))"),
             ctx.check("χ² (ρ = 0)", auto["chi2"], "2 * (as.numeric(logLik(ar)) - as.numeric(logLik(ols)))", tol=1e-5)]
    lines += _serial_bounds(auto, par, kind, ctx) + _serial_coefs(par, terms, ctx)
    return lines + _serial_checks(par, terms, c, ctx)


def _time_column(column: str | None, par: dict) -> str:
    """t — число; дата — дни, месяцы или годы от первой даты, как в BioStat."""
    unit, start = par["time_unit"], int(par.get("time_origin", 0))
    if column is None:
        return "t = seq_len(nrow(d))"
    raw = f"d[[{_str(column)}]]"
    if unit == "number":
        return f"t = as.numeric({raw})"
    date = f"as.Date(sub(\"[T ].*$\", \"\", {raw}), format = {_str(par['time_format'])})"
    if unit == "day":
        return f"t = as.numeric({date}) - {start - 719163}"
    lt = f"as.POSIXlt({date})"
    return f"t = {lt}$year - {start - 1900}" if unit == "year" else f"t = 12 * ({lt}$year + 1900) + {lt}$mon + 1 - {start}"


def _serial_bounds(auto: dict, par: dict, kind: str, ctx: Ctx) -> list[str]:
    """Границы профильного ДИ: там 2·(max log L − log L) равно квантилю χ²₁."""
    lines = []
    for key, what in (("ci_lower", ctx.t["ci_lower"]), ("ci_upper", ctx.t["ci_upper"])):
        b = auto[key]
        if abs(b) == 1 or (kind == "corCAR1" and b < 1e-6):  # ДИ дошёл до края области ρ
            continue
        at = f"gls(form, data = k, correlation = {kind}({b!r}, form = ~ pos | s, fixed = TRUE), method = \"REML\")"
        lines.append(ctx.check(f"ρ {what} = {b:.4f}: 2Δ log L", _chi2_quantile(par["alpha"]),
                               f"2 * (as.numeric(logLik(ar)) - as.numeric(logLik({at})))", tol=1e-4))
    return lines


def _chi2_quantile(alpha: float) -> float:
    from scipy import stats

    return float(stats.chi2.ppf(1 - alpha, 1))


def _serial_coefs(par: dict, terms: list[str], ctx: Ctx) -> list[str]:
    lines = ["tt <- summary(ar)$tTable; t0 <- summary(ols)$tTable"]
    for i, r in enumerate(par["coefficients_table"], start=1):
        name = ctx.t["intercept"] if r["term"] == "intercept" else r["term"]
        lines += [ctx.check(name, r["estimate"], f"tt[{i}, 1]", tol=1e-3), ctx.check(f"{name}: SE", r["se"], f"tt[{i}, 2]", tol=1e-3),
                  ctx.check_p(f"{name}: P", r["p"], f"tt[{i}, 4]", tol=1e-2), ctx.check(f"{name}: SE (OLS)", r["ols_se"], f"t0[{i}, 2]")]
    if terms:
        lines.append("av <- anova(ar, type = \"marginal\")")
        lines += [ctx.check(f"F {r['term']}", r["f"], f"av[{_str(v)}, \"F-value\"]", tol=1e-3) for r, v in zip(par["term_tests"], terms)]
    return lines


def _serial_checks(par: dict, terms: list[str], c: dict, ctx: Ctx) -> list[str]:
    """Дарбин–Уотсон и Льюнг–Бокс — для одного ряда без пропусков."""
    auto, box = par["autocorrelation"], par.get("ljung_box")
    lines = ["e <- residuals(lm(form, data = k)); same <- k$s[-1] == k$s[-nrow(k)]",
             ctx.check(ctx.t["dw"], auto["dw"], "sum((diff(e)^2)[same]) / sum(e^2)")]
    if not c.get("unit") and auto["dw_exact"]:
        dw_check = (ctx.check(f"{ctx.t['dw']}: P < 0.0001", 1, "as.numeric(dw$p.value < 1e-4)") if auto["dw_p"] < 1e-4 else  # точность lmtest
                    ctx.check_p(f"{ctx.t['dw']}: P", auto["dw_p"], "dw$p.value", tol=1e-3))
        lines += ["if (requireNamespace(\"lmtest\", quietly = TRUE)) {",
                  "  dw <- lmtest::dwtest(form, data = k, alternative = \"two.sided\", exact = TRUE)",
                  "  " + dw_check, f"}} else cat({_str(ctx.t['dw_no_lmtest'])}, \"\\n\")"]
    if box:
        lines.append(ctx.check(f"{ctx.t['ljung']} Q({box['lags']})", box["q"],
                               f"Box.test(residuals(ar, type = \"normalized\"), lag = {box['lags']}, type = \"Ljung-Box\")$statistic", tol=1e-2))
    return lines


def _kappa(run: dict, ctx: Ctx) -> list[str] | None:
    """Каппа Коэна: vcd::Kappa (κ и SE) и irr::kappa2 (z при κ = 0); частоты категорий — coin::mh_test."""
    res, c = run["result"], run["columns"]
    par, st = res["parameters"], res["statistics"]
    if not par.get("agreement"):
        return None
    ctx.packages |= {"vcd", "irr"}
    ag, how = par["agreement"], par["weights"]
    order = f"c({', '.join(_str(v) for v in par['levels'])})"
    lines = [f"a <- as.character(d[[{_str(c['rater_a'])}]]); b <- as.character(d[[{_str(c['rater_b'])}]])",
             f"ok <- !is.na(a) & !is.na(b); a <- factor(a[ok], levels = {order}); b <- factor(b[ok], levels = {order})",
             "tab <- table(a, b); print(tab)",
             f"K <- vcd::Kappa(tab{'' if how == 'none' else ', weights = ' + _str({'linear': 'Equal-Spacing', 'quadratic': 'Fleiss-Cohen'}[how])})",
             f"k <- K${'Unweighted' if how == 'none' else 'Weighted'}; print(K)",
             f"z0 <- irr::kappa2(cbind(as.integer(a), as.integer(b)), weight = {_str({'none': 'unweighted', 'linear': 'equal', 'quadratic': 'squared'}[how])})",
             ctx.check("n", res["n"], "sum(tab)"), ctx.check(ctx.t["matches"], st["agreement"], "sum(diag(tab)) / sum(tab)"),
             ctx.check("κ", st["kappa"], "k[[1]]"), ctx.check("SE", st["se"], "k[[2]]"), ctx.check("z", st["z"], "z0$statistic"),
             ctx.check_p("P", res["p_value"], "2 * pnorm(-abs(z0$statistic))")]
    if ag["ci_lower"] is not None:
        q = f"qnorm({1 - par['alpha'] / 2!r}) * k[[2]] / (1 - k[[1]]^2)"
        lines += [ctx.check(f"κ: {ctx.t['ci_lower']}", ag["ci_lower"], f"tanh(atanh(k[[1]]) - {q})"),
                  ctx.check(f"κ: {ctx.t['ci_upper']}", ag["ci_upper"], f"tanh(atanh(k[[1]]) + {q})")]
    for r in par["categories"]:
        lv = _str(r["category"])
        lines.append(ctx.check(f"{ctx.t['specific']} {r['category']}", r["agreement"],
                               f"2 * tab[{lv}, {lv}] / (sum(tab[{lv}, ]) + sum(tab[, {lv}]))"))
    if test := par.get("marginal_test"):
        ctx.packages.add("coin")
        lines += ["u <- rowSums(tab) + colSums(tab) > 2 * diag(tab)  # категория без расхождений в тест не входит",
                  "mh <- coin::mh_test(as.table(tab[u, u]))", ctx.check(ctx.t["marginal"], test["chi2"], "as.numeric(coin::statistic(mh))"),
                  ctx.check_p(f"{ctx.t['marginal']}: P", test["p"], "as.numeric(coin::pvalue(mh))")]
    return lines


def _icc(run: dict, ctx: Ctx) -> list[str] | None:
    """ICC и ДИ одного измерения — irr::icc; среднее k — Спирмен–Браун; F, SEM и сдвиг — anova(lm)."""
    res, c = run["result"], run["columns"]
    par, st = res["parameters"], res["statistics"]
    if not par.get("types"):
        return None
    ctx.packages.add("irr")
    lines = [*_icc_matrix(par, c), "y <- y[complete.cases(y), ]; n <- nrow(y); k <- ncol(y); print(head(y))",
             "long <- data.frame(y = as.vector(y), s = factor(rep(1:n, k)), r = factor(rep(1:k, each = n)))",
             ctx.check("n", res["n"], "n"), ctx.check("k", par["k"], "k")]
    if par["kind"] == "oneway":
        lines += ["av <- anova(lm(y ~ s, long)); mse <- av[2, 3]; sem <- sqrt(mse)"]
    else:
        noise = "sqrt(mse + max(0, (av[2, 3] - mse) / n))" if par["kind"] == "agreement" else "sqrt(mse)"
        test = par["rater_test"]
        lines += [f"av <- anova(lm(y ~ s + r, long)); mse <- av[3, 3]; sem <- {noise}",
                  ctx.check(f"F {ctx.t['rater']}", test["f"], "av[2, 4]"), ctx.check_p(f"P {ctx.t['rater']}", test["p"], "av[2, 5]")]
    lines += [ctx.check("F", st["F"], "av[1, 4]"), ctx.check_p("P", res["p_value"], "av[1, 5]"), ctx.check("SEM", st["measurement_error"], "sem"),
              ctx.check(ctx.t["change"], st["smallest_change"], f"qnorm({1 - par['alpha'] / 2!r}) * sqrt(2) * sem"),
              "of_mean <- function(v) k * v / (1 + (k - 1) * v)  # Spearman–Brown"]
    names = {"agreement": ("ICC(A)", '"twoway", type = "agreement"'), "consistency": ("ICC(C)", '"twoway", type = "consistency"'),
             "oneway": ("ICC(1)", '"oneway"')}
    for row in par["types"]:
        name, how = names[row["type"]]
        lines.append(f"q <- irr::icc(y, model = {how}, unit = \"single\", conf.level = {1 - par['alpha']!r}); print(q)")
        for key, mean, code, what in (("icc", "icc_mean", "q$value", ""), ("ci_lower", "mean_lower", "q$lbound", f": {ctx.t['ci_lower']}"),
                                      ("ci_upper", "mean_upper", "q$ubound", f": {ctx.t['ci_upper']}")):
            lines.append(ctx.check(f"{name}{what}", row[key], code))
            if row[mean] is not None:
                lines.append(ctx.check(f"{name}, k = {par['k']}{what}", row[mean], f"of_mean({code})"))
    return lines


def _icc_matrix(par: dict, c: dict) -> list[str]:
    """Таблица объект × наблюдатель из широкой или длинной таблицы."""
    if not c.get("value"):
        return [f"y <- as.matrix(d[, c({', '.join(_str(v) for v in par['columns'])})])"]
    y, s = (f"d[[{_str(c[slot])}]]" for slot in ("value", "subject"))
    keep = f"ok <- !is.na({y}) & !is.na({s})" + (f" & !is.na(d[[{_str(c['rater'])}]])" if c.get("rater") else "")
    who = f"d[[{_str(c['rater'])}]][ok]" if c.get("rater") else f"ave(seq_len(sum(ok)), {s}[ok], FUN = seq_along)"
    return [keep, f"y <- tapply({y}[ok], list({s}[ok], {who}), mean)"]


def _bland(run: dict, ctx: Ctx) -> list[str] | None:
    """Бланд–Альтман базовым R: t.test, qt с ncp (одна пара на объекте) или MOVER (повторы), наклоны — lm."""
    res, c = run["result"], run["columns"]
    par, st = res["parameters"], res["statistics"]
    if not par.get("limits"):
        return None
    ratio, a2 = par["scale"] == "ratio", par["alpha"] / 2
    unit = f"as.character(d[[{_str(c['unit'])}]])" if c.get("unit") else "seq_len(nrow(d))"
    log, back = ("log", "exp") if ratio else ("", "")
    lines = [f"k <- na.omit(data.frame(a = d[[{_str(c['rater_a'])}]], b = d[[{_str(c['rater_b'])}]], s = {unit}))",
             f"k$d <- {log}(k$a) - {log}(k$b); k$m <- ({log}(k$a) + {log}(k$b)) / 2; z <- qnorm(0.975); al <- {par['alpha']!r}",
             "o <- aggregate(cbind(d, m) ~ s, data = k, FUN = mean); n <- nrow(o)",
             "tt <- t.test(o$d, conf.level = 1 - al)"]
    if par.get("repeats"):
        lines += ["mi <- as.vector(table(k$s)); N <- nrow(k); part <- 1 - mean(1 / mi)",
                  "vb <- var(o$d); vw <- deviance(lm(d ~ factor(s), k)) / (N - n); v <- vb + part * vw; s <- sqrt(v)",
                  "side <- function(p) sqrt((vb * (1 - (n - 1) / qchisq(p, n - 1)))^2 + (part * vw * (1 - (N - n) / qchisq(p, N - n)))^2)",
                  "h <- diff(tt$conf.int) / 2; lo <- sqrt(max(0, v - side(1 - al / 2))); hi <- sqrt(v + side(al / 2))",
                  "near <- z * s - sqrt(h^2 + z^2 * (s - lo)^2); far <- z * s + sqrt(h^2 + z^2 * (hi - s)^2)"]
    else:
        lines += ["s <- sd(o$d); near <- qt(al / 2, n - 1, ncp = z * sqrt(n)) * s / sqrt(n)",
                  "far <- qt(1 - al / 2, n - 1, ncp = z * sqrt(n)) * s / sqrt(n)"]
    lines += ["mb <- mean(o$d)", ctx.check("n", res["n"], "nrow(k)"), ctx.check(ctx.t["object"], par["objects"], "n"),
              ctx.check("SD", st["sd_difference"], "s"), ctx.check("t", st["t"], "tt$statistic"), ctx.check_p("P", res["p_value"], "tt$p.value")]
    codes = {"bias": ("mb", "tt$conf.int[1]", "tt$conf.int[2]"), "lower": ("mb - z * s", "mb - far", "mb - near"),
             "upper": ("mb + z * s", "mb + near", "mb + far")}
    for row in par["limits"]:
        for key, code, what in zip(("estimate", "ci_lower", "ci_upper"), codes[row["line"]], ("", f": {ctx.t['ci_lower']}", f": {ctx.t['ci_upper']}")):
            lines.append(ctx.check(f"{ctx.t['ba_' + row['line']]}{what}", row[key], f"{back}({code})", tol=1e-6 if key == "estimate" else 1e-5))
    return lines + _bland_slopes(par, ctx)


def _bland_slopes(par: dict, ctx: Ctx) -> list[str]:
    """Наклоны разности и её разброса по среднему, Шапиро–Уилк — по средним объектов."""
    lines = []
    if t := par.get("trend"):
        lines += ["f1 <- lm(d ~ m, o); q1 <- summary(f1)$coefficients; f2 <- lm(abs(residuals(f1)) ~ o$m); q2 <- summary(f2)$coefficients",
                  ctx.check(ctx.t["ba_trend"], t["slope"], "q1[2, 1]"), ctx.check_p(f"{ctx.t['ba_trend']}: P", t["p"], "q1[2, 4]")]
        if v := par.get("spread_trend"):
            lines += [ctx.check(ctx.t["ba_spread"], v["slope"], "q2[2, 1]"), ctx.check_p(f"{ctx.t['ba_spread']}: P", v["p"], "q2[2, 4]")]
    if par.get("normality_p") is not None:
        lines.append(ctx.check_p("Shapiro–Wilk: P", par["normality_p"], "shapiro.test(o$d)$p.value", tol=1e-3))
    return lines


def _cochran(run: dict, ctx: Ctx) -> list[str] | None:
    """Q Кокрена: friedman.test (на 0/1 это тот же Q); точный P — свёртка по объектам; пары — binom.test + Холм."""
    res, c = run["result"], run["columns"]
    par, st = res["parameters"], res["statistics"]
    if not par.get("shares"):
        return None
    y, g, s = (f"d[[{_str(c[k])}]]" for k in ("response", "condition", "subject"))
    order = f"c({', '.join(_str(v) for v in par['conditions'])})"
    lines = [f"k <- na.omit(data.frame(y = as.integer(as.character({y}) == {_str(par['success'])}), g = factor({g}, levels = {order}), s = as.character({s})))",
             "m <- tapply(k$y, list(k$s, k$g), sum); m <- m[complete.cases(m), ]; n <- nrow(m); nc <- ncol(m); print(colMeans(m))",
             ctx.check("n", res["n"], "n"), ctx.check(ctx.t["informative"], st["n_informative"], "sum(rowSums(m) > 0 & rowSums(m) < nc)")]
    if st["n_informative"] > 0:
        lines += ["q <- friedman.test(m)", ctx.check("Q", st["Q"], "q$statistic"), ctx.check("df", st["df"], "q$parameter"),
                  ctx.check_p("P (χ²)", st["p_chi2"], "q$p.value")]
    if st.get("p_exact") is not None and st["n_informative"] > 0:
        lines += [*_COCHRAN_EXACT, ctx.check_p(ctx.t["p_exact"], st["p_exact"], "p")]
    lines += _cochran_pairs(par, ctx)
    for r in par["shares"]:
        at = f"m[, {_str(r['condition'])}]"
        lines += [ctx.check(r["condition"], r["proportion"], f"mean({at})"),
                  ctx.check(f"{r['condition']}: {ctx.t['ci_lower']}", r["ci_lower"], f"prop.test(sum({at}), n, correct = FALSE, conf.level = {1 - par['alpha']!r})$conf.int[1]"),
                  ctx.check(f"{r['condition']}: {ctx.t['ci_upper']}", r["ci_upper"], f"prop.test(sum({at}), n, correct = FALSE, conf.level = {1 - par['alpha']!r})$conf.int[2]")]
    return lines


_COCHRAN_EXACT = [  # распределение сумм по условиям: таблица «суммы → вероятность», объект за объектом
    "w <- m[rowSums(m) > 0 & rowSums(m) < nc, , drop = FALSE]; prob <- c(1); names(prob) <- paste(rep(0, nc), collapse = \" \")",
    "for (r in rowSums(w)) {",
    "  places <- combn(nc, r); from <- do.call(rbind, strsplit(names(prob), \" \")); mode(from) <- \"integer\"",
    "  to <- unlist(lapply(seq_len(ncol(places)), function(j) { a <- from; a[, places[, j]] <- a[, places[, j]] + 1L; apply(a, 1, paste, collapse = \" \") }))",
    "  v <- tapply(rep(prob, ncol(places)) / ncol(places), to, sum); prob <- setNames(as.vector(v), names(v))",
    "}",
    "g <- do.call(rbind, strsplit(names(prob), \" \")); mode(g) <- \"integer\"; p <- sum(prob[rowSums(g^2) >= sum(colSums(w)^2)])",
]


def _cochran_pairs(par: dict, ctx: Ctx) -> list[str]:
    rows = par["pairwise"]
    lines = [f"z <- qnorm(1 - {par['alpha']!r} / {2 * len(rows)}); pp <- c()"]
    for i, r in enumerate(rows, start=1):
        a, b = _str(r["group1"]), _str(r["group2"])
        name = f"{r['group2']} − {r['group1']}"
        lines += [f"up <- sum(m[, {b}] > m[, {a}]); dn <- sum(m[, {b}] < m[, {a}]); pp[{i}] <- if (up + dn) binom.test(up, up + dn)$p.value else 1",
                  "a <- (up + 1) / (n + 2); b <- (dn + 1) / (n + 2); h <- z * sqrt((a + b - (a - b)^2) / (n + 2))",
                  ctx.check(name, r["difference"], "(up - dn) / n"), ctx.check(f"{name}: {ctx.t['ci_lower']}", r["ci_lower"], "max(-1, a - b - h)"),
                  ctx.check(f"{name}: {ctx.t['ci_upper']}", r["ci_upper"], "min(1, a - b + h)")]
    lines.append("adj <- p.adjust(pp, \"holm\")")
    return lines + [ctx.check_p(f"{r['group2']} − {r['group1']}: P", r["p_adj"], f"adj[{i}]") for i, r in enumerate(rows, start=1)]


def _partial(run: dict, ctx: Ctx) -> list[str] | None:
    """Частная корреляция: t и P коэффициента x в lm(y ~ x + учтённое), r = t/√(t² + df); ДИ — Фишер."""
    res, c = run["result"], run["columns"]
    par, st = res["parameters"], res["statistics"]
    if not par.get("comparison") or res["p_value"] is None or st.get("p_simple") is None:
        return None
    ranks, terms = par["coefficient"] == "spearman", {nm: f"z{i}" for i, nm in enumerate(par["variables"], start=1)}
    cols = {"x": c["x"], "y": c["y"], **{v: nm for nm, v in terms.items()}}
    pieces = [f"{v} = d[[{_str(nm)}]]" for v, nm in cols.items()]
    if par.get("group_name"):
        pieces.append(f"g = d[[{_str(par['group_name'])}]]")
        terms[par["group_name"]] = "g"
    lines = [f"k <- na.omit(data.frame({', '.join(pieces)})); n <- nrow(k)", ctx.check("n", res["n"], "n")]
    if terms.get(par.get("group_name")):
        lines.append("k$g <- factor(k$g)")
    if ranks:
        lines.append(f"k[{_vec(list(cols))}] <- lapply(k[{_vec(list(cols))}], rank)")
    lines += [f"ci <- function(r, df) tanh(atanh(r) + c(-1, 1) * qnorm({1 - par['alpha'] / 2!r}) * sqrt({'1.06' if ranks else '1'} / (df - 1)))",
              "part <- function(form) { f <- lm(form, k); v <- summary(f)$coefficients[\"x\", ]; df <- f$df.residual",
              "  c(r = unname(v[3] / sqrt(v[3]^2 + df)), t = unname(v[3]), df = df, p = unname(v[4])) }"]
    everything = " + ".join(terms.values())
    for row, form in zip(par["comparison"], ("y ~ x", f"y ~ x + {everything}")):
        what = ctx.t[f"r_{row['kind']}"]
        lines += [f"a <- part({form})", ctx.check(what, row["r"], "a[\"r\"]"), ctx.check("t", row["t"], "a[\"t\"]"),
                  ctx.check("df", row["df"], "a[\"df\"]"), ctx.check_p("P", row["p"], "a[\"p\"]")]
        if row["ci_lower"] is not None:
            lines += [ctx.check(f"{what}: {ctx.t[f'ci_{side}']}", row[f"ci_{side}"], f"ci(a[\"r\"], a[\"df\"])[{i}]")
                      for i, side in enumerate(("lower", "upper"), start=1)]
    return lines + _partial_controls(par, st, terms, everything, ctx)


def _partial_controls(par: dict, st: dict, terms: dict[str, str], everything: str, ctx: Ctx) -> list[str]:
    """Вклад каждой учтённой переменной, объяснённая доля x и y, нормальность остатков."""
    lines = []
    for row in par["controls"]:
        z = terms[row["control"]]
        for v in ("x", "y"):
            code = f"sqrt(summary(lm({v} ~ g, k))$r.squared)" if z == "g" else f"cor(k${v}, k${z})"
            lines.append(ctx.check(f"{row['control']} — {par[v + '_name']}", row[f"link_{v}"], code))
        if row["p_alone"] is not None:
            lines += [f"a <- part(y ~ x + {z})", ctx.check(f"{row['control']}: r, {ctx.t['alone']}", row["r_alone"], "a[\"r\"]"),
                      ctx.check_p(f"{row['control']}: P, {ctx.t['alone']}", row["p_alone"], "a[\"p\"]")]
    for v, share in zip(("x", "y"), par["explained"]):
        lines += [f"f <- lm({v} ~ {everything}, k)", ctx.check(f"{par[v + '_name']}: {ctx.t['explained']}", share, "summary(f)$r.squared")]
        if (p := st.get(f"shapiro_p_{v}")) is not None:
            lines.append(ctx.check_p(f"Shapiro–Wilk, {par[v + '_name']}: P", p, "shapiro.test(resid(f))$p.value", tol=1e-3))
    return lines


_KENDALL_EXACT = [  # несогласованные пары при H0: сумма независимых статистик Манна–Уитни по группам совпадений
    "null_d <- function(sizes) {",
    "  p <- 1; before <- 0",
    "  for (m in sizes) {",
    "    if (before > 0) {",
    "      u <- dwilcox(0:(before * m), before, m); out <- numeric(length(p) + length(u) - 1)",
    "      for (j in seq_along(u)) { at <- j:(j + length(p) - 1); out[at] <- out[at] + p * u[j] }",
    "      p <- out",
    "    }",
    "    before <- before + m",
    "  }",
    "  p",
    "}",
]


def _kendall(run: dict, ctx: Ctx) -> list[str] | None:
    """Кендалл: cor и cor.test; точный P при совпадениях — свёртка dwilcox или перебор; Тейл–Сен — медиана наклонов."""
    res, c = run["result"], run["columns"]
    par, st = res["parameters"], res["statistics"]
    if not par.get("tau"):
        return None
    lines = [f"k <- na.omit(data.frame(x = d[[{_str(c['x'])}]], y = d[[{_str(c['y'])}]])); n <- nrow(k)",
             "sx <- sign(outer(k$x, k$x, \"-\")); sy <- sign(outer(k$y, k$y, \"-\")); a <- sx * sy; S <- sum(a) / 2",
             ctx.check("n", res["n"], "n"), ctx.check("τ-b", st["tau_b"], "cor(k$x, k$y, method = \"kendall\")"),
             ctx.check(ctx.t["concordant"], st["n_concordant"], "sum(a > 0) / 2"), ctx.check(ctx.t["discordant"], st["n_discordant"], "sum(a < 0) / 2"),
             *_KENDALL_EXACT, *_kendall_p(par, res, ctx)]
    if par["tau"]["ci_lower"] is not None:
        lines += ["h <- rowSums(a) / (n - 1); hx <- rowSums(sx != 0) / (n - 1); hy <- rowSums(sy != 0) / (n - 1); tau <- mean(h) / sqrt(mean(hx) * mean(hy))",
                  "v <- h / sqrt(mean(hx) * mean(hy)) - tau / 2 * (hx / mean(hx) + hy / mean(hy))",
                  f"ci <- tanh(atanh(tau) + c(-1, 1) * qt({0.5 + par['ci_level'] / 2!r}, n - 2) * 2 * sd(v) / sqrt(n) / (1 - tau^2))",
                  ctx.check(f"τ-b: {ctx.t['ci_lower']}", par["tau"]["ci_lower"], "ci[1]"), ctx.check(f"τ-b: {ctx.t['ci_upper']}", par["tau"]["ci_upper"], "ci[2]")]
    return lines + (_sen(par, ctx) if par.get("line") else [])


def _kendall_p(par: dict, res: dict, ctx: Ctx) -> list[str]:
    """P тем же способом, что в BioStat: приближение, cor.test без совпадений, свёртка или перебор."""
    x, y = par["x"], par["y"]
    side = {"two-sided": "two.sided"}.get(par["alternative"], par["alternative"])
    tail = {"two-sided": "abs({0}) >= abs(S)", "greater": "{0} >= S", "less": "{0} <= S"}[par["alternative"]]
    if par["p_method"] != "exact":
        return [ctx.check_p("P", res["p_value"], f"suppressWarnings(cor.test(k$x, k$y, method = \"kendall\", exact = FALSE, alternative = \"{side}\"))$p.value")]
    lines = []
    if len(set(x)) == len(x) == len(set(y)):
        lines.append(ctx.check_p("P (cor.test)", res["p_value"], f"cor.test(k$x, k$y, method = \"kendall\", exact = TRUE, alternative = \"{side}\")$p.value"))
    if len(x) in (len(set(x)), len(set(y))):
        tied = "y" if len(set(x)) == len(x) else "x"
        return lines + [f"p <- null_d(as.vector(table(k${tied}))); s <- length(p) - 1 - 2 * (seq_along(p) - 1)",
                        ctx.check_p("P", res["p_value"], f"min(1, sum(p[{tail.format('s')}]))")]
    return ["perms <- matrix(1, 1, 1); for (m in 2:n) perms <- do.call(rbind, lapply(0:(m - 1), function(p) cbind(perms[, seq_len(p), drop = FALSE], m, perms[, seq_len(m - 1 - p) + p, drop = FALSE])))",
            "s <- numeric(nrow(perms)); for (i in 2:n) for (j in 1:(i - 1)) s <- s + sx[i, j] * sign(k$y[perms[, i]] - k$y[perms[, j]])",
            ctx.check_p("P", res["p_value"], f"mean({tail.format('s')})")]


def _sen(par: dict, ctx: Ctx) -> list[str]:
    line, n = par["line"], len(par["x"])
    half = (1 - par["ci_level"]) / 2
    lines = ["i <- lower.tri(sx) & sx != 0; b <- sort((outer(k$y, k$y, \"-\") / outer(k$x, k$x, \"-\"))[i]); ties <- as.vector(table(k$x))",
             ctx.check(ctx.t["sen"], line["slope"], "median(b)"), ctx.check(ctx.t["intercept"], line["intercept"], "median(k$y - median(b) * k$x)")]
    lines.append(f"m <- sum(cumsum(null_d(ties)) <= {half!r})" if n <= 100 else
                 f"g <- function(t) t * (t - 1) * (2 * t + 5); m <- floor((length(b) + qnorm({half!r}) * sqrt((g(n) - sum(g(ties))) / 18)) / 2)")
    if line["ci_lower"] is not None:
        lines += [ctx.check(f"{ctx.t['sen']}: {ctx.t['ci_lower']}", line["ci_lower"], "b[m]"),
                  ctx.check(f"{ctx.t['sen']}: {ctx.t['ci_upper']}", line["ci_upper"], "b[length(b) + 1 - m]")]
    return lines


TEMPLATES: dict[str, Template] = {
    "one_way_anova": _one_way, "welch_anova": _welch, "two_sample_t": _t_test,
    "rcbd_anova": _rcbd, "factorial_anova": _factorial, "simple_linear_regression": _regression,
    "tukey_hsd": _tukey, "mean_comparisons": _comparisons, "batch_group_comparison": _batch,
    "kruskal_wallis": _kruskal, "principal_components": _pca, "manova": _manova,
    "discriminant_analysis": _lda, "cluster_analysis": _cluster, "strip_plot_anova": _strip,
    "stability_regression": _stability, "heritability": _heritability,
    "alpha_lattice_anova": _alpha, "augmented_rcbd": _augmented,
    "path_analysis": _path, "kaplan_meier": _survival, "cox_regression": _cox,
    "censored_regression": _tobit, "censored_km": _censored_km,
    "serial_regression": _serial, "cohen_kappa": _kappa, "icc": _icc, "bland_altman": _bland,
    "cochran_q": _cochran, "partial_correlation": _partial, "kendall_correlation": _kendall,
    **BASIC,
    **DESIGNS,
    **REGRESSION,
    **MODELS,
    **MIXED,
}


# --- Данные ---------------------------------------------------------------------------------------


def _run_factors(run: dict) -> set[str]:
    """Колонки прогона, которые нужны в R метками (факторами)."""
    slots = (*FACTOR_SLOTS, *LABEL_SLOTS.get(run.get("method"), ()))
    if run.get("method") == "frequency_table" and run["result"]["parameters"].get("kind") == "categorical":
        slots += ("response",)
    if run.get("method") in ("glm_analysis", "glmm_analysis") and run["result"]["parameters"].get("success") is not None:
        slots += ("value",)  # отклик-метки «да/нет»
    return {v for k, v in (run.get("columns") or {}).items() if k in slots and v}


def _cell(raw: str, numeric: bool, decimal: str) -> str:
    if is_missing(raw):
        return "NA"
    if numeric:
        number = parse_number(raw, decimal)
        return "NA" if number is None else repr(float(number))
    return _label(raw)


def _label(raw: str) -> str:
    return " ".join(raw.replace("\t", " ").splitlines()).strip()


def data_block(table: Any, runs: list[dict]) -> tuple[str, dict[str, str], dict[str, list[str]]]:
    """Текст TSV, классы колонок для read.delim и уровни факторов в естественном порядке."""
    if table is None:  # только планирование: данных нет
        return "", {}, {}
    factors = set().union(*(_run_factors(run) for run in runs)) if runs else set()
    types = {p.name: p.detected_type.value for p in table.profiles}
    raw = {(r.get("columns") or {}).get("value") for r in runs if r.get("method") in LIMIT_METHODS}  # «<0.05» — текстом
    numbers = {v for r in runs for k, v in (r.get("columns") or {}).items() if k in NUMBER_SLOTS and r.get("method") in (*BASIC, *DESIGNS, *REGRESSION, *MODELS, *MIXED)}
    numeric = {n: (types.get(n) == "numeric" or n in numbers) and n not in factors and n not in raw for n in table.header}
    columns = {n: table.column_values(n) for n in table.header}
    lines = ["\t".join(h.replace("\t", " ") for h in table.header)]
    for i in range(table.n_rows):
        lines.append("\t".join(_cell(columns[n][i], numeric[n], table.dialect.decimal) for n in table.header))
    levels = {n: sorted({_label(v) for v in columns[n] if not is_missing(v)}, key=natural_key) for n in table.header if n in factors}  # порядок колонок файла: скрипт одинаков при каждом запуске
    classes = {n: "numeric" if numeric[n] else "character" for n in table.header}
    return "\n".join(lines), classes, levels


def _numbers_again(run: dict, table: Any, levels: dict[str, list[str]], t: dict) -> list[str]:
    """Колонка — категория в другом прогоне журнала (дозы в ANOVA), а здесь число: вернуть числа."""
    own, params = _run_factors(run), " ".join(str(v) for v in (run.get("params") or {}).values())
    used = set((run.get("columns") or {}).values()) | set(run["result"]["parameters"].get("summary") or {}) | set(run["result"]["parameters"].get("variables") or [])
    lines = []
    for name in (n for n in levels if n not in own and (n in used or n in params)):
        values = [parse_number(v, table.dialect.decimal) for v in levels[name]]
        if any(v is not None for v in values):
            numbers = ", ".join("NA" if v is None else repr(float(v)) for v in values)
            lines.append(f"d[[{_str(name)}]] <- c({numbers})[d[[{_str(name)}]]]  # {t['number_again']}")
    return ["d_all <- d", *lines] if lines else []


def _balanced(table: Any, columns: dict) -> bool:
    """Равная повторность всех ячеек A × B (× блок): тогда последовательные SS aov совпадают."""
    keys = [columns[k] for k in ("factor_a", "factor_b", "block") if columns.get(k)]
    values = table.column_values(columns["value"])
    cells: dict[tuple, int] = {}
    for i, raw in enumerate(values):
        labels = tuple(table.column_values(k)[i].strip() for k in keys)
        if is_missing(raw) or any(is_missing(x) for x in labels):
            return False
        cells[labels] = cells.get(labels, 0) + 1
    return len(set(cells.values())) == 1


# --- Сборка скрипта --------------------------------------------------------------------------------

PRELUDE = '''CHECKS <- list()
check <- function(run, what, biostat, r, tol = 1e-6, note = "") {{
  r <- as.numeric(r)[1]
  ok <- !is.na(r) && isTRUE(all.equal(as.numeric(biostat), r, tolerance = tol))
  CHECKS[[length(CHECKS) + 1]] <<- data.frame(
    {run} = run, {what} = what, BioStat = signif(as.numeric(biostat), 7), R = signif(r, 7),
    {ok} = ok, {note} = note, check.names = FALSE)
}}
# {tiny}
check_p <- function(run, what, biostat, r, tol = 1e-6, note = "") {{
  r <- as.numeric(r)[1]
  if (!is.na(r) && biostat < 1e-15 && r < 1e-15) {{
    check(run, what, 0, 0, note = "{tiny_note}")
  }} else check(run, what, biostat, r, tol = tol, note = note)
}}
check_all <- function(run, what, biostat, r, tol = 1e-6, fun = check)
  for (i in names(biostat)) fun(run, paste0(what, i), biostat[[i]], if (i %in% names(r)) r[[i]] else NA, if (length(tol) > 1) tol[[i]] else tol)'''

SUMMARY = '''res <- do.call(rbind, CHECKS)
op <- options(width = max(getOption("width"), 250L))
print(res, row.names = FALSE, max = length(res) * nrow(res) + 1L)
options(op)
cat(if (all(res[[5]])) "\\n{all_ok}\\n" else "\\n{not_ok}\\n")
sessionInfo()'''


def _header(t: dict, meta: dict, raw: bytes | None, n_runs: int) -> list[str]:
    head = [f"# BioStat — {t['title']}",
            f"# {t['file']}: {meta.get('file') or '—'} · SHA-256 {sha256(raw) if raw else '—'}"
            f" · {meta.get('rows') or 0} {t['rows']} · {t['runs']}: {n_runs}",
            *[f"# {line}" for line in t["about"]]]
    return head


def _packages(t: dict, packages: set[str]) -> list[str]:
    if not packages:
        return []
    return [f"## 0. {t['packages']} " + "-" * 40,
            f"need <- {_vec(sorted(packages))}",
            "miss <- need[!vapply(need, requireNamespace, logical(1), quietly = TRUE)]",
            "if (length(miss)) install.packages(miss)", ""]


def _data_lines(t: dict, text: str, classes: dict, levels: dict) -> list[str]:
    cls = ", ".join(f"{_str(k)} = {_str(v)}" for k, v in classes.items())
    lines = [f"## 1. {t['data']} " + "-" * 40, f'DATA <- r"---({text})---"',
             f"d <- read.delim(text = DATA, colClasses = c({cls}), na.strings = \"NA\",",
             "                check.names = FALSE, quote = \"\", comment.char = \"\")"]
    for col, lv in levels.items():
        lines.append(f"d[[{_str(col)}]] <- factor(d[[{_str(col)}]], levels = {_vec(lv)})  # {t['factor_note']}")
    return lines


def r_script(table: Any, raw: bytes | None, runs: list[dict], meta: dict, lang: str) -> str:
    """Текст .R: пакеты, данные, прогоны с проверками, таблица сверки и sessionInfo()."""
    t = RT[lang]
    blocks, packages = [], set()
    text, classes, levels = data_block(table, runs)
    for k, run in enumerate(runs, start=1):
        run = _prepared(run, table)
        ctx = Ctx(k, lang)
        ctx.levels = levels
        template = TEMPLATES.get(run["method"])
        body = template(run, ctx) if template else None
        title = f"## {t['run']} {k} — {run.get('label') or run['method']}" + (f". {t['on_site']}: {run['stat']}"
                                                                                if run.get("stat") else "")
        numbers = _numbers_again(run, table, levels, t) if body else []
        body = [*numbers, *body, *(["d <- d_all"] if numbers else [])] if body else None
        blocks += [title, *(body or [f"# {t['no_template'] if template is None else t['unsupported']}"]), ""]
        packages |= ctx.packages if body else set()
    prelude = PRELUDE.format(run=t["col_run"], what=t["col_what"], ok=t["col_ok"], note=t["col_note"],
                             tiny=t["tiny"], tiny_note=t["tiny_note"])
    out = [*_header(t, meta, raw, len(runs)), "", *_packages(t, packages), *(_data_lines(t, text, classes, levels) if classes else []),
           "", f"## {t['checks']} " + "-" * 40, prelude, "", *blocks,
           f"## {t['summary']} " + "-" * 40, SUMMARY.format(all_ok=t["all_ok"], not_ok=t["not_ok"])]
    return "\n".join(out) + "\n"


def _prepared(run: dict, table: Any) -> dict:
    """Прогон с удобными полями: коды предупреждений результата, сбалансированность ячеек."""
    result = dict(run["result"])
    result["warnings_codes"] = {w.get("code") for w in result.get("warnings") or []}
    out = dict(run, result=result)
    if run["method"] == "factorial_anova":
        out["balanced"] = _balanced(table, run["columns"])
    return out
