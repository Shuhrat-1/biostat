"""R-шаблоны ANOVA, планов опыта и расчёта повторности (гл. 4–11, 19 Welham).

Каждый прогон собирает таблицу k: отклик y (на шкале анализа) и факторы под короткими именами.
SS — из anova(lm()) в R; у планов с несколькими стратами F считается против ошибки своей страты.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

from core.export_r_base import _LOGIT_TOP, Ctx, _d, _named, _num, _rescaled, _side, _str, _vec, _vector

Lines = list[str] | None
SHORT = {"factor_a": "a", "factor_b": "b", "factor_c": "c", "group": "g", "block": "blk", "member": "m", "unit": "u",
         "row": "r", "column": "cl", "whole_plot": "w", "extraneous": "e"}
STRATA_R = ("s <- tab$`Sum Sq`; f <- tab$Df; names(s) <- names(f) <- trimws(rownames(tab)); ms <- s / f\n"
            "fv <- function(i, e) unname(ms[i] / ms[e]); fp <- function(i, e) unname(pf(ms[i] / ms[e], f[i], f[e], lower.tail = FALSE))")
POWER_R = """power <- function(delta, sed, df, a, side = "two.sided") {
  q <- qt(1 - a / (if (side == "two.sided") 2 else 1), df); nc <- delta / sed
  up <- pt(q, df, nc, lower.tail = FALSE); low <- pt(-q, df, nc)
  switch(side, greater = up, less = low, up + low)
}"""


# --- Общее --------------------------------------------------------------------------------------------


def _scale(res: dict) -> tuple[str, float]:
    par = res["parameters"]
    return par.get("transform") or "none", float(par.get("offset") or 0)


def _response(run: dict) -> str:
    """Отклик на шкале анализа: как есть, log, √ или logit со сдвигом."""
    return _rescaled(_d(run["columns"]["value"]), *_scale(run["result"]))


def _back(res: dict, z: str) -> str:
    """Обратное преобразование выражения R."""
    kind, offset = _scale(res)
    if kind in _LOGIT_TOP:
        return f"(({_LOGIT_TOP[kind]} + {offset!r}) * exp({z}) - {offset!r}) / (1 + exp({z}))"
    return {"log10": f"10^({z}) - {offset!r}", "ln": f"exp({z}) - {offset!r}", "sqrt": f"pmax({z}, 0)^2 - {offset!r}"}.get(kind, z)


def _frame(run: dict, *slots: str) -> str:
    c = run["columns"]
    cols = "".join(f", {SHORT[s]} = {_d(c[s])}" for s in slots if c.get(s))
    return f"k <- droplevels(na.omit(data.frame(y = {_response(run)}{cols})))"


def _strata(res: dict, terms: dict[str, tuple[str, str]], ctx: Ctx) -> list[str]:
    """Строки ANOVA: член BioStat → (строка таблицы R, строка ошибки для F)."""
    rows = {r["term"]: r for r in res["parameters"].get("anova_table") or []}
    lines = ["print(tab)", STRATA_R]
    for term, (name, error) in terms.items():
        row = rows.get(term)
        if row is None or not row["df"]:
            continue
        lines += [ctx.check(f"{term}: SS", row["ss"], f"s[{_str(name)}]"), ctx.check(f"{term}: df", row["df"], f"f[{_str(name)}]")]
        if row.get("F") is not None and error:
            lines += [ctx.check(f"{term}: F", row["F"], f"fv({_str(name)}, {_str(error)})"), ctx.check_p(f"{term}: P", row["p"], f"fp({_str(name)}, {_str(error)})")]
    return lines


def _pairs(ctx: Ctx, rows: list[dict], sed: str = "sqrt(s2 * (1 / n[A] + 1 / n[B]))") -> list[str]:
    """Все пары: разность, SED, P без поправки. Нужны m и n (по меткам), s2 и df."""
    if not rows:
        return []
    names = [f"{r['group1']}–{r['group2']}" for r in rows]
    key = lambda field: dict(zip(names, (r.get(field) for r in rows)))  # noqa: E731
    lines = [f"A <- {_vec([r['group1'] for r in rows])}; B <- {_vec([r['group2'] for r in rows])}",
             f"h <- unname(m[B] - m[A]); se <- unname({sed}); nm <- paste(A, B, sep = \"–\")", _vector(ctx, ctx.t["diff"], key("mean_diff"), "setNames(h, nm)")]
    if "sed" in rows[0]:
        lines.append(_vector(ctx, "SED", key("sed"), "setNames(se + 0 * h, nm)"))
    if "p_unadjusted" in rows[0]:
        lines.append(_vector(ctx, "P", key("p_unadjusted"), "setNames(2 * pt(-abs(h / se), df), nm)", p=True))
    return lines


def _means(ctx: Ctx, rows: list[dict], name: str = "label") -> list[str]:
    """Средние с SE и ДИ по общей s²; нужны m, n, s2, df, q."""
    key = lambda field: {r[name]: r.get(field) for r in rows}  # noqa: E731
    return [_vector(ctx, ctx.t["mean"], key("mean"), "m"), _vector(ctx, "SE", key("se"), "sqrt(s2 / n)"),
            _vector(ctx, ctx.t["ci_lower"], key("ci_lower"), "m - q * sqrt(s2 / n)"), _vector(ctx, ctx.t["ci_upper"], key("ci_upper"), "m + q * sqrt(s2 / n)")]


def back_means(ctx: Ctx, res: dict, rows: list[dict], se: str = "sqrt(s2 / n)") -> list[str]:
    """Средние и границы ДИ на исходной шкале отклика; нужны m, n, s2, q."""
    key = lambda field: {r["label"]: r[field] for r in rows}  # noqa: E731
    return [f"w <- q * {se}", _vector(ctx, ctx.t["mean"], key("mean"), _back(res, "m")), _vector(ctx, ctx.t["ci_lower"], key("ci_lower"), _back(res, "(m - w)")),
            _vector(ctx, ctx.t["ci_upper"], key("ci_upper"), _back(res, "(m + w)"))] if rows else []


def ratios(ctx: Ctx, res: dict, rows: list[dict] | None) -> list[str]:
    """Отношения средних с ДИ после log-трансформации — сразу после _pairs (h, se, nm)."""
    if not rows:
        return []
    base = {"log10": "10", "ln": "exp(1)"}[res["parameters"]["transform"]]
    names = [f"{r['group1']}–{r['group2']}" for r in rows]
    cases = ((ctx.t["ratio"], "ratio", "h"), (f"{ctx.t['ratio']}, {ctx.t['ci_lower']}", "ci_lower", "h - q * se"), (f"{ctx.t['ratio']}, {ctx.t['ci_upper']}", "ci_upper", "h + q * se"))
    return [_vector(ctx, what, dict(zip(names, (r[field] for r in rows))), f"setNames({base}^({expr}), nm)") for what, field, expr in cases]


def _by(key: str, y: str = "y") -> str:
    """Средние и повторности по метке; as.vector убирает размерность tapply."""
    return f"m <- tapply(k${y}, {key}, mean); n <- tapply(k${y}, {key}, length); m <- setNames(as.vector(m), names(m)); n <- setNames(as.vector(n), names(n))"


def _estimates(res: dict) -> list[dict]:
    return [{"label": e["name"].removeprefix("mean_"), "mean": e["value"], "se": e["std_error"], "ci_lower": e["ci_lower"], "ci_upper": e["ci_upper"]}
            for e in res["estimates"]]


def _error(alpha: float) -> str:
    return f"s2 <- sigma(fit)^2; df <- df.residual(fit); q <- qt({1 - alpha / 2!r}, df)"


def _labels(table: dict, names: dict[str, str]) -> str:
    """Метки ячеек как на сайте: «A=a1 × B=b2». names: имя колонки → короткое имя в k."""
    first = table["rows"][0]["label"]
    used = [(col, short) for col, short in names.items() if first.startswith(f"{col}=") or f" × {col}=" in first]
    return "paste0(" + ", \" × \", ".join(f"{_str(col + '=')}, k${short}" for col, short in used) + ")"


# --- Один фактор ---------------------------------------------------------------------------------------


def _treatment_means(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "residual_ms" not in st or par.get("se_basis") != "pooled":
        return None
    return [_frame(run, "group"), "fit <- lm(y ~ g, data = k); print(anova(fit))", _error(par["alpha"]), _by("k$g"),
            ctx.check("s²", st["residual_ms"], "s2"), ctx.check("df", st["df_resid"], "df"), *_means(ctx, _estimates(res)), *_pairs(ctx, par["comparisons"])]


def _scheffe(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "critical_S" not in st:
        return None
    rows = par["comparisons"]
    names = [f"{r['group1']}–{r['group2']}" for r in rows]
    key = lambda field: dict(zip(names, (r[field] for r in rows)))  # noqa: E731
    lines = [_frame(run, "group"), "fit <- lm(y ~ g, data = k); print(anova(fit))", _error(par["alpha"]), _by("k$g"),
             f"t1 <- length(m) - 1; S <- sqrt(t1 * qf({1 - par['alpha']!r}, t1, df))", ctx.check("S", st["critical_S"], "S"), ctx.check("s²", st["ms_within"], "s2"),
             *_pairs(ctx, rows), _vector(ctx, "F", key("F_scheffe"), "setNames((h / se)^2 / t1, nm)"),
             _vector(ctx, "P", key("p_adj"), "setNames(pf((h / se)^2 / t1, t1, df, lower.tail = FALSE), nm)", p=True),
             _vector(ctx, ctx.t["ci_lower"], key("ci_lower"), "setNames(h - S * se, nm)"), _vector(ctx, ctx.t["ci_upper"], key("ci_upper"), "setNames(h + S * se, nm)")]
    for row in par.get("contrasts") or []:
        lines += [f"l <- {_named(row['coefficients'])}; h <- sum(l * m[names(l)]); se <- sqrt(s2 * sum(l^2 / n[names(l)]))",
                  ctx.check(row["term"], row["estimate"], "h"), ctx.check(f"{row['term']}: SE", row["se"], "se"),
                  ctx.check_p(f"{row['term']}: P", row["p_adjusted"], "pf((h / se)^2 / t1, t1, df, lower.tail = FALSE)"), ctx.check(f"{row['term']}: {ctx.t['ci_lower']}", row["ci_lower"], "h - S * se")]
    return lines


def _permutation(run: dict, ctx: Ctx) -> Lines:
    """F и его P — точно; перестановочное P — своя случайная выборка, сравнение в пределах ошибки Монте-Карло."""
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "F" not in st:
        return None
    return [_frame(run, "group"), "tab <- anova(lm(y ~ g, data = k)); print(tab)", ctx.check("F", st["F"], "tab$`F value`[1]"), ctx.check_p("F: P", st["f_test_p"], "tab$`Pr(>F)`[1]"),
            f"# {ctx.t['perm_mc']}", f"B <- {max(int(par['n_permutations']), 999)}L; set.seed(1); g <- as.integer(k$g); n <- tabulate(g)",
            "ssb <- function(y) sum(rowsum(y, g)^2 / n); o <- ssb(k$y); p <- (sum(replicate(B, ssb(sample(k$y))) >= o * (1 - 1e-12)) + 1) / (B + 1)",
            f"cat(\"P (R, B = \", B, \"): \", p, \"; BioStat: \", {_num(res['p_value'])}, \"\\n\", sep = \"\")",
            f"pm <- (p + {_num(res['p_value'])}) / 2", ctx.check(ctx.t["perm_ok"], 1, f"abs(p - {_num(res['p_value'])}) <= 5 * sqrt(pm * (1 - pm) * (1 / B + 1 / {int(par['n_permutations'])})) + 2 / B")]


def _residuals(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "residual_ms" not in st:
        return None
    lines = [_frame(run, "group"), "fit <- lm(y ~ g, data = k); r <- rstandard(fit)", ctx.check("s²", st["residual_ms"], "sigma(fit)^2"), ctx.check("df", st["df_resid"], "df.residual(fit)"),
             ctx.check(ctx.t["max_std"], st["max_abs_std_residual"], "max(abs(r), na.rm = TRUE)"), ctx.check(ctx.t["gt_2"], st["n_abs_std_residual_gt_2"], "sum(abs(r) > 2, na.rm = TRUE)"),
             "by_g <- split(r, k$g)"]
    return lines + [ctx.check(f"{o['group']}, № {o['index_in_group']}", o["std_residual"], f"by_g[[{_str(o['group'])}]][{int(o['index_in_group'])}]") for o in (par.get("potential_outliers") or [])[:10]]


def _transformed(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "F" not in st:
        return None
    lines = [_frame(run, "group"), "fit <- lm(y ~ g, data = k); tab <- anova(fit); print(tab)", _error(par["alpha"]), _by("k$g"), ctx.check("F", st["F"], "tab$`F value`[1]"),
             ctx.check_p("P", res["p_value"], "tab$`Pr(>F)`[1]"), ctx.check("SS", st["ss_between"], "tab$`Sum Sq`[1]"), ctx.check("s²", st["ms_within"], "s2"), f"# {ctx.t['back']}",
             *back_means(ctx, res, _estimates(res))]
    return lines + _pairs(ctx, par["transformed"]["comparisons"]) + ratios(ctx, res, par.get("ratios"))


# --- Контрасты -------------------------------------------------------------------------------------------


def _one_factor(run: dict, ctx: Ctx) -> list[str]:
    """Модель y ~ (блок) + вариант: таблица, s², средние — основа контрастов, мощности и TOST."""
    res, has = run["result"], bool(run["columns"].get("block"))
    terms = {"Block": ("blk", "Residuals"), res["parameters"]["factor"]: ("g", "Residuals"), "Residual": ("Residuals", "")}
    return [f"fit <- lm(y ~ {'blk + ' if has else ''}g, data = k); tab <- anova(fit)", *_strata(res, terms, ctx), _error(res["parameters"]["alpha"]), _by("k$g")]


def _contrast_rows(run: dict, ctx: Ctx) -> list[str]:
    par = run["result"]["parameters"]
    rows, m = par["contrasts"], len(par["contrasts"])
    lines = ["ct <- function(l) { h <- sum(l * m[names(l)]); c(h, sqrt(s2 * sum(l^2 / n[names(l)]))) }",
             f"L <- list({', '.join(_named(r['coefficients']) for r in rows)}); z <- sapply(L, ct); p <- 2 * pt(-abs(z[1, ] / z[2, ]), df)"]
    adjusted = {"bonferroni": "p.adjust(p, \"bonferroni\")", "fdr": "p.adjust(p, \"BH\")"}.get(par.get("adjustment"), "p")
    crit = f"qt({1 - par['alpha'] / (2 * m)!r}, df)" if par.get("adjustment") == "bonferroni" else "q"
    lines += [f"pa <- {adjusted}; qc <- {crit}"]
    for i, r in enumerate(rows, start=1):
        lines += [ctx.check(r["term"], r["estimate"], f"z[1, {i}]"), ctx.check(f"{r['term']}: SE", r["se"], f"z[2, {i}]"), ctx.check(f"{r['term']}: F", r["F"], f"(z[1, {i}] / z[2, {i}])^2"),
                  ctx.check_p(f"{r['term']}: P", r["p"], f"p[{i}]"), ctx.check_p(f"{r['term']}: P ({ctx.t['adjusted']})", r["p_adjusted"], f"pa[{i}]"),
                  ctx.check(f"{r['term']}: {ctx.t['ci_lower']}", r["ci_lower"], f"z[1, {i}] - qc * z[2, {i}]"), ctx.check(f"{r['term']}: {ctx.t['ci_upper']}", r["ci_upper"], f"z[1, {i}] + qc * z[2, {i}]")]
    return lines


def _contrasts(run: dict, ctx: Ctx) -> Lines:
    par = run["result"]["parameters"]
    if not par.get("contrasts"):
        return None
    lines = [_frame(run, "group", "block"), *_one_factor(run, ctx), *_contrast_rows(run, ctx)]
    rest = par.get("remainder")
    if rest and len(par["means"]) - 1 - rest["df"] == len(par["contrasts"]):  # контрасты линейно независимы
        lines += ["M <- do.call(rbind, lapply(L, function(l) l[names(m)])); h <- M %*% m", "j <- c(t(h) %*% solve(M %*% (t(M) / n), h)); d2 <- length(m) - 1 - nrow(M)",
                  ctx.check(f"{ctx.t['remainder']}: SS", rest["ss"], "s[\"g\"] - j"), ctx.check_p(f"{ctx.t['remainder']}: P", rest["p"], "pf((s[\"g\"] - j) / d2 / s2, d2, df, lower.tail = FALSE)")]
    return lines


def _polynomial(run: dict, ctx: Ctx) -> Lines:
    """Последовательные SS степеней x (вариант — последним, его SS — остаток от тренда) и сами контрасты."""
    res = run["result"]
    par = res["parameters"]
    if not par.get("contrasts"):
        return None
    levels = [r["level"] for r in par["means"]]
    x = ", ".join(f"{_str(lv)} = {_num(v)}" for lv, v in zip(levels, par["x"]))
    powers = " + ".join(f"I(x^{q})" for q in range(1, par["degree"] + 1))
    lines = [_frame(run, "group", "block"), *_one_factor(run, ctx), f"x <- c({x})[as.character(k$g)]; k$x <- (x - mean(x)) / sd(x)",
             f"tr <- anova(lm(terms(y ~ {'blk + ' if run['columns'].get('block') else ''}{powers} + g, keep.order = TRUE), data = k)); print(tr); o <- which(rownames(tr) == \"I(x^1)\") - 1"]
    for i, row in enumerate(par["contrasts"], start=1):
        lines += [ctx.check(f"{row['term']}: SS", row["ss"], f"tr$`Sum Sq`[o + {i}]"), ctx.check_p(f"{row['term']}: P (anova)", row["p"], f"tr$`Pr(>F)`[o + {i}]")]
    if par.get("remainder"):
        i = par["degree"] + 1
        lines += [ctx.check(f"{ctx.t['remainder']}: SS", par["remainder"]["ss"], f"tr$`Sum Sq`[o + {i}]"), ctx.check_p(f"{ctx.t['remainder']}: P", par["remainder"]["p"], f"tr$`Pr(>F)`[o + {i}]")]
    return lines + _contrast_rows(run, ctx)


def _equivalence(run: dict, ctx: Ctx) -> Lines:
    res, c = run["result"], run["columns"]
    par, rows = res["parameters"], res["parameters"].get("equivalence")
    if not rows:
        return None
    extra = [s for s in ("factor_b", "factor_c") if c.get(s)]
    lines = [_frame(run, "group", *extra, "block")]
    if extra:
        lines.append(f"k$g <- factor(paste(k$g, {', '.join('k$' + SHORT[s] for s in extra)}, sep = \" × \"))")
    a = par["alpha"] / (len(rows) if par["adjustment"] == "bonferroni" else 1)
    key = lambda field: {r["level"]: r[field] for r in rows}  # noqa: E731
    return lines + [*_one_factor(run, ctx), f"B <- {_vec([r['level'] for r in rows])}; S <- {_str(par['control'])}; mg <- {_num(par['margin'])}; qa <- qt({1 - a!r}, df)",
                    "h <- setNames(unname(m[B] - m[S]), B); se <- setNames(unname(sqrt(s2 * (1 / n[B] + 1 / n[S]))), B)", _vector(ctx, ctx.t["diff"], key("difference"), "h"), _vector(ctx, "SED", key("sed"), "se"),
                    _vector(ctx, "P (TOST)", key("p_tost"), "pmax(pt((h + mg) / se, df, lower.tail = FALSE), pt((h - mg) / se, df))", p=True),
                    _vector(ctx, ctx.t["ci_lower"], key("ci_lower"), "h - qa * se"), _vector(ctx, ctx.t["ci_upper"], key("ci_upper"), "h + qa * se")]


# --- Планы опыта ------------------------------------------------------------------------------------------


def _subsampling(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "F" not in st:
        return None
    lines = [_frame(run, "group", "block", "unit"), "k$u <- factor(paste(k$blk, k$u, sep = \"/\")); tab <- suppressWarnings(anova(lm(y ~ blk + g + u, data = k)))",
             *_strata(res, {"Block": ("blk", "u"), "Treatment": ("g", "u"), "Residual": ("u", "Residuals" if par["subsamples_per_unit"] > 1 else ""),
                            "Within plots": ("Residuals", "")}, ctx),
             f"s2 <- unname(ms[\"u\"]); df <- unname(f[\"u\"]); q <- qt({1 - par['alpha'] / 2!r}, df)", _by("k$g")]
    if _scale(res)[0] == "none":
        lines += _means(ctx, _estimates(res))
    return lines + _pairs(ctx, par["comparisons"])


MARGIN_R = """margin <- function(M, N, s2, df) {  # средние строк M с равными весами ячеек: F их равенства и Тьюки–Крамер
  m <- rowMeans(M); v <- s2 * rowSums(1 / N) / ncol(M)^2; L <- diff(diag(length(m))); h <- L %*% m; f <- c(t(h) %*% solve(L %*% diag(v) %*% t(L), h)) / nrow(L)
  list(m = m, se = sqrt(v), F = f, P = pf(f, nrow(L), df, lower.tail = FALSE), pair = ptukey(abs(outer(m, m, `-`)) / sqrt(outer(v, v, `+`) / 2), length(m), df, lower.tail = FALSE))
}"""
FAMILY_R = """wald_l <- function(fit, S, y, L) {  # гипотеза L b = 0: замена параметров, в которой L b — первые q коэффициентов
  j <- seq_len(nrow(L)); Q <- rbind(L, t(qr.Q(qr(t(L)), complete = TRUE)[, -j, drop = FALSE])); wald(gls(fit, y, fit$X %*% solve(Q)), S, j)
}
family <- function(fit, S, y, E, nm) {  # средние E b: F их равенства и все пары Тьюки–Крамера
  i <- combn(nrow(E), 2); w <- apply(E[i[2, ], , drop = FALSE] - E[i[1, ], , drop = FALSE], 1, function(d) tukey_pair(fit, S, d, nrow(E)))
  P <- matrix(1, nrow(E), nrow(E), dimnames = list(nm, nm)); P[t(i)] <- w["p", ]; P[t(i[2:1, , drop = FALSE])] <- w["p", ]; w <- wald_l(fit, S, y, diff(E))
  list(m = setNames(c(E %*% fit$b), nm), se = setNames(sqrt(rowSums((E %*% fit$F) * E)), nm), F = w[["F"]], ddf = w[["ddf"]], P = w[["p"]], pair = P)
}"""


def _family_checks(ctx: Ctx, name: str, row: dict, pairs: list[dict], means: list[dict]) -> list[str]:
    """Сверка списка f (средние, F, P, пары) с семейством сайта."""
    out = [ctx.check(f"{name}: F", row["F"], "f$F", 1e-5), ctx.check_p(f"{name}: P", row["p"], "f$P", 1e-3)]
    if means:
        out += [_vector(ctx, f"{name}, {ctx.t['adj_mean']}", {m["level"]: m["mean"] for m in means}, "f$m"),
                _vector(ctx, f"{name}, {ctx.t['adj_mean']}, SE", {m["level"]: m["se"] for m in means}, "f$se", 1e-5)]
    if not pairs:  # сводная таблица пар не хранит
        return out
    a, b = [p["group1"] for p in pairs], [p["group2"] for p in pairs]
    return [*out, f"A <- {_vec(a)}; B <- {_vec(b)}", _vector(ctx, f"{name}, P (Tukey)", {f"{x}–{y}": p["p_adj"] for x, y, p in zip(a, b, pairs)},
                                                            "setNames(f$pair[cbind(A, B)], paste(A, B, sep = \"–\"))", tol=1e-3, p=True)]


def _simple_reml(run: dict, ctx: Ctx) -> Lines:
    """Блоки с пропусками или крупные делянки: b — средние ячеек, случайные члены — как на сайте."""
    from core.export_r_mixed import PAIR_R, REML_R

    res, c = run["result"], run["columns"]
    st, par = res["statistics"], res["parameters"]
    comps = {k.removeprefix("sigma2_"): v for k, v in st.items() if k.startswith("sigma2_")}
    outer = [SHORT[s] for s in ("block", "whole_plot") if c.get(s)]
    keys = [outer[:i + 1] for i in range(len(outer))] + ([[*outer, "cell"]] if "cell" in comps else [])
    cells = ", ".join(f"interaction({', '.join('k$' + x for x in key)}, drop = TRUE)" for key in keys)
    lines = [_frame(run, "factor_a", "factor_b", "block", "whole_plot"), f"# {ctx.t['reml']}", REML_R, PAIR_R, FAMILY_R,
             "for (v in names(k)[-1]) k[[v]] <- factor(k[[v]]); k$cell <- interaction(k$a, k$b, sep = \"|\"); na <- nlevels(k$a); nb <- nlevels(k$b)",
             f"S <- c(lapply(list({cells}), function(u) tcrossprod(model.matrix(~ 0 + u))), list(diag(nrow(k)))); fit <- reml(k$y, model.matrix(~ 0 + cell, k), S)",
             _vector(ctx, "σ²", comps, f"setNames(fit$theta, {_vec(list(comps))})", 1e-4),
             "w <- wald_l(fit, S, k$y, kronecker(diff(diag(nb)), diff(diag(na))))",
             ctx.check(f"{ctx.t['interaction']}: F", st["F_interaction"], "w[[\"F\"]]", 1e-5), ctx.check(f"{ctx.t['interaction']}: ddf", st["ddf_interaction"], "w[[\"ddf\"]]", 1e-4),
             ctx.check_p(f"{ctx.t['interaction']}: P", st["p_interaction"], "w[[\"p\"]]", 1e-3)]
    for row in par["margins"]:
        own, rows = ("a", "kronecker(t(rep(1 / nb, nb)), diag(na))") if row is par["margins"][0] else ("b", "kronecker(diag(nb), t(rep(1 / na, na)))")
        lines += [f"f <- family(fit, S, k$y, {rows}, levels(k${own}))", ctx.check(f"{row['factor']}: ddf", row["ddf"], "f$ddf", 1e-4), *_family_checks(ctx, row["factor"], row, row["comparisons"], row["means"])]
    for i, row in enumerate(par["simple_effects"]):
        first = i < len(par["margins"][1]["means"])  # сначала A при каждом B, затем B при каждом A
        rows = "(j - 1) * na + seq_len(na)" if first else "j + (seq_len(nb) - 1) * na"
        effect, at = ("a", "b") if first else ("b", "a")
        name = f"{row['effect_of']} | {row['at']} = {row['level']}"
        lines += [f"j <- match({_str(row['level'])}, levels(k${at})); f <- family(fit, S, k$y, diag(na * nb)[{rows}, ], levels(k${effect}))",
                  *_family_checks(ctx, name, row, _bare_pairs(par, row), [])]
    return lines


def _bare_pairs(par: dict, row: dict) -> list[dict]:
    """Пары одного простого эффекта; метки «a1 @ b2» — без хвоста с уровнем."""
    tail = f" @ {row['level']}"
    return [{**p, "group1": p["group1"].removesuffix(tail), "group2": p["group2"].removesuffix(tail)}
            for p in par["comparisons"] if p["family"] == row["family"] and p["level"] == row["level"]]


def _simple(run: dict, ctx: Ctx) -> Lines:
    res, c = run["result"], run["columns"]
    st, par = res["statistics"], res["parameters"]
    if par.get("error") == "reml":
        return _simple_reml(run, ctx)
    if "ms_within" not in st:
        return None
    blocks = "blk + " if c.get("block") else ""
    lines = [_frame(run, "factor_a", "factor_b", "block"), f"fit <- lm(y ~ {blocks}a * b, data = k); tab <- anova(fit); print(tab)", _error(par["alpha"]),
             ctx.check("s²", st["ms_within"], "s2"), ctx.check("df", st["df_within"], "df")]
    if "F_interaction" in st:
        lines += [ctx.check(f"{ctx.t['interaction']}: F", st["F_interaction"], "tab[\"a:b\", \"F value\"]"), ctx.check_p(f"{ctx.t['interaction']}: P", st["p_interaction"], "tab[\"a:b\", \"Pr(>F)\"]")]
    for row in par["simple_effects"]:
        first = row["effect_of"] == c["factor_a"] and row["at"] == c["factor_b"]
        effect, at = ("a", "b") if first else ("b", "a")
        name = f"{row['effect_of']} | {row['at']} = {row['level']}"
        lines += [f"x <- droplevels(k[k${at} == {_str(row['level'])}, ]); v <- anova(lm(y ~ {effect}, data = x)); f <- v$`Mean Sq`[1] / s2", ctx.check(f"{name}: SS", row["ss"], "v$`Sum Sq`[1]"),
                  ctx.check(f"{name}: F", row["F"], "f"), ctx.check_p(f"{name}: P", row["p"], "pf(f, v$Df[1], df, lower.tail = FALSE)")]
        lines += _simple_pairs(_bare_pairs(par, row), effect, name, ctx)
    lines += [MARGIN_R, "M <- tapply(k$y, list(k$a, k$b), mean); N <- tapply(k$y, list(k$a, k$b), length)"] if par.get("margins") else []
    for row, turn in zip(par.get("margins") or [], ("{}", "t({})")):
        lines += [f"f <- margin({turn.format('M')}, {turn.format('N')}, s2, df)", *_family_checks(ctx, row["factor"], row, row["comparisons"], row["means"])]
    return lines


def _simple_pairs(pairs: list[dict], effect: str, name: str, ctx: Ctx) -> list[str]:
    """Тьюки–Крамер внутри одного простого эффекта."""
    if not pairs:
        return []
    names = [f"{r['group1']}–{r['group2']}" for r in pairs]
    return [_by(f"x${effect}").replace("k$y", "x$y"), f"A <- {_vec([r['group1'] for r in pairs])}; B <- {_vec([r['group2'] for r in pairs])}",
            "h <- unname(m[B] - m[A]); se <- unname(sqrt(s2 / 2 * (1 / n[A] + 1 / n[B]))); nm <- paste(A, B, sep = \"–\")",
            _vector(ctx, f"{name}, {ctx.t['diff']}", dict(zip(names, (r["mean_diff"] for r in pairs))), "setNames(h, nm)"),
            _vector(ctx, f"{name}, P (Tukey)", dict(zip(names, (r["p_adj"] for r in pairs))), "setNames(ptukey(abs(h) / se, length(m), df, lower.tail = FALSE), nm)", tol=1e-4, p=True)]


def _nested(run: dict, ctx: Ctx) -> Lines:
    res, c = run["result"], run["columns"]
    st, par = res["statistics"], res["parameters"]
    if not st.get("df_resid"):
        return None
    g, inner = c["group"], f"{c['group']}.{c['member']}"
    lines = [_frame(run, "group", "member", "block"), "k$m <- factor(paste(k$g, k$m, sep = \"/\"))", f"fit <- lm(y ~ {'blk + ' if c.get('block') else ''}g + m, data = k); tab <- anova(fit)",
             *_strata(res, {"Block": ("blk", "Residuals"), g: ("g", "Residuals"), inner: ("m", "Residuals"), "Residual": ("Residuals", "")}, ctx), _error(par["alpha"])]
    for row in par["anova_table"]:
        if row["term"].startswith(f"{inner}["):
            level = row["term"][len(inner) + 1:-1]
            lines += [f"v <- anova(lm(y ~ m, data = droplevels(k[k$g == {_str(level)}, ])))", ctx.check(f"{row['term']}: SS", row["ss"], "v$`Sum Sq`[1]"),
                      ctx.check_p(f"{row['term']}: P", row["p"], "pf(v$`Mean Sq`[1] / s2, v$Df[1], df, lower.tail = FALSE)")]
    table = next((t for t in par["tables"] if t["term"] == g), None)
    return lines + ([f"k$t <- {_labels(table, {g: 'g'})}", _by("k$t"), *_means(ctx, table["rows"]), *_pairs(ctx, table["comparisons"])] if table else [])


def _latin(run: dict, ctx: Ctx) -> Lines:
    res, c = run["result"], run["columns"]
    st, par = res["statistics"], res["parameters"]
    if not st.get("df_resid"):
        return None
    a, b = c["factor_a"], c.get("factor_b")
    terms = {c["row"]: ("r", "Residuals"), c["column"]: ("cl", "Residuals"), a: ("a", "Residuals"), "Residual": ("Residuals", "")}
    if b:
        terms |= {b: ("b", "Residuals"), f"{a}.{b}": ("a:b", "Residuals")}
    lines = [_frame(run, "factor_a", "factor_b", "row", "column"), f"fit <- lm(y ~ r + cl + {'a * b' if b else 'a'}, data = k); tab <- anova(fit)", *_strata(res, terms, ctx), _error(par["alpha"])]
    names = {a: "a", **({b: "b"} if b else {})}
    for table in par.get("tables") or []:
        lines += [f"k$t <- {_labels(table, names)}", _by("k$t"), *_means(ctx, table["rows"]), *_pairs(ctx, table["comparisons"])]
    return lines


def _split_plot(run: dict, ctx: Ctx) -> Lines:
    """Члены по порядку: блок, A, целые делянки, B, A:B — SS трёх страт из одной anova(lm())."""
    res, c = run["result"], run["columns"]
    st, par = res["statistics"], res["parameters"]
    if "ms_wholeplot" not in st:
        return None
    a, b, has = c["factor_a"], c["factor_b"], bool(c.get("block"))
    second = "k$w" if c.get("whole_plot") else "k$a"
    lines = [_frame(run, "factor_a", "factor_b", "block", "whole_plot"), f"k$wp <- factor({f'paste(k$blk, {second}, sep = {_str(chr(47))})' if has else second})",
             f"print(summary(aov(y ~ {'blk + ' if has else ''}a * b + Error(wp), data = k)))", f"tab <- anova(lm(y ~ {'blk + ' if has else ''}a + wp + b + a:b, data = k))",
             *_strata(res, {"Block": ("blk", "wp"), a: ("a", "wp"), "WholePlot residual": ("wp", "Residuals"), b: ("b", "Residuals"), f"{a}.{b}": ("a:b", "Residuals"), "Residual": ("Residuals", "")}, ctx),
             "sw <- unname(ms[\"wp\"]); s2 <- unname(ms[\"Residuals\"]); fw <- unname(f[\"wp\"]); fr <- unname(f[\"Residuals\"])",
             "ta <- nlevels(k$a); tb <- nlevels(k$b); r <- nlevels(k$wp) / ta; mix <- sw + (tb - 1) * s2; fs <- mix^2 / (sw^2 / fw + ((tb - 1) * s2)^2 / fr)"]
    errors = {a: ("sw / (tb * r)", "fw"), b: ("s2 / (ta * r)", "fr"), f"{a}.{b}": ("mix / (tb * r)", "fs")}
    for table in par["tables"]:
        lines += _split_table(table, *errors[table["term"]], {a: "a", b: "b"}, ctx)
    return lines


def _split_table(table: dict, var: str, df: str, names: dict[str, str], ctx: Ctx) -> list[str]:
    row, term = table["rows"][0], table["term"]
    lines = [f"k$t <- {_labels(table, names)}", _by("k$t"), _vector(ctx, ctx.t["mean"], {r["label"]: r["mean"] for r in table["rows"]}, "m"),
             ctx.check(f"{term}: SE", row["se"], f"sqrt({var})"), ctx.check(f"{term}: df", row["df"], df)]
    across = [r for r in table["comparisons"] if abs(r["df"] - row["df"]) < 1e-9]
    inside = [r for r in table["comparisons"] if abs(r["df"] - row["df"]) >= 1e-9]  # один уровень A: ошибка субделянок
    for rows, v, dof in ((across, f"2 * {var}", df), (inside, "2 * s2 / r", "fr")):
        if rows:
            lines += [f"df <- {dof}", *_pairs(ctx, rows, f"rep(sqrt({v}), length(A))")]
    return lines


def _bibd(run: dict, ctx: Ctx) -> Lines:
    """Внутри блоков — lm(y ~ блок + вариант); средние — LS-means при равном весе блоков; между блоками — регрессия средних блоков."""
    res, c = run["result"], run["columns"]
    st, par = res["statistics"], res["parameters"]
    if not par.get("adjusted_means"):
        return None
    g, rows = c["group"], {r["term"]: r for r in par["anova_table"]}
    between, rest = rows[f"{g} (between blocks)"], rows.get("Block residual")
    lines = [_frame(run, "group", "block"), "fit <- lm(y ~ blk + g, data = k); tab <- anova(fit)", *_strata(res, {g: ("g", "Residuals"), "Residual": ("Residuals", "")}, ctx), _error(par["alpha"]),
             "N <- unclass(table(k$blk, k$g)); u <- sum(N[1, ]); bm <- as.vector(tapply(k$y, k$blk, mean)); o <- lm(bm ~ N); sb <- u * sum((fitted(o) - mean(bm))^2); se <- u * deviance(o); fe <- df.residual(o); fb <- ncol(N) - 1",
             ctx.check(f"{g} ({ctx.t['between_blocks']}): SS", between["ss"], "sb")]
    if rest:
        lines += [ctx.check(f"{ctx.t['block_rest']}: SS", rest["ss"], "se"), ctx.check_p(f"{g} ({ctx.t['between_blocks']}): P", between["p"], "pf(sb / fb / (se / fe), fb, fe, lower.tail = FALSE)"),
                  ctx.check_p(f"{ctx.t['block_rest']}: P", rest["p"], "pf(se / fe / s2, fe, df, lower.tail = FALSE)")]
    lines += ["fa <- lm(y ~ 0 + g + blk, data = k, contrasts = list(blk = \"contr.sum\")); j <- seq_len(ncol(N)); m <- setNames(coef(fa)[j], levels(k$g)); V <- vcov(fa)[j, j]; dimnames(V) <- list(levels(k$g), levels(k$g))",
              _vector(ctx, ctx.t["mean"], par["adjusted_means"], "m")]
    return lines + _pairs(ctx, par["comparisons"], "sqrt(diag(V)[A] + diag(V)[B] - 2 * V[cbind(A, B)])")


# --- Неортогональная ANOVA -----------------------------------------------------------------------------------


def _unbalanced(run: dict, ctx: Ctx) -> Lines:
    res, c = run["result"], run["columns"]
    par = res["parameters"]
    if not par.get("type2"):
        return None
    slots = [s for s in ("extraneous", "factor_a", "factor_b", "factor_c") if c.get(s)]
    sizes = range(1, len(slots) + 1) if par["model"] == "full" else [1]
    terms = {".".join(c[s] for s in combo): combo for size in sizes for combo in combinations(slots, size)}
    code = lambda combo: ":".join(SHORT[s] for s in combo)  # noqa: E731
    base = "blk" if c.get("block") else ""
    formula = lambda combos: "y ~ " + (" + ".join([*([base] if base else []), *map(code, combos)]) or "1")  # noqa: E731
    named = {label: (code(combo), "Residuals") for label, combo in terms.items()}
    lines = [_frame(run, *slots, "block"), f"fit <- lm({formula(terms.values())}, data = k); tab <- anova(fit)",
             *_strata(res, {**({c["block"]: ("blk", "Residuals")} if base else {}), **named, "Residual": ("Residuals", "")}, ctx),
             "s2 <- sigma(fit)^2; df <- df.residual(fit); dev <- function(x) { o <- lm(x, data = k); c(deviance(o), df.residual(o)) }", f"# {ctx.t['type2']}"]
    for row in par["type2"]:
        combo = terms[row["term"]]
        others = [t for t in terms.values() if len(t) <= len(combo) and t != combo]
        if row.get("F") is not None:
            lines += [f"h <- dev({formula(others)}) - dev({formula([*others, combo])})", ctx.check(f"{row['term']} (II): SS", row["ss"], "h[1]"),
                      ctx.check_p(f"{row['term']} (II): P", row["p"], "pf(h[1] / h[2] / s2, h[2], df, lower.tail = FALSE)")]
    final = [terms[t] for t in par["final_terms"]]
    return lines + _final_model(run, formula(final), slots + (["block"] if base else []), ctx)


def _final_model(run: dict, formula: str, slots: list[str], ctx: Ctx) -> list[str]:
    """Итоговая модель и её предсказания: средние по сетке уровней с равными весами прочих факторов."""
    res, c = run["result"], run["columns"]
    st, par = res["statistics"], res["parameters"]
    lines = [f"fit <- lm({formula}, data = k); print(anova(fit))", _error(par["alpha"]), ctx.check(f"{ctx.t['final']}: s²", st["ms_resid_final"], "s2"), ctx.check(f"{ctx.t['final']}: df", st["df_resid_final"], "df")]
    if any(not r["estimable"] for t in par["tables"] for r in t["rows"]):
        return lines
    grid = ", ".join(f"{SHORT[s]} = levels(k${SHORT[s]})" for s in slots)
    lines += [f"G <- expand.grid({grid}); X <- model.matrix(delete.response(terms(fit)), G, xlev = fit$xlevels); u <- !is.na(coef(fit))",
              "pred <- function(z) { w <- rowsum(X[, u, drop = FALSE], z) / as.vector(table(z)); cbind(m = as.vector(w %*% coef(fit)[u]), se = sqrt(rowSums((w %*% vcov(fit)[u, u]) * w))) }"]
    names = {c[s]: SHORT[s] for s in slots}
    for table in par["tables"]:
        lines += [f"p <- pred({_labels(table, names).replace('k$', 'G$')})", _vector(ctx, f"{table['term']}, {ctx.t['mean']}", {r["label"]: r["mean"] for r in table["rows"]}, "p[, \"m\"]"),
                  _vector(ctx, f"{table['term']}, SE", {r["label"]: r["se"] for r in table["rows"]}, "p[, \"se\"]")]
    return lines


# --- Повторность и мощность -------------------------------------------------------------------------------------


def _planning_table(rows: list[dict], par: dict, alpha: float, s2: str, ctx: Ctx, what: str = "") -> list[str]:
    """LSD и мощность при каждой повторности."""
    t, side = par["n_treatments"], par["alternative"]
    df = {"rcbd": f"(n - 1) * {t - 1}", "latin_square": f"rep({(t - 1) * (t - 2)}, length(n))"}.get(par["design"], f"n * {t} - {t}")
    tails = 2 if side == "two-sided" else 1
    key = lambda field: {f"n = {r['n']}": r[field] for r in rows}  # noqa: E731
    return [f"n <- c({', '.join(str(r['n']) for r in rows)}); df <- {df}; sed <- sqrt(2 * {s2} / n); nm <- paste(\"n =\", n)", _vector(ctx, f"LSD{what}", key("lsd"), f"setNames(qt({1 - alpha / tails!r}, df) * sed, nm)"),
            f"pw <- mapply(function(e, v) power({_num(-par['delta'] if side == 'less' else par['delta'])}, e, v, {alpha!r}, {_str(_side(par))}), sed, df)", _vector(ctx, f"{ctx.t['power']}{what}", key("power"), "setNames(pw, nm)")]


def _first_n(ctx: Ctx, what: str, value: float | None, rule: str) -> list[str]:
    return [] if value is None else [ctx.check(what, value, f"n[which({rule})[1]]")]


def _replication_power(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if not par.get("replication_table"):
        return None
    s2 = "s2" if par["s2_source"] == "pilot" else _num(st["s2_planning"])
    return [_frame(run, "group", "block"), *_one_factor(run, ctx), ctx.check("s²", st["s2_planning"], s2), POWER_R, *_planning_table(par["replication_table"], par, par["alpha"], s2, ctx),
            *_first_n(ctx, "n (LSD)", st["n_required_lsd"], f"qt({1 - par['alpha'] / (2 if par['alternative'] == 'two-sided' else 1)!r}, df) * sed <= {_num(par['delta'])}"),
            *_first_n(ctx, f"n ({ctx.t['power']})", st["n_required_power"], f"pw >= {_num(par['target_power'])}")]


def _variance(par: dict, mean: float, value: float) -> str:
    """s² из заданной вариации: дисперсия, SD, %CV или размах/4."""
    return {"s2": f"{value!r}", "sd": f"{value!r}^2", "cv": f"({value!r} / 100 * {mean!r})^2", "range": f"({value!r} / 4)^2"}[par["variation_kind"]]


def _replication_plan(run: dict, ctx: Ctx) -> Lines:
    res, given = run["result"], run.get("params") or {}
    st, par = res["statistics"], res["parameters"]
    if not par.get("replication_table"):
        return None
    alpha, mean = float(given.get("alpha", 0.05)), float(given.get("mean") or 0)
    lines = [POWER_R, f"v <- {_variance(par, mean, float(par['variation']))}", ctx.check("s²", st["s2_planning"], "v"), *_planning_table(par["replication_table"], par, alpha, "v", ctx),
             *_first_n(ctx, f"n ({ctx.t['power']})", st["n_required_power"], f"pw >= {_num(par['target_power'])}")]
    if par.get("replication_table_worst"):
        lines += [f"v <- {_variance(par, mean, float(given['variation_worst']))}", *_planning_table(par["replication_table_worst"], par, alpha, "v", ctx, f" ({ctx.t['worst']})")]
    return lines


def _split_plan(run: dict, ctx: Ctx) -> Lines:
    res, given = run["result"], run.get("params") or {}
    st, par = res["statistics"], res["parameters"]
    rows = par.get("split_plot_table")
    if not rows:
        return None
    a, b, alpha = par["n_a"], par["n_b"], float(given.get("alpha", 0.05))
    lines = [POWER_R, f"v <- {_variance(par, float(given.get('mean') or 0), float(par['variation']))}; w <- v + {b} * {_num(par['sigma2_w'])}; n <- c({', '.join(str(r['m']) for r in rows)}); nm <- paste(\"m =\", n)",
             ctx.check("s²", st["s2_planning"], "v"), ctx.check(ctx.t["ms_whole"], st["ms_whole_plot"], "w"),
             f"fw <- {a - 1} * (n - 1); fr <- {a * (b - 1)} * (n - 1); mix <- w + {b - 1} * v; fs <- mix^2 / (w^2 / fw + ({b - 1} * v)^2 / fr)"]
    cases = {"a_in_b": (f"sqrt(2 * mix / ({b} * n))", "fs"), "a": (f"sqrt(2 * w / ({b} * n))", "fw"), "b": (f"sqrt(2 * v / ({a} * n))", "fr"), "b_in_a": ("sqrt(2 * v / n)", "fr")}
    for key, (sed, df) in cases.items():
        name = ctx.t[f"plan_{key}"]
        col = lambda field: {f"m = {r['m']}": r[f"{key}_{field}"] for r in rows}  # noqa: B023, E731
        lines += [f"sed <- {sed}; pw <- mapply(function(e, q) power({_num(par['delta'])}, e, q, {alpha!r}), sed, {df})", _vector(ctx, f"{name}, SED", col("sed"), "setNames(sed, nm)"),
                  _vector(ctx, f"{name}, {ctx.t['power']}", col("power"), "setNames(pw, nm)")]
    return lines


def _sampling(run: dict, ctx: Ctx) -> Lines:
    """Дисперсия единицы, отнесённая к одному измерению: сумма компонент × число измерений ниже уровня."""
    par = run["result"]["parameters"]
    if not par.get("schemes"):
        return None
    lines = [POWER_R, f"v <- c({', '.join(_num(c['variance']) for c in par['components'][1:])})  # {ctx.t['components']}"]
    for i, row in enumerate(par["schemes"], start=1):
        name = f"{ctx.t['scheme']} {i}"
        lines += [f"n <- c({', '.join(str(x) for x in row['subsamples'])}); s2 <- sum(v * rev(cumprod(c(1, rev(n))))); r <- {row['n_blocks']} * prod(n); df <- {(row['n_blocks'] - 1) * (row['n_treatments'] - 1)}; sed <- sqrt(2 * s2 / r)",
                  ctx.check(f"{name}: s²", row["s2_unit"], "s2"), ctx.check(f"{name}: SE", row["se_mean"], "sqrt(s2 / r)"), ctx.check(f"{name}: SED", row["sed"], "sed")]
        if row.get("power") is not None:
            lines.append(ctx.check(f"{name}: {ctx.t['power']}", row["power"], f"power({_num(par['delta'])}, sed, df, {par['alpha']!r})"))
    return lines


DESIGNS: dict[str, Callable[[dict, Ctx], Lines]] = {
    "treatment_means": _treatment_means, "scheffe_test": _scheffe, "anova_permutation_test": _permutation, "anova_residuals": _residuals,
    "transformed_means": _transformed, "treatment_contrasts": _contrasts, "polynomial_contrasts": _polynomial, "equivalence_test": _equivalence,
    "rcbd_subsampling_anova": _subsampling, "simple_effects": _simple, "nested_anova": _nested, "latin_square_anova": _latin,
    "split_plot_anova": _split_plot, "bibd_anova": _bibd, "unbalanced_anova": _unbalanced, "replication_power": _replication_power,
    "replication_plan": _replication_plan, "split_plot_plan": _split_plan, "sampling_scheme_power": _sampling,
}
