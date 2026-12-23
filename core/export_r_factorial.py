"""R-шаблоны RCBD, факторного ANOVA, полос и сравнений средних (гл. 7, 8 Welham; полосы — Gomez & Gomez 1984).

Отклик — на шкале анализа (таблица k, как в core/export_r_designs.py); при трансформации средние и
границы ДИ сверяются и на исходной шкале. Сравнения считаются по формулам процедур средствами R,
Даннет — двойным интегралом (Dunnett 1955), а не ядром BioStat.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

from core.export_r_base import Ctx, _named, _str, _vector
from core.export_r_designs import (
    SHORT, Lines, _by, _error, _estimates, _frame, _labels, _means, _pairs, _scale, _strata, back_means, ratios,
)
from core.stats.contrasts import parse_contrasts

DUNNETT_R = """p_dunnett <- function(x, r, df, two) {  # P(max |T| <= x), r = n_i / n_0
  inner <- function(v) integrate(function(z) {
    p <- dnorm(z)
    for (ri in r) p <- p * (pnorm(z * sqrt(ri) + x * v * sqrt(1 + ri)) - (if (two) pnorm(z * sqrt(ri) - x * v * sqrt(1 + ri)) else 0))
    p }, -9, 9, rel.tol = 1e-9, subdivisions = 500L, stop.on.error = FALSE)$value
  lim <- sqrt(c(qchisq(1e-13, df), qchisq(1e-13, df, lower.tail = FALSE)) / df)
  integrate(function(s) sapply(s, inner) * 2 * s * df * dchisq(df * s^2, df), lim[1], lim[2], rel.tol = 1e-8, subdivisions = 500L, stop.on.error = FALSE)$value
}
q_dunnett <- function(a, r, df, two) uniroot(function(x) p_dunnett(x, r, df, two) - (1 - a), c(0, 20), extendInt = "upX", tol = 1e-8)$root"""


def _table(res: dict, table: dict, names: dict[str, str], ctx: Ctx) -> list[str]:
    """Таблица средних члена: средние, SE, ДИ, пары; при трансформации — исходная шкала и отношения."""
    lines = [f"k$t <- {_labels(table, names)}", _by("k$t"), *_analysis_means(res, table, ctx), *_pairs(ctx, table["comparisons"])]
    return lines + _original_scale(res, table, ctx)


def _analysis_means(res: dict, table: dict, ctx: Ctx) -> list[str]:
    """Средние с SE и ДИ; при трансформации здесь только SE — средние и ДИ сверит _original_scale."""
    if _scale(res)[0] == "none":
        return _means(ctx, table["rows"])
    return [_vector(ctx, "SE", {r["label"]: r["se"] for r in table["rows"]}, "sqrt(s2 / n)")]


def _original_scale(res: dict, table: dict, ctx: Ctx, se: str = "sqrt(s2 / n)") -> list[str]:
    """Средние и ДИ после обратного преобразования; для log — отношения (после _pairs: h, se, nm)."""
    if _scale(res)[0] == "none":
        return []
    rows = [{"label": r["label"], **{f: r[f"back_{f}"] for f in ("mean", "ci_lower", "ci_upper")}} for r in table["rows"]]
    pairs = [{**r, "ci_lower": r["ratio_ci_lower"], "ci_upper": r["ratio_ci_upper"]} for r in table["comparisons"] if "ratio" in r]
    return ratios(ctx, res, pairs) + back_means(ctx, res, rows, se)


# --- RCBD ----------------------------------------------------------------------------------------------


def _rcbd(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "F" not in st:
        return None
    terms = {"Block": ("blk", "Residuals"), "Treatment": ("g", "Residuals"), "Residual": ("Residuals", "")}
    lines = [_frame(run, "group", "block"), "fit <- lm(y ~ blk + g, data = k); tab <- anova(fit)", *_strata(res, terms, ctx),
             _error(par["alpha"]), _by("k$g"), ctx.check("LSD", st["lsd"], "q * sqrt(2 * s2 / n[1])")]
    if _scale(res)[0] == "none":
        return lines + _means(ctx, _estimates(res)) + _pairs(ctx, par["comparisons"])
    return lines + _pairs(ctx, par["comparisons"]) + ratios(ctx, res, par.get("ratios")) + back_means(ctx, res, _estimates(res))


# --- Факторный ANOVA -------------------------------------------------------------------------------------


def _factorial(run: dict, ctx: Ctx) -> Lines:
    res, c = run["result"], run["columns"]
    par = res["parameters"]
    if not par.get("anova_table"):
        return None
    slots = [s for s in ("factor_a", "factor_b", "factor_c") if c.get(s)]
    names, block = {c[s]: SHORT[s] for s in slots}, "blk + " if c.get("block") else ""
    whole = [r["term"] for r in par["anova_table"] if r["stratum"] == "unit" and r["term"] != "Residual"]
    code = dict(zip(whole, _codes(list(names.values()))))
    terms = {"Block": ("blk", "Residuals"), **{t: (r, "Residuals") for t, r in code.items()}, "Residual": ("Residuals", "")}
    lines = [_frame(run, *slots, "block"), f"fit <- lm(y ~ {block}{' * '.join(names.values())}, data = k); tab <- anova(fit)",
             *_strata(res, terms, ctx), _error(par["alpha"]), *_factorial_contrasts(run, code, block, ctx)]
    for table in par.get("tables") or []:
        lines += _table(res, table, names, ctx)
    return lines


def _codes(short: list[str]) -> list[str]:
    """Члены модели в порядке таблицы ANOVA: a, b, c, a:b, a:c, b:c, a:b:c."""
    return [":".join(t) for size in range(1, len(short) + 1) for t in combinations(short, size)]


def _factorial_contrasts(run: dict, code: dict[str, str], block: str, ctx: Ctx) -> list[str]:
    """Контраст уровней A — числовая переменная z: его SS и SS его взаимодействий из anova(lm(... * z))."""
    par, c = run["result"]["parameters"], run["columns"]
    if not par.get("contrasts"):
        return []
    parts = [r for r in par["anova_table"] if r["stratum"] == "within_term"]
    parsed = parse_contrasts(run["params"]["contrasts"], list(par["effects"][c["factor_a"]]))
    others = " * ".join(SHORT[s] for s in ("factor_b", "factor_c") if c.get(s))
    lines = [f"# {ctx.t['factorial_contrasts']}", "ma <- tapply(k$y, k$a, mean); na <- tapply(k$y, k$a, length); used <- list()"]
    for (name, coefs), row in zip(parsed, par["contrasts"]):
        weights = _named(dict(zip(par["effects"][c["factor_a"]], coefs.tolist())))
        lines += [f"l <- {weights}; k$z <- l[as.character(k$a)]; ct <- anova(lm(y ~ {block}{others} * z, data = k))",
                  "h <- sum(l * ma[names(l)]); se <- sqrt(s2 * sum(l^2 / na[names(l)]))", ctx.check(name, row["estimate"], "h"),
                  ctx.check(f"{name}: SE", row["se"], "se"), ctx.check_p(f"{name}: P (t)", row["p"], "2 * pt(-abs(h / se), df)")]
        for part in (p for p in parts if p["term"] == name or p["term"].startswith(f"({name}).")):
            lines += _contrast_part(part, code[part["parent"]], ctx)
    return lines + [x for p in parts if p["term"].startswith("Remainder[") for x in _contrast_rest(p, code[p["parent"]], ctx)]


def _contrast_part(part: dict, parent: str, ctx: Ctx) -> list[str]:
    """parent — член модели с A («a:b»); в модели с z та же строка — «b:z»."""
    row = ":".join([*parent.split(":")[1:], "z"])
    return [f"x <- ct[{_str(row)}, \"Sum Sq\"]; v <- ct[{_str(row)}, \"Df\"]; used[[{_str(parent)}]] <- c(used[[{_str(parent)}]], x)",
            ctx.check(f"{part['term']}: SS", part["ss"], "x"), ctx.check(f"{part['term']}: df", part["df"], "v"),
            ctx.check_p(f"{part['term']}: P", part["p"], "pf(x / v / s2, v, df, lower.tail = FALSE)")]


def _contrast_rest(part: dict, parent: str, ctx: Ctx) -> list[str]:
    what = f"{ctx.t['remainder']} [{part['parent']}]"
    return [f"x <- s[{_str(parent)}] - sum(used[[{_str(parent)}]]); v <- {part['df']}", ctx.check(f"{what}: SS", part["ss"], "x"),
            ctx.check_p(f"{what}: P", part["p"], "pf(x / v / s2, v, df, lower.tail = FALSE)")]


# --- Полосы ------------------------------------------------------------------------------------------------


def _strip(run: dict, ctx: Ctx) -> Lines:
    """Три страты из одной anova(lm()); SED и df — по их MS (Саттертуэйт) и, независимо, по lmerTest."""
    res, c = run["result"], run["columns"]
    par = res["parameters"]
    if not par.get("strip_sed"):
        return None
    a, b = c["factor_a"], c["factor_b"]
    terms = {"Block": ("blk", ""), a: ("a", "blk:a"), "StripA residual": ("blk:a", ""), b: ("b", "blk:b"), "StripB residual": ("blk:b", ""),
             f"{a}.{b}": ("a:b", "Residuals"), "Residual": ("Residuals", "")}
    lines = [_frame(run, "factor_a", "factor_b", "block"), "print(summary(aov(y ~ a * b + Error(blk / (a * b)), data = k)))",
             "tab <- anova(lm(y ~ blk + a + b + blk:a + blk:b + a:b, data = k))", *_strata(res, terms, ctx), *_strip_variances(par, ctx)]
    for table in par.get("tables") or []:
        lines += _strip_table(res, table, {a: "a", b: "b"}, ctx)
    return lines + _strip_lmer(res, ctx)


def _strip_variances(par: dict, ctx: Ctx) -> list[str]:
    lines = [f"# {ctx.t['strip_variances']}", "E <- unname(ms[c(\"blk:a\", \"blk:b\", \"Residuals\")]); D <- unname(f[c(\"blk:a\", \"blk:b\", \"Residuals\")])",
             "ta <- nlevels(k$a); tb <- nlevels(k$b); r <- nlevels(k$blk)",
             "st <- function(w, m) { x <- w * E; c(v = 2 * sum(x) / m, df = sum(x)^2 / sum(x^2 / D)) }",
             "V <- list(a = st(c(1, 0, 0), r * tb), b = st(c(0, 1, 0), r * ta), a_same_b = st(c(1, 0, tb - 1), r * tb),",
             "          b_same_a = st(c(0, 1, ta - 1), r * ta), both = st(c(ta, tb, ta * tb - ta - tb), r * ta * tb))"]
    for row in par["strip_sed"]:
        kind = row["comparison"]
        lines += [ctx.check(f"SED, {ctx.t[f'strip_{kind}']}", row["sed"], f"sqrt(V${kind}[[\"v\"]])"),
                  ctx.check(f"df, {ctx.t[f'strip_{kind}']}", row["df"], f"V${kind}[[\"df\"]]")]
    return lines


def _strip_table(res: dict, table: dict, names: dict[str, str], ctx: Ctx) -> list[str]:
    """Средние члена с SE и df своей страты; пары — с дисперсией своего вида сравнения."""
    alpha, term = res["parameters"]["alpha"], table["term"]
    kind = "both" if term not in names else names[term]
    lines = [f"k$t <- {_labels(table, names)}", _by("k$t"),
             f"s2 <- V${kind}[[\"v\"]] / 2 * n[1]; df <- V${kind}[[\"df\"]]; q <- qt({1 - alpha / 2!r}, df)", *_analysis_means(res, table, ctx)]
    for way, rows in _strip_kinds(table["comparisons"], kind).items():
        if rows:
            lines += [f"df <- V${way}[[\"df\"]]; q <- qt({1 - alpha / 2!r}, df)", *_pairs(ctx, rows, f"rep(sqrt(V${way}[[\"v\"]]), length(A))"),
                      *_original_scale(res, {"rows": [], "comparisons": rows}, ctx)]
    return lines + [f"df <- V${kind}[[\"df\"]]; q <- qt({1 - alpha / 2!r}, df)", *_original_scale(res, {**table, "comparisons": []}, ctx)]


def _strip_kinds(rows: list[dict], kind: str) -> dict[str, list[dict]]:
    """Пары сочетаний A × B — по тому, какой уровень у них общий."""
    if kind != "both":
        return {kind: rows}
    out: dict[str, list[dict]] = {"a_same_b": [], "b_same_a": [], "both": []}
    for row in rows:
        (a1, b1), (a2, b2) = row["group1"].split(" × ", 1), row["group2"].split(" × ", 1)
        out["b_same_a" if a1 == a2 else "a_same_b" if b1 == b2 else "both"].append(row)
    return out


def _strip_lmer(res: dict, ctx: Ctx) -> list[str]:
    """Те же SED и df по lmerTest + emmeans; REML равна ANOVA, только если дисперсии полос не отрицательны."""
    par = res["parameters"]
    ms = {r["term"]: r["ms"] for r in par["anova_table"]}
    if min(ms["StripA residual"], ms["StripB residual"]) <= ms["Residual"] * (1 + 1e-6):
        return []
    sed = {s["comparison"]: s for s in par["strip_sed"]}
    pairs = {"b_same_a": "gr[[1]] == A1 & gr[[2]] == B2", "a_same_b": "gr[[1]] == A2 & gr[[2]] == B1", "both": "gr[[1]] == A2 & gr[[2]] == B2"}
    out = ['if (requireNamespace("lmerTest", quietly = TRUE) && requireNamespace("emmeans", quietly = TRUE)) {',
           "  mm <- lmerTest::lmer(y ~ blk + a * b + (1 | blk:a) + (1 | blk:b), data = k)",
           "  em <- emmeans::emmeans(mm, ~ a * b, lmer.df = \"satterthwaite\"); gr <- as.data.frame(em); print(gr)",
           "  A1 <- levels(k$a)[1]; A2 <- levels(k$a)[2]; B1 <- levels(k$b)[1]; B2 <- levels(k$b)[2]; o <- gr[[1]] == A1 & gr[[2]] == B1"]
    for kind, pick in pairs.items():
        name = ctx.t[f"strip_{kind}"]
        out += [f"  pr <- as.data.frame(emmeans::contrast(em, list(d = ({pick}) - o)))",
                f"  {ctx.check(f'SED (lmer), {name}', sed[kind]['sed'], 'pr$SE', tol=1e-4)}",
                f"  {ctx.check(f'df (lmer), {name}', sed[kind]['df'], 'pr$df', tol=1e-3)}"]
    return out + [f"}} else cat({_str(ctx.t['strip_no_lmer'])}, \"\\n\")"]


# --- Сравнения средних ----------------------------------------------------------------------------------------


def comparisons_by_formula(run: dict, ctx: Ctx) -> Lines:
    """Все процедуры «Сравнений средних» по их формулам: контроль, направление и трансформация допустимы."""
    par = run["result"]["parameters"]
    rows = par.get("comparisons")
    if not rows:
        return None
    alpha, side, way = par["alpha"], par["alternative"], par["procedure"]
    lines = [_frame(run, "group", "block"), f"fit <- lm(y ~ {'blk + ' if run['columns'].get('block') else ''}g, data = k); print(anova(fit))",
             _error(alpha), _by("k$g"), *_means(ctx, par["means"], "level"),
             *_pairs(ctx, [{f: v for f, v in r.items() if f != "p_unadjusted"} for r in rows]),
             f"tv <- h / se; p <- {_one_p(side)}; m1 <- length(h)"]
    if way == "dunnett":
        lines += [DUNNETT_R, f"r <- unname(n[B] / n[A]); {_glht(rows[0]['group1'], side)}"]
    adjusted, crit = _procedure(way, alpha, side)
    lines.append(f"pa <- {adjusted}; qc <- {crit}")
    key = lambda field: {f"{r['group1']}–{r['group2']}": r[field] for r in rows}  # noqa: E731
    tol = 1e-4 if way in ("tukey", "alsd", "dunnett") else 1e-6
    lines += [_vector(ctx, "P", key("p_unadjusted"), "setNames(p, nm)", p=True),
              _vector(ctx, f"P ({ctx.t['adjusted']})", key("p_adjusted"), "setNames(pa, nm)", tol=tol, p=True)]
    if side != "less":
        lines.append(_vector(ctx, ctx.t["ci_lower"], key("ci_lower"), "setNames(h - qc * se, nm)", tol=tol))
    if side != "greater":
        lines.append(_vector(ctx, ctx.t["ci_upper"], key("ci_upper"), "setNames(h + qc * se, nm)", tol=tol))
    return lines


def _one_p(side: str) -> str:
    return {"greater": "pt(tv, df, lower.tail = FALSE)", "less": "pt(tv, df)"}.get(side, "2 * pt(-abs(tv), df)")


def _procedure(way: str, alpha: float, side: str) -> tuple[str, str]:
    """P с поправкой и множитель SED для ДИ (стр. 196–201)."""
    tails = 2 if side == "two-sided" else 1
    plain = f"qt({1 - alpha / tails!r}, df)"
    bonferroni = f"qt(1 - {alpha!r} / ({tails} * m1), df)"
    if way in ("tukey", "alsd"):
        size = "length(m)" if way == "tukey" else "length(m) - 1"
        return f"ptukey(abs(tv) * sqrt(2), {size}, df, lower.tail = FALSE)", f"qtukey({1 - alpha!r}, {size}, df) / sqrt(2)"
    if way == "dunnett":
        two, x = ("TRUE", "abs(tv)") if side == "two-sided" else ("FALSE", "tv" if side == "greater" else "-tv")
        return f"1 - sapply({x}, p_dunnett, r = r, df = df, two = {two})", f"q_dunnett({alpha!r}, r, df, {two})"
    return {"holm": ("p.adjust(p, \"holm\")", bonferroni), "bonferroni": ("p.adjust(p, \"bonferroni\")", bonferroni),
            "fdr": ("p.adjust(p, \"BH\")", plain)}.get(way, ("p", plain))


def _glht(control: str, side: str) -> str:
    """Печать multcomp::glht для читателя: её P — случайная квадратура, сверка идёт по интегралу."""
    return (f"if (requireNamespace(\"multcomp\", quietly = TRUE)) try(print(summary(multcomp::glht(update(fit, data = transform(k, g = relevel(g, ref = {_str(control)}))), "
            f"linfct = multcomp::mcp(g = \"Dunnett\"), alternative = {_str(side.replace('two-sided', 'two.sided'))}))))")


FACTORIAL: dict[str, Callable[[dict, Ctx], Lines]] = {
    "rcbd_anova": _rcbd, "factorial_anova": _factorial, "strip_plot_anova": _strip,
}
