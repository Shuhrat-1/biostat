"""R-шаблоны простых методов: описание, одна и две выборки, пары, доли, частоты, корреляции.

Где в R есть готовая функция — вызывается она; где её нет или она считает другое (точный P при
совпадениях, ДИ Ходжеса–Лемана, Ньюкомб, ε Гринхауса–Гейссера) — формула записана в скрипте.
"""

from __future__ import annotations

from collections.abc import Callable

from core.export_r_base import Ctx, _d, _named, _num, _side, _str, _vec

Lines = list[str] | None

# Распределение суммы рангов со знаком и суммы рангов группы: ранги удвоены — целые при совпадениях.
SIGNED_R = """signed_p <- function(x, side = "two.sided") {
  x <- signif(x[x != 0], 10); if (!length(x)) return(1)
  r <- round(2 * rank(abs(x))); p <- 1
  for (k in r) p <- 0.5 * (c(p, numeric(k)) + c(numeric(k), p))
  s <- seq_along(p) - 1; o <- sum(r[x > 0]); m <- sum(r) / 2
  min(1, sum(p[switch(side, greater = s >= o, less = s <= o, abs(s - m) >= abs(o - m) - 1e-9)]))
}"""
RANKSUM_R = """ranksum_p <- function(a, b, side = "two.sided") {
  r <- round(2 * rank(c(a, b))); n <- length(a); S <- sum(r)
  w <- matrix(0, S + 1, n + 1); w[1, 1] <- 1
  for (k in r) for (j in n:1) w[(k + 1):(S + 1), j + 1] <- w[(k + 1):(S + 1), j + 1] + w[1:(S + 1 - k), j]
  p <- w[, n + 1] / sum(w[, n + 1]); s <- 0:S; o <- sum(r[seq_len(n)]); m <- n * S / length(r)
  min(1, sum(p[switch(side, greater = s >= o, less = s <= o, abs(s - m) >= abs(o - m) - 1e-9)]))
}"""
WALSH_R = """walsh_ci <- function(x, a, exact) {
  n <- length(x); w <- outer(x, x, "+") / 2; w <- sort(w[lower.tri(w, diag = TRUE)])
  k <- if (exact) sum(psignrank(0:(n * (n + 1) / 2), n) <= a / 2) else
    max(0, floor(n * (n + 1) / 4 + qnorm(a / 2) * sqrt(n * (n + 1) * (2 * n + 1) / 24)))
  k <- min(k, (length(w) + 1) %/% 2)
  c(median(w), if (k > 0) c(w[k], w[length(w) + 1 - k]) else c(NA, NA))
}"""
DESCRIBE_R = """desc <- function(x) {
  x <- x[!is.na(x)]; n <- length(x); q <- unname(quantile(x, c(0.25, 0.75))); z <- (x - mean(x)) / sqrt(mean((x - mean(x))^2))
  c(n = n, mean = mean(x), median = median(x), sd = sd(x), se = sd(x) / sqrt(n), min = min(x), max = max(x),
    Q1 = q[1], Q3 = q[2], MAD = mad(x, constant = 1), "CV, %" = 100 * sd(x) / mean(x),
    skewness = mean(z^3) * sqrt(n * (n - 1)) / (n - 2),
    kurtosis = ((n + 1) * (mean(z^4) - 3) + 6) * (n - 1) / ((n - 2) * (n - 3)), SS = sum((x - mean(x))^2))
}"""
WILSON_R = """wilson <- function(x, n, a) {
  z <- qnorm(1 - a / 2); m <- (x + z^2 / 2) / (n + z^2); h <- z / (n + z^2) * sqrt(x * (n - x) / n + z^2 / 4)
  cbind(m - h, m + h)
}"""
_DESC_KEYS = {"n": "n", "mean": "mean", "median": "median", "std": "sd", "sem": "se", "min": "min", "max": "max",
              "q1": "Q1", "q3": "Q3", "mad": "MAD", "cv_pct": "CV, %", "skewness": "skewness", "kurtosis": "kurtosis",
              "ss": "SS"}


def _ci(ctx: Ctx, est: dict, r_ci: str, what: str = "") -> list[str]:
    """Границы ДИ, которые конечны (у односторонней гипотезы одна граница пустая)."""
    head = f"{what}: " if what else ""
    return [ctx.check(f"{head}{ctx.t[key]}", est[key], f"{r_ci}[{i}]")
            for i, key in ((1, "ci_lower"), (2, "ci_upper")) if est.get(key) is not None]


def _describe(name: str, metrics: dict, r_values: str, ctx: Ctx) -> str:
    values = {r_name: metrics.get(key) for key, r_name in _DESC_KEYS.items()}
    return f"check_all({ctx.k}, {_str(name + ': ')}, {_named(values)}, desc({r_values}))"


def _describe_all(run: dict, ctx: Ctx) -> Lines:
    summary = run["result"]["parameters"].get("summary")
    if not summary:
        return None
    return [f"# {ctx.t['desc_how']}", DESCRIBE_R, *(_describe(k, m, _d(k), ctx) for k, m in summary.items() if m.get("n"))]


def _describe_by_group(run: dict, ctx: Ctx) -> Lines:
    par, c = run["result"]["parameters"], run["columns"]
    if not par.get("summary"):
        return None
    y, g = _d(c["value"]), _d(c["group"])
    lines = [f"# {ctx.t['desc_how']}", DESCRIBE_R]
    for level, metrics in par["summary"].items():
        rows = f"!is.na({g})" if level == par["total_label"] else f"which({g} == {_str(level)})"
        lines.append(_describe(level, metrics, f"{y}[{rows}]", ctx))
    return lines


def _mean_ci(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    if not res["estimates"]:
        return None
    est = res["estimates"][0]
    return [f"tt <- t.test({_d(run['columns']['value'])}, conf.level = {est['ci_level']!r})", "print(tt$conf.int)",
            ctx.check(ctx.t["mean"], est["value"], "tt$estimate"), ctx.check("SE", est["std_error"], "tt$stderr"),
            *_ci(ctx, est, "tt$conf.int")]


def _normality(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st = res["statistics"]
    if "W" not in st:
        return None
    return [DESCRIBE_R, f"x <- {_d(run['columns']['value'])}", "sw <- shapiro.test(x); print(sw)",
            ctx.check("W", st["W"], "sw$statistic"), ctx.check_p("P", res["p_value"], "sw$p.value", tol=1e-3, note=ctx.t["shapiro"]),
            f"check_all({ctx.k}, \"\", {_named({'skewness': st['skewness'], 'kurtosis': st['kurtosis']})}, desc(x))"]


def _shapiro(ctx: Ctx, p: float | None, r_values: str, what: str = "") -> list[str]:
    return [] if p is None else [ctx.check_p(f"Shapiro–Wilk{what}: P", p, f"shapiro.test({r_values})$p.value", tol=1e-3, note=ctx.t["shapiro"])]


def _one_sample_t(run: dict, ctx: Ctx) -> Lines:
    res, par = run["result"], run["result"]["parameters"]
    st = res["statistics"]
    if "t" not in st:
        return None
    return [f"x <- {_d(run['columns']['value'])}",
            f"tt <- t.test(x, mu = {_num(par['popmean'])}, alternative = \"{_side(par)}\", conf.level = {st['ci_level']!r}); print(tt)",
            ctx.check("t", st["t"], "tt$statistic"), ctx.check("df", st["df"], "tt$parameter"),
            ctx.check_p("P", res["p_value"], "tt$p.value"), ctx.check(ctx.t["mean"], st["mean"], "tt$estimate"),
            *_ci(ctx, st, "tt$conf.int"), ctx.check("d", st["cohens_d"], f"(mean(x, na.rm = TRUE) - {_num(par['popmean'])}) / sd(x, na.rm = TRUE)"),
            *_shapiro(ctx, st.get("shapiro_p_sample"), "x")]


def _pairs(run: dict) -> str:
    c = run["columns"]
    return f"k <- na.omit(data.frame(a = {_d(c['before'])}, b = {_d(c['after'])})); x <- k$a - k$b"


def _paired_t(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st = res["statistics"]
    if "t" not in st:
        return None
    return [_pairs(run), f"tt <- t.test(k$a, k$b, paired = TRUE, alternative = \"{_side(res['parameters'])}\", conf.level = {st['ci_level']!r}); print(tt)",
            ctx.check("n", res["n"], "nrow(k)"), ctx.check("t", st["t"], "tt$statistic"), ctx.check("df", st["df"], "tt$parameter"),
            ctx.check_p("P", res["p_value"], "tt$p.value"), ctx.check(ctx.t["diff"], st["mean_diff"], "mean(x)"),
            *_ci(ctx, st, "tt$conf.int"), ctx.check("d_z", st["cohens_dz"], "mean(x) / sd(x)"),
            *_shapiro(ctx, st.get("shapiro_p_differences"), "x")]


def _signed_rank(run: dict, ctx: Ctx, data: str) -> Lines:
    """Уилкоксон по разностям x: суммы рангов, P тем же способом, что на сайте, псевдомедиана с ДИ."""
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "W" not in st:
        return None
    side = _side(par)
    lines = [data, "z <- signif(x[x != 0], 10); r <- rank(abs(z))", ctx.check("R+", st["r_plus"], "sum(r[z > 0])"),
             ctx.check("R−", st["r_minus"], "sum(r[z < 0])")]
    if par["p_method"] == "exact":
        lines += [f"# {ctx.t['rank_exact']}", SIGNED_R, ctx.check_p("P", res["p_value"], f"signed_p(x, \"{side}\")"),
                  "if (!anyDuplicated(abs(z)))  # wilcox.test", f"  {ctx.check_p('P (wilcox.test)', res['p_value'], f'wilcox.test(z, exact = TRUE, alternative = {_str(side)})$p.value')}"]
    else:
        lines.append(ctx.check_p("P", res["p_value"], f"wilcox.test(z, exact = FALSE, correct = FALSE, alternative = \"{side}\")$p.value"))
    exact = "TRUE" if par["hl_ci_method"] == "exact" else "FALSE"
    lines += [WALSH_R, f"hl <- walsh_ci(x, {1 - st['ci_level']!r}, exact = {exact})", ctx.check(ctx.t["hl"], st["hl_shift"], "hl[1]")]
    return lines + _ci(ctx, {"ci_lower": st["hl_ci_lower"], "ci_upper": st["hl_ci_upper"]}, "hl[2:3]", ctx.t["hl"])


def _wilcoxon(run: dict, ctx: Ctx) -> Lines:
    return _signed_rank(run, ctx, _pairs(run))


def _one_sample_wilcoxon(run: dict, ctx: Ctx) -> Lines:
    mu = _num(run["result"]["parameters"].get("popmean", 0))
    return _signed_rank(run, ctx, f"x <- na.omit({_d(run['columns']['value'])}) - {mu}")


def _mann_whitney(run: dict, ctx: Ctx) -> Lines:
    res, c = run["result"], run["columns"]
    st, par = res["statistics"], res["parameters"]
    if "U" not in st:
        return None
    side, ties = _side(par), "anyDuplicated(c(a, b)) > 0"
    lines = [f"k <- na.omit(data.frame(y = {_d(c['value'])}, g = {_d(c['group'])})); s <- split(k$y, droplevels(k$g)); a <- s[[1]]; b <- s[[2]]",
             ctx.check("U", st["U"], "sum(outer(a, b, \">\")) + sum(outer(a, b, \"==\")) / 2"),
             ctx.check(ctx.t["rank_sum"], st["rank_sum_a"], "sum(rank(c(a, b))[seq_along(a)])")]
    if par["p_method"] == "exact" and res["n"] <= 100:
        lines += [f"# {ctx.t['rank_exact']}", RANKSUM_R, ctx.check_p("P", res["p_value"], f"ranksum_p(a, b, \"{side}\")"),
                  f"if (!({ties}))  # wilcox.test", f"  {ctx.check_p('P (wilcox.test)', res['p_value'], f'wilcox.test(a, b, exact = TRUE, alternative = {_str(side)})$p.value')}"]
    else:
        exact = "TRUE" if par["p_method"] == "exact" else "FALSE"
        lines.append(ctx.check_p("P", res["p_value"], f"wilcox.test(a, b, exact = {exact}, alternative = \"{side}\")$p.value"))
    half = (1 - st["ci_level"]) / 2
    rank = (f"sum(pwilcox(0:(m * n), m, n) <= {half!r})" if par["hl_ci_method"] == "exact"
            else f"max(0, floor(m * n / 2 + qnorm({half!r}) * sqrt(m * n * (m + n + 1) / 12)))")
    lines += [f"m <- length(a); n <- length(b); w <- sort(outer(a, b, \"-\")); q <- min({rank}, (m * n + 1) %/% 2)",
              ctx.check(ctx.t["hl"], st["hl_shift"], "median(w)")]
    return lines + [ctx.check(f"{ctx.t['hl']}: {ctx.t[key]}", st[f"hl_{key}"], r) for key, r in
                    (("ci_lower", "w[q]"), ("ci_upper", "w[m * n + 1 - q]")) if st[f"hl_{key}"] is not None]


# --- Доли и частоты ---------------------------------------------------------------------------------


def _counted(run: dict, slots: dict[str, str]) -> str:
    """Таблица k: метки по слотам и вес строки (колонка частот или 1)."""
    c = run["columns"]
    cols = [f"{short} = {_d(c[slot])}" for slot, short in slots.items()]
    weight = _d(c["count"]) if c.get("count") else "1"
    return f"k <- na.omit(data.frame({', '.join(cols)}, w = {weight}))"


def _one_proportion(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "binomial_p" not in st:
        return None
    level, side = 1 - par["alpha"], _side(par)
    return [_counted(run, {"response": "r"}), f"x <- sum(k$w[k$r == {_str(par['success'])}]); n <- sum(k$w)", WILSON_R,
            ctx.check(ctx.t["successes"], st["successes"], "x"), ctx.check("n", st["n_total"], "n"),
            ctx.check(ctx.t["share"], st["proportion"], "x / n"),
            f"b <- binom.test(x, n, p = {_num(st['p0'])}, alternative = \"{side}\"); print(b)", ctx.check_p("P", res["p_value"], "b$p.value"),
            f"s <- suppressWarnings(prop.test(x, n, p = {_num(st['p0'])}, alternative = \"{side}\", correct = FALSE))",
            ctx.check("z²", None if st["z"] is None else st["z"] ** 2, "s$statistic"), ctx.check_p("P (z)", st["p_score"], "s$p.value"),
            f"w <- wilson(x, n, {par['alpha']!r}); e <- binom.test(x, n, conf.level = {level!r})$conf.int", *_ci(ctx, st, "w", ctx.t["wilson"]),
            *_ci(ctx, {"ci_lower": st["exact_ci_lower"], "ci_upper": st["exact_ci_upper"]}, "e", ctx.t["clopper"])]


def _two_proportions(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "z" not in st:
        return None
    side = _side(par)
    lines = [_counted(run, {"response": "r", "group": "g"}), f"g <- {_vec(par['groups'])}",
             f"x <- sapply(g, function(v) sum(k$w[k$g == v & k$r == {_str(par['success'])}])); n <- sapply(g, function(v) sum(k$w[k$g == v])); p <- x / n",
             "print(rbind(x, n, p))", WILSON_R, ctx.check(ctx.t["diff"], st["diff"], "p[2] - p[1]"),
             f"s <- suppressWarnings(prop.test(rev(x), rev(n), alternative = \"{side}\", correct = FALSE))", ctx.check("z²", None if st["z"] is None else st["z"] ** 2, "s$statistic"),
             ctx.check_p("P", res["p_value"], "s$p.value"), f"# {ctx.t['newcombe']}", f"w <- wilson(x, n, {par['alpha']!r}); h <- p[2] - p[1]",
             "ci <- c(h - sqrt((p[2] - w[2, 1])^2 + (w[1, 2] - p[1])^2), h + sqrt((w[2, 2] - p[2])^2 + (p[1] - w[1, 1])^2))", *_ci(ctx, st, "ci"),
             ctx.check_p(f"{ctx.t['fisher']}: P", st["fisher_p"], f"fisher.test(cbind(rev(x), rev(n - x)), alternative = \"{side}\")$p.value")]
    if "chi2_yates" in st:
        lines += ["y <- suppressWarnings(prop.test(x, n))", ctx.check(f"{ctx.t['yates']}: χ²", st["chi2_yates"], "y$statistic"),
                  ctx.check_p(f"{ctx.t['yates']}: P", st["p_yates"], "y$p.value")]
    return lines


def _mcnemar(run: dict, ctx: Ctx) -> Lines:
    res, c = run["result"], run["columns"]
    st, par = res["statistics"], res["parameters"]
    if "p_exact" not in st:
        return None
    s = _str(par["success"])
    lines = [f"k <- na.omit(data.frame(a = {_d(c['first'])}, b = {_d(c['second'])})); m <- table(factor(k$a == {s}, c(TRUE, FALSE)), factor(k$b == {s}, c(TRUE, FALSE))); print(m)",
             ctx.check("n", st["n_pairs"], "sum(m)"), ctx.check(ctx.t["change_10"], st["discordant_10"], "m[1, 2]"),
             ctx.check(ctx.t["change_01"], st["discordant_01"], "m[2, 1]")]
    if st["discordant_10"] + st["discordant_01"] > 0:
        lines += [ctx.check_p("P", res["p_value"], "binom.test(m[1, 2], m[1, 2] + m[2, 1])$p.value"),
                  "u <- mcnemar.test(m, correct = FALSE); v <- mcnemar.test(m, correct = TRUE)", ctx.check("χ²", st["chi2"], "u$statistic"),
                  ctx.check_p("χ²: P", st["p_chi2"], "u$p.value"), ctx.check(f"{ctx.t['corrected']}: χ²", st["chi2_corrected"], "v$statistic"),
                  ctx.check_p(f"{ctx.t['corrected']}: P", st["p_chi2_corrected"], "v$p.value")]
    return lines + ["h <- (m[2, 1] - m[1, 2]) / sum(m); se <- sqrt(m[1, 2] + m[2, 1] - (m[1, 2] - m[2, 1])^2 / sum(m)) / sum(m)",
                    ctx.check(ctx.t["diff"], st["diff"], "h"), f"ci <- h + c(-1, 1) * qnorm({1 - par['alpha'] / 2!r}) * se", *_ci(ctx, st, "ci")]


def _goodness(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, cells, alpha = res["statistics"], res["parameters"].get("cells"), res["parameters"]["alpha"]
    if not cells:
        return None
    names = [cell["category"] for cell in cells]
    lines = [_counted(run, {"response": "r"}), f"o <- sapply({_vec(names)}, function(v) sum(k$w[k$r == v])); p0 <- c({', '.join(_num(x['p_h0']) for x in cells)})",
             "x <- suppressWarnings(chisq.test(o, p = p0, rescale.p = TRUE)); print(x)", ctx.check("χ²", st["chi2"], "x$statistic"), ctx.check("df", st["df"], "x$parameter"),
             ctx.check_p("P", res["p_value"], "x$p.value"), ctx.check("G²", st["g2"], "2 * sum(ifelse(o > 0, o * log(o / x$expected), 0))"), WILSON_R,
             f"w <- wilson(o, sum(o), {alpha!r}); a <- setNames(w[, 1], names(o)); b <- setNames(w[, 2], names(o))"]
    for what, key, expr in ((ctx.t["observed"], "observed", "o"), (ctx.t["residual"], "adjusted_residual", "x$stdres"),
                            (ctx.t["ci_lower"], "ci_lower", "a"), (ctx.t["ci_upper"], "ci_upper", "b")):
        lines.append(f"check_all({ctx.k}, {_str(what + ': ')}, {_named({cell['category']: cell[key] for cell in cells})}, setNames({expr}, names(o)))")
    if "binomial_p" in st:
        lines.append(ctx.check_p("binom.test: P", st["binomial_p"], "binom.test(o[1], sum(o), p0[1])$p.value"))
    return lines


def _contingency(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, tab = res["statistics"], res["parameters"].get("table")
    if "chi2" not in st:
        return None
    lines = [_counted(run, {"factor_a": "a", "factor_b": "b"}),
             f"m <- unclass(xtabs(w ~ factor(a, {_vec(tab['rows'])}) + factor(b, {_vec(tab['columns'])}), data = k)); print(m)",
             f"x <- suppressWarnings(chisq.test(m, correct = {'TRUE' if st['yates'] else 'FALSE'})); print(x)", ctx.check("χ²", st["chi2"], "x$statistic"),
             ctx.check("df", st["df"], "x$parameter"), ctx.check_p("P", res["p_value"], "x$p.value"),
             ctx.check("G²", st["g2"], "2 * sum(ifelse(m > 0, m * log(m / x$expected), 0))"),
             ctx.check("V", st["cramers_v"], "sqrt(suppressWarnings(chisq.test(m, correct = FALSE))$statistic / (sum(m) * (min(dim(m)) - 1)))")]
    cells = res["parameters"]["cells"]
    adjusted = {f"{cell['row']} × {cell['column']}": cell["adjusted_residual"] for cell in cells}
    lines.append(f"check_all({ctx.k}, {_str(ctx.t['residual'] + ': ')}, {_named(adjusted)}, setNames(as.vector(t(x$stdres)), {_vec(list(adjusted))}))")
    return lines + (_two_by_two(run, st, ctx) if "fisher_p" in st else [])


def _two_by_two(run: dict, st: dict, ctx: Ctx) -> list[str]:
    z = f"qnorm({1 - run['result']['parameters']['alpha'] / 2!r})"
    return [ctx.check_p(f"{ctx.t['fisher']}: P", st["fisher_p"], "fisher.test(m)$p.value"),
            f"# {ctx.t['ratios']}", "h <- if (any(m == 0)) m + 0.5 else m; or <- h[1, 1] * h[2, 2] / (h[1, 2] * h[2, 1]); s <- sqrt(sum(1 / h))",
            f"p <- h[, 1] / rowSums(h); q <- sqrt(sum(1 / h[, 1] - 1 / rowSums(h)))",
            ctx.check(f"OR: {ctx.t['ci_lower']}", st["or_ci_lower"], f"or * exp(-{z} * s)"), ctx.check(f"OR: {ctx.t['ci_upper']}", st["or_ci_upper"], f"or * exp({z} * s)"),
            ctx.check("RR", st["risk_ratio"], "p[1] / p[2]"), ctx.check(f"RR: {ctx.t['ci_lower']}", st["rr_ci_lower"], f"p[1] / p[2] * exp(-{z} * q)"),
            ctx.check(f"RR: {ctx.t['ci_upper']}", st["rr_ci_upper"], f"p[1] / p[2] * exp({z} * q)")]


def _frequency(run: dict, ctx: Ctx) -> Lines:
    par, rows = run["result"]["parameters"], run["result"]["parameters"].get("table")
    if not rows:
        return None
    names = [row["class"] for row in rows]
    lines = [_counted(run, {"response": "r"}), WILSON_R]
    if par["kind"] == "categorical":
        lines.append(f"f <- sapply({_vec(names)}, function(v) sum(k$w[k$r == v]))")
    else:
        edges = ", ".join(_num(x) for x in [*(row["real_lower"] for row in rows), rows[-1]["real_upper"]])
        lines += [f"i <- findInterval(k$r, c({edges}))  # {ctx.t['real_limits']}", f"f <- sapply(seq_len({len(rows)}), function(j) sum(k$w[i == j])); names(f) <- {_vec(names)}"]
    lines.append(f"w <- wilson(f, sum(f), {par['alpha']!r}); print(cbind(f, \"%\" = 100 * f / sum(f)))")
    parts = [("f", "f", "f"), (ctx.t["ci_lower"], "ci_lower", "w[, 1]"), (ctx.t["ci_upper"], "ci_upper", "w[, 2]")]
    if par["ordered"]:
        parts.append((ctx.t["cumulative"], "cumulative_percent", "100 * cumsum(f) / sum(f)"))
    return lines + [f"check_all({ctx.k}, {_str(what + ': ')}, {_named({row['class']: row[key] for row in rows})}, setNames({expr}, names(f)))" for what, key, expr in parts]


# --- Корреляции ---------------------------------------------------------------------------------------


def _xy(run: dict) -> str:
    c = run["columns"]
    return f"k <- na.omit(data.frame(x = {_d(c['x'])}, y = {_d(c['y'])})); n <- nrow(k)"


def _pearson(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "t" not in st:
        return None
    lines = [_xy(run), f"ct <- cor.test(k$x, k$y, alternative = \"{_side(par)}\", conf.level = {par['ci_level']!r}); print(ct)", ctx.check("n", res["n"], "n"),
             ctx.check("r", st["r"], "ct$estimate"), ctx.check("t", st["t"], "ct$statistic"), ctx.check("df", st["df"], "ct$parameter"),
             ctx.check_p("P", res["p_value"], "ct$p.value")]
    if res["n"] > 3:
        lines += _ci(ctx, res["estimates"][0], "ct$conf.int")
    return lines + _shapiro(ctx, st.get("shapiro_p_x"), "k$x", ", x") + _shapiro(ctx, st.get("shapiro_p_y"), "k$y", ", y")


def _spearman(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "rho" not in st:
        return None
    side, tail = _side(par), {"greater": "s >= o", "less": "s <= o"}.get(par["alternative"], "abs(s) >= abs(o)")
    lines = [_xy(run), "rx <- rank(k$x); ry <- rank(k$y); rho <- cor(k$x, k$y, method = \"spearman\")", ctx.check("n", res["n"], "n"),
             ctx.check("ρ", st["rho"], "rho"), ctx.check("ΣD²", st["sum_d_squared"], "sum((rx - ry)^2)")]
    if par.get("p_method") == "exact":
        lines += [f"# {ctx.t['spearman_exact']}", "perms <- matrix(1, 1, 1); for (m in 2:n) perms <- do.call(rbind, lapply(0:(m - 1), function(p) cbind(perms[, seq_len(p), drop = FALSE], m, perms[, seq_len(m - 1 - p) + p, drop = FALSE])))",
                  "u <- 2 * rx - n - 1; v <- 2 * ry - n - 1; o <- round(sum(u * v)); s <- round(as.vector(matrix(v[perms], ncol = n) %*% u))",
                  ctx.check_p("P", res["p_value"], f"mean({tail})")]
    else:
        lines.append(ctx.check_p("P", res["p_value"], f"suppressWarnings(cor.test(k$x, k$y, method = \"spearman\", exact = FALSE, alternative = \"{side}\"))$p.value"))
    if st.get("ci_lower") is not None:
        lines += [f"ci <- tanh(atanh(rho) + c(-1, 1) * qnorm({0.5 + par['ci_level'] / 2!r}) * sqrt(1.06 / (n - 3)))", *_ci(ctx, st, "ci")]
    return lines


# --- Несколько групп и повторные измерения -------------------------------------------------------------


def _bartlett(run: dict, ctx: Ctx) -> Lines:
    res, c = run["result"], run["columns"]
    st = res["statistics"]
    if "chi2" not in st:
        return None
    variances = res["parameters"]["group_variances"]
    return [f"k <- droplevels(na.omit(data.frame(y = {_d(c['value'])}, g = {_d(c['group'])}))); b <- bartlett.test(y ~ g, data = k); print(b)",
            ctx.check("χ²", st["chi2"], "b$statistic"), ctx.check("df", st["df"], "b$parameter"), ctx.check_p("P", res["p_value"], "b$p.value"),
            ctx.check("s²", st["pooled_variance"], "sigma(lm(y ~ g, data = k))^2"),
            f"check_all({ctx.k}, \"s²: \", {_named(variances)}, tapply(k$y, k$g, var))"]


def _wide(run: dict) -> str:
    """Матрица объекты × условия (порядок условий — как на сайте); неполные объекты убраны."""
    c, labels = run["columns"], run["result"]["parameters"]["labels"]
    return (f"w <- tapply({_d(c['value'])}, list({_d(c['subject'])}, {_d(c['condition'])}), mean)[, {_vec(labels)}, drop = FALSE]\n"
            "w <- w[complete.cases(w), , drop = FALSE]; n <- nrow(w); k <- ncol(w)")


def _pair_index(row: dict) -> str:
    return f"w[, {_str(row['group2'])}] - w[, {_str(row['group1'])}]"


def _rm_anova(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "F" not in st:
        return None
    lines = [_wide(run), ctx.check(ctx.t["subjects"], st["n_subjects"], "n"), "l <- data.frame(y = as.vector(w), cond = factor(rep(seq_len(k), each = n)), subj = factor(rep(seq_len(n), k)))",
             "tab <- anova(lm(y ~ subj + cond, data = l)); print(tab)", ctx.check("F", st["F"], "tab$`F value`[2]"), ctx.check_p("P", res["p_value"], "tab$`Pr(>F)`[2]"),
             ctx.check("SS", st["ss_between"], "tab$`Sum Sq`[2]"), ctx.check(ctx.t["ss_subject"], st["ss_subject"], "tab$`Sum Sq`[1]"),
             ctx.check(ctx.t["ms_error"], st["ms_error"], "tab$`Mean Sq`[3]")]
    if st["n_conditions"] > 2:
        lines += _sphericity(st, ctx)
    lines += ["tk <- function(a, b) ptukey(abs(mean(w[, b]) - mean(w[, a])) / sqrt(tab$`Mean Sq`[3] / n), k, (k - 1) * (n - 1), lower.tail = FALSE)"]
    for row in par["comparisons"]:
        lines.append(ctx.check_p(f"{row['group1']}–{row['group2']}: P (Tukey)", row["p_adj"], f"tk({_str(row['group1'])}, {_str(row['group2'])})", tol=1e-4, note=ctx.t["ptukey"]))
    return lines + _paired_rows(par, ctx)


def _sphericity(st: dict, ctx: Ctx) -> list[str]:
    """ε по собственным числам ковариации контрастов; Маучли и P с поправкой ГГ — функциями R."""
    lines = ["C <- contr.helmert(k); C <- t(C) / sqrt(colSums(C^2)); M <- C %*% cov(w) %*% t(C); gg <- sum(diag(M))^2 / ((k - 1) * sum(M^2))",
             "hf <- min(1, (n * (k - 1) * gg - 2) / ((k - 1) * (n - 1 - (k - 1) * gg)))", ctx.check("ε (GG)", st["epsilon_gg"], "gg")]
    if st["n_subjects"] - 1 > (st["n_conditions"] - 1) * st["epsilon_gg"] + 1e-9:
        lines += [ctx.check("ε (HF)", st["epsilon_hf"], "hf"),
                  ctx.check_p("P (HF)", st["p_hf"], "pf(tab$`F value`[2], hf * (k - 1), hf * (k - 1) * (n - 1), lower.tail = FALSE)")]
    lines.append(ctx.check_p("P (GG)", st["p_gg"], "pf(tab$`F value`[2], gg * (k - 1), gg * (k - 1) * (n - 1), lower.tail = FALSE)"))
    if st.get("mauchly_w") is not None:
        lines += ["ml <- lm(w ~ 1); mt <- mauchly.test(ml, X = ~1); print(mt)", ctx.check("W (Mauchly)", st["mauchly_w"], "mt$statistic"),
                  ctx.check_p("P (Mauchly)", st["mauchly_p"], "mt$p.value")]
    return lines


def _paired_rows(par: dict, ctx: Ctx) -> list[str]:
    rows = par["paired_comparisons"]
    level = 1 - par["alpha"] / len(rows)
    lines = [f"pt <- list({', '.join(f't.test({_pair_index(row)}, conf.level = {level!r})' for row in rows)})", "ph <- p.adjust(sapply(pt, function(z) z$p.value), \"holm\")"]
    for i, row in enumerate(rows, start=1):
        pair = f"{row['group1']}–{row['group2']}"
        lines += [ctx.check(f"{pair}: {ctx.t['diff']}", row["mean_diff"], f"pt[[{i}]]$estimate"), *_ci(ctx, row, f"pt[[{i}]]$conf.int", pair),
                  ctx.check_p(f"{pair}: P (Holm)", row["p_adj"], f"ph[{i}]")]
    return lines


def _friedman(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "chi2" not in st:
        return None
    rows = par["comparisons"]
    lines = [_wide(run), ctx.check(ctx.t["subjects"], st["n_subjects"], "n"), "fr <- friedman.test(w); print(fr)", ctx.check("χ²", st["chi2"], "fr$statistic"),
             ctx.check_p("P", res["p_value"], "fr$p.value"), ctx.check("W", st["kendalls_w"], "fr$statistic / (n * (k - 1))"),
             f"check_all({ctx.k}, {_str(ctx.t['rank_sum'] + ': ')}, {_named({r['level']: r['rank_sum'] for r in par['ranks']})}, colSums(t(apply(w, 1, rank))))"]
    if st.get("p_iman_davenport") is not None:
        lines += ["f <- (n - 1) * fr$statistic / (n * (k - 1) - fr$statistic)", ctx.check("F (Iman–Davenport)", st["F_iman_davenport"], "f"),
                  ctx.check_p("F: P", st["p_iman_davenport"], "pf(f, k - 1, (k - 1) * (n - 1), lower.tail = FALSE)")]
    lines += [f"# {ctx.t['rank_exact']}", SIGNED_R, WALSH_R, f"x <- list({', '.join(_pair_index(row) for row in rows)})",
              "p <- sapply(x, signed_p)" if st["n_subjects"] <= 200 else "p <- sapply(x, function(z) wilcox.test(signif(z[z != 0], 10), exact = FALSE, correct = FALSE)$p.value)",
              "ph <- p.adjust(p, \"holm\")"]
    for i, row in enumerate(rows, start=1):
        pair, exact = f"{row['group1']}–{row['group2']}", "TRUE" if row["ci_method"] == "exact" else "FALSE"
        lines += [f"hl <- walsh_ci(x[[{i}]], {par['alpha'] / len(rows)!r}, exact = {exact})", ctx.check_p(f"{pair}: P (Holm)", row["p_adj"], f"ph[{i}]"),
                  ctx.check(f"{pair}: {ctx.t['hl']}", row["hl_shift"], "hl[1]"), *_ci(ctx, row, "hl[2:3]", pair)]
    return lines


BASIC: dict[str, Callable[[dict, Ctx], Lines]] = {
    "describe_all": _describe_all, "describe_by_group": _describe_by_group, "mean_ci": _mean_ci,
    "normality_test": _normality, "one_sample_t": _one_sample_t, "paired_t": _paired_t, "wilcoxon": _wilcoxon,
    "one_sample_wilcoxon": _one_sample_wilcoxon, "mann_whitney": _mann_whitney, "one_proportion": _one_proportion,
    "two_proportions": _two_proportions, "mcnemar_test": _mcnemar, "chi2_goodness_of_fit": _goodness,
    "contingency_test": _contingency, "frequency_table": _frequency, "pearson_correlation": _pearson,
    "spearman_correlation": _spearman, "bartlett_test": _bartlett, "rm_anova": _rm_anova, "friedman": _friedman,
}
