"""R-шаблоны смешанной модели (гл. 16), кривых в блоках (гл. 17) и опытов в разных средах (GGE, AMMI).

REML — своя запись на базовом R (Fisher scoring): как на сайте, компонента может быть отрицательной, чего
lme4 не умеет; при положительных компонентах те же числа сверяются и с lme4::lmer. Нелинейные кривые —
nls(algorithm = "plinear"): линейные параметры (блоки, группы, β) он находит сам. Биплоты — svd().
"""

from __future__ import annotations

from collections.abc import Callable

from core.export_r_base import Ctx, _d, _num, _rescaled, _str, _vec, _vector
from core.export_r_design import DESIGN_R, LEVELS_R, SHORT, Plan, Term, factor_columns, frame_lines, near, z_of
from core.stats.ancova import _marginal
from core.stats.mixed import fixed_terms

Lines = list[str] | None
_FIXED = {"A": "factor_a", "B": "factor_b", "C": "factor_c"}
_STRATA = {"s1": "stratum_1", "s2": "stratum_2", "s3": "stratum_3"}

REML_R = """inv_sc <- function(A) { s <- 1 / sqrt(diag(A)); s * t(s * solve(s * t(s * A))) }  # solve() в исходных единицах 1e-9 счёл бы матрицу вырожденной
reml <- function(y, X, S) {  # V = Σ θ_k S_k; шаг Фишера по REML, θ_k < 0 допустима, пока V положительно определена
  inv <- function(th) { R <- tryCatch(chol(Reduce(`+`, Map(`*`, th, S))), error = function(e) NULL); if (is.null(R)) NULL else chol2inv(R) }
  th <- rep(mean((y - mean(y))^2) / length(S), length(S)); m <- seq_along(S)
  state <- function(th) { Vi <- inv(th); F <- inv_sc(crossprod(X, Vi %*% X)); W <- Vi %*% X; list(Vi = Vi, F = F, P = Vi - W %*% F %*% t(W)) }
  for (step in 1:200) {
    s <- state(th); py <- c(s$P %*% y); PS <- lapply(S, function(v) s$P %*% v)
    g <- sapply(m, function(k) (sum(py * (S[[k]] %*% py)) - sum(diag(PS[[k]]))) / 2); I <- outer(m, m, Vectorize(function(a, b) sum(PS[[a]] * t(PS[[b]])) / 2))
    d <- solve(I, g); while (th[length(th)] + d[length(d)] <= 0 || is.null(inv(th + d))) d <- d / 2
    th <- th + d; if (max(abs(d)) < 1e-11 * max(var(y), abs(th))) break
  }
  s <- state(th); py <- c(s$P %*% y); q <- lapply(S, function(v) c(v %*% py))
  AI <- outer(m, m, Vectorize(function(a, b) c(q[[a]] %*% s$P %*% q[[b]]) / 2))  # средняя информация — SE компонент, как в GenStat
  c(s, list(theta = th, AI = AI, X = X, b = setNames(c(s$F %*% crossprod(X, s$Vi %*% y)), colnames(X)), py = py))
}
gls <- function(fit, y, X) { F <- inv_sc(crossprod(X, fit$Vi %*% X)); fit$X <- X; fit$F <- F; fit$b <- setNames(c(F %*% crossprod(X, fit$Vi %*% y)), colnames(X)); fit }
wald <- function(fit, S, j) {  # F = W/q и df знаменателя по Кенварду–Роджеру (1997)
  if (!length(j)) return(c(F = NA, ddf = NA, p = NA))
  b <- fit$b[j]; q <- length(j); f <- c(b %*% solve(fit$F[j, j], b)) / q; W <- solve(fit$AI); r <- seq_along(S)
  M <- lapply(S, function(v) { h <- fit$Vi %*% fit$X; -fit$F[, j, drop = FALSE] %*% solve(fit$F[j, j]) %*% fit$F[j, , drop = FALSE] %*% crossprod(h, v %*% h) })
  A1 <- sum(outer(r, r, Vectorize(function(a, b) W[a, b] * sum(diag(M[[a]])) * sum(diag(M[[b]]))))); A2 <- sum(outer(r, r, Vectorize(function(a, b) W[a, b] * sum(M[[a]] * t(M[[b]])))))
  B <- (A1 + 6 * A2) / (2 * q); g <- ((q + 1) * A1 - (q + 4) * A2) / ((q + 2) * A2); d <- 3 * q + 2 * (1 - g); k <- c(g, q - g, q + 2 - g) / d
  E <- 1 / (1 - A2 / q); v <- 2 / q * (1 + k[1] * B) / ((1 - k[2] * B)^2 * (1 - k[3] * B)); df <- 4 + (q + 2) / (q * v / (2 * E^2) - 1)
  c(F = f, ddf = df, p = pf(f, q, df, lower.tail = FALSE))
}"""
PAIR_R = """tukey_pair <- function(fit, S, d, k) {  # P Тьюки–Крамера для разности d'b: SED и df Кенварда–Роджера своей пары
  Fd <- c(fit$F %*% d); v <- sum(d * Fd); h <- fit$Vi %*% fit$X
  g <- sapply(S, function(s) { u <- c(h %*% Fd); -sum(u * (s %*% u)) / v }); a <- c(g %*% solve(fit$AI) %*% g)
  B <- 7 * a / 2; x <- (2 * a - 5 * a) / (3 * a); m <- 3 + 2 * (1 - x); w <- c(x, 1 - x, 3 - x) / m
  r <- 2 * (1 + w[1] * B) / ((1 - w[2] * B)^2 * (1 - w[3] * B)) * (1 - a)^2 / 2; df <- 4 + 3 / (r - 1); t <- sum(d * fit$b) / sqrt(v)
  c(ddf = df, p = ptukey(abs(t) * sqrt(2), k, df, lower.tail = FALSE))
}"""


# --- Смешанная модель --------------------------------------------------------------------------------------


def _mixed(run: dict, ctx: Ctx) -> Lines:
    res, c = run["result"], run["columns"]
    st, par = res["statistics"], res["parameters"]
    if "variance_components" not in par:
        return None
    plan = Plan(ctx, par["column_names"], {k: c[s] for k, s in _FIXED.items() if c.get(s)})
    every = fixed_terms((["cov"] if c.get("covariate") else []) + list(plan.columns))
    terms = plan.by_label(every, par["selected_terms"]) if "selected_terms" in par else every
    strata = [k for k, s in _STRATA.items() if c.get(s)] + (["cell"] if (run.get("params") or {}).get("cell_unit") == "yes" else [])
    comps = [{**r, "se": max(abs(r["se"]), 1e-300)} for r in par["variance_components"]]
    lines = [_mixed_frame(run, plan, strata), f"# {ctx.t['reml']}", DESIGN_R, REML_R, _strata_r(strata), f"rhs <- {plan.rhs(terms)}; X <- design(rhs, k); fit <- reml(k$y, X, S)",
             f"nm <- {_vec([r['term'] for r in comps])}", _vector(ctx, "σ²", {r["term"]: r["estimate"] for r in comps}, "setNames(fit$theta, nm)", near(comps, 1e-5)), _vector(ctx, "σ², SE", {r["term"]: r["se"] for r in comps}, "setNames(sqrt(abs(diag(solve(fit$AI)))), nm)", 1e-4),
             "b <- fit$b; V <- fit$F", *plan.coefs(terms, par["fixed_effects"], rel=1e-6), *_wald_rows(plan, terms, par)]
    for i, step in enumerate(par.get("selection_steps") or [], start=1):
        now = plan.by_label(every, step["terms"])
        if tests := step["tests"]:
            at = [now.index(plan.by_label(every, [r["term"]])[0]) + 1 for r in tests]
            lines += [f"h <- design({plan.rhs(now)}, k); f <- reml(k$y, h, S); w <- sapply(c({', '.join(map(str, at))}), function(i) wald(f, S, which(attr(h, \"assign\") == i)))",
                      _vector(ctx, f"{ctx.t['step']} {i}, P", {r["term"]: r["p"] for r in tests}, f"setNames(w[\"p\", ], {_vec([r['term'] for r in tests])})", 1e-4, p=True)]
    lines += [*_mixed_means(plan, terms, par, st), "base <- reml(k$y, X[, 1, drop = FALSE], S)", ctx.check(ctx.t["accounted"], st["variance_accounted_pct"], "100 * (1 - sum(fit$theta) / sum(base$theta))", _abs(st["variance_accounted_pct"], 1e-4))]
    return lines + _blups(ctx, par, strata) + _by_lme4(ctx, par, plan, terms, strata)


def _abs(value: float, eps: float) -> float:
    """Относительный допуск, равный абсолютной точности eps."""
    return float(f"{min(1.0, max(1e-6, eps / max(abs(value), 1e-300))):.2g}")


def _mixed_frame(run: dict, plan: Plan, strata: list[str]) -> str:
    c, given = run["columns"], run.get("params") or {}
    pieces = {"y": _rescaled(_d(c["value"]), given.get("transform_kind") or "none", float(given.get("offset") or 0))}
    if c.get("covariate"):
        pieces["x"] = _rescaled(_d(c["covariate"]), given.get("covariate_transform") or "none")
    cell = f"; k$cell <- interaction({', '.join('k$' + SHORT[f] for f in plan.columns)}, drop = TRUE, sep = \".\")" if "cell" in strata else ""
    return frame_lines(pieces | factor_columns(plan, list(plan.columns)) | {k: _d(c[_STRATA[k]]) for k in strata if k in _STRATA}) + cell


def _nested(strata: list[str]) -> list[str]:
    return [":".join(strata[:i + 1]) for i in range(len(strata))]


def _strata_r(strata: list[str]) -> str:
    cells = ", ".join(f"interaction({', '.join('k$' + s for s in strata[:i + 1])}, drop = TRUE, sep = \".\")" for i in range(len(strata)))
    return f"U <- list({cells}); Z <- lapply(U, function(u) model.matrix(~ 0 + u)); S <- c(lapply(Z, tcrossprod), list(diag(nrow(k))))"


def _wald_rows(plan: Plan, terms: list[Term], par: dict) -> list[str]:
    """Последовательные тесты — при компонентах полной модели, маргинальные — в полной модели."""
    ctx = plan.ctx
    lines = [f"w <- sapply(seq_len({len(terms)}), function(i) {{ j <- attr(X, \"assign\") <= i; h <- gls(fit, k$y, X[, j, drop = FALSE]); wald(h, S, which(attr(X, \"assign\")[j] == i)) }}); nm <- {_vec(['+ ' + plan.label(t) for t in terms])}", *_test_rows(ctx, par["incremental"])] if par["incremental"] else []
    drop = [t for t in terms if not _marginal(t, terms)]
    at = ", ".join(str(terms.index(t) + 1) for t in drop)
    if par["marginal"]:
        lines += [f"w <- sapply(c({at}), function(i) wald(fit, S, which(attr(X, \"assign\") == i))); nm <- {_vec(['- ' + plan.label(t) for t in drop])}", *_test_rows(ctx, par["marginal"])]
    return lines


def _test_rows(ctx: Ctx, rows: list[dict]) -> list[str]:
    finite = {r["term"]: r["ddf"] for r in rows if r["ddf"] < 1e6}
    return [_vector(ctx, "F", {r["term"]: r["F"] for r in rows}, "setNames(w[\"F\", ], nm)", 1e-5), _vector(ctx, "ddf", finite, "setNames(w[\"ddf\", ], nm)", 1e-4), _vector(ctx, "P", {r["term"]: r["p"] for r in rows if r["term"] in finite}, "setNames(w[\"p\", ], nm)", 1e-3, p=True)]


def _mixed_means(plan: Plan, terms: list[Term], par: dict, st: dict) -> list[str]:
    ctx, used = plan.ctx, [k for k in plan.columns if any(k in t for t in terms)]
    if not used or not par["predictions"]:
        return []
    lines = [LEVELS_R, f"G <- {plan.grid(used, 'mean(k$x)' if any('cov' in t for t in terms) else '')}"]
    sets = [(tuple(used), par["predictions"], "cell")] + ([((k,), m["means"], "level") for k, m in zip(used, par["factor_means"])] if len(used) > 1 else [])
    for keys, rows, name in sets:
        rows = [{**r, "term": r[name]} for r in rows]
        lines += [f"L <- levels_at(rhs, G, {z_of(keys)}, b, V)", _vector(ctx, ctx.t["adj_mean"], {r["term"]: r["mean"] for r in rows}, "setNames(L$eta, rownames(L))"), _vector(ctx, f"{ctx.t['adj_mean']}, SE", {r["term"]: r["se"] for r in rows}, "setNames(L$se, rownames(L))", 1e-5)]
    if "sed_min" in st:
        lines += [f"M <- average(model.matrix(terms(rhs, keep.order = TRUE), G)[, names(b), drop = FALSE], {z_of(tuple(used))}); j <- combn(nrow(M), 2); D <- M[j[1, ], , drop = FALSE] - M[j[2, ], , drop = FALSE]; sed <- sqrt(rowSums((D %*% V) * D))",
                  ctx.check("SED min", st["sed_min"], "min(sed)", 1e-5), ctx.check("SED max", st["sed_max"], "max(sed)", 1e-5)]
    if par.get("comparisons") and len(used) == 1:
        rows = [{**r, "term": f"{r['group2']} − {r['group1']}"} for r in par["comparisons"]]
        lines += [PAIR_R, "w <- apply(D, 1, function(d) tukey_pair(fit, S, d, nrow(M))); nm <- c(paste(rownames(M)[j[2, ]], \"−\", rownames(M)[j[1, ]]), paste(rownames(M)[j[1, ]], \"−\", rownames(M)[j[2, ]]))",
                  _vector(ctx, f"ddf, {ctx.t['tukey_pairs']}", {r["term"]: r["df"] for r in rows}, "setNames(rep(w[\"ddf\", ], 2), nm)", 1e-4),
                  _vector(ctx, f"P, {ctx.t['tukey_pairs']}", {r["term"]: r["p_adjusted"] for r in rows}, "setNames(rep(w[\"p\", ], 2), nm)", 1e-3, p=True)]
    return lines


def _blups(ctx: Ctx, par: dict, strata: list[str]) -> list[str]:
    """eBLUP уровней и ошибка предсказания: первые 12 уровней каждого члена."""
    lines, table = [], par.get("blup_table") or []
    for i, comp in enumerate(par["variance_components"][:len(strata)], start=1):
        rows = [{**r, "term": r["level"], "se": max(r["se"], 1e-300)} for r in table if r["term"] == comp["term"]][:12]
        if rows:
            lines += [f"u <- fit$theta[{i}] * crossprod(Z[[{i}]], fit$py); s <- sqrt(pmax(fit$theta[{i}] - fit$theta[{i}]^2 * colSums(Z[[{i}]] * (fit$P %*% Z[[{i}]])), 0)); nm <- levels(U[[{i}]])",
                      _vector(ctx, f"BLUP, {comp['term']}", {r["term"]: r["blup"] for r in rows}, "setNames(c(u), nm)", {r["term"]: _abs(r["blup"], 1e-5 * max(abs(x["blup"]) for x in rows)) for r in rows})]
            if comp["estimate"] > 0:
                lines.append(_vector(ctx, f"BLUP, SE, {comp['term']}", {r["term"]: r["se"] for r in rows}, "setNames(s, nm)", 1e-4))
    return lines


def _by_lme4(ctx: Ctx, par: dict, plan: Plan, terms: list[Term], strata: list[str]) -> list[str]:
    """Те же компоненты и эффекты у lme4 — если все компоненты положительны (отрицательных lme4 не даёт)."""
    comps, total = par["variance_components"], sum(abs(r["estimate"]) for r in par["variance_components"])
    if min(r["estimate"] for r in comps) < 1e-3 * total:
        return [f"# {ctx.t['no_lme4']}"]
    if not 1e-8 < total < 1e8:
        return [f"# {ctx.t['lme4_units']}"]
    ctx.packages.add("lme4")
    groups = _nested(strata)
    known = plan.coef_names(terms)
    rows = par["fixed_effects"]
    return [f"m <- lme4::lmer(y {plan.rhs(terms)} + {' + '.join(f'(1 | {g})' for g in groups)}, data = k, REML = TRUE, control = lme4::lmerControl(optimizer = \"bobyqa\", optCtrl = list(rhoend = 1e-10))); print(summary(m))",
            f"v <- c(sapply({_vec(groups)}, function(i) lme4::VarCorr(m)[[i]][1, 1]), sigma(m)^2)", _vector(ctx, "lme4, σ²", {r["term"]: r["estimate"] for r in comps}, f"setNames(v, {_vec([r['term'] for r in comps])})", {r["term"]: _abs(r["estimate"], 1e-3 * r["estimate"]) for r in comps}),
            _vector(ctx, "lme4", {r["term"]: r["estimate"] for r in rows}, f"setNames(lme4::fixef(m)[{_vec([known[r['term']] for r in rows])}], {_vec([r['term'] for r in rows])})", near(rows, 1e-3))]


# --- Кривые в блоках --------------------------------------------------------------------------------------------


def _curve_columns(run: dict) -> tuple[str, bool, bool]:
    """Таблица k (отклик, x, блок, группа); есть ли блок и группа."""
    c, given = run["columns"], run.get("params") or {}
    pieces = {"y": _rescaled(_d(c["value"]), given.get("transform_kind") or "none", float(given.get("offset") or 0)), "x": _d(c["x"])}
    pieces |= {short: _d(c[slot]) for short, slot in (("blk", "block"), ("g", "group")) if c.get(slot)}
    return frame_lines(pieces), "blk" in pieces, "g" in pieces


_FACX_R = "k$fx <- factor(sprintf(\"%g\", k$x), levels = unique(sprintf(\"%g\", sort(k$x))))"


def _curve_blocks(run: dict, ctx: Ctx) -> Lines:
    res, given = run["result"], run.get("params") or {}
    st, par = res["statistics"], res["parameters"]
    if "sequential" not in par:
        return None
    frame, has_block, has_group = _curve_columns(run)
    names, q = par["column_names"], int(par["degree"])
    if par["curve"] == "polynomial":
        x0 = "(v - mean(k$x))"
        ws = [(f"w{i}", names["x"] + ("" if i == 1 else f"^{i}"), x0 if i == 1 else f"{x0}^{i}") for i in range(1, q + 1)]
    else:
        kind = given.get("x_transform_kind") or "log10"
        ws = [("w1", f"{kind}({names['x']})", _rescaled("v", kind, float(given.get("x_offset") or 0)))]
    code = {names["block"]: "blk", names["group"]: "g", names["facx"]: "fx", f"{names['facx']}.{names['group']}": "fx:g"}
    code |= {label: w for w, label, _ in ws} | {f"{label}.{names['group']}": f"{w}:g" for w, label, _ in ws}
    seq, final = [r["term"][2:] for r in par["sequential"] if r["term"].startswith("+ ")], par["model_terms"]
    model = lambda labels: "~ " + " + ".join(code[t] for t in labels)  # noqa: E731
    kept = [r for r in par["sequential"] if r["df"] and r["term"] != "Total"]
    tested = [r for r in kept if r.get("p") is not None]
    lines = [frame, _FACX_R, f"curve <- function(v) data.frame({', '.join(f'{w} = {expr}' for w, _, expr in ws)}); k <- cbind(k, curve(k$x))", f"tab <- anova(lm(terms(y {model(seq)}, keep.order = TRUE), data = k)); print(tab); nm <- {_vec([r['term'] for r in kept])}",
             _vector(ctx, "SS", {r["term"]: r["ss"] for r in kept}, "setNames(tab$`Sum Sq`, nm)"), _vector(ctx, "F", {r["term"]: r["F"] for r in tested}, "setNames(tab$`F value`, nm)"), _vector(ctx, "P", {r["term"]: r["p"] for r in tested}, "setNames(tab$`Pr(>F)`, nm)", p=True),
             f"rhs <- {model(final)}; fit <- lm(terms(y {model(final)}, keep.order = TRUE), data = k); print(summary(fit)); b <- coef(fit); V <- vcov(fit); q <- qt({1 - par['alpha'] / 2!r}, df.residual(fit))"]
    rows = par["parameter_tests"]
    lines += [f"cf <- summary(fit)$coefficients; nm <- {_vec([r['term'] for r in rows])}", *[_vector(ctx, what, {r["term"]: r[key] for r in rows}, expr, 1e-6 if key in ("se", "p") else near(rows, 1e-6, key), p=what == "P") for what, key, expr in
              (("", "estimate", "setNames(unname(cf[, 1]), nm)"), ("SE", "se", "setNames(unname(cf[, 2]), nm)"), ("P", "p", "setNames(unname(cf[, 4]), nm)"), (ctx.t["ci_lower"], "ci_lower", "setNames(unname(cf[, 1] - q * cf[, 2]), nm)"))]]
    return lines + _curve_points(ctx, par, has_block, any("g" in code[t].split(":") for t in final))


def _picked(par: dict, points: tuple[int, ...] = (0, 50, 100)) -> list[dict]:
    """Предсказания пользователя и точки нарисованных кривых каждой группы (без повторов подписи)."""
    rows = [dict(r) for r in par.get("predictions") or []]
    for c in par["curves"]:
        rows += [{"x": c["x"][i], "group": c["group"], "fitted": c["fitted"][i], "mean_lower": c["lower"][i], "mean_upper": c["upper"][i]} for i in points]
    out: dict[str, dict] = {}
    for r in rows:
        out.setdefault((f"{r['group']}, " if r["group"] is not None else "") + f"x = {r['x']:.4g}", r)
    return [{**r, "term": k} for k, r in out.items()]


def _curve_points(ctx: Ctx, par: dict, has_block: bool, by_group: bool) -> list[str]:
    """Кривая среднего блока: строки сетки x × блок, усреднённые по блокам."""
    rows = _picked(par)
    cells = ("expand.grid(i = seq_along(xs), blk = levels(k$blk))" if has_block else "data.frame(i = seq_along(xs))")
    group = f"; G$g <- factor({_vec([str(r['group']) for r in rows])}[G$i], levels = levels(k$g))" if by_group else ""
    lines = [LEVELS_R, f"xs <- c({', '.join(_num(r['x']) for r in rows)}); G <- {cells}; G <- cbind(G, curve(xs[G$i])){group}", f"L <- levels_at(rhs, G, sprintf(\"%03d\", G$i), b, V, q); s <- sqrt(L$se^2 + sigma(fit)^2); nm <- {_vec([r['term'] for r in rows])}"]
    for key, expr in (("fitted", "L$eta"), ("mean_lower", "L$lower"), ("mean_upper", "L$upper"), ("new_lower", "L$eta - q * s"), ("new_upper", "L$eta + q * s")):
        values = {r["term"]: r[key] for r in rows if key in r}
        if values:
            lines.append(_vector(ctx, ctx.t[f"pred_{key}"], values, f"setNames({expr}, nm)", 1e-5))
    return lines


_SHAPE = {"exponential": ("exp(-ga{i} * x)", ("ga",)), "inverse_linear": ("1 / (1 + ga{i} * x)", ("ga",)), "power": ("x^th{i}", ("th",)),
          "logistic": ("1 / (1 + exp(-ga{i} * (x - de{i})))", ("ga", "de")), "gompertz": ("exp(-exp(-ga{i} * (x - de{i})))", ("ga", "de"))}
_GREEK = {"gamma": "ga", "delta": "de", "theta": "th"}
_NL_REL = 1e-3


def _nonlinear_blocks(run: dict, ctx: Ctx) -> Lines:
    """plinear: y ~ cbind(M, кривая) — M (блоки, сдвиги групп) и β линейны, итерации только по γ, δ, θ."""
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "rss" not in st:
        return None
    frame, has_block, has_group = _curve_columns(run)
    kind, rows, levels = par["selected_model"], par["parameter_tests"], [cu["group"] for cu in par["curves"]] if has_group else []
    start = _starts(rows, par["model"], levels)
    lines = [frame, f"# {ctx.t['plinear']}", _FACX_R, *_nl_fits(par, start, has_block, has_group, kind)]
    if has_group:
        models = par["group_models"]
        tested = [r for r in models if "F" in r]
        lines += [f"nm <- {_vec([r['model'] for r in models])}; rss <- sapply(fits[nm], function(f) if (is.null(f)) NA else deviance(f)); f <- sapply(fits[nm], function(f) if (is.null(f)) NA else df.residual(f)); h <- c(NA, -diff(rss) / -diff(f)) / (rss[\"all\"] / f[\"all\"])", _vector(ctx, "RSS", {r["model"]: r["rss"] for r in models}, "setNames(rss, nm)", 1e-6),
                  _vector(ctx, "F", {r["model"]: r["F"] for r in tested}, "setNames(h, nm)", {r["model"]: _abs(r["F"], 1e-4) for r in tested}), _vector(ctx, "P", {r["model"]: r["p"] for r in tested}, "setNames(pf(h, c(NA, -diff(f)), f[\"all\"], lower.tail = FALSE), nm)", 1e-2, p=True)]
    m = len(_SHAPE[par["model"]][1]) * (len(levels) if kind == "all" and has_group else 1)
    lines += [f"fit <- fits[[{_str(kind)}]]; print(summary(fit)); cf <- summary(fit)$coefficients; j <- c({m + 1}:nrow(cf), 1:{m}); cf <- cf[j, , drop = FALSE]; q <- qt({1 - par['alpha'] / 2!r}, df.residual(fit)); nm <- {_vec(_nl_order(rows, par, levels, kind))}",
              _vector(ctx, "", {r["term"]: r["estimate"] for r in rows}, "setNames(cf[, 1], nm)", near(rows, _NL_REL)), _vector(ctx, "SE", {r["term"]: r["se"] for r in rows}, "setNames(cf[, 2], nm)", 1e-3), _vector(ctx, "P", {r["term"]: r["p"] for r in rows}, "setNames(cf[, 4], nm)", 2e-2, p=True),
              ctx.check("s²", st["ms_resid"], "sigma(fit)^2"), *_nl_lack(ctx, par, has_block, has_group), *_nl_points(ctx, par, kind, has_block, has_group, m)]
    return lines


def _nl_order(rows: list[dict], par: dict, levels: list[str], kind: str) -> list[str]:
    """Подписи в порядке plinear: линейные параметры, затем γ всех групп, δ всех групп."""
    greek = [g for g, short in _GREEK.items() if short in _SHAPE[par["model"]][1]]
    if kind != "all" or not levels:
        return [r["term"] for r in rows]
    shape = [f"{g} {lev}" for g in greek for lev in levels]
    return [r["term"] for r in rows if r["term"] not in shape] + shape


def _starts(rows: list[dict], model: str, levels: list[str]) -> dict[str, dict[str, float]]:
    """Старт — оценки до двух значащих цифр; для «all» — свои у групп, если они есть."""
    value = {r["term"]: float(f"{r['estimate']:.2g}") for r in rows}
    greek = {short: g for g, short in _GREEK.items() if short in _SHAPE[model][1]}
    own = {s: [value.get(f"{g} {lev}", value.get(g, 0.0)) for lev in levels] for s, g in greek.items()}
    return {"one": {s: value.get(g, sorted(own[s])[len(levels) // 2] if levels else 0.0) for s, g in greek.items()}, "all": own}


def _nl_fits(par: dict, start: dict, has_block: bool, has_group: bool, kind: str) -> list[str]:
    """Вложенные модели: общая, сдвиги α, свои α и β, все параметры свои."""
    shape, _ = _SHAPE[par["model"]]
    block = "~ blk" if has_block else "~ 1"
    lines = [f"M0 <- model.matrix({block}, k)"]
    one, own = ", ".join(f"{s} = {v!r}" for s, v in start["one"].items()), ", ".join(f"{s} = c({', '.join(map(repr, v))})" for s, v in start["all"].items())
    curve, each = shape.replace("{i}", ""), shape.replace("{i}", "[g]")
    models = {"common": ("M0", curve, one)}
    if has_group:
        lines.append(f"M1 <- model.matrix({block + ' + g' if has_block else '~ g'}, k); Gr <- model.matrix(~ 0 + g, k)")
        models |= {"alpha": ("M1", curve, one), "alpha_beta": ("M1", f"Gr * {_wrap(curve)}", one), "all": ("M1", f"Gr * {_wrap(each)}", own)}
    lines.append("nl <- function(f, start) tryCatch(nls(f, data = k, start = start, algorithm = \"plinear\", control = nls.control(maxiter = 500, tol = 1e-6, warnOnly = TRUE)), error = function(e) NULL)")
    fits = ",\n  ".join(f"{name} = nl(y ~ cbind({m}, {expr}), list({s}))" for name, (m, expr, s) in models.items())
    return [*lines, f"fits <- list({fits})"]


def _wrap(expr: str) -> str:
    return f"({expr})"


def _nl_lack(ctx: Ctx, par: dict, has_block: bool, has_group: bool) -> list[str]:
    lof = par["lack_of_fit"]
    if not lof:
        return []
    cell = "interaction(fx, g, drop = TRUE)" if has_group else "fx"
    return [f"o <- lm(y ~ {'blk + ' if has_block else ''}{cell}, data = k); g <- df.residual(fit) - df.residual(o); f <- (deviance(fit) - deviance(o)) / g / sigma(o)^2", ctx.check(f"{ctx.t['lack']}: F", lof["F"], "f", _abs(lof["F"], 1e-5)),
            ctx.check_p(f"{ctx.t['lack']}: P", lof["p"], "pf(f, g, df.residual(o), lower.tail = FALSE)", 1e-3)]


def _nl_points(ctx: Ctx, par: dict, kind: str, has_block: bool, has_group: bool, m: int) -> list[str]:
    """Кривая среднего блока; SE — дельта-метод по численному градиенту всех параметров."""
    rows, (shape, greek) = _picked(par), _SHAPE[par["model"]]
    own = kind == "all" and has_group
    n_groups = len(par["curves"]) if has_group else 1
    index = {s: f"[{i * n_groups} + g]" if own else f"[{i + 1}]" for i, s in enumerate(greek)}
    body = shape
    for s in greek:
        body = body.replace(s + "{i}", "v" + index[s])
    shift = has_group and kind != "common"
    level = "g <- match(gs, levels(k$g))" if has_group else "g <- rep(1, length(xs))"
    slope = "c(l[nb + g])" if kind in ("alpha_beta", "all") and has_group else "l[nb + 1]"
    lines = [f"xs <- c({', '.join(_num(r['x']) for r in rows)}){'; gs <- ' + _vec([str(r['group']) for r in rows]) if has_group else ''}; {level}; nm <- {_vec([r['term'] for r in rows])}",
             f"A <- cbind(1{', matrix(1 / nlevels(k$blk), length(xs), nlevels(k$blk) - 1)' if has_block else ', matrix(0, length(xs), 0)'}{', outer(g, seq_len(nlevels(k$g))[-1], `==`) + 0' if shift else ''}); nb <- ncol(A)",
             f"mu <- function(p) {{ v <- p[1:{m}]; l <- p[-(1:{m})]; x <- xs; c(A %*% l[1:nb]) + {slope} * {_wrap(body)} }}",
             "p <- unname(coef(fit)); D <- sapply(seq_along(p), function(i) { h <- replace(0 * p, i, 1e-5 * max(1, abs(p[i]))); (mu(p + h) - mu(p - h)) / (2 * sum(h)) }); s <- sqrt(rowSums((D %*% vcov(fit)) * D))"]
    for key, expr in (("fitted", "mu(p)"), ("mean_lower", "mu(p) - q * s"), ("mean_upper", "mu(p) + q * s")):
        lines.append(_vector(ctx, ctx.t[f"pred_{key}"], {r["term"]: r[key] for r in rows}, f"setNames({expr}, nm)", 1e-3))
    return lines


# --- Сорт × среда: GGE и AMMI --------------------------------------------------------------------------------------


def _met_frame(run: dict) -> list[str]:
    c = run["columns"]
    pieces = {"y": _d(c["value"]), "g": _d(c["factor_a"]), "e": _d(c["factor_b"])} | ({"r": _d(c["block"])} if c.get("block") else {})
    return [frame_lines(pieces), "tab <- tapply(k$y, list(k$g, k$e), mean); print(round(tab, 3))"]


_MET_CODE = {"Environment": "e", "Replicate(Environment)": "e:r", "Genotype": "g", "Genotype × Environment": "e:g"}


def _met_anova(run: dict, ctx: Ctx) -> list[str]:
    """ANOVA по порядку E, R(E), G, G × E; среда с блоками проверяется по R(E)."""
    rows = [r for r in run["result"]["parameters"].get("anova_table") or [] if r["term"] in _MET_CODE or r["term"] == "Residual"]
    if not any(r["term"] == "Residual" for r in rows):  # без повторностей F нет
        return []
    model = " + ".join(_MET_CODE[r["term"]] for r in rows[:-1])
    lines = [f"tb <- anova(lm(terms(y ~ {model}, keep.order = TRUE), data = k)); print(tb); nm <- {_vec([r['term'] for r in rows])}; ms <- tb$`Mean Sq`; fv <- tb$`F value`; pv <- tb$`Pr(>F)`"]
    if any(r["term"] == "Replicate(Environment)" for r in rows):
        lines.append("fv[1] <- ms[1] / ms[2]; pv[1] <- pf(fv[1], tb$Df[1], tb$Df[2], lower.tail = FALSE)")
    tested = [r for r in rows if r["F"] is not None]
    return lines + [_vector(ctx, "SS", {r["term"]: r["ss"] for r in rows}, "setNames(tb$`Sum Sq`, nm)"), _vector(ctx, "F", {r["term"]: r["F"] for r in tested}, "setNames(fv, nm)"), _vector(ctx, "P", {r["term"]: r["p"] for r in tested}, "setNames(pv, nm)", p=True)]


def _scores(ctx: Ctx, what: str, names: list[str], values: list[list[float]], matrix: str) -> list[str]:
    """Координаты первых двух осей: допуск — доля наибольшей координаты оси."""
    out = []
    for j in (0, 1):
        top = max(abs(v[j]) for v in values)
        out.append(_vector(ctx, f"{what}, {ctx.t['axis']} {j + 1}", dict(zip(names, (v[j] for v in values))), f"setNames({matrix}[, {j + 1}], rownames({matrix}))", {n: _abs(v[j], 1e-6 * top) for n, v in zip(names, values)}))
    return out


def _align(values: list[list[float]], j: int, u: str) -> str:
    """Знак оси произволен: повернуть R к наибольшей по модулю координате сайта."""
    i = max(range(len(values)), key=lambda n: abs(values[n][j]))
    sign = 1 if values[i][j] > 0 else -1
    return f"if ({u}[{i + 1}, {j + 1}] * {sign} < 0) {{ {u}[, {j + 1}] <- -{u}[, {j + 1}]; sv$v[, {j + 1}] <- -sv$v[, {j + 1}] }}"


def _gge(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "scores" not in par:
        return None
    gens, envs, scores = par["genotypes"], par["environments"], par["scores"]
    scaled = "; x <- sweep(x, 2, pmax(apply(x, 2, sd), 1e-300), \"/\")" if par["scaling"] == "sd" else ""
    lines = [*_met_frame(run), f"x <- sweep(tab, 2, colMeans(tab)){scaled}; sv <- svd(x); pct <- 100 * sv$d^2 / sum(sv$d^2)", ctx.check("PC1, %", st["pct_pc1"], "pct[1]"), ctx.check("PC2, %", st["pct_pc2"], "pct[2]"),
             f"# {ctx.t['sign_free']}", _align(scores["symmetric"]["genotypes"], 0, "sv$u"), _align(scores["symmetric"]["genotypes"], 1, "sv$u"),
             "score <- function(f) list(g = structure(sweep(sv$u[, 1:2], 2, sv$d[1:2]^f, \"*\"), dimnames = list(rownames(tab), NULL)), e = structure(sweep(sv$v[, 1:2], 2, sv$d[1:2]^(1 - f), \"*\"), dimnames = list(colnames(tab), NULL)))"]
    for key, f in (("symmetric", 0.5), ("genotype", 1), ("environment", 0)):
        lines += [f"s <- score({f}); G <- s$g; E <- s$e", *_scores(ctx, f"SVP {f}, {par['genotype_name']}", gens, scores[key]["genotypes"], "G"), *_scores(ctx, f"SVP {f}, {par['environment_name']}", envs, scores[key]["environments"], "E")]
    table, vectors = par["mean_stability"]["table"], par["environment_vectors"]
    lines += [f"# {ctx.t['aec']}", "a <- colMeans(E) / sqrt(sum(colMeans(E)^2)); len <- sqrt(rowSums(E^2)); ang <- acos(pmin(1, pmax(-1, c(E %*% a) / len))) * 180 / pi", _vector(ctx, ctx.t["vector_length"], {r["environment"]: r["length"] for r in vectors}, "len"), _vector(ctx, ctx.t["angle"], {r["environment"]: r["angle_to_aec"] for r in vectors}, "setNames(ang, rownames(E))", {r["environment"]: _abs(r["angle_to_aec"], 1e-4) for r in vectors}),
              "s <- score(1); G <- s$g; E <- s$e; a <- colMeans(E) / sqrt(sum(colMeans(E)^2)); ax <- c(G %*% a); off <- abs(c(G %*% c(-a[2], a[1]))); best <- max(ax, 0) * a; dist <- sqrt(colSums((t(G) - best)^2))"]
    top = max(abs(r["mean_axis"]) for r in table)
    for key, expr in (("mean_axis", "ax"), ("instability", "off"), ("distance_to_ideal", "dist")):
        lines.append(_vector(ctx, ctx.t[key], {r["genotype"]: r[key] for r in table}, f"setNames({expr}, rownames(G))", {r["genotype"]: _abs(r[key], 1e-6 * top) for r in table}))
    lines += ["s <- score(0.5); win <- rownames(tab)[apply(s$g %*% t(s$e), 2, which.max)]; top <- rownames(tab)[apply(tab, 2, which.max)]", ctx.check(ctx.t["same_winners"], 1, f"all(win == {_vec([par['which_won_where']['winners'][e] for e in envs])})"),
              ctx.check(ctx.t["winners_agree"], st["n_winners_agree"], "sum(win == top)")]
    if hull := par["which_won_where"]["hull"]:
        lines.append(ctx.check(ctx.t["hull"], 1, f"setequal(rownames(tab)[chull(s$g)], {_vec([gens[i] for i in hull])})"))
    return lines + _met_anova(run, ctx)


def _ammi(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "ipca" not in par:
        return None
    gens, envs, rows, scores = par["genotypes"], par["environments"], par["ipca"], par["scores"]
    lines = [*_met_frame(run), *_met_anova(run, ctx), "x <- sweep(sweep(tab, 1, rowMeans(tab)), 2, colMeans(tab)) + mean(tab); sv <- svd(x); m <- min(dim(tab)) - 1; d2 <- sv$d[1:m]^2",
             f"nm <- {_vec([r['term'] for r in rows])}", _vector(ctx, "%", {r["term"]: r["pct"] for r in rows}, "setNames(100 * d2 / sum(d2), nm)", {r["term"]: _abs(r["pct"], 1e-6) for r in rows})]
    tested = [r for r in rows if "F" in r]
    if tested:
        lines += [f"# {ctx.t['gollob']}", "g <- nrow(tab); e <- ncol(tab); n <- nrow(k) / (g * e); i <- seq_len(m); f <- g + e - 1 - 2 * i; s2 <- tail(tb$`Mean Sq`, 1); fr <- tail(tb$Df, 1)", _vector(ctx, "SS", {r["term"]: r["ss"] for r in rows}, "setNames(n * d2, nm)", {r["term"]: _abs(r["ss"], 1e-6 * rows[0]["ss"]) for r in rows}),
                  _vector(ctx, "F", {r["term"]: r["F"] for r in tested}, "setNames(n * d2 / f / s2, nm)", {r["term"]: _abs(r["F"], 1e-6 * rows[0]["F"]) for r in tested}), _vector(ctx, "P", {r["term"]: r["p"] for r in tested}, "suppressWarnings(setNames(pf(n * d2 / f / s2, f, fr, lower.tail = FALSE), nm))", 1e-5, p=True)]
        rest = [r for r in rows if "F_R" in r]
        lines += ["h <- (g - 1 - i) * (e - 1 - i); u <- n * (sum(d2) - cumsum(d2)) / h / s2", _vector(ctx, "F_R", {r["term"]: r["F_R"] for r in rest}, "setNames(u, nm)", {r["term"]: _abs(r["F_R"], 1e-6) for r in rest}), _vector(ctx, "P (F_R)", {r["term"]: r["p_R"] for r in rest}, "suppressWarnings(setNames(pf(u, h, fr, lower.tail = FALSE), nm))", 1e-5, p=True)]
    lines += [f"# {ctx.t['sign_free']}", _align(scores["genotypes"], 0, "sv$u"), _align(scores["genotypes"], 1, "sv$u"), "r <- sqrt(sv$d[1:2]); G <- structure(sweep(sv$u[, 1:2], 2, r, \"*\"), dimnames = list(rownames(tab), NULL)); E <- structure(sweep(sv$v[, 1:2], 2, r, \"*\"), dimnames = list(colnames(tab), NULL))",
              *_scores(ctx, par["genotype_name"], gens, scores["genotypes"], "G"), *_scores(ctx, par["environment_name"], envs, scores["environments"], "E"),
              "asv <- sqrt((d2[1] / d2[2] * G[, 1])^2 + G[, 2]^2); ysi <- rank(asv, ties.method = \"min\") + rank(-rowMeans(tab), ties.method = \"min\")", _vector(ctx, "ASV", {r["genotype"]: r["asv"] for r in par["stability"]}, "asv", 1e-5), _vector(ctx, "YSI", {r["genotype"]: r["ysi"] for r in par["stability"]}, "ysi")]
    kept = int(st["k_model"])
    model = f" + sv$u[, 1:{kept}, drop = FALSE] %*% (sv$d[1:{kept}] * t(sv$v[, 1:{kept}, drop = FALSE]))" if kept else ""
    return lines + [f"h <- outer(rowMeans(tab), colMeans(tab), \"+\") - mean(tab){model}; win <- rownames(tab)[apply(h, 2, which.max)]", ctx.check(ctx.t["same_winners"], 1, f"all(win == {_vec([par['winners'][e] for e in envs])})")]


MIXED: dict[str, Callable[[dict, Ctx], Lines]] = {
    "mixed_model": _mixed, "curve_in_blocks": _curve_blocks, "nonlinear_in_blocks": _nonlinear_blocks, "gge_biplot": _gge, "ammi_analysis": _ammi,
}
