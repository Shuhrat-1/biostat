"""R-шаблоны обобщённых моделей (гл. 18 Welham): GLM, счёты, бета-регрессия, порядковый отклик, GLMM.

GLM — glm() с жёстким порогом сходимости. Модели с дополнительными параметрами (NB, нулевое раздувание,
бета, порядковая) — максимум правдоподобия на плотностях R (dnbinom, dbeta, plogis) через optim; где есть
привычная функция (MASS::glm.nb, MASS::polr, betareg), сверяется и её log L. GLMM — lme4::glmer.
"""

from __future__ import annotations

from collections.abc import Callable

from core.export_r_base import Ctx, _d, _num, _rescaled, _str, _vec, _vector
from core.export_r_design import DESIGN_R, LEVELS_R, UNDER_R, Plan, Term, covariate_checks, factor_columns, frame_lines, has_ratio, level_checks, near
from core.stats.glm import eligible, model_terms

Lines = list[str] | None
_SLOTS = {"blk": "block", "A": "factor_a", "B": "factor_b"}
_RANDOM = {"r1": "stratum_1", "r2": "stratum_2", "r3": "stratum_3"}
_FAMILY = {"binomial": "binomial", "poisson": "poisson", "gamma": "Gamma", "inverse_gaussian": "inverse.gaussian"}
_LINK = {"inverse_squared": "1/mu^2"}
_CONTINUOUS = ("gamma", "inverse_gaussian", "tweedie")
MAX_MODES = 12

TWEEDIE_R = """tweedie <- function(p) {  # квази-семейство с V(μ) = μ^p, связь log
  f <- quasi(link = "log", variance = "mu"); f$variance <- function(mu) mu^p
  f$dev.resids <- function(y, mu, wt) { u <- y + (y == 0); 2 * wt * (y * (u^(1 - p) - mu^(1 - p)) / (1 - p) - (y^(2 - p) - mu^(2 - p)) / (2 - p)) }
  f
}
tw_loglik <- function(y, mu, p, phi) {  # сумма Pois(λ) слагаемых Gamma(α, γ): плотность рядом по числу слагаемых
  la <- mu^(2 - p) / (phi * (2 - p)); al <- (2 - p) / (p - 1); ga <- phi * (p - 1) * mu^(p - 1); n <- seq_len(ceiling(max(la) + 12 * sqrt(max(la)) + 30 + 3 * max(y / ga) / al))
  sum(ifelse(y == 0, -la, log(sapply(seq_along(y), function(i) if (y[i] == 0) 1 else sum(dpois(n, la[i]) * dgamma(y[i], n * al, scale = ga[i]))))))
}"""
ML_R = """basis <- function(X) backsolve(qr.R(qr(X)), diag(ncol(X))) * sqrt(nrow(X))  # X %*% basis(X) — ортогональные столбцы: optim сходится при любом масштабе x
ml <- function(nll, starts) {  # максимум правдоподобия из нескольких начальных точек; V — обратный численный гессиан
  f <- function(v) { s <- suppressWarnings(nll(v)); if (is.finite(s)) s else 1e10 }
  best <- NULL
  for (p in starts) {
    for (i in 1:6) p <- optim(p, f, method = "BFGS", control = list(ndeps = rep(1e-4, length(p)), reltol = 1e-16, maxit = 5000))$par
    if (is.null(best) || f(p) < f(best)) best <- p
  }
  H <- optimHess(best, f, control = list(ndeps = rep(1e-3, length(best))))
  list(par = best, ll = -f(best), V = tryCatch(solve(H), error = function(e) H * NA))
}"""


# --- Общее --------------------------------------------------------------------------------------------


def _plan(run: dict, ctx: Ctx) -> Plan:
    c = run["columns"]
    return Plan(ctx, run["result"]["parameters"]["column_names"], {k: c[s] for k, s in _SLOTS.items() if c.get(s)})


def _transform(given: dict) -> tuple[str, float]:
    return given.get("covariate_transform") or "none", float(given.get("covariate_offset") or 0)


def _pieces(run: dict, plan: Plan, y: str) -> dict[str, str]:
    """Колонки таблицы k: отклик, испытания, экспозиция, ковариата, факторы."""
    c, given = run["columns"], run.get("params") or {}
    out = {"y": y}
    if c.get("trials"):
        out["m"] = _d(c["trials"])
    if c.get("exposure"):
        out["e"] = _d(c["exposure"])
    if c.get("covariate"):
        out["x"] = _rescaled(_d(c["covariate"]), *_transform(given))
    return out | factor_columns(plan, list(plan.columns))


def _terms(run: dict, plan: Plan, lof: bool = False, reverse: bool = False) -> list[Term]:
    given, has_x = run.get("params") or {}, bool(run["columns"].get("covariate"))
    factors = [k for k in _SLOTS if k in plan.columns] + (["lof"] if lof else [])
    return model_terms(factors, ["x"] if has_x else [], given.get("interactions", "yes") == "yes", reverse)


def _codes(run: dict) -> set[str]:
    return run["result"].get("warnings_codes") or set()


def _response(run: dict) -> str:
    """Отклик-метки («да/нет») — 1 у «успеха»."""
    y, success = _d(run["columns"]["value"]), run["result"]["parameters"].get("success")
    return f"as.numeric({y} == {_str(success)})" if success is not None else y


_GLM_REL = 1e-5  # IRLS с обеих сторон останавливается по отклонению: SE — с точностью ~1e-6


# --- GLM -------------------------------------------------------------------------------------------------


def _family(par: dict, st: dict) -> str:
    if par["distribution"] == "tweedie":
        return f"tweedie({_num(st['var_power'])})"
    return f"{_FAMILY[par['distribution']]}({_str(_LINK.get(par['link'], par['link']))})"


def _phi_source(par: dict, estimated: bool) -> str:
    """Чем оценена φ: отклонением, Пирсоном или не оценена (1)."""
    if not estimated:
        return "1"
    mode = par["dispersion_method"]
    by_pearson = mode != "deviance" if par["distribution"] in _CONTINUOUS else mode == "pearson"
    return "sum(residuals(o, \"pearson\")^2) / o$df.residual" if by_pearson else "o$deviance / o$df.residual"


def _p_change(estimated: bool, df: str = "f", dev: str = "s", phi: str = "phi", rest: str = "o$df.residual") -> str:
    tail = "lower.tail = FALSE"
    return f"pf({dev} / {df} / {phi}, {df}, {rest}, {tail})" if estimated else f"pchisq({dev}, {df}, {tail})"


def _changes(ctx: Ctx, what: str, rows: list[dict], models: list[str], names: list[str], estimated: bool, sign: str) -> list[str]:
    """Изменения отклонения: sign «seq» — между соседними моделями, «drop» — против модели o."""
    if not rows:
        return []
    head = f"{what}, " if what else ""
    diffs = "s <- -diff(z[1, ]); f <- -diff(z[2, ])" if sign == "seq" else "s <- z[1, ] - o$deviance; f <- z[2, ] - o$df.residual"
    lines = [f"z <- sapply(list({', '.join(models)}), dv); {diffs}; nm <- {_vec(names)}", _vector(ctx, f"{head}{ctx.t['deviance']}", {r["term"]: r["deviance"] for r in rows}, "setNames(s, nm)", _dev_tol(rows)),
             _vector(ctx, f"{head}P", {r["term"]: r["p"] for r in rows}, f"suppressWarnings(setNames({_p_change(estimated)}, nm))", 1e-5, p=True)]
    return lines


def _dev_tol(rows: list[dict]) -> dict[str, float]:
    """Отклонения — разности больших чисел: абсолютная точность 1e-7."""
    return {r["term"]: float(f"{min(1.0, max(1e-6, 1e-7 / max(abs(r['deviance']), 1e-300))):.2g}") for r in rows}


def _glm(run: dict, ctx: Ctx) -> Lines:
    res, given = run["result"], run.get("params") or {}
    st, par = res["statistics"], res["parameters"]
    if "deviance" not in st:
        return None
    plan = _plan(run, ctx)
    lof = given.get("lack_of_fit") == "yes" and bool(run["columns"].get("covariate"))
    terms = _terms(run, plan, lof)
    lines = [*_glm_frame(run, plan, lof), *_glm_tools(run, par, st), *_glm_full(run, plan, terms, lof)]
    final = plan.by_label(terms, par["final_terms"]) if "final_terms" in par else terms
    for step in par.get("selection_steps") or []:
        now = plan.by_label(terms, step["terms"])
        lines += [f"# {ctx.t['step']} {step['step']}", *_glm_at(par, plan, now, "F" in step["tests"][0]), ctx.check(f"{ctx.t['step']} {step['step']}: φ", step["phi"], "phi"), *_marginal(plan, now, step["tests"], f"{ctx.t['step']} {step['step']}")]
    disp = par.get("final_dispersion") or par["dispersion"]
    lines += [f"# {ctx.t['final']}", *_glm_at(par, plan, final, disp["estimated"]), "print(summary(o, dispersion = phi))", *_marginal(plan, final, par["marginal"], ""), *_glm_summary(run, ctx, disp["estimated"], plan.rhs(terms))]
    if any("lof" in t for t in final):  # уровни фактора неадекватности зависят от x: средних и кривой нет
        return lines
    q = f"qt({1 - par['alpha'] / 2!r}, o$df.residual)" if disp["estimated"] else f"qnorm({1 - par['alpha'] / 2!r})"
    tail = "pt(-abs(est / se), o$df.residual)" if disp["estimated"] else "pnorm(-abs(est / se))"
    rhs, call = plan.rhs(final), "b, V, q, fam$linkinv, fam$mu.eta"
    lines += [f"b <- coef(o)[!is.na(coef(o))]; V <- phi * summary(o)$cov.unscaled; q <- {q}", LEVELS_R, *(_glm_ratio(run, disp["estimated"]) if has_ratio(res) else []), *plan.coefs(final, par["parameter_tests"], rel=_GLM_REL, p=f"2 * {tail}"),
              *level_checks(plan, res, final, rhs, call, _GLM_REL), *covariate_checks(plan, res, final, rhs, call, _transform(given), _GLM_REL)]
    return lines + _doses(plan, res, final, rhs, _transform(given))


def _glm_ratio(run: dict, estimated: bool) -> list[str]:
    """P при ограничении на план: изменение отклонения модели o."""
    par, offset = run["result"]["parameters"], ", offset = k$lo" if run["columns"].get("exposure") else ""
    left = "cbind(k$y, k$m - k$y)" if par["distribution"] == "binomial" else "k$y"
    return [DESIGN_R, UNDER_R, f"lr_p <- function(X0) {{ s <- max(suppressWarnings(glm({left} ~ 0 + X0{offset}, family = fam, control = glm.control(epsilon = 1e-10, maxit = 300)))$deviance - o$deviance, 0); {_p_change(estimated, '1')} }}"]


def _glm_frame(run: dict, plan: Plan, lof: bool) -> list[str]:
    par, given = run["result"]["parameters"], run.get("params") or {}
    pieces = _pieces(run, plan, _response(run))
    if lof:
        pieces["xr"] = _d(run["columns"]["covariate"])
    lines = [frame_lines(pieces)]
    if par.get("distribution") == "binomial" and "m" not in pieces:
        lines.append(f"k$m <- {1 if par.get('success') is not None else int(given.get('n_trials') or 1)}")
    if lof:
        lines.append("k$lof <- factor(sprintf(\"%g\", k$xr), levels = unique(sprintf(\"%g\", sort(k$xr))))")
    return lines + (["k$lo <- log(k$e)"] if "e" in pieces else [])


def _glm_tools(run: dict, par: dict, st: dict) -> list[str]:
    left = "cbind(y, m - y)" if par["distribution"] == "binomial" else "y"
    offset = ", \"+ offset(lo)\"" if run["columns"].get("exposure") else ""
    return [*([TWEEDIE_R] if par["distribution"] == "tweedie" else []), f"fam <- {_family(par, st)}",
            f"g <- function(rhs) glm(terms(as.formula(paste(\"{left} ~\", deparse1(rhs[[2]]){offset})), keep.order = TRUE), family = fam, data = k, control = glm.control(epsilon = 1e-10, maxit = 300))",
            "dv <- function(rhs) { o <- g(rhs); c(o$deviance, o$df.residual) }"]


def _glm_at(par: dict, plan: Plan, terms: list[Term], estimated: bool) -> list[str]:
    return [f"o <- g({plan.rhs(terms)}); phi <- {_phi_source(par, estimated)}"]


def _glm_full(run: dict, plan: Plan, terms: list[Term], lof: bool) -> list[str]:
    """Полная модель: φ, проверка сверхдисперсии, ANODEV в одном или двух порядках."""
    ctx, par = plan.ctx, run["result"]["parameters"]
    disp, est = par["dispersion"], par["dispersion"]["estimated"]
    lines = [*_glm_at(par, plan, terms, est), ctx.check("φ", disp["phi"], "phi")]
    if disp["deviance_estimate"] is not None:
        lines += [ctx.check(ctx.t["phi_deviance"], disp["deviance_estimate"], "o$deviance / o$df.residual"), ctx.check(ctx.t["phi_pearson"], disp["pearson_estimate"], "sum(residuals(o, \"pearson\")^2) / o$df.residual")]
    if par["distribution"] not in _CONTINUOUS and disp["p_overdispersion"] == disp["p_overdispersion"]:
        lines.append(ctx.check_p(ctx.t["over_p"], disp["p_overdispersion"], "pchisq(o$deviance, o$df.residual, lower.tail = FALSE)", 1e-5))
    for key, what, rev in (("sequential", "", False), ("sequential_reverse", ctx.t["reverse"], True)):
        if par.get(key):
            order = _terms(run, plan, lof, rev)
            lines += _changes(ctx, what, par[key], [plan.rhs(order[:i]) for i in range(len(order) + 1)], ["+ " + plan.label(t) for t in order], est, "seq")
    return lines


def _marginal(plan: Plan, terms: list[Term], rows: list[dict], what: str) -> list[str]:
    drop = eligible(terms)
    return _changes(plan.ctx, what, rows, [plan.rhs([o for o in terms if o != t]) for t in drop], ["- " + plan.label(t) for t in drop], bool(rows) and "F" in rows[0], "drop")


def _glm_summary(run: dict, ctx: Ctx, estimated: bool, full: str) -> list[str]:
    st, par, res = run["result"]["statistics"], run["result"]["parameters"], run["result"]
    lines = ["z <- dv(~ 1); s <- z[1] - o$deviance; f <- z[2] - o$df.residual", ctx.check("φ", st["phi"], "phi"), ctx.check(ctx.t["deviance"], st["deviance"], "o$deviance"), ctx.check(f"{ctx.t['deviance']}, H₀", st["null_deviance"], "z[1]"),
             ctx.check("χ² (Pearson)", st["pearson_chi2"], "sum(residuals(o, \"pearson\")^2)"), ctx.check_p("P", res["p_value"], _p_change(estimated), 1e-5)]
    if "taylor_slope" in st:
        cell = "interaction(k$a, k$b, drop = TRUE)" if run["columns"].get("factor_b") and run["columns"].get("factor_a") else "k$a" if run["columns"].get("factor_a") else "k$b"
        lines += [f"h <- do.call(rbind, tapply(k$y, {cell}, function(v) c(length(v), mean(v), var(v)))); h <- h[h[, 1] >= 3 & h[, 2] > 0 & h[, 3] > 0, ]", ctx.check(ctx.t["taylor"], st["taylor_slope"], "coef(lm(log(h[, 3]) ~ log(h[, 2])))[2]")]
    return lines + (_tweedie(run, ctx, full) if par["distribution"] == "tweedie" else [])


def _tweedie(run: dict, ctx: Ctx, full: str) -> list[str]:
    """φ по максимуму правдоподобия и вершина профиля по степени p: p взята с сайта, правдоподобие — своё."""
    st, prof, p = run["result"]["statistics"], run["result"]["parameters"].get("tweedie_profile"), _num(run["result"]["statistics"]["var_power"])
    best = "optimize(function(v) tw_loglik(k$y, mu, p, exp(v)), c(-12, 12), maximum = TRUE, tol = 1e-8)"
    lines = [f"# {ctx.t['tweedie']}", f"top <- function(mu, p) {best}", f"h <- exp(top(fitted(o), {p})$maximum)", ctx.check(ctx.t["phi_ml"], st["phi_ml"], "h", 1e-3)]
    if "zero_expected" in st:
        lines.append(ctx.check(ctx.t["zeros"], st["zero_expected"], f"mean(exp(-fitted(o)^(2 - {p}) / (h * (2 - {p}))))", 1e-3))
    if prof:
        lines += [f"pl <- function(p) {{ fam <<- tweedie(p); v <- top(fitted(g({full})), p)$objective; fam <<- tweedie({p}); v }}", ctx.check("log L(p̂)", prof["loglik"], f"pl({p})", 1e-5)]
        if "glm_tweedie_edge" not in _codes(run):
            lines.append(ctx.check(ctx.t["profile_top"], 1, f"pl({p}) > pl({p} - 0.01) && pl({p}) > pl({p} + 0.01)"))
    return lines


def _doses(plan: Plan, res: dict, terms: list[Term], rhs: str, transform: tuple[str, float]) -> list[str]:
    """Доза для вероятности p: w₀ = (g(p) − a)/s, пределы Филлера — корни квадратного уравнения."""
    ctx, rows = plan.ctx, res["parameters"].get("doses")
    if not rows:
        return []
    used = [k for k in ("blk", "A", "B") if any(k in t for t in terms)]
    group = [k for k in used if k != "blk"]
    z = ("paste(" + ", ".join(f"G${'a' if k == 'A' else 'b'}" for k in group) + ", sep = \" × \")") if group else "rep(\"all\", nrow(G))"
    back = {"ln": "exp(w)", "log10": "10^w", "sqrt": "w^2"}.get(transform[0], "w") + (f" - {transform[1]!r}" if transform[0] != "none" and transform[1] else "")
    ps = list(dict.fromkeys(r["p"] for r in rows))
    named = lambda key: {f"{r['group']}, p = {r['p']:g}": r.get(key) for r in rows if r.get(key) is not None}  # noqa: E731
    lines = [f"# {ctx.t['fieller_dose']}", f"G <- {plan.grid(used)}; z <- {z}", f"X <- function(v) average(model.matrix(terms({rhs}, keep.order = TRUE), transform(G, x = v))[, names(b), drop = FALSE], z)",
             "M0 <- X(0); D <- X(1) - M0; back <- function(w) " + back,
             "dose <- function(p, i) {\n  h <- fam$linkfun(p) - c(M0 %*% b)[i]; s <- c(D %*% b)[i]; A <- s^2 - q^2 * c(D[i, ] %*% V %*% D[i, ]); B <- -2 * h * s - 2 * q^2 * c(M0[i, ] %*% V %*% D[i, ]); C <- h^2 - q^2 * c(M0[i, ] %*% V %*% M0[i, ])\n"
             "  r <- if (A > 0) (-B + c(-1, 1) * sqrt(B^2 - 4 * A * C)) / (2 * A) else c(NA, NA)\n  c(back(h / s), sort(back(r), na.last = TRUE))\n}",
             f"e <- expand.grid(p = c({', '.join(_num(p) for p in ps)}), i = seq_len(nrow(M0))); r <- mapply(dose, e$p, e$i); nm <- paste0(rownames(M0)[e$i], \", p = \", sprintf(\"%g\", e$p))"]
    for i, (key, what) in enumerate((("dose", ctx.t["dose"]), ("lower", f"{ctx.t['dose']}, {ctx.t['ci_lower']}"), ("upper", f"{ctx.t['dose']}, {ctx.t['ci_upper']}")), start=1):
        if named(key):
            lines.append(_vector(ctx, what, named(key), f"setNames(r[{i}, ], nm)", 1e-5))
    return lines


# --- Максимум правдоподобия: счёты, бета, порядковая ---------------------------------------------------------

COUNT_R = """count_fit <- function(rhs, model) {
  X <- if (is.matrix(rhs)) rhs else design(rhs, k); A <- basis(X); Z <- X %*% A; n <- nrow(X); p <- ncol(X); o <- if (is.null(k$lo)) rep(0, n) else k$lo
  nb <- model %in% c("negbin", "zinb"); zi <- model %in% c("zip", "zinb")
  nll <- function(v) {
    mu <- exp(c(Z %*% v[1:p]) + o); l <- if (nb) dnbinom(k$y, size = exp(-v[p + 1]), mu = mu, log = TRUE) else dpois(k$y, mu, log = TRUE)
    if (zi) { w <- plogis(v[length(v)]); l <- ifelse(k$y == 0, log(w + (1 - w) * exp(l)), log(1 - w) + l) }
    -sum(l)
  }
  b0 <- unname(coef(glm(k$y ~ 0 + Z + offset(o), family = poisson)))
  m <- ml(nll, if (zi) lapply(c(-3, 0), function(w) c(b0, if (nb) -1, w)) else list(c(b0, if (nb) -1)))
  j <- seq_len(p); V <- A %*% m$V[j, j, drop = FALSE] %*% t(A); dimnames(V) <- list(colnames(X), colnames(X)); mu <- exp(c(Z %*% m$par[j]) + o)
  p0 <- if (nb) dnbinom(0, size = exp(-m$par[p + 1]), mu = mu) else exp(-mu); w <- if (zi) plogis(m$par[length(m$par)]) else 0
  list(b = setNames(c(A %*% m$par[j]), colnames(X)), V = V, ll = m$ll, np = length(m$par), extra = m$par[-j], extra_se = sqrt(diag(m$V))[-j], zeros = sum(w + (1 - w) * p0))
}"""
BETA_R = """beta_fit <- function(rhs) {
  X <- design(rhs, k); A <- basis(X); Z <- X %*% A; p <- ncol(X)
  nll <- function(v) { mu <- lk$inv(c(Z %*% v[1:p])); nu <- exp(v[p + 1]); -sum(dbeta(k$y, mu * nu, (1 - mu) * nu, log = TRUE)) }
  m <- ml(nll, list(c(lm.fit(Z, lk$fun(k$y))$coefficients, 1))); b <- c(A %*% m$par[1:p]); e <- c(X %*% b); mu <- lk$inv(e); nu <- exp(m$par[p + 1])
  # ожидаемая информация Фишера по (β, ln ν) — как betareg
  t1 <- trigamma(mu * nu); t2 <- trigamma((1 - mu) * nu); d <- lk$der(e); u <- crossprod(X, nu * (t1 * mu - t2 * (1 - mu)) * d) * nu
  I <- rbind(cbind(nu * crossprod(X * (nu * (t1 + t2) * d^2), X), u), c(u, sum(t1 * mu^2 + t2 * (1 - mu)^2 - trigamma(nu)) * nu^2))
  V <- solve(I); j <- 1:p; W <- V[j, j, drop = FALSE]; dimnames(W) <- list(colnames(X), colnames(X))
  list(b = setNames(b, colnames(X)), V = W, ll = m$ll, np = p + 1, lnu = m$par[p + 1], lnu_se = sqrt(V[p + 1, p + 1]), eta = e)
}"""
ORDINAL_R = """ord_fit <- function(rhs) {  # P(Y ≤ j) = F(θ_j − xβ); θ_1, затем логарифмы шагов между порогами
  X <- design(rhs, k)[, -1, drop = FALSE]; p <- ncol(X); y <- as.integer(k$y); K <- nlevels(k$y)
  if (!p) { h <- tabulate(y, K); return(list(ll = sum(h * log(h / sum(h))), np = K - 1)) }
  mu <- colMeans(X); s <- apply(X, 2, sd); Z <- sweep(sweep(X, 2, mu), 2, s, "/")
  cuts <- function(v) cumsum(c(v[p + 1], exp(v[p + 1 + seq_len(K - 2)])))
  nll <- function(v) { e <- c(Z %*% v[seq_len(p)]); h <- c(-Inf, cuts(v), Inf); -sum(log(cdf(h[y + 1] - e) - cdf(h[y] - e))) }
  q0 <- qf0(cumsum(table(k$y))[-K] / length(y)); m <- ml(nll, list(c(rep(0, p), q0[1], log(diff(q0))))); v <- m$par
  J <- matrix(0, p + K - 1, length(v)); J[cbind(seq_len(p), seq_len(p))] <- 1 / s; J[p + seq_len(K - 1), seq_len(p)] <- rep(mu / s, each = K - 1); J[p + seq_len(K - 1), p + 1] <- 1
  for (i in seq_len(K - 2)) J[p + seq(i + 1, K - 1), p + 1 + i] <- exp(v[p + 1 + i])
  V <- J %*% m$V %*% t(J); b <- setNames(v[seq_len(p)] / s, colnames(X)); W <- V[seq_len(p), seq_len(p), drop = FALSE]; dimnames(W) <- list(names(b), names(b))
  list(b = b, V = W, theta = cuts(v) + sum(b * mu), theta_se = sqrt(diag(V))[p + seq_len(K - 1)], ll = m$ll, np = length(v))
}"""
_REL = 2e-4  # допуск итеративных оценок — доля SE


def _term_tests(plan: Plan, terms: list[Term], rows: list[dict], fit: str) -> list[str]:
    """Отношение правдоподобия для исключения каждого допустимого члена; fit — вызов с «%s» вместо модели."""
    if not rows:
        return []
    drop = eligible(terms)
    models = ", ".join(plan.rhs([o for o in terms if o != t]) for t in drop)
    rows = [{**r, "deviance": r["lr"]} for r in rows]
    return [f"z <- sapply(list({models}), function(f) {{ r <- {fit}; c(2 * (o$ll - r$ll), o$np - r$np) }}); nm <- {_vec(['- ' + plan.label(t) for t in drop])}", _lr(plan.ctx, "LR", rows, "setNames(z[1, ], nm)"),
            _vector(plan.ctx, "P", {r["term"]: r["p"] for r in rows}, "setNames(pchisq(pmax(z[1, ], 0), z[2, ], lower.tail = FALSE), nm)", 1e-3, p=True)]


def _lr(ctx: Ctx, what: str, rows: list[dict], r: str) -> str:
    """LR — разность двух максимумов: абсолютная точность 1e-5."""
    rows = [x for x in rows if x["deviance"] is not None]
    return _vector(ctx, what, {x["term"]: x["deviance"] for x in rows}, r, {x["term"]: float(f"{min(1.0, max(1e-5, 1e-5 / max(abs(x['deviance']), 1e-300))):.2g}") for x in rows})


def _whole(ctx: Ctx, st: dict, null: str) -> list[str]:
    """log L, AIC и LR всей модели против нулевой."""
    return [ctx.check("log L", st["loglik"], "o$ll", 1e-6), ctx.check("AIC", st["aic"], "2 * o$np - 2 * o$ll"), f"r <- {null}", ctx.check("LR", st["lr_model"], "2 * (o$ll - r$ll)", 1e-5),
            ctx.check_p("P", st["p_model"], "pchisq(2 * (o$ll - r$ll), o$np - r$np, lower.tail = FALSE)", 1e-3)]


_Z_TAIL = "2 * pnorm(-abs(est / se))"


def _count(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "loglik" not in st:
        return None
    plan, model = _plan(run, ctx), par["model"]
    terms = _terms(run, plan)
    rhs, a, zi = plan.rhs(terms), par.get("nb_alpha"), par.get("zero_inflation")
    lines = [*_glm_frame(run, plan, False), f"# {ctx.t['ml']}", DESIGN_R, ML_R, COUNT_R, f"o <- count_fit({rhs}, {_str(model)})", *_whole(ctx, st, f"count_fit(~ 1, {_str(model)})"), ctx.check("BIC", st["bic"], "log(nrow(k)) * o$np - 2 * o$ll")]
    if "lr_vs_poisson" in st:
        lines += [f"r <- count_fit({rhs}, \"poisson\")", ctx.check("AIC (Poisson)", st["aic_poisson"], "2 * r$np - 2 * r$ll"), _lr(ctx, "", [{"term": "LR (Poisson)", "deviance": st["lr_vs_poisson"]}], "c(\"LR (Poisson)\" = 2 * (o$ll - r$ll))")]
    if _codes(run) & {"count_no_zero_inflation", "count_not_converged"} or (a and (a["se"] is None or a["estimate"] < 0.05 * a["se"])):
        return lines  # лишний параметр на границе: гессиан вырожден, SE не определены
    lines += [ctx.check(ctx.t["zeros"], st["expected_zeros"], "o$zeros", 1e-4), "b <- o$b; V <- o$V; q <- " + f"qnorm({1 - par['alpha'] / 2!r})", *plan.coefs(terms, par["parameter_tests"], rel=_REL, p=_Z_TAIL)]
    if a:
        lines += [ctx.check("α (NB)", a["estimate"], "exp(o$extra[1])", near([{**a, "term": "a"}], _REL)["a"]), ctx.check("α (NB), SE", a["se"], "exp(o$extra[1]) * o$extra_se[1]", 1e-3)]
    if zi:
        lines += [ctx.check(ctx.t["structural"], zi["pi"], "plogis(o$extra[length(o$extra)])", 1e-3), ctx.check(f"{ctx.t['structural']}, logit SE", zi["se"], "o$extra_se[length(o$extra)]", 1e-3)]
    lines += [*_term_tests(plan, terms, par["term_tests"], f"count_fit(f, {_str(model)})"), LEVELS_R]
    if has_ratio(res):
        lines += [UNDER_R, f"lr_p <- function(X0) pchisq(max(2 * (o$ll - count_fit(X0, {_str(model)})$ll), 0), 1, lower.tail = FALSE)"]
    lines += level_checks(plan, res, terms, rhs, "b, V, q, exp, exp", _REL)
    if model == "negbin":
        offset = " + offset(lo)" if run["columns"].get("exposure") else ""
        lines += [f"if (requireNamespace(\"MASS\", quietly = TRUE)) {{ m <- suppressWarnings(MASS::glm.nb(y {rhs}{offset}, data = k)); print(summary(m))", "  " + ctx.check("MASS::glm.nb, log L", st["loglik"], "as.numeric(logLik(m))", 1e-6), "}"]
    return lines


_BETA_LINKS = {"loglog": "lk <- list(fun = function(m) -log(-log(m)), inv = function(e) exp(-exp(-e)), der = function(e) exp(-e - exp(-e)))"}


def _beta(run: dict, ctx: Ctx) -> Lines:
    res, given = run["result"], run.get("params") or {}
    st, par = res["statistics"], res["parameters"]
    if "loglik" not in st:
        return None
    plan = _plan(run, ctx)
    terms, link, prec = _terms(run, plan), par["link"], par["precision"]
    rhs, call = plan.rhs(terms), "b, V, q, lk$inv, lk$der"
    y = _d(run["columns"]["value"]) + (" / 100" if par["response_scale"] == "percent" else "")
    lines = [frame_lines(_pieces(run, plan, y)), "if (any(k$y == 0 | k$y == 1)) k$y <- (k$y * (nrow(k) - 1) + 0.5) / nrow(k)  # Smithson & Verkuilen 2006",
             _BETA_LINKS.get(link, f"lk <- make.link({_str(link)}); lk <- list(fun = lk$linkfun, inv = lk$linkinv, der = lk$mu.eta)"), f"# {ctx.t['ml']}", DESIGN_R, ML_R, BETA_R, f"o <- beta_fit({rhs})", *_whole(ctx, st, "beta_fit(~ 1)"),
             ctx.check("ν", prec["nu"], "exp(o$lnu)", 1e-4), ctx.check("ln ν, SE", prec["log_nu_se"], "o$lnu_se", 1e-3), ctx.check(ctx.t["pseudo_r2"], st["pseudo_r2"], "cor(lk$fun(k$y), o$eta)^2", 1e-4),
             f"b <- o$b; V <- o$V; q <- qnorm({1 - par['alpha'] / 2!r})", *plan.coefs(terms, par["parameter_tests"], rel=_REL, p=_Z_TAIL), *_term_tests(plan, terms, par["term_tests"], "beta_fit(f)"), LEVELS_R,
             *level_checks(plan, res, terms, rhs, call, _REL), *covariate_checks(plan, res, terms, rhs, call, _transform(given), _REL)]
    return lines + [f"if (requireNamespace(\"betareg\", quietly = TRUE)) {{ m <- betareg::betareg(y {rhs}, data = k, link = {_str(link)}, link.phi = \"log\"); print(summary(m))", "  " + ctx.check("betareg, log L", st["loglik"], "as.numeric(logLik(m))", 1e-6), "}"]


def _ordinal(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "loglik" not in st:
        return None
    plan, order = _plan(run, ctx), par["categories"]
    terms, logit = _terms(run, plan), par["link"] == "logit"
    rhs, rows = plan.rhs(terms), par["coefficients"]
    lines = [frame_lines(_pieces(run, plan, f"factor(as.character({_d(run['columns']['response'])}), levels = {_vec(order)}, ordered = TRUE)")), f"cdf <- {'plogis' if logit else 'pnorm'}; qf0 <- {'qlogis' if logit else 'qnorm'}", f"# {ctx.t['ml']}", DESIGN_R, ML_R, ORDINAL_R,
             f"o <- ord_fit({rhs})", *_whole(ctx, st, "ord_fit(~ 1)"), f"b <- o$b; V <- o$V; q <- qnorm({1 - par['alpha'] / 2!r})", *plan.coefs(terms, rows, rel=_REL, p=_Z_TAIL)]
    cuts = [{**r, "term": r["between"]} for r in par["thresholds"]]
    lines += [f"nm <- {_vec([r['term'] for r in cuts])}", _vector(ctx, ctx.t["threshold"], {r["term"]: r["estimate"] for r in cuts}, "setNames(o$theta, nm)", near(cuts, _REL)), _vector(ctx, f"{ctx.t['threshold']}, SE", {r["term"]: r["se"] for r in cuts}, "setNames(o$theta_se, nm)", 1e-3)]
    lines += _term_tests(plan, terms, par["term_tests"], "ord_fit(f)") + _categories(plan, par, terms, rhs)
    known = plan.coef_names(terms)
    for row in par["proportionality"]:
        if None not in row["slopes"].values():  # None — разделение: оценка уходит в бесконечность
            lines.append(_vector(ctx, row["event"], row["slopes"], f"setNames(coef(suppressWarnings(glm(terms(as.integer(k$y) > {row['key']} {rhs}, keep.order = TRUE), family = binomial({_str(par['link'])}), data = k, control = glm.control(epsilon = 1e-10, maxit = 300))))"
                                 f"[{_vec([known[t] for t in row['slopes']])}], {_vec(list(row['slopes']))})", 1e-5))
    method = "logistic" if logit else "probit"
    return lines + [f"if (requireNamespace(\"MASS\", quietly = TRUE)) {{ m <- MASS::polr(y {rhs}, data = k, method = {_str(method)}, Hess = TRUE, control = list(reltol = 1e-14, maxit = 5000)); print(summary(m))", "  " + ctx.check("MASS::polr, log L", st["loglik"], "as.numeric(logLik(m))", 1e-6), "}"]


def _categories(plan: Plan, par: dict, terms: list[Term], rhs: str) -> list[str]:
    """Вероятности категорий по уровням фактора: η — среднее по прочим факторам, ковариата — среднее."""
    ctx, used = plan.ctx, [k for k in ("blk", "A", "B") if any(k in t for t in terms)]
    lines = [f"G <- {plan.grid(used, 'mean(k$x)' if any('x' in t for t in terms) else '')}; X <- model.matrix(terms({rhs}, keep.order = TRUE), G)[, names(b), drop = FALSE]; e <- c(X %*% b)"]
    for key in [k for k in used if k != "blk"]:
        rows = [r for r in par["category_probabilities"] if r["factor"] == plan.names[key]]
        cells = {f"{r['level']}, {c}": v for r in rows for c, v in r["probabilities"].items()}
        lines += [f"h <- tapply(e, as.character(G${'a' if key == 'A' else 'b'}), mean); w <- sapply(h, function(v) diff(c(0, cdf(o$theta - v), 1)))",
                  _vector(ctx, f"{ctx.t['probability']}, {plan.names[key]}", cells, "setNames(c(w), paste0(rep(names(h), each = nlevels(k$y)), \", \", levels(k$y)))", 1e-3)]
    return lines


# --- GLMM ---------------------------------------------------------------------------------------------------

AGQ_R = """exact <- function(rhs, b, s) {  # −2 log L прямым интегрированием по случайному эффекту каждого уровня r1
  e <- c(model.matrix(terms(rhs, keep.order = TRUE), k)[, names(b), drop = FALSE] %*% b) + (if (is.null(k$lo)) 0 else k$lo)
  one <- function(i) {
    f <- function(u) sapply(u, function(v) sum(lf(k$y[i], if (is.null(k$m)) 1 else k$m[i], e[i] + s * v)) - v^2 / 2)
    top <- optimize(f, c(-20, 20), maximum = TRUE, tol = 1e-10); h <- 1 / sqrt(max(-(f(top$maximum + 1e-3) - 2 * f(top$maximum) + f(top$maximum - 1e-3)) / 1e-6, 1e-3))
    top$objective + log(integrate(function(u) exp(f(u) - top$objective), top$maximum - 10 * h, top$maximum + 10 * h, rel.tol = 1e-8, stop.on.error = FALSE)$value) - log(2 * pi) / 2
  }
  -2 * sum(sapply(split(seq_len(nrow(k)), k$r1), one))
}"""
_GLMM_REL = 8e-3  # lme4 ищет условную моду с допуском tolPwrss: его −2 log L бывает выше минимума на ~0.001


_LR_CLEAR = 0.05


def _glmm(run: dict, ctx: Ctx) -> Lines:
    """lme4::glmer на стандартизованной ковариате; оценки пересчитаны в исходную шкалу x."""
    res, c = run["result"], run["columns"]
    st, par = res["statistics"], res["parameters"]
    if "m2ll" not in st or "glmm_not_converged" in _codes(run):
        return None
    ctx.packages.add("lme4")
    plan = _plan(run, ctx)
    terms = _terms(run, plan)
    rhs, rand = plan.rhs(terms), [k for k, s in _RANDOM.items() if c.get(s)]
    groups = [":".join(rand[:i + 1]) for i in range(len(rand))] if par["random_structure"] == "nested" else rand
    pieces = _pieces(run, plan, _response(run)) | {k: _d(c[_RANDOM[k]]) for k in rand}
    lines = [_glmm_frame(run, pieces), DESIGN_R, *_glmm_fit(run, plan, terms, groups), *_glmm_whole(run, ctx, rhs, groups)]
    comps = par["variance_components"]
    lines += [f"nm <- {_vec([r['term'] for r in comps])}; v <- sapply({_vec(groups)}, function(i) lme4::VarCorr(m)[[i]][1, 1])", _vector(ctx, "σ²", {r["term"]: r["variance"] for r in comps}, "setNames(v, nm)", {r["term"]: float(f"{min(1.0, max(5e-3, 1e-5 / max(r['variance'], 1e-300))):.2g}") for r in comps})]
    if "glmm_boundary" in _codes(run):  # σ² = 0: гессиан на границе не определён, SE у lme4 другие
        return lines + [_vector(ctx, "", {r["term"]: r["estimate"] for r in par["parameter_tests"]}, f"setNames(b[{_vec([plan.coef_names(terms)[r['term']] for r in par['parameter_tests']])}], {_vec([r['term'] for r in par['parameter_tests']])})", near(par["parameter_tests"], _GLMM_REL))]
    link = _str(par["link"])
    lines += [f"q <- qnorm({1 - par['alpha'] / 2!r}); lk <- make.link({link})", *plan.coefs(terms, par["parameter_tests"], rel=_GLMM_REL, p=_Z_TAIL), *_glmm_ratio(plan, terms, res), *_wald(plan, terms, par["wald_terms"]), LEVELS_R, *level_checks(plan, res, terms, rhs, "b, V, q, lk$linkinv, lk$mu.eta", _GLMM_REL)]
    return lines + _modes(ctx, par, groups)


def _glmm_frame(run: dict, pieces: dict[str, str]) -> str:
    par, given = run["result"]["parameters"], run.get("params") or {}
    head = frame_lines(pieces)
    if par["distribution"] == "binomial" and "m" not in pieces:
        head += f"; k$m <- {1 if par.get('success') is not None else int(given.get('n_trials') or 1)}"
    return head + ("; k$lo <- log(k$e)" if "e" in pieces else "")


def _glmm_fit(run: dict, plan: Plan, terms: list[Term], groups: list[str]) -> list[str]:
    par, rhs = run["result"]["parameters"], plan.rhs(terms)
    left = "cbind(y, m - y)" if par["distribution"] == "binomial" else "y"
    offset = " + offset(lo)" if run["columns"].get("exposure") else ""
    has_x = any("x" in t for t in terms)
    lines = [f"ks <- {'transform(k, x = (x - mean(x)) / sd(x))' if has_x else 'k'}  # {plan.ctx.t['scaled_x']}" if has_x else "ks <- k",
             f"try_fit <- function(rand, f, tol) lme4::glmer(as.formula(paste(\"{left} ~\", deparse1(f[[2]]), \"{offset} +\", rand)), data = ks, family = {par['distribution']}({_str(par['link'])}), nAGQ = {par.get('n_agq', 1)}, control = lme4::glmerControl(optimizer = \"bobyqa\", tolPwrss = tol, optCtrl = list(maxfun = 1e5, rhoend = 1e-9)))",
             f"fit <- function(rand, f = {rhs}) tryCatch(try_fit(rand, f, 1e-10), error = function(e) try_fit(rand, f, 1e-7))  # {plan.ctx.t['pirls']}",
             f"rand <- {_vec([f'(1 | {g})' for g in groups])}; m <- fit(paste(rand, collapse = \" + \")); suppressWarnings(print(summary(m)))"]
    return lines + [f"Xs <- design({rhs}, ks); X <- design({rhs}, k); A <- solve(qr.solve(Xs, X)); b <- setNames(c(A %*% lme4::fixef(m)[colnames(Xs)]), colnames(X)); V <- A %*% as.matrix(vcov(m))[colnames(Xs), colnames(Xs)] %*% t(A); dimnames(V) <- list(names(b), names(b))"]


def _glmm_whole(run: dict, ctx: Ctx, rhs: str, groups: list[str]) -> list[str]:
    """−2 log L (Лаплас — logLik lme4, квадратура — прямое интегрирование), LR дисперсий, сверхдисперсия."""
    st, par = run["result"]["statistics"], run["result"]["parameters"]
    over, comps, agq = par["overdispersion"], par["variance_components"], par.get("n_agq", 1) > 1
    left, offset = "cbind(y, m - y)" if par["distribution"] == "binomial" else "y", " + offset(lo)" if run["columns"].get("exposure") else ""
    lines = [f"d0 <- -2 * as.numeric(logLik(glm(as.formula(paste(\"{left} ~\", deparse1(({rhs})[[2]]), \"{offset}\")), data = k, family = {par['distribution']}({_str(par['link'])}), control = glm.control(epsilon = 1e-10, maxit = 200))))", ctx.check("−2 log L, GLM", par["glm_m2ll"], "d0")]
    if agq:
        density = f"dbinom(y, m, make.link({_str(par['link'])})$linkinv(e), log = TRUE)" if par["distribution"] == "binomial" else "dpois(y, exp(e), log = TRUE)"
        lines += [f"# {ctx.t['agq']}", f"lf <- function(y, m, e) {density}", AGQ_R, f"d1 <- exact({rhs}, b, sqrt(lme4::VarCorr(m)[[1]][1, 1]))"]
    else:
        lines.append("d1 <- -2 * as.numeric(logLik(m))")
    lines += [ctx.check("−2 log L", st["m2ll"], "d1", 1e-5), ctx.check("AIC", st["aic"], f"d1 + 2 * (length(b) + {len(groups)})", 1e-5)]
    if st["lr_random"] > _LR_CLEAR:  # у LR ≈ 0 шестой знак −2 log L меняет P от 0.5 до 1
        k = len(groups)
        lines.append(ctx.check_p("P (σ² = 0)", st["p_random"], f"sum(choose({k}, 1:{k}) / 2^{k} * pchisq(d0 - d1, 1:{k}, lower.tail = FALSE))", 1e-3))
    if len(groups) > 1:
        rows = [{"term": r["term"], "deviance": r["lr"]} for r in comps]
        lines += ["z <- sapply(seq_along(rand), function(i) -2 * as.numeric(logLik(fit(paste(rand[-i], collapse = \" + \")))) - d1)", _vector(ctx, "LR", {r["term"]: r["deviance"] for r in rows}, f"setNames(pmax(z, 0), {_vec([r['term'] for r in rows])})", {r["term"]: float(f"{min(1.0, max(1e-4, 2e-3 / max(r['deviance'], 1e-300))):.2g}") for r in rows})]
    return lines + [ctx.check("χ² (Pearson)", over["chi2"], "sum(residuals(m, \"pearson\")^2)", 5e-3)]


def _glmm_ratio(plan: Plan, terms: list[Term], res: dict) -> list[str]:
    """Отношение правдоподобия glmer: пары (lr_p) и члены, у которых теста Вальда нет."""
    rows = [r for r in res["parameters"]["wald_terms"] if r.get("lr_test")]
    if not rows and not has_ratio(res):
        return []
    labels = {plan.label(t): i for i, t in enumerate(terms, start=1)}
    lines = [UNDER_R, "lr0 <- function(X0) { ks$X0 <<- qr.Q(qr(X0)) * sqrt(nrow(X0)); max(2 * as.numeric(logLik(m) - logLik(fit(paste(rand, collapse = \" + \"), ~ 0 + X0))), 0) }; lr_p <- function(X0) pchisq(lr0(X0), 1, lower.tail = FALSE)"]
    for r in rows:
        lines += [f"s <- lr0(X[, attr(X, \"assign\") != {labels[r['term']]}, drop = FALSE])", plan.ctx.check(f"{r['term']}: LR", r["chi2"], "s", float(f"{min(1.0, max(1e-4, 5e-3 / max(r['chi2'], 1e-300))):.2g}")),
                  plan.ctx.check_p(f"{r['term']}: P (LR)", r["p"], f"pchisq(s, {r['df']}, lower.tail = FALSE)", 1e-2)]
    return lines


def _wald(plan: Plan, terms: list[Term], rows: list[dict]) -> list[str]:
    ctx, labels = plan.ctx, {plan.label(t): i for i, t in enumerate(terms, start=1)}
    rows = [r for r in rows if not r.get("lr_test") and r["chi2"] is not None]
    if not rows:
        return []
    at = ", ".join(str(labels[r["term"]]) for r in rows)
    return [f"w <- sapply(c({at}), function(i) {{ j <- which(attr(X, \"assign\") == i); c(b[j] %*% solve(V[j, j], b[j])) }})", _vector(ctx, "χ² (Wald)", {r["term"]: r["chi2"] for r in rows}, f"setNames(w, {_vec([r['term'] for r in rows])})", {r["term"]: float(f"{min(1.0, max(2e-2, 2e-2 / max(r['chi2'], 1e-300)**0.5)):.2g}") for r in rows})]


def _modes(ctx: Ctx, par: dict, groups: list[str]) -> list[str]:
    """Условные моды уровней (ranef) — первые MAX_MODES каждого члена."""
    lines = []
    for comp, group in zip(par["variance_components"], groups):
        rows = [{**r, "term": r["level"].replace(":", "."), "se": max(r["sd"], 1e-12)} for r in par["conditional_modes"] if r["term"] == comp["term"]][:MAX_MODES]
        lines += [f"h <- lme4::ranef(m)[[{_str(group)}]]", _vector(ctx, f"{ctx.t['mode']}, {comp['term']}", {r["term"]: r["b"] for r in rows}, "setNames(h[, 1], gsub(\":\", \".\", rownames(h), fixed = TRUE))", near(rows, 2e-2, "b"))]
    return lines


MODELS: dict[str, Callable[[dict, Ctx], Lines]] = {
    "glm_analysis": _glm, "count_regression": _count, "beta_regression": _beta, "ordinal_regression": _ordinal, "glmm_analysis": _glmm,
}
