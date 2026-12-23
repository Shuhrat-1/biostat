"""R-шаблоны регрессии (гл. 12–17 Welham): прямая, кривые, несколько переменных, группы и ковариата.

Таблица прогона k: отклик y (на шкале анализа), x или x1 … xq, факторы под короткими именами. Модели —
lm() и nls(); где в R нет готовой величины (Филлер, статистика Кука C, амплитуда и фаза) — формула.
AIC и SBC — по книге: N ln RSS + 2p; extractAIC в R меньше на N ln N, разности моделей те же.
"""

from __future__ import annotations

from collections.abc import Callable

from core.export_r_base import Ctx, _d, _named, _num, _rescaled, _str, _vec, _vector
from core.export_r_design import near
from core.stats.regression_checks import _folds
from core.stats.response_surface import surface_terms, term_name

Lines = list[str] | None
QUALITY_R = ("quality <- function(rss, y, p) { n <- length(y); t <- sum((y - mean(y))^2); c(\"R²\" = 1 - rss / t, \"R² adj\" = 1 - rss / (n - p) / (t / (n - 1)),\n"
             "  AIC = n * log(rss) + 2 * p, SBC = n * log(rss) + p * log(n)) }")
PRED_R = """pred <- function(fit, new, a) {
  m <- predict(fit, new, interval = "confidence", level = 1 - a); o <- predict(fit, new, interval = "prediction", level = 1 - a)
  cbind(fitted = m[, 1], mean_lower = m[, 2], mean_upper = m[, 3], new_lower = o[, 2], new_upper = o[, 3])
}"""
ERRORS_R = """errors <- function(y, p) { e <- y - p; m <- mean(y); s <- sqrt(mean(e^2))
  c(PB = mean(e), MAD = mean(abs(e)), MSEP = mean(e^2), RMSE = s, "PB, %" = 100 * mean(e) / m, "MAD, %" = 100 * mean(abs(e)) / m, "RMSE, %" = 100 * s / m) }"""
_ERRORS = {"pb": "PB", "mad": "MAD", "msep": "MSEP", "rmse": "RMSE", "pb_pct": "PB, %", "mad_pct": "MAD, %", "rmse_pct": "RMSE, %"}
_QUALITY = {"r_squared": "R²", "adj_r_squared": "R² adj", "aic": "AIC", "sbc": "SBC"}
CURVES_R = {"exponential": ("al + be * exp(-ga * x)", ("al", "be", "ga")), "inverse_linear": ("al + be / (1 + ga * x)", ("al", "be", "ga")),
            "logistic": ("al + be / (1 + exp(-ga * (x - de)))", ("al", "be", "ga", "de")), "gompertz": ("al + be * exp(-exp(-ga * (x - de)))", ("al", "be", "ga", "de")),
            "power": ("al + be * x^th", ("al", "be", "th"))}


# --- Общее --------------------------------------------------------------------------------------------


def _xy(run: dict, x_kind: str = "none", x_offset: float = 0.0) -> str:
    """Пары без пропусков; номер строки файла — для сверок по наблюдениям."""
    c, par = run["columns"], run["result"]["parameters"]
    y = _rescaled(_d(c["y"]), par.get("transform") or "none", par.get("offset") or 0)
    return f"k <- na.omit(data.frame(row = seq_len(nrow(d)), x = {_rescaled(_d(c['x']), x_kind, x_offset)}, y = {y}))"


def _several(run: dict, names: list[str], factors: dict[str, str] | None = None) -> str:
    """Отклик, x1 … xq и факторы (короткое имя → колонка)."""
    par = run["result"]["parameters"]
    y = _rescaled(_d(run["columns"].get("y") or run["columns"]["value"]), par.get("transform") or "none", par.get("offset") or 0)
    cols = [f"x{i} = {_d(name)}" for i, name in enumerate(names, start=1)] + [f"{short} = {_d(col)}" for short, col in (factors or {}).items()]
    return f"k <- droplevels(na.omit(data.frame(row = seq_len(nrow(d)), y = {y}, {', '.join(cols)})))"


def _key(rows: list[dict], field: str, name: str = "term") -> dict:
    return {str(r[name]): r.get(field) for r in rows}


def _bound(rows: list[dict], key: str, name: str, tol: float) -> float | dict[str, float]:
    """Допуск: 1e-6 относительно или 1e-6 SE — у границы ДИ около нуля относительный слишком узок."""
    return tol if tol != 1e-6 or not rows or not rows[0].get("se") else near(rows, 1e-6, key, name)


def _coefs(ctx: Ctx, rows: list[dict], alpha: float, name: str = "term", tol: float = 1e-6, cf: str = "summary(fit)$coefficients") -> list[str]:
    """Оценки, SE, P и ДИ по порядку коэффициентов модели fit."""
    lines = [f"cf <- {cf}; q <- qt({1 - alpha / 2!r}, df.residual(fit)); nm <- {_vec([r[name] for r in rows])}",
             _vector(ctx, "", _key(rows, "estimate", name), "setNames(unname(cf[, 1]), nm)", _bound(rows, "estimate", name, tol)), _vector(ctx, "SE", _key(rows, "se", name), "setNames(unname(cf[, 2]), nm)", tol)]
    if rows and rows[0].get("p") is not None:
        lines.append(_vector(ctx, "P", _key(rows, "p", name), "setNames(unname(cf[, 4]), nm)", 1e-6 if tol == 1e-6 else 1e-3, p=True))
    if rows and rows[0].get("ci_lower") is not None:
        lines += [_vector(ctx, ctx.t["ci_lower"], _key(rows, "ci_lower", name), "setNames(unname(cf[, 1] - q * cf[, 2]), nm)", _bound(rows, "ci_lower", name, tol)),
                  _vector(ctx, ctx.t["ci_upper"], _key(rows, "ci_upper", name), "setNames(unname(cf[, 1] + q * cf[, 2]), nm)", _bound(rows, "ci_upper", name, tol))]
    return lines


def _quality(ctx: Ctx, st: dict, rss: str = "deviance(fit)", p: str = "length(coef(fit))", tol: float = 1e-6, what: str = "") -> str:
    return _vector(ctx, what, {label: st.get(key) for key, label in _QUALITY.items()}, f"quality({rss}, k$y, {p})", tol)


def _sequential(ctx: Ctx, rows: list[dict], what: str = "") -> list[str]:
    """Строки anova() по порядку членов; члены без df в R не печатаются — их нет и в сверке."""
    kept = [r for r in rows if r["term"] != "Total" and r["df"]]
    names, head = [r["term"] for r in kept], f"{what}, " if what else ""
    tested = [r for r in kept if r.get("p") is not None]
    return [f"nm <- {_vec(names)}", _vector(ctx, f"{head}SS", _key(kept, "ss"), "setNames(tab$`Sum Sq`, nm)"), _vector(ctx, f"{head}F", _key(tested, "F"), "setNames(tab$`F value`, nm)"),
            _vector(ctx, f"{head}P", _key(tested, "p"), "setNames(tab$`Pr(>F)`, nm)", p=True)]


def _lack(ctx: Ctx, st: dict) -> list[str]:
    """Неадекватность: модель против своей средней на каждый уровень x."""
    if st.get("F_lack_of_fit") is None:
        return []
    return ["lf <- lm(y ~ factor(x), data = k); g <- df.residual(fit) - df.residual(lf); f <- (deviance(fit) - deviance(lf)) / g / sigma(lf)^2",
            ctx.check(f"{ctx.t['lack']}: F", st["F_lack_of_fit"], "f"), ctx.check_p(f"{ctx.t['lack']}: P", st["p_lack_of_fit"], "pf(f, g, df.residual(lf), lower.tail = FALSE)")]


def _p_of_f(ctx: Ctx, res: dict, fit: str) -> str:
    """P всей модели: summary.lm печатает его, но не хранит."""
    return ctx.check_p("P", res["p_value"], f"local({{ f <- summary({fit})$fstatistic; pf(f[1], f[2], f[3], lower.tail = FALSE) }})")


_BANDS = ("fitted", "mean_lower", "mean_upper", "new_lower", "new_upper")


def _predictions(ctx: Ctx, rows: list[dict], alpha: float, new: str) -> list[str]:
    """Предсказания с ДИ среднего и нового наблюдения; new — таблица новых точек."""
    if not rows:
        return []
    names = [", ".join(f"{k} = {v:g}" for k, v in r["point"].items()) if "point" in r else f"x = {r['x']:g}" for r in rows]
    lines = [PRED_R, f"pr <- pred(fit, {new}, {alpha!r}); nm <- {_vec(names)}"]
    return lines + [_vector(ctx, ctx.t[f"pred_{b}"], dict(zip(names, (r[b] for r in rows))), f"setNames(unname(pr[, \"{b}\"]), nm)") for b in _BANDS]


def _points(rows: list[dict]) -> str:
    return "c(" + ", ".join(_num(r["x"]) for r in rows) + ")"


def _curve(ctx: Ctx, par: dict, alpha: float) -> list[str]:
    """Пять точек нарисованной кривой с полосой ДИ среднего."""
    curve = par.get("curve") or {}
    if not curve.get("lower"):
        return []
    rows = [{"x": curve["x"][i], "fitted": curve["fitted"][i], "mean_lower": curve["lower"][i], "mean_upper": curve["upper"][i]} for i in (0, 25, 50, 75, 100)]
    names = [f"x = {r['x']:.4g}" for r in rows]
    if len(set(names)) < len(names):
        return []
    lines = [f"cu <- predict(fit, data.frame(x = {_points(rows)}), interval = \"confidence\", level = {1 - alpha!r}); nm <- {_vec(names)}"]
    return lines + [_vector(ctx, f"{ctx.t['curve']}, {ctx.t[f'pred_{b}']}", dict(zip(names, (r[b] for r in rows))), f"setNames(unname(cu[, {i}]), nm)", 1e-5)
                    for i, b in enumerate(_BANDS[:3], start=1)]


# --- Прямая ---------------------------------------------------------------------------------------------


def _details(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "F_model" not in st:
        return None
    origin, alpha = par["through_origin"], par["alpha"]
    tests = par["parameter_tests"]
    lines = [_xy(run), f"fit <- lm(y ~ {'0 + ' if origin else ''}x, data = k); print(summary(fit))", *_coefs(ctx, [{k: v for k, v in r.items() if k != "p"} for r in tests], alpha, "parameter"),
             f"t0 <- (cf[, 1] - c({', '.join(_num(r['null']) for r in tests)})) / cf[, 2]", _vector(ctx, "P", _key(tests, "p", "parameter"), "setNames(2 * pt(-abs(unname(t0)), df.residual(fit)), nm)", p=True),
             ctx.check("s²", st["ms_resid"], "sigma(fit)^2")]
    rows = {r["term"]: r for r in par["anova_table"]}
    pure = rows.get("Pure error")
    lines += _lack(ctx, st)
    err = ("sigma(lf)^2", "df.residual(lf)") if pure else ("sigma(fit)^2", "df.residual(fit)")
    lines += [f"f <- anova(fit)$`Mean Sq`[1] / {err[0]}", ctx.check("F", rows["Model"]["F"], "f"), ctx.check_p("P (F)", rows["Model"]["p"], f"pf(f, 1, {err[1]}, lower.tail = FALSE)")]
    if origin:
        lines.append(ctx.check("R² (emp)", st["r_squared_emp"], "1 - deviance(fit) / sum((k$y - mean(k$y))^2)"))
    else:
        lines += [ctx.check("R²", st["r_squared"], "summary(fit)$r.squared"), ctx.check("R² adj", st["adj_r_squared"], "summary(fit)$adj.r.squared")]
    if scaled := par.get("scaled"):
        z = "(x - mean(x)) / sd(x)" if scaled["scaling"] == "standardized" else "x - mean(x)"
        lines += [f"z <- summary(lm(y ~ z, data = transform(k, z = {z})))$coefficients",
                  *[ctx.check(f"{ctx.t['scaled']}: {ctx.t[w]}{e}", scaled[w + s], f"z[{i}, {j}]") for i, w in ((1, "intercept"), (2, "slope")) for j, s, e in ((1, "", ""), (2, "_se", ", SE"))]]
    return lines + _predictions(ctx, par["predictions"], alpha, f"data.frame(x = {_points(par['predictions'])})")


def _inverse(run: dict, ctx: Ctx) -> Lines:
    """Пределы Филлера — корни квадратного уравнения (y₀ − a − bx)² = t²·(s²/r + Var(a + bx))."""
    res = run["result"]
    par, rows = res["parameters"], res["parameters"].get("calibration")
    if not rows:
        return None
    lines = [_xy(run), "fit <- lm(y ~ x, data = k); print(summary(fit)); b <- unname(coef(fit)); V <- unname(vcov(fit))", f"q <- qt({1 - par['alpha'] / 2!r}, df.residual(fit)); r <- {par['replicates']}", f"# {ctx.t['fieller']}",
             "limits <- function(y0) { A <- b[2]^2 - q^2 * V[2, 2]; B <- -2 * b[2] * (y0 - b[1]) - 2 * q^2 * V[1, 2]; C <- (y0 - b[1])^2 - q^2 * (sigma(fit)^2 / r + V[1, 1])\n"
             "  sort((-B + c(-1, 1) * sqrt(B^2 - 4 * A * C)) / (2 * A)) }", ctx.check("g", rows[0]["g"], "(q / (b[2] / sqrt(V[2, 2])))^2")]
    for row in rows:
        name = f"x({row['y_new']:g})"
        lines.append(ctx.check(name, row["x_hat"], f"({_num(row['y_new'])} - b[1]) / b[2]"))
        if row["g"] < 1:
            lines += [f"l <- limits({_num(row['y_new'])})", ctx.check(f"{name}: {ctx.t['ci_lower']}", row["lower"], "l[1]"), ctx.check(f"{name}: {ctx.t['ci_upper']}", row["upper"], "l[2]")]
    return lines


def _line_model(par: dict) -> str:
    return "y ~ 0 + x" if par["through_origin"] == "yes" else "y ~ x"


def _diagnostics(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if not par.get("observations"):
        return None
    lines = [_xy(run, par["x_transform"], par["x_offset"]), f"fit <- lm({_line_model(par)}, data = k); n <- nrow(k); p <- length(coef(fit)); row.names(k) <- k$row",
             "h <- unname(hatvalues(fit)); rs <- unname(rstandard(fit)); rd <- unname(rstudent(fit)); D <- unname(cooks.distance(fit)); C <- abs(unname(dffits(fit))) * sqrt((n - p) / p)", f"# {ctx.t['cook_c']}",
             ctx.check(ctx.t["max_h"], st["max_leverage"], "max(h)"), ctx.check(ctx.t["max_c"], st["max_modified_cook"], "max(C)"), ctx.check(ctx.t["max_del"], st["max_abs_deletion_residual"], "max(abs(rd))"),
             ctx.check("h > 2p/N", st["n_high_leverage"], "sum(h > 2 * p / n)"), ctx.check("|r(i)| > 2", st["n_outlier"], "sum(abs(rd) > 2)"),
             ctx.check("C > 2√((N − p)/N)", st["n_influential"], "sum(C > 2 * sqrt((n - p) / n))"), ctx.check("D > 1", st["n_cook_d_gt_1"], "sum(D > 1)")]
    shown = ([o for o in par["observations"] if o["influential"] or o["outlier"]] or par["observations"])[:6]
    for what, key, r in (("h", "leverage", "h"), (ctx.t["std_res"], "std_residual", "rs"), (ctx.t["del_res"], "deletion_residual", "rd"), ("D", "cook_d", "D"), ("C", "modified_cook", "C")):
        lines.append(_vector(ctx, what, {f"{ctx.t['line_no']} {o['row']}": o[key] for o in shown}, f"setNames({r}, paste({_str(ctx.t['line_no'])}, k$row))"))
    if refit := par.get("refit_without_influential"):
        lines.append(f"z <- summary(lm({_line_model(par)}, data = k[C <= 2 * sqrt((n - p) / n), ]))$coefficients")
        for i, row in enumerate(refit["parameters"], start=1):
            lines += [ctx.check(f"{ctx.t['without']}: {ctx.t[row['parameter']]}", row["without"], f"z[{i}, 1]"), ctx.check(f"{ctx.t['without']}: {ctx.t[row['parameter']]}, SE", row["se_without"], f"z[{i}, 2]")]
    return lines


def _int_vec(values: list) -> str:
    return "c(" + ", ".join(str(int(v)) for v in values) + ")"


def _line_cv(run: dict, ctx: Ctx) -> Lines:
    """Разбиение на части взято с сайта (генератор NumPy), подгонки и ошибки прогноза — в R."""
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    table = par.get("discrepancies")
    if not table:
        return None
    lines = [_xy(run, par["x_transform"], par["x_offset"]), f"# {ctx.t['folds']}", f"row <- {_int_vec([r['row'] for r in table])}; fold <- {_int_vec([r['fold'] for r in table])}",
             f"p <- unlist(lapply(unique(fold), function(f) {{ o <- row[fold == f]; setNames(predict(lm({_line_model(par)}, data = k[!(k$row %in% o), ]), k[match(o, k$row), ]), o) }}))",
             "y <- k$y[match(row, k$row)]; p <- p[as.character(row)]", ERRORS_R, _vector(ctx, "", {label: st.get(key) for key, label in _ERRORS.items()}, "errors(y, p)"),
             ctx.check(ctx.t["full_s2"], st["ms_resid_full"], f"sigma(lm({_line_model(par)}, data = k))^2")]
    if "press" in st:
        lines += [f"o <- lm({_line_model(par)}, data = k)", ctx.check("PRESS", st["press"], "sum((resid(o) / (1 - hatvalues(o)))^2)")]
    if training := par.get("training"):
        lines += [f"fit <- lm({_line_model(par)}, data = k[!(k$row %in% row), ])", *_coefs(ctx, training["parameters"], 0.05, "parameter"), ctx.check("s", training["s"], "sigma(fit)")]
    return lines


# --- Кривые ----------------------------------------------------------------------------------------------


def _x_transform(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "F_model" not in st:
        return None
    alpha, offset = par["alpha"], par["x_offset"]
    w = lambda kind: _rescaled("x", kind, offset)  # noqa: E731
    lines = [_xy(run), f"fit <- lm(y ~ I({w(par['x_transform'])}), data = k); print(summary(fit)); tab <- anova(fit)", QUALITY_R, *_coefs(ctx, par["parameter_tests"], alpha),
             ctx.check("F", st["F_model"], "tab$`F value`[1]"), ctx.check_p("P", res["p_value"], "tab$`Pr(>F)`[1]"), _quality(ctx, st), *_lack(ctx, st), f"# {ctx.t['alternatives']}"]
    for row in par["alternatives"]:
        if not row["chosen"]:
            lines.append(_quality(ctx, row, f"deviance(lm(y ~ I({w(row['x_transform'])}), data = k))", "2", what=row["x_transform"]))
    return lines + _predictions(ctx, par["predictions"], alpha, f"data.frame(x = {_points(par['predictions'])})") + _curve(ctx, par, alpha)


def _polynomial(run: dict, ctx: Ctx) -> Lines:
    """Полином — lm с poly(x, q, raw = TRUE); последовательные SS степеней и ортогональный базис — poly(x, q)."""
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "F_model" not in st:
        return None
    q, alpha = par["degree"], par["alpha"]
    tol = 1e-6 if q <= 3 else 1e-4  # выше порядок — сырые степени почти зависимы
    seq = [r for r in par["anova_table"] if r["term"].startswith("+ ")]
    lines = [_xy(run), QUALITY_R, f"fit <- lm(y ~ poly(x, {q}, raw = TRUE), data = k, tol = 1e-14); print(summary(fit))", *_coefs(ctx, par["raw_parameters"], alpha, tol=tol),
             f"o <- lm(y ~ poly(x, {q}), data = k); z <- summary(o)$coefficients[-1, , drop = FALSE]; nm <- {_vec([r['term'] for r in seq])}  # {ctx.t['orthogonal']}",
             _vector(ctx, "SS", _key(seq, "ss"), "setNames(unname(z[, 1])^2, nm)"), _vector(ctx, "P", _key(seq, "p"), "setNames(unname(z[, 4]), nm)", p=True),
             ctx.check("F", st["F_model"], "summary(o)$fstatistic[1]"), _p_of_f(ctx, res, "o"), _quality(ctx, st, "deviance(o)"), *_lack(ctx, st)]
    if par["basis"] == "centred":
        rows = par["parameter_tests"]
        lines += [f"z <- summary(lm(y ~ poly(x - mean(x), {q}, raw = TRUE), data = k, tol = 1e-14))$coefficients; nm <- {_vec([r['term'] for r in rows])}",
                  _vector(ctx, "", _key(rows, "estimate"), "setNames(unname(z[, 1]), nm)", tol), _vector(ctx, "SE", _key(rows, "se"), "setNames(unname(z[, 2]), nm)", tol)]
    if par["vif"] and par["basis"] != "orthogonal":
        v = "k$x - mean(k$x)" if par["basis"] == "centred" else "k$x"
        lines += [f"z <- lm(y ~ poly({v}, {q}, raw = TRUE), data = k, tol = 1e-14); nm <- {_vec([r['variable'] for r in par['vif']])}",
                  _vector(ctx, "VIF", _key(par["vif"], "vif", "variable"), f"setNames(unname(diag(vcov(z))[-1]) / sigma(z)^2 * colSums(scale(outer({v}, 1:{q}, \"^\"), scale = FALSE)^2), nm)", max(tol, 1e-5))]
    lines.append(f"fit <- o  # {ctx.t['poly_predict']}")
    return lines + _predictions(ctx, par["predictions"], alpha, f"data.frame(x = {_points(par['predictions'])})") + _curve(ctx, par, alpha)


def _trigonometric(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "F_model" not in st:
        return None
    alpha, harmonics, free = par["alpha"], par["harmonics"], par.get("period_estimate")
    lines = [_xy(run), QUALITY_R]
    if free:
        lines += _free_period(par, free, st, ctx)
    period = "w" if free else _num(par["period"])
    terms = " + ".join(f"I(sin(2 * pi * {h} * x / {period})) + I(cos(2 * pi * {h} * x / {period}))" for h in range(1, harmonics + 1))
    lines.append(f"fit <- lm(y ~ {terms}, data = k); print(summary(fit))")
    if not free:
        lines += [*_coefs(ctx, par["parameter_tests"], alpha), "tab <- anova(fit); s <- tab$`Sum Sq`", _quality(ctx, st),
                  ctx.check("F", st["F_model"], "summary(fit)$fstatistic[1]"), _p_of_f(ctx, res, "fit"), *_lack(ctx, st), "b <- unname(coef(fit)); V <- unname(vcov(fit))"]
        for row in par["anova_table"][:harmonics]:
            h = int(row["term"].split()[-1])
            lines += [ctx.check(f"{ctx.t['harmonic']} {h}: SS", row["ss"], f"s[{2 * h - 1}] + s[{2 * h}]"),
                      ctx.check_p(f"{ctx.t['harmonic']} {h}: P", row["p"], f"pf((s[{2 * h - 1}] + s[{2 * h}]) / 2 / sigma(fit)^2, 2, df.residual(fit), lower.tail = FALSE)")]
    for row in par["harmonics_table"]:
        h, name = row["harmonic"], f"{ctx.t['harmonic']} {row['harmonic']}"
        lines += [f"i <- c({2 * h}, {2 * h + 1}); a <- sqrt(sum(b[i]^2)); ph <- atan2(-b[i[2]], b[i[1]]) %% (2 * pi); g1 <- b[i] / a; g2 <- c(b[i[2]], -b[i[1]]) / a^2",
                  ctx.check(f"{name}: {ctx.t['amplitude']}", row["amplitude"], "a", 1e-5), ctx.check(f"{name}: {ctx.t['amplitude']}, SE", row["se_amplitude"], "sqrt(c(g1 %*% V[i, i] %*% g1))", 1e-4 if free else 1e-6),
                  ctx.check(f"{name}: {ctx.t['phase']}", row["phase_time"], f"ph * {period} / (2 * pi * {h})", 1e-5), ctx.check(f"{name}: {ctx.t['phase']}, SE", row["se_phase_time"], f"sqrt(c(g2 %*% V[i, i] %*% g2)) * {period} / (2 * pi * {h})", 1e-4 if free else 1e-6)]
    return lines + ([] if free else _predictions(ctx, par["predictions"], alpha, f"data.frame(x = {_points(par['predictions'])})") + _curve(ctx, par, alpha))


def _free_period(par: dict, free: dict, st: dict, ctx: Ctx) -> list[str]:
    """Период — параметр: nls от округлённых оценок; b и V дальше берутся из неё."""
    rows, harmonics = par["parameter_tests"], par["harmonics"]
    names = ["b0", *[f"{f}{h}" for h in range(1, harmonics + 1) for f in ("s", "c")]]
    body = " + ".join(f"s{h} * sin(2 * pi * {h} * x / w) + c{h} * cos(2 * pi * {h} * x / w)" for h in range(1, harmonics + 1))
    start = ", ".join(f"{n} = {_rough(r['estimate'])}" for n, r in zip(names, rows)) + f", w = {_rough(free['estimate'])}"
    return [f"nl <- nls(y ~ b0 + {body}, data = k, start = list({start}), control = nls.control(maxiter = 200, tol = 1e-6, warnOnly = TRUE)); print(summary(nl))",
            f"b <- unname(coef(nl)); V <- unname(vcov(nl)); w <- b[{len(names) + 1}]; z <- summary(nl)$coefficients; nm <- {_vec([r['term'] for r in rows])}",
            ctx.check(ctx.t["period"], free["estimate"], "w", 1e-6), ctx.check(f"{ctx.t['period']}, SE", free["se"], f"z[{len(names) + 1}, 2]", 1e-4),
            _vector(ctx, "", _key(rows, "estimate"), f"setNames(b[1:{len(names)}], nm)", 1e-4), _vector(ctx, "SE", _key(rows, "se"), f"setNames(unname(z[1:{len(names)}, 2]), nm)", 1e-4),
            _quality(ctx, st, "deviance(nl)", str(len(names) + 1))]


def _rough(value: float) -> str:
    """Начальное значение: оценка до трёх значащих цифр — nls всё равно должна сойтись сама."""
    return repr(float(f"{value:.3g}"))


def _nonlinear(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "F_model" not in st:
        return None
    body, names = CURVES_R[par["model"]]
    rows, alpha = par["parameter_tests"], par["alpha"]
    start = ", ".join(f"{n} = {_rough(r['estimate'])}" for n, r in zip(names, rows))
    lines = [_xy(run), QUALITY_R, f"fit <- nls(y ~ {body}, data = k, start = list({start}), control = nls.control(maxiter = 500, tol = 1e-6, warnOnly = TRUE)); print(summary(fit))",
             *_coefs(ctx, rows, alpha, tol=1e-4), _quality(ctx, st, tol=1e-6), ctx.check("s²", st["ms_resid"], "sigma(fit)^2"),
             "t <- sum((k$y - mean(k$y))^2); g <- length(coef(fit)) - 1; f <- (t - deviance(fit)) / g / sigma(fit)^2", ctx.check("F", st["F_model"], "f"),
             ctx.check_p("P", res["p_value"], "pf(f, g, df.residual(fit), lower.tail = FALSE)", 1e-5), "V <- vcov(fit); b <- coef(fit)"]
    zero = ", ".join(["0"] * (len(names) - 2))
    grads = {"value_at_0": f"c(1, 1, {zero})", "asymptote": f"c(1, 0, {zero})", "lower_asymptote": f"c(1, 0, {zero})", "upper_asymptote": f"c(1, 1, {zero})", "value_at_delta": f"c(1, 0.5, {zero})"}
    for row in par["derived"]:
        if g := grads.get(row["quantity"]):
            lines += [f"g <- {g}", ctx.check(row["quantity"], row["estimate"], "sum(g * b)", 1e-4), ctx.check(f"{row['quantity']}: SE", row["se"], "sqrt(c(g %*% V %*% g))", 1e-4)]
        elif row["quantity"] == "phi":
            lines += [ctx.check("phi", row["estimate"], "exp(-b[3])", 1e-4), ctx.check("phi: SE", row["se"], "exp(-b[3]) * sqrt(V[3, 3])", 1e-4)]
    if par["predictions"]:
        pts, args = par["predictions"], ", ".join(names)
        nm = [f"x = {r['x']:g}" for r in pts]
        lines += [f"fn <- deriv(~ {body}, {_vec(list(names))}, function({args}, x) NULL); v <- do.call(fn, c(as.list(b), list(x = {_points(pts)}))); G <- attr(v, \"gradient\"); G[is.nan(G)] <- 0; nm <- {_vec(nm)}  # {ctx.t['delta']}",
                  _vector(ctx, ctx.t["pred_fitted"], dict(zip(nm, (r["fitted"] for r in pts))), "setNames(as.vector(v), nm)", 1e-5), _vector(ctx, "SE", dict(zip(nm, (r["se_mean"] for r in pts))), "setNames(sqrt(rowSums((G %*% V) * G)), nm)", 1e-4)]
    return lines


# Нелинейные параметры — перебором по сетке и optim: α и β при них находятся обычной регрессией.
PROFILE_R = """profile_rss <- function(shape, grid) {
  rss <- function(t) { g <- shape(k$x, t); if (any(!is.finite(g)) || diff(range(g)) < 1e-12 * max(1, abs(g))) return(Inf); sum(lm.fit(cbind(1, g), k$y)$residuals^2) }
  v <- apply(grid, 1, rss); best <- Inf
  for (i in order(v)[1:3]) {
    p <- as.numeric(grid[i, ])
    for (j in 1:4) p <- optim(p, function(t) min(rss(t), 1e300), method = "Nelder-Mead", control = list(reltol = 1e-15, maxit = 5000, warn.1d.NelderMead = FALSE))$par
    best <- min(best, rss(p))
  }
  best
}
span <- diff(range(k$x)); rate <- exp(seq(log(0.01), log(100), length.out = 41)) / span; rate <- c(rate, -rate); at <- seq(min(k$x), max(k$x), length.out = 21)"""
_SHAPES = {"exponential": ("exp(-t[1] * x)", "cbind(rate)"), "inverse_linear": ("1 / (1 + t[1] * x)", "cbind(rate)"), "power": ("x^t[1]", "cbind(setdiff(round(seq(-4, 4, 0.1), 1), 0))"),
           "logistic": ("1 / (1 + exp(-t[1] * (x - t[2])))", "as.matrix(expand.grid(rate, at))"), "gompertz": ("exp(-exp(-t[1] * (x - t[2])))", "as.matrix(expand.grid(rate, at))")}


def _comparison(run: dict, ctx: Ctx) -> Lines:
    rows = [r for r in run["result"]["parameters"].get("models_table") or [] if r["fitted"]]
    if not rows:
        return None
    lines = [_xy(run), QUALITY_R]
    if any(r["model"] in _SHAPES for r in rows):
        lines += [f"# {ctx.t['profile']}", PROFILE_R]
    for row in rows:
        name = row["model"]
        if name in _SHAPES:
            shape, grid = _SHAPES[name]
            rss, tol = f"suppressWarnings(profile_rss(function(x, t) {shape}, {grid}))", 1e-5
        else:
            formula = "x" if name == "linear" else f"poly(x, {name[4:]})" if name.startswith("poly") else f"I({_rescaled('x', name)})"
            rss, tol = f"deviance(lm(y ~ {formula}, data = k))", 1e-6
        lines.append(_quality(ctx, row, rss, str(row["p"]), tol, name))
    return lines


def _smooth(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par, given = res["statistics"], res["parameters"], run.get("params") or {}
    if "r_squared" not in st:
        return None
    alpha = par["alpha"]
    if par["smoother"] == "bspline":
        knots, degree = int(given.get("n_knots", 3)), int(given.get("degree", 3))
        inner = f"knots = quantile(unique(k$x), seq_len({knots}) / {knots + 1}), " if knots else ""
        lines = [_xy(run), QUALITY_R, f"fit <- lm(y ~ 0 + splines::bs(x, {inner}degree = {degree}, intercept = TRUE, Boundary.knots = range(k$x)), data = k); o <- lm(y ~ x, data = k)",
                 _quality(ctx, st), ctx.check("s²", st["ms_resid"], "sigma(fit)^2"), *_lack(ctx, st)]
        if st["df_vs_line"] > 0:
            lines += ["g <- df.residual(o) - df.residual(fit); f <- (deviance(o) - deviance(fit)) / g / sigma(fit)^2", ctx.check(f"{ctx.t['vs_line']}: F", st["F_vs_line"], "f"),
                      ctx.check_p(f"{ctx.t['vs_line']}: P", st["p_vs_line"], "pf(f, g, df.residual(fit), lower.tail = FALSE)")]
        return lines + _curve(ctx, par, alpha)
    curve = [{"x": par["curve"]["x"][i], "fitted": par["curve"]["fitted"][i]} for i in (0, 25, 50, 75, 100)]
    nm = [f"x = {r['x']:.4g}" for r in curve]
    if par["smoother"] == "loess":
        return [_xy(run), f"o <- lowess(k$x, k$y, f = {given.get('frac', 0.667)!r}, iter = {int(given.get('iterations', 3))}, delta = {par.get('loess_step', 0.0)!r}); e <- k$y[order(k$x)] - o$y",
                ctx.check("RMSE", st["rmse"], "sqrt(mean(e^2))", 1e-4), ctx.check("R²", st["r_squared"], "1 - sum(e^2) / sum((k$y - mean(k$y))^2)", 1e-4)]
    return [_xy(run), f"# {ctx.t['spline']}", f"o <- smooth.spline(k$x, k$y, lambda = {_num(st['lambda'])} / diff(range(k$x))^3, all.knots = TRUE, tol = 1e-9 * diff(range(k$x))); print(o)",
            "e <- k$y - predict(o, k$x)$y; n <- nrow(k)", ctx.check(ctx.t["edf"], st["edf"], "o$df", 1e-4), ctx.check("s²", st["ms_resid"], "sum(e^2) / (n - o$df)", 1e-4),
            ctx.check("GCV", st["gcv"], "n * sum(e^2) / (n - o$df)^2", 1e-4), ctx.check("R²", st["r_squared"], "1 - sum(e^2) / sum((k$y - mean(k$y))^2)", 1e-4),
            _vector(ctx, ctx.t["curve"], dict(zip(nm, (r["fitted"] for r in curve))), f"setNames(predict(o, {_points(curve)})$y, {_vec(nm)})", 1e-4)]


# --- Несколько переменных ---------------------------------------------------------------------------------


def _formula(names: list[str], every: list[str]) -> str:
    return "y ~ " + (" + ".join(f"x{every.index(n) + 1}" for n in names) or "1")


def _legend(ctx: Ctx, names: list[str]) -> str:
    return "# " + "; ".join(f"x{i} — {n}" for i, n in enumerate(names, start=1))


def _multiple(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    st, par = res["statistics"], res["parameters"]
    if "F_model" not in st:
        return None
    names, alpha = par["variables"], par["alpha"]
    marginal = par["marginal"]
    lines = [_legend(ctx, names), _several(run, names), QUALITY_R, f"fit <- lm({_formula(names, names)}, data = k); print(summary(fit)); tab <- anova(fit)", *_coefs(ctx, par["parameter_tests"], alpha),
             ctx.check("F", st["F_model"], "summary(fit)$fstatistic[1]"), _p_of_f(ctx, res, "fit"), ctx.check("s²", st["ms_resid"], "sigma(fit)^2"), _quality(ctx, st), *_sequential(ctx, par["sequential"]),
             f"dr <- drop1(fit, test = \"F\")[-1, ]; nm <- {_vec([r['term'] for r in marginal])}", _vector(ctx, "SS", _key(marginal, "ss"), "setNames(dr$`Sum of Sq`, nm)"), _vector(ctx, "P", _key(marginal, "p"), "setNames(dr$`Pr(>F)`, nm)", p=True),
             f"X <- as.matrix(k[paste0(\"x\", 1:{len(names)})])"]
    if par["vif"]:
        lines += [f"nm <- {_vec(names)}", _vector(ctx, "VIF", _key(par["vif"], "vif", "variable"), "setNames(unname(diag(solve(cor(X)))), nm)")]
    pairs = par["correlations"][:45]
    index = {**{n: i for i, n in enumerate(names, start=1)}, par["response"]: len(names) + 1}
    lines += [f"Z <- cbind(X, k$y); i <- {_int_vec([index[r['var1']] for r in pairs])}; j <- {_int_vec([index[r['var2']] for r in pairs])}; nm <- {_vec([_pair_name(r) for r in pairs])}",
              "ct <- mapply(function(a, b) { z <- cor.test(Z[, a], Z[, b]); c(z$estimate, z$p.value) }, i, j)", _vector(ctx, "r", {_pair_name(r): r["r"] for r in pairs}, "setNames(ct[1, ], nm)"),
              _vector(ctx, "r, P", {_pair_name(r): r["p"] for r in pairs}, "setNames(ct[2, ], nm)", p=True),
              "n <- nrow(k); p <- length(coef(fit)); C <- abs(dffits(fit)) * sqrt((n - p) / p)", ctx.check("h > 2p/N", st["n_high_leverage"], "sum(hatvalues(fit) > 2 * p / n)"),
              ctx.check("|r(i)| > 2", st["n_outlier"], "sum(abs(rstudent(fit)) > 2)"), ctx.check("C > 2√((N − p)/N)", st["n_influential"], "sum(C > 2 * sqrt((n - p) / n))")]
    if sub := par.get("submodel_test"):
        small = [n for n in (run["params"].get("submodel") or "").replace(";", ",").split(",") if n.strip()]
        lines += [f"a <- anova(lm({_formula([n.strip() for n in small], names)}, data = k), fit); print(a)", ctx.check(f"{ctx.t['submodel']}: F", sub[1]["F"], "a$F[2]"), ctx.check_p(f"{ctx.t['submodel']}: P", sub[1]["p"], "a$`Pr(>F)`[2]")]
    new = ", ".join(f"x{i} = c({', '.join(_num(r['point'][n]) for r in par['predictions'])})" for i, n in enumerate(names, start=1))
    return lines + _predictions(ctx, par["predictions"], alpha, f"data.frame({new})")


def _pair_name(row: dict) -> str:
    return f"{row['var1']} ~ {row['var2']}"


def _subsets(run: dict, ctx: Ctx) -> Lines:
    res = run["result"]
    par, rows = res["parameters"], res["parameters"].get("subsets")
    if not rows:
        return None
    names = par["variables"]
    shown = sorted(rows, key=lambda r: r["sbc"])[:60]  # большие переборы — лучшие 60 по SBC
    label = lambda r: " + ".join(r["terms"]) or "[1]"  # noqa: E731
    sets = ", ".join(_int_vec([names.index(t) + 1 for t in r["terms"]]) if r["terms"] else "integer(0)" for r in shown)
    lines = [_legend(ctx, names), _several(run, names), QUALITY_R, f"X <- as.matrix(k[paste0(\"x\", 1:{len(names)})]); full <- lm({_formula(names, names)}, data = k); n <- nrow(k)", f"sets <- list({sets}); nm <- {_vec([label(r) for r in shown])}",
             "z <- sapply(sets, function(j) { e <- sum(lm.fit(cbind(1, X[, j, drop = FALSE]), k$y)$residuals^2); p <- length(j) + 1; c(quality(e, k$y, p), Cp = e / sigma(full)^2 + 2 * p - n) })",
             ctx.check(ctx.t["n_models"], res["statistics"]["n_models"], f"2^{len(par['candidates'])}")]
    for key, name in (("adj_r_squared", "R² adj"), ("aic", "AIC"), ("sbc", "SBC"), ("cp", "Cp")):
        lines.append(_vector(ctx, name, {label(r): r[key] for r in shown}, f"setNames(z[{_str(name)}, ], nm)"))
    return lines


def _stepwise(run: dict, ctx: Ctx) -> Lines:
    """Каждый шаг: выбранная переменная — лучшая по add1/drop1, её F и P; для AIC — ещё и step()."""
    res = run["result"]
    par = res["parameters"]
    if "steps" not in par:
        return None
    names, alpha = par["variables"], par["alpha"]
    keep = [n.strip() for n in ((run.get("params") or {}).get("always_include") or "").replace(";", ",").split(",") if n.strip()]
    current = list(names) if par["strategy"].startswith("backward") else keep
    lines = [_legend(ctx, names), _several(run, names), QUALITY_R, "aic <- function(o) nobs(o) * log(deviance(o)) + 2 * length(coef(o))"]
    first = _formula(current, names)
    for i, step in enumerate(par["steps"], start=1):
        x, name = f"x{names.index(step['variable']) + 1}", f"{ctx.t['step']} {i} ({'+' if step['action'] == 'add' else '−'} {step['variable']})"
        if step["action"] == "add":
            lines.append(f"o <- lm({_formula(current, names)}, data = k); a <- add1(o, {_formula(names, names).replace('y ~', '. ~')}, test = \"F\")")
        else:
            free = [n for n in current if n not in keep]
            lines.append(f"o <- lm({_formula(current, names)}, data = k); a <- drop1(o, {_formula(free, names).replace('y ~', '. ~')}, test = \"F\")")
        lines += [ctx.check(f"{name}: F", step["F"], f"a[{_str(x)}, \"F value\"]"), ctx.check_p(f"{name}: P", step["p"], f"a[{_str(x)}, \"Pr(>F)\"]")]
        if par["criterion"] == "F":
            lines.append(ctx.check(f"{name}: {ctx.t['best_choice']}", 1, f"a[{_str(x)}, \"F value\"] == {'max' if step['action'] == 'add' else 'min'}(a$`F value`, na.rm = TRUE)"))
        current = [*current, step["variable"]] if step["action"] == "add" else [n for n in current if n != step["variable"]]
        if "aic" in step:
            lines.append(ctx.check(f"{name}: AIC", step["aic"], f"aic(lm({_formula(current, names)}, data = k))"))
    if par["criterion"] == "AIC":
        way = {"forward": "forward", "backward": "backward"}.get(par["strategy"], "both")
        lines += [f"s <- step(lm({first}, data = k), scope = list(lower = {_formula(keep, names)[1:]}, upper = {_formula(names, names)[1:]}), direction = \"{way}\", trace = 0)",
                  ctx.check(ctx.t["same_step"], 1, f"setequal(attr(terms(s), \"term.labels\"), {_vec([f'x{names.index(n) + 1}' for n in par['selected']]) if par['selected'] else 'character(0)'})")]
    ordered = [r["term"] for r in par.get("parameter_tests") or [] if r["term"] != "[1]"]
    if not par.get("parameter_tests"):
        return lines
    return lines + [f"fit <- lm({_formula(ordered, names)}, data = k); print(summary(fit))", *_coefs(ctx, par["parameter_tests"], alpha), _quality(ctx, res["statistics"])]


def _models_cv(run: dict, ctx: Ctx) -> Lines:
    res, given = run["result"], run.get("params") or {}
    par, rows = res["parameters"], res["parameters"].get("models")
    if not rows:
        return None
    names = par["variables"]
    folds = _folds(res["n"], par["scheme"], float(given.get("train_fraction", 0.5)), int(given.get("k_folds", 5)), par["seed"])
    lines = [_legend(ctx, names), _several(run, names), f"# {ctx.t['folds']}", f"folds <- list({', '.join(_int_vec([i + 1 for i in part]) for part in folds)}); test <- unlist(folds)", ERRORS_R,
             "cv <- function(f) errors(k$y[test], unlist(lapply(folds, function(o) unname(predict(lm(f, data = k[-o, ]), k[o, ])))))"]
    for row in rows:
        lines.append(_vector(ctx, " + ".join(row["terms"]), {label: row.get(key) for key, label in _ERRORS.items()}, f"cv({_formula(row['terms'], names)})"))
    return lines


def _surface(run: dict, ctx: Ctx) -> Lines:
    """Члены поверхности по порядку; F, SE и P — против чистой ошибки (повторы или заданная)."""
    res, given = run["result"], run.get("params") or {}
    st, par = res["statistics"], res["parameters"]
    if "F_model" not in st:
        return None
    names, error, alpha = par["variables"], par["error"], par["alpha"]
    centred, w = par["centre"], int(given.get("replicates") or 1)
    prefix = "c" if given.get("centre", "mean") == "mean" else ""
    terms = {term_name(t, tuple(prefix + n for n in names)): t for t in surface_terms(par["order"], len(names))}
    code = lambda t, v: "I(" + " * ".join(f"{v}{i}^{p}" if p > 1 else f"{v}{i}" for i, p in enumerate(t, start=1) if p) + ")"  # noqa: E731
    shift = ", ".join(f"u{i} = x{i} - {_num(centred[f'x{i}'])}" for i in range(1, len(names) + 1))
    model = lambda labels, v="u": "y ~ " + " + ".join(code(terms[t], v) for t in labels)  # noqa: E731
    lines = [_legend(ctx, names), _several(run, names), f"k <- transform(k, {shift}); w <- rep({w}, nrow(k))"]
    if error["source"] == "replicates":
        lines += [f"pe <- lm(y ~ interaction({', '.join(f'x{i}' for i in range(1, len(names) + 1))}, drop = TRUE), data = k, weights = w); s2 <- sigma(pe)^2; df <- df.residual(pe)", ctx.check(ctx.t["pure"], error["ms"], "s2")]
    else:
        lines.append(f"s2 <- {_num(error['ms'])}; df <- {error['df']}")
    seq = [r for r in par["sequential"] if r["term"].startswith("+ ")]
    lines += [f"full <- lm(terms({model(terms)}, keep.order = TRUE), data = k, weights = w); h <- anova(full)$`Sum Sq`[1:{len(seq)}]; nm <- {_vec([r['term'] for r in seq])}", _vector(ctx, "SS", _key(seq, "ss"), "setNames(h, nm)"),
              _vector(ctx, "P", _key(seq, "p"), "setNames(pf(h / s2, 1, df, lower.tail = FALSE), nm)", p=True)]
    rest = next((r for r in par["sequential"] if r["term"] == "Remainder"), None)
    if rest:
        inside = "deviance(pe)" if error["source"] == "replicates" else "0"
        lines += [f"f <- (deviance(full) - {inside}) / {rest['df']} / s2", ctx.check(f"{ctx.t['lack']}: F", rest["F"], "f"), ctx.check_p(f"{ctx.t['lack']}: P", rest["p"], f"pf(f, {rest['df']}, df, lower.tail = FALSE)")]
    rows, final = par["parameter_tests"], par["selected_terms"]
    lines += [f"fit <- lm({model(final) if final else 'y ~ 1'}, data = k, weights = w); se <- sqrt(s2 * diag(summary(fit)$cov.unscaled)); b <- unname(coef(fit)); nm <- {_vec([r['term'] for r in rows])}  # {ctx.t['final']}",
              _vector(ctx, "", _key(rows, "estimate"), "setNames(b, nm)"), _vector(ctx, "SE", _key(rows, "se"), "setNames(unname(se), nm)"), _vector(ctx, "P", _key(rows, "p"), "setNames(unname(2 * pt(-abs(b / se), df)), nm)", p=True)]
    if final:
        lines += ["g <- length(b) - 1; f <- (deviance(lm(y ~ 1, data = k, weights = w)) - deviance(fit)) / g / s2", ctx.check("F", st["F_model"], "f"), ctx.check_p("P", res["p_value"], "pf(f, g, df, lower.tail = FALSE)")]
    raw = par["raw_parameters"]
    return lines + [f"nm <- {_vec([r['term'] for r in raw])}", _vector(ctx, ctx.t["uncentred"], _key(raw, "estimate"), f"setNames(unname(coef(lm({model(final, 'x') if final else 'y ~ 1'}, data = k, weights = w))), nm)", 1e-5)]


# --- Группы и ковариата -------------------------------------------------------------------------------------


def _with_groups(run: dict, ctx: Ctx) -> Lines:
    res, c = run["result"], run["columns"]
    st, par = res["statistics"], res["parameters"]
    if "adj_r_squared" not in st:
        return None
    names, g, alpha = par["variables"], c["group"], par["alpha"]
    code = {**{n: f"x{i}" for i, n in enumerate(names, start=1)}, g: "g", **{f"{n}.{g}": f"x{i}:g" for i, n in enumerate(names, start=1)}}
    model = lambda labels, first="": f"terms(y ~ {first}{' + '.join(code[t] for t in labels) or '1'}, keep.order = TRUE)"  # noqa: E731
    lines = [_legend(ctx, names), _several(run, names, {"g": g})]
    for key, what in (("sequential", ""), ("sequential_reverse", ctx.t["reverse"])):
        order = [r["term"][2:] for r in par[key] if r["term"].startswith("+ ")]
        lines += [f"full <- lm({model(order)}, data = k); tab <- anova(full){'; print(tab)' if not what else ''}", *_sequential(ctx, par[key], what)]
    for row in par.get("standard_models") or []:
        rhs = {"null": "1", "single_line": "x1", "separate_groups": "g", "parallel_lines": "x1 + g", "separate_lines": "x1 * g"}[row["model"]]
        lines.append(ctx.check(f"R² adj: {row['model']}", row["adj_r_squared"], f"summary(lm(y ~ {rhs}, data = k))$adj.r.squared"))
    lines += _group_steps(par, code, ctx)
    chosen, parts = set(par["selected_terms"]), []
    parts.append("0 + g" if g in chosen else "1")
    parts += [f"g:{code[n]}" if f"{n}.{g}" in chosen else code[n] for n in names if n in chosen or f"{n}.{g}" in chosen]
    lines += [f"fit <- lm(terms(y ~ {' + '.join(parts)}, keep.order = TRUE), data = k); print(summary(fit))", *_coefs(ctx, par["parameter_tests"], alpha), ctx.check("s²", st["ms_resid"], "sigma(fit)^2"),
              ctx.check("R² adj", st["adj_r_squared"], "1 - sigma(fit)^2 / var(k$y)")]
    for row in par.get("intercept_differences") or []:
        b, a = row["contrast"].split(" − ", 1)
        lines += [f"l <- (names(coef(fit)) == {_str('g' + b)}) - (names(coef(fit)) == {_str('g' + a)}); h <- sum(l * coef(fit)); s <- sqrt(c(l %*% vcov(fit) %*% l))",
                  ctx.check(row["contrast"], row["difference"], "h"), ctx.check(f"{row['contrast']}: SE", row["se"], "s"), ctx.check(f"{row['contrast']}: {ctx.t['ci_lower']}", row["ci_lower"], "h - q * s")]
    return lines


DEV_R = "dev <- function(x) { o <- lm(x, data = k); c(deviance(o), df.residual(o)) }"


def _group_steps(par: dict, code: dict[str, str], ctx: Ctx) -> list[str]:
    """Обратный отбор: F исключаемого члена против ошибки полной модели (при ≤ 10 df — текущей)."""
    current = [r["term"][2:] for r in par["sequential"] if r["term"].startswith("+ ")]
    full_df = next(r["df"] for r in par["sequential"] if r["term"] == "Residual")
    rhs = lambda labels: "y ~ " + (" + ".join(code[t] for t in labels) or "1")  # noqa: E731
    lines = [DEV_R, f"e <- dev({rhs(current)})"]
    for i, step in enumerate(par["selection_steps"], start=1):
        smaller = [t for t in current if t != step["term"]]
        name = f"{ctx.t['step']} {i} (− {step['term']})"
        lines += [f"b <- dev({rhs(current)}); h <- dev({rhs(smaller)}) - b{'' if full_df > 10 else '; e <- b'}; f <- h[1] / h[2] / (e[1] / e[2])", ctx.check(f"{name}: F", step["F"], "f"),
                  ctx.check_p(f"{name}: P", step["p"], "pf(f, h[2], e[2], lower.tail = FALSE)")]
        if step["dropped"]:
            current = smaller
    return lines


def _blocked(run: dict, ctx: Ctx) -> Lines:
    res, c = run["result"], run["columns"]
    st, par = res["statistics"], res["parameters"]
    if "F_x" not in st:
        return None
    line = par["line"]
    lof = " + factor(x1)" if "F_lack_of_fit" in st or any("Fac" in r["term"] for r in par["sequential"]) else ""
    return [_several(run, [c["x"]], {"b": c["block"]}), f"tab <- anova(lm(y ~ b + x1{lof}, data = k)); print(tab)", *_sequential(ctx, par["sequential"]),
            "fit <- lm(y ~ b + x1, data = k); print(summary(fit))", *_coefs(ctx, par["parameter_tests"], par["alpha"]), f"# {ctx.t['mean_line']}",
            "l <- c(1, rep(1 / nlevels(k$b), nlevels(k$b) - 1), 0)", ctx.check(f"{ctx.t['mean_line']}: {ctx.t['intercept']}", line["intercept"], "sum(l * coef(fit))"),
            ctx.check(f"{ctx.t['mean_line']}: {ctx.t['intercept']}, SE", line["intercept_se"], "sqrt(c(l %*% vcov(fit) %*% l))")]


def _ancova(run: dict, ctx: Ctx) -> Lines:
    res, c = run["result"], run["columns"]
    st, par = res["statistics"], res["parameters"]
    if "covariate_mean" not in st:
        return None
    slots = {"a": "group", "b": "factor_b", "blk": "block"}
    factors = {short: c[slot] for short, slot in slots.items() if c.get(slot)}
    label = {"x": c["covariate"], **factors}
    trt = [("a",), ("b",), ("a", "b")] if "b" in factors else [("a",)]
    every = ([("blk",)] if "blk" in factors else []) + [("x",)] + trt + [("x", *t) for t in trt]
    code = {".".join(label[p] for p in t): ":".join("x1" if p == "x" else p for p in t) for t in every}
    model = lambda labels, y="y": f"terms({y} ~ {' + '.join(code[t] for t in labels) or '1'}, keep.order = TRUE)"  # noqa: E731
    seq = [r["term"][2:] for r in par["sequential"] if r["term"].startswith("+ ")]
    check_terms = [t for t in seq if "x1" not in code[t]]
    rows = [r for r in par["covariate_check"] if r["term"].startswith("+ ")]
    lines = [_several(run, [c["covariate"]], factors), f"tab <- anova(lm({model(check_terms, 'x1')}, data = k)); nm <- c({', '.join(_str('+ ' + t) for t in check_terms)}, \"Residual\")  # {ctx.t['cov_check']}",
             _vector(ctx, f"{ctx.t['covariate']}, P", _key(rows, "p"), "setNames(tab$`Pr(>F)`, nm)", p=True), f"tab <- anova(lm({model(seq)}, data = k)); print(tab)", *_sequential(ctx, par["sequential"])]
    final = par["selected_terms"]
    lines += [f"fit <- lm({model(final)}, data = k); print(summary(fit))", ctx.check(f"{ctx.t['final']}: s²", st["ms_resid"], "sigma(fit)^2"), ctx.check(f"{ctx.t['final']}: df", st["df_resid"], "df.residual(fit)")]
    simple = [r for r in par["parameter_tests"] if r["term"] in ("[1]", label["x"])]
    lines += ["cf <- summary(fit)$coefficients[c(\"(Intercept)\", \"x1\"), ]", _vector(ctx, "", _key(simple, "estimate"), f"setNames(cf[, 1], {_vec(['[1]', label['x']])})"), _vector(ctx, "SE", _key(simple, "se"), f"setNames(cf[, 2], {_vec(['[1]', label['x']])})")]
    used = [p for p in ("a", "b") if p in factors and any(p in code[t].split(":") for t in final)]
    return lines + _adjusted(par, st, factors, used, ctx)


def _adjusted(par: dict, st: dict, factors: dict[str, str], used: list[str], ctx: Ctx) -> list[str]:
    """Средние групп при среднем ковариаты (параллельные линии) или сдвиг и наклон каждой группы."""
    means, lines_by = par.get("adjusted_means"), par.get("group_lines")
    if not (means or lines_by) or not used:
        return []
    groups = "paste(" + ", ".join(f"G${p}" for p in used) + ", sep = \" × \")" if len(used) > 1 else f"as.character(G${used[0]})"
    grid = ", ".join(f"{p} = levels(k${p})" for p in factors)
    out = [f"G <- expand.grid({grid}); z <- {groups}",
           "at <- function(o, x) { M <- model.matrix(delete.response(terms(o)), transform(G, x1 = x), xlev = o$xlevels); rowsum(M, z) / as.vector(table(z)) }",
           "est <- function(o, M) cbind(setNames(as.vector(M %*% coef(o)), rownames(M)), sqrt(rowSums((M %*% vcov(o)) * M)))"]
    if means:
        out += ["M <- at(fit, mean(k$x1)); e <- est(fit, M); D <- M[combn(nrow(M), 2)[1, ], , drop = FALSE] - M[combn(nrow(M), 2)[2, ], , drop = FALSE]; sed <- sqrt(rowSums((D %*% vcov(fit)) * D))",
                _vector(ctx, ctx.t["adj_mean"], _key(means, "mean", "group"), "e[, 1]"), _vector(ctx, f"{ctx.t['adj_mean']}, SE", _key(means, "se", "group"), "e[, 2]"),
                ctx.check("SED min", st["sed_min"], "min(sed)"), ctx.check("SED max", st["sed_max"], "max(sed)")]
        plain, block = par["unadjusted_means"], "blk + " if "blk" in factors else ""
        return out + [f"o <- lm(y ~ {block}{' * '.join(used)}, data = k); e <- est(o, at(o, 0))", _vector(ctx, ctx.t["unadj_mean"], _key(plain, "mean", "group"), "e[, 1]"), _vector(ctx, f"{ctx.t['unadj_mean']}, SE", _key(plain, "se", "group"), "e[, 2]")]
    return out + ["e <- est(fit, at(fit, 0)); s <- est(fit, at(fit, 1) - at(fit, 0))", *[_vector(ctx, f"{ctx.t[w]}{x}", _key(lines_by, w + f, "group"), f"{v}[, {i}]")
                                                                                for w, v in (("intercept", "e"), ("slope", "s")) for i, f, x in ((1, "", ""), (2, "_se", ", SE"))]]


REGRESSION: dict[str, Callable[[dict, Ctx], Lines]] = {
    "regression_details": _details, "inverse_prediction": _inverse, "regression_diagnostics": _diagnostics, "regression_cross_validation": _line_cv,
    "x_transform_regression": _x_transform, "polynomial_regression": _polynomial, "trigonometric_regression": _trigonometric, "nonlinear_regression": _nonlinear,
    "smooth_curve": _smooth, "curve_comparison": _comparison, "multiple_regression": _multiple, "regression_subsets": _subsets, "stepwise_selection": _stepwise,
    "model_cross_validation": _models_cv, "response_surface": _surface, "regression_with_groups": _with_groups, "blocked_regression": _blocked, "ancova": _ancova,
}
