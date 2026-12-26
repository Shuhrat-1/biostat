"""План модели для R-шаблонов: члены под короткими именами, имена коэффициентов R, средние уровней.

В таблице прогона k блок — blk, факторы — a, b, c1, ковариата — x. Члены идут в порядке сайта
(terms(…, keep.order = TRUE)); коэффициенты сверяются по именам R, а не по месту: у A × B порядок
столбцов в R другой. Средние уровней — равные веса по остальным факторам, ковариата — среднее.
"""

from __future__ import annotations

from itertools import combinations, product

from core.export_r_base import Ctx, _d, _num, _rescaled, _str, _vec, _vector
from core.stats.ancova import _label

Term = tuple[str, ...]
SHORT = {"blk": "blk", "A": "a", "B": "b", "C": "c1", "x": "x", "cov": "x", "lof": "lof"}
_NUMERIC = ("x", "cov")
MAX_PAIRS = 45

DESIGN_R = """design <- function(rhs, data) {  # столбцы плана без линейно зависимых, слева направо
  X <- model.matrix(terms(rhs, keep.order = TRUE), data); q <- qr(X); j <- sort(q$pivot[seq_len(q$rank)])
  structure(X[, j, drop = FALSE], assign = attr(X, "assign")[j])
}"""
LEVELS_R = """average <- function(X, z) { M <- rowsum(X, z); M / as.vector(table(z)[rownames(M)]) }
levels_at <- function(rhs, data, z, b, V, q = 0, inv = identity, der = function(e) rep(1, length(e))) {
  X <- model.matrix(terms(rhs, keep.order = TRUE), data)[, names(b), drop = FALSE]
  M <- average(X, z); e <- c(X %*% b); eta <- c(M %*% b); se <- sqrt(rowSums((M %*% V) * M)); D <- average(X * der(e), z)
  data.frame(eta = eta, se = se, natural = inv(eta), lower = pmin(inv(eta - q * se), inv(eta + q * se)), upper = pmax(inv(eta - q * se), inv(eta + q * se)),
    mean_after = c(average(cbind(inv(e)), z)), mean_after_se = sqrt(rowSums((D %*% V) * D)), row.names = rownames(M))
}
pairs_at <- function(rhs, data, z, b, V, A, B) {
  M <- average(model.matrix(terms(rhs, keep.order = TRUE), data)[, names(b), drop = FALSE], z); D <- M[B, , drop = FALSE] - M[A, , drop = FALSE]
  data.frame(d = c(D %*% b), se = sqrt(rowSums((D %*% V) * D)))
}"""

# Проверка бесконечной разности: план, где контраст «B − A» равен нулю, — столбцы, ортогональные ему
UNDER_R = """under <- function(rhs, data, z, b, A, B) {
  M <- average(model.matrix(terms(rhs, keep.order = TRUE), data)[, names(b), drop = FALSE], z)
  design(rhs, k)[, names(b), drop = FALSE] %*% qr.Q(qr(M[B, ] - M[A, ]), complete = TRUE)[, -1, drop = FALSE]
}"""


class Plan:
    """Факторы, ковариата и подписи членов одного прогона."""

    def __init__(self, ctx: Ctx, names: dict[str, str], columns: dict[str, str]) -> None:
        """names — ключ члена → имя на сайте; columns — ключ фактора → колонка файла."""
        self.ctx, self.names, self.columns = ctx, names, columns

    def label(self, term: Term) -> str:
        return _label(term, self.names)

    def rhs(self, terms: list[Term]) -> str:
        return "~ " + (" + ".join(":".join(SHORT[k] for k in t) for t in terms) or "1")

    def by_label(self, terms: list[Term], labels: list[str]) -> list[Term]:
        known = {self.label(t): t for t in terms}
        return [known[x] for x in labels]

    def _levels(self, key: str) -> list[str]:
        return self.ctx.levels.get(self.columns[key], [])

    def coef_names(self, terms: list[Term]) -> dict[str, str]:
        """Подпись коэффициента на сайте → имя в R: «A a1.B b1» → «aa1:bb1»."""
        out = {"[1]": "(Intercept)"}
        for term in terms:
            parts = [[(self.names[k], SHORT[k])] if k in _NUMERIC else [(f"{self.names[k]} {v}", SHORT[k] + v) for v in self._levels(k)] for k in term]
            out.update({".".join(p[0] for p in combo): ":".join(p[1] for p in combo) for combo in product(*parts)})
        return out

    def coefs(self, terms: list[Term], rows: list[dict], est: str = "b", se: str = "sqrt(diag(V))", crit: str = "q", rel: float = 0.0, p: str = "") -> list[str]:
        """Оценки, SE, P и ДИ по именам коэффициентов; rel — допуск в долях SE для итеративных оценок."""
        ctx, known = self.ctx, self.coef_names(terms)
        lines = [f"nm <- c({', '.join(f'{_str(r['term'])} = {_str(known[r['term']])}' for r in rows)}); est <- setNames({est}[nm], names(nm)); se <- setNames(({se})[nm], names(nm))",
                 _vector(ctx, "", {r["term"]: r["estimate"] for r in rows}, "est", near(rows, rel)), _vector(ctx, "SE", {r["term"]: r["se"] for r in rows}, "se", max(1e-6, 5 * rel))]
        if rows and "ci_lower" in rows[0] and crit:
            lines += [_vector(ctx, ctx.t["ci_lower"], {r["term"]: r["ci_lower"] for r in rows}, f"est - {crit} * se", near(rows, 4 * rel, "ci_lower")),
                      _vector(ctx, ctx.t["ci_upper"], {r["term"]: r["ci_upper"] for r in rows}, f"est + {crit} * se", near(rows, 4 * rel, "ci_upper"))]
        if p:
            bound = _p_tol(rows, rel)
            chosen = {r["term"]: r["p"] for r in rows if not rel or r["term"] in bound}
            lines += [_vector(ctx, "P", chosen, p, bound, p=True)] if chosen else []
        return lines

    def grid(self, keys: list[str], x: str = "") -> str:
        """Все сочетания уровней факторов; x — выражение ковариаты."""
        cells = f"expand.grid({', '.join(f'{SHORT[k]} = levels(k${SHORT[k]})' for k in keys)})" if keys else "data.frame(one = 1)"
        return f"transform({cells}, x = {x})" if x else cells


def near(rows: list[dict], rel: float, key: str = "estimate", name: str = "term") -> float | dict[str, float]:
    """Относительный допуск каждой оценки: rel·SE/|оценка|, не уже 1e-6 — у оценки около нуля он шире."""
    if not rel:
        return 1e-6
    bounds = {str(r[name]): float(f"{min(1.0, max(1e-6, rel * r['se'] / max(abs(r[key]), 1e-300))):.2g}") for r in rows if r["se"] is not None}
    return 1e-6 if all(v == 1e-6 for v in bounds.values()) else bounds


def _p_tol(rows: list[dict], rel: float) -> float | dict[str, float]:
    """Допуск P: сдвиг z на rel·(1 + |z|) меняет P в exp(rel·z²) раз; P с допуском шире 0.3 не сверяются."""
    if not rel:
        return 1e-6
    bounds = {str(r["term"]): float(f"{5 * rel * (1 + (r['estimate'] / r['se']) ** 2):.2g}") for r in rows if r["se"] is not None}
    return {k: v for k, v in bounds.items() if v <= 0.3}


def z_of(keys: Term) -> str:
    """Подпись строки сетки G по её факторам: «a1 × b1»."""
    return f"as.character(G${SHORT[keys[0]]})" if len(keys) == 1 else "paste(" + ", ".join(f"G${SHORT[k]}" for k in keys) + ", sep = \" × \")"


def level_checks(plan: Plan, res: dict, terms: list[Term], rhs: str, call: str, rel: float = 0.0) -> list[str]:
    """Средние уровней на шкале предиктора и отклика и разности уровней; call — хвост вызова: b, V, q, связь."""
    ctx, par = plan.ctx, res["parameters"]
    used = [k for k in ("blk", "A", "B") if any(k in t for t in terms)]
    has_x = any("x" in t for t in terms)
    lines = [f"G <- {plan.grid(used, 'mean(k$x)' if has_x else '')}"]
    for keys in [(k,) for k in used if k != "blk"] + ([("A", "B")] if ("A", "B") in terms else []):
        name = plan.label(keys)
        rows = [{**r, "term": r["level"], "estimate": r["eta"]} for r in par["factor_predictions"] if r["factor"] == name]
        if not rows:  # фактор совпал с другими членами: средних по нему нет
            continue
        lines += [f"z <- {z_of(keys)}; L <- levels_at({rhs}, G, z, {call})", *_level_rows(ctx, name, rows, rel)]
        pairs = [r for r in par["comparisons"] if r["factor"] == name][:MAX_PAIRS]
        if pairs:
            order = list(combinations([r["level"] for r in rows], 2))[:MAX_PAIRS]
            pr = [{**r, "term": r["pair"], "estimate": r["difference"]} for r in pairs]
            lines += [f"D <- pairs_at({rhs}, G, z, b, V, {_vec([a for a, _ in order])}, {_vec([b for _, b in order])}); nm <- {_vec([r['pair'] for r in pairs])}",
                      _vector(ctx, name, {r["term"]: r["estimate"] for r in pr}, "setNames(D$d, nm)", near(pr, rel)), _vector(ctx, f"{name}, SED", {r["term"]: r["se"] for r in pr}, "setNames(D$se, nm)", max(1e-6, 5 * rel)),
                      *_ratio_checks(ctx, name, rhs, list(zip(order, pairs)))]
    return lines


def _ratio_checks(ctx: Ctx, name: str, rhs: str, pairs: list[tuple[tuple[str, str], dict]]) -> list[str]:
    """P пар с бесконечной разностью — отношение правдоподобия; lr_p(план) задаёт шаблон метода."""
    found = [(a, b, r) for (a, b), r in pairs if r.get("lr_test") and r["p"] is not None]
    if not found:
        return []
    call = f"mapply(function(i, j) lr_p(under({rhs}, G, z, b, i, j)), {_vec([a for a, _, _ in found])}, {_vec([b for _, b, _ in found])})"
    tol = {r["pair"]: float(f"{min(0.3, max(1e-3, 5e-3 * (1 + abs(r['statistic'])))):.2g}") for _, _, r in found}
    return [_vector(ctx, f"{name}, P (LR)", {r["pair"]: r["p"] for _, _, r in found}, f"setNames({call}, {_vec([r['pair'] for _, _, r in found])})", tol, p=True)]


def has_ratio(res: dict) -> bool:
    """Есть ли в результате пары, проверенные отношением правдоподобия."""
    return any(r.get("lr_test") for r in res["parameters"].get("comparisons") or [])


def _level_rows(ctx: Ctx, name: str, rows: list[dict], rel: float) -> list[str]:
    head = f"{name}, " if name else ""
    return [_vector(ctx, f"{head}{ctx.t['eta']}", {r["term"]: r["eta"] for r in rows}, "setNames(L$eta, rownames(L))", near(rows, rel, "eta")),
            _vector(ctx, f"{head}{ctx.t['eta']}, SE", {r["term"]: r["se"] for r in rows}, "setNames(L$se, rownames(L))", max(1e-6, 5 * rel)),
            _vector(ctx, f"{head}{ctx.t['response']}", {r["term"]: r["natural"] for r in rows}, "setNames(L$natural, rownames(L))", max(1e-6, 2 * rel)),
            _vector(ctx, f"{head}{ctx.t['response']}, {ctx.t['ci_lower']}", {r["term"]: r["natural_lower"] for r in rows}, "setNames(L$lower, rownames(L))", max(1e-6, 5 * rel)),
            _vector(ctx, f"{head}{ctx.t['response']}, {ctx.t['ci_upper']}", {r["term"]: r["natural_upper"] for r in rows}, "setNames(L$upper, rownames(L))", max(1e-6, 5 * rel)),
            _vector(ctx, f"{head}{ctx.t['mean_resp']}", {r["term"]: r["mean_after"] for r in rows}, "setNames(L$mean_after, rownames(L))", max(1e-6, 2 * rel)),
            _vector(ctx, f"{head}{ctx.t['mean_resp']}, SE", {r["term"]: r["mean_after_se"] for r in rows}, "setNames(L$mean_after_se, rownames(L))", max(1e-6, 5 * rel))]


def covariate_checks(plan: Plan, res: dict, terms: list[Term], rhs: str, call: str, transform: tuple[str, float], rel: float = 0.0) -> list[str]:
    """Предсказания в точках пользователя и пять точек кривой, среднее по уровням факторов."""
    par, ctx = res["parameters"], plan.ctx
    if not any("x" in t for t in terms):
        return []
    grid = plan.grid([k for k in ("blk", "A", "B") if any(k in t for t in terms)])
    value, lines = _rescaled("v", *transform), [f"G <- {grid}"]
    rows = [{**r, "term": f"x = {r['x']:g}", "estimate": r["eta"]} for r in par.get("predictions") or []]
    if rows:
        lines += [_stack(rows, value, rhs, call), *_level_rows(ctx, "", rows, rel)]
    curve = par.get("curve") or {}
    pick = [{"x": curve["x"][i], "term": f"x = {curve['x'][i]:.4g}", **{k: curve[k][i] for k in ("fitted", "lower", "upper")}} for i in (0, 25, 50, 75, 100)] if curve.get("x") else []
    if len({r["term"] for r in pick}) == 5:
        lines += [_stack(pick, value, rhs, call), *[_vector(ctx, f"{ctx.t['curve']}, {ctx.t[w]}", {r["term"]: r[key] for r in pick}, f"setNames(L${col}, rownames(L))", max(1e-5, 5 * rel))
                                                    for w, key, col in (("response", "fitted", "natural"), ("ci_lower", "lower", "lower"), ("ci_upper", "upper", "upper"))]]
    return lines


def _stack(rows: list[dict], value: str, rhs: str, call: str) -> str:
    xs = ", ".join(_num(r["x"]) for r in rows)
    return (f"N <- do.call(rbind, lapply(c({xs}), function(v) transform(G, x = {value}))); z <- rep({_vec([r['term'] for r in rows])}, each = nrow(G)); "
            f"L <- levels_at({rhs}, N, z, {call})")


def frame_lines(pieces: dict[str, str]) -> str:
    """k — полные строки: короткое имя → выражение по колонкам d."""
    return f"k <- droplevels(na.omit(data.frame({', '.join(f'{name} = {expr}' for name, expr in pieces.items())})))"


def factor_columns(plan: Plan, keys: list[str]) -> dict[str, str]:
    return {SHORT[k]: _d(plan.columns[k]) for k in keys}
