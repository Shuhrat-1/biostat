"""Движок обобщённых линейных смешанных моделей (GLMM) — экспериментальный.

Модель: g(μ) = Xβ + ZΛu, u ~ N(0, I), Λ = diag(θ_k) для уровней k-го случайного
фактора (случайные интерсепты, скрещённые или вложенные). Распределения —
биномиальное (logit, probit, cloglog) и пуассоновское (log).

- Условная мода u* при данных (θ, β) — PIRLS (Ньютон по штрафному
  правдоподобию h(u) = Σ log f(y | η) − ½‖u‖²).
- Аппроксимация Лапласа, как devfun lme4: −2ℓ = −2Σ log f(y | u*) + ‖u*‖² +
  log det(I + ΛZᵀWZΛ) (контрольное значение теста lme4 elston.R совпадает).
  Z хранится номерами уровней, крупный фактор исключается точно (glmm_levels).
- Адаптивная квадратура Гаусса–Эрмита (один случайный фактор): интеграл по
  каждой группе отдельно, узлы в моде с масштабом по кривизне; один узел ≡
  Лаплас.
- (θ, β) — максимум приближённого правдоподобия: стадия 1 по θ с совместной
  модой (β, u) (как nAGQ = 0), стадия 2 по (θ, β) (L-BFGS-B, θ ≥ 0) с точным
  градиентом (glmm_gradient). X внутри ортонормируется. Ковариация (θ, β) = 2·H⁻¹,
  H — гессиан −2ℓ по разностям градиента (как use.hessian в lme4); условная (RX) —
  через дополнение Шура.

Ни statsmodels, ни scipy не дают частотного GLMM, поэтому это собственный код
со сверкой: 1 узел = Лаплас, θ → 0 = обычная GLM, эталоны lme4 (cbpp, grouseticks).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, sparse, special, stats
from scipy.linalg import block_diag

from core.stats.basis import orthonormal
from core.stats.glmm_gradient import gradient
from core.stats.glmm_levels import Levels, Penalised
from core.stats.glmm_links import constant, derivatives, loglik
from core.stats.unbounded import finite_plane, rows_at_limit

_LINKS = ("logit", "probit", "cloglog", "log")
_PIRLS_ITER = 60
_PIRLS_TOL = 1e-10
_INSIDE = (0.2, 0.6)  # старты повторного поиска, если θ попала в ноль
_RESTARTS, _FLAT = 6, 1e-2  # градиент −2ℓ крупнее _FLAT — не минимум
_BOUNDARY = 1e-3  # θ у нуля: минимум на границе, Ньютону там делать нечего


@dataclass
class GLMMData:
    """Отклик, число испытаний (биномиальное), планы X и Z, принадлежность столбцов Z."""

    y: np.ndarray
    m: np.ndarray
    x: np.ndarray
    z: sparse.csr_matrix
    groups: list[np.ndarray]  # индексы столбцов Z каждого случайного фактора
    family: str
    link: str
    offset: np.ndarray = field(default=None)
    levels: Levels = field(init=False)
    constant: np.ndarray = field(init=False)  # часть log f(y | η), не зависящая от η

    def __post_init__(self) -> None:
        self.z = sparse.csr_matrix(self.z)
        self.levels = Levels(self.z, self.groups)
        self.constant = constant(self.family, self.y, self.m)
        if self.offset is None:
            self.offset = np.zeros_like(self.y)
        if self.link not in _LINKS:
            raise ValueError(f"link ∈ {_LINKS}")


# --- Семейство и связь ------------------------------------------------------------


def inverse_link(eta: np.ndarray, link: str) -> tuple[np.ndarray, np.ndarray]:
    """μ-шкала (доля p или среднее) и dμ/dη."""
    if link == "logit":
        p = special.expit(eta)
        return p, p * (1 - p)
    if link == "probit":
        return stats.norm.cdf(eta), stats.norm.pdf(eta)
    if link == "cloglog":
        e = np.exp(np.clip(eta, -700, 50))
        return -np.expm1(-e), e * np.exp(-e)
    mu = np.exp(np.clip(eta, -700, 300))
    return mu, mu


def loglik_terms(d: GLMMData, eta: np.ndarray) -> np.ndarray:
    """log f(y | η) по наблюдениям, с полной константой (как family$aic в R)."""
    return loglik(d.link, d.y, d.m, eta) + d.constant


def deviance_terms(d: GLMMData, eta: np.ndarray) -> np.ndarray:
    """Отклонения d_i от насыщенной модели (Σ d_i — девианс GLM, остатки отклонения)."""
    mu, _ = inverse_link(eta, d.link)
    if d.family == "poisson":
        return 2 * (special.xlogy(d.y, d.y / np.maximum(mu, 1e-300)) - (d.y - mu))
    fit = np.clip(mu, 1e-300, 1 - 1e-16) * d.m
    return 2 * (special.xlogy(d.y, d.y / fit) + special.xlogy(d.m - d.y, (d.m - d.y) /
                                                              np.maximum(d.m - fit, 1e-300)))


# --- Условная мода и Лаплас ----------------------------------------------------------


def lambda_diag(d: GLMMData, theta: np.ndarray) -> np.ndarray:
    """Диагональ Λ: θ_k для столбцов k-го фактора."""
    lam = np.zeros(d.z.shape[1])
    for k, idx in enumerate(d.groups):
        lam[idx] = theta[k]
    return lam


def conditional_mode(d: GLMMData, theta: np.ndarray, beta: np.ndarray,
                     u0: np.ndarray | None = None) -> dict:
    """PIRLS: u* = argmax Σ log f(y | Xβ + ZΛu) − ½‖u‖², с половинным шагом."""
    lam = lambda_diag(d, theta)
    z, fixed = d.levels, d.x @ beta + d.offset
    u = np.zeros(d.z.shape[1]) if u0 is None else u0.copy()

    def objective(v: np.ndarray) -> float:
        return float(loglik_terms(d, fixed + z.times(lam * v)).sum() - 0.5 * v @ v)

    current = objective(u)
    if not current >= (rest := objective(np.zeros_like(u))):  # мода прошлой точки поиска здесь может быть хуже нуля
        u, current = np.zeros_like(u), rest
    for _ in range(_PIRLS_ITER):
        eta = fixed + z.times(lam * u)
        score, _, observed, _ = derivatives(d.link, d.y, d.m, eta)  # Ньютон по наблюдаемой информации
        step = Penalised(z, lam, observed).solve(lam * z.transposed(score) - u)
        for _ in range(30):
            trial = objective(u + step)
            if trial >= current - 1e-12:
                break
            step /= 2
        u, current = u + step, trial
        if np.max(np.abs(step)) < _PIRLS_TOL * (1 + np.max(np.abs(u))):  # по шагу: log det зависит от u линейно
            break
    eta = fixed + z.times(lam * u)
    w = derivatives(d.link, d.y, d.m, eta)[1]
    return {"u": u, "eta": eta, "w": w, "lu": Penalised(z, lam, w), "lam": lam}


def laplace(d: GLMMData, theta: np.ndarray, beta: np.ndarray,
            u0: np.ndarray | None = None) -> dict:
    """−2ℓ по Лапласу: −2Σ log f(y | u*) + ‖u*‖² + log det(I + ΛZᵀWZΛ) (как devfun lme4)."""
    mode = conditional_mode(d, theta, beta, u0)
    logdet = mode["lu"].logdet
    uu = float(mode["u"] @ mode["u"])
    m2ll = float(-2 * loglik_terms(d, mode["eta"]).sum()) + uu + logdet
    return {**mode, "m2ll": m2ll}


def agq(d: GLMMData, theta: np.ndarray, beta: np.ndarray, n_nodes: int,
        u0: np.ndarray | None = None) -> dict:
    """Адаптивная квадратура Гаусса–Эрмита для одного случайного фактора (−2ℓ)."""
    if len(d.groups) != 1:
        raise ValueError("Квадратура — только для одного случайного фактора")
    mode = conditional_mode(d, theta, beta, u0)
    nodes, weights = np.polynomial.hermite.hermgauss(n_nodes)
    member = d.levels.codes[:, 0]  # уровень фактора наблюдения
    scale = np.sqrt(2) / np.sqrt(mode["lu"].diagonal)
    u_nodes = mode["u"][:, None] + scale[:, None] * nodes[None, :]  # уровни × узлы
    eta = (d.x @ beta + d.offset)[:, None] + theta[0] * u_nodes[member]
    h = np.zeros_like(u_nodes)
    np.add.at(h, member, loglik(d.link, d.y[:, None], d.m[:, None], eta) + d.constant[:, None])
    vals = np.log(weights) + h - 0.5 * u_nodes ** 2 + nodes ** 2
    total = special.logsumexp(vals, axis=1) + np.log(scale) - 0.5 * np.log(2 * np.pi)
    return {**mode, "m2ll": float(-2 * total.sum()), "vals": vals, "u_nodes": u_nodes, "eta_nodes": eta,
            "member": member, "shift": scale[:, None] * nodes[None, :]}


def _node_parts(d: GLMMData, fit: dict, theta: float) -> dict:
    """Вклады узлов в градиент: веса узлов ω и производные по строкам, θ, моде и масштабу групп."""
    share = np.exp(fit["vals"] - special.logsumexp(fit["vals"], axis=1, keepdims=True))
    score = derivatives(d.link, d.y[:, None], d.m[:, None], fit["eta_nodes"])[0]
    summed = np.zeros_like(share)
    np.add.at(summed, fit["member"], score)
    pull = share * (theta * summed - fit["u_nodes"])
    return {"score": (score * share[fit["member"]]).sum(axis=1), "theta": float(np.sum(share * fit["u_nodes"] * summed)),
            "mode": pull.sum(axis=1), "scale": 1 + (pull * fit["shift"]).sum(axis=1)}


# --- Оценивание (θ, β) ---------------------------------------------------------------


def joint_mode(d: GLMMData, theta: np.ndarray, beta0: np.ndarray, u0: np.ndarray | None) -> dict:
    """Совместная мода (β, u) при данном θ — как nAGQ = 0 в lme4 (первая стадия, только старт для второй)."""
    def at(beta: np.ndarray, u: np.ndarray | None) -> tuple[dict, float]:
        mode = conditional_mode(d, theta, beta, u)
        return mode, float(loglik_terms(d, mode["eta"]).sum() - 0.5 * mode["u"] @ mode["u"])

    beta = beta0
    mode, current = at(beta, u0)
    for _ in range(_PIRLS_ITER):
        score, _, observed, _ = derivatives(d.link, d.y, d.m, mode["eta"])
        step = np.linalg.lstsq(schur(d, mode, observed), d.x.T @ score, rcond=None)[0]
        for _ in range(30):  # без половинного шага cloglog и probit уходили в бесконечность
            try:
                trial, value = at(beta + step, mode["u"])
            except np.linalg.LinAlgError:  # шаг увёл в область, где матрица вырождена
                value = -np.inf
            if value >= current - 1e-10:
                break
            step = step / 2
        else:
            break
        beta, mode, current = beta + step, trial, value
        if np.max(np.abs(step)) < 1e-7:
            break
    return {"beta": beta, "u": mode["u"]}


def schur(d: GLMMData, mode: dict, weight: np.ndarray | None = None) -> np.ndarray:
    """Информация по β после исключения u: XᵀWX − XᵀWZΛ(ΛZᵀWZΛ + I)⁻¹ΛZᵀWX; weight — вместо веса Фишера."""
    w, lu = (mode["w"], mode["lu"]) if weight is None else (weight, Penalised(d.levels, mode["lam"], weight))
    xw = d.x * w[:, None]
    cross = mode["lam"][:, None] * d.levels.transposed(xw)
    return d.x.T @ xw - cross.T @ lu.solve(cross)


def _m2ll(d: GLMMData, theta: np.ndarray, beta: np.ndarray, n_agq: int, state: dict) -> float:
    """−2ℓ(θ, β) (Лаплас или квадратура) с тёплым стартом; неудача → +∞."""
    fit = _evaluate(d, theta, beta, n_agq, state)
    return 1e300 if fit is None else fit["m2ll"]


def _evaluate(d: GLMMData, theta: np.ndarray, beta: np.ndarray, n_agq: int, state: dict) -> dict | None:
    """Подгонка в точке (θ, β); мода запоминается в state для следующего вызова."""
    try:
        fit = laplace(d, theta, beta, state.get("u")) if n_agq <= 1 else \
            agq(d, theta, beta, n_agq, state.get("u"))
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(fit["m2ll"]):
        return None
    state["u"] = fit["u"]
    return fit


def value_and_gradient(d: GLMMData, params: np.ndarray, n_agq: int, state: dict) -> tuple[float, np.ndarray]:
    """−2ℓ и точный градиент по (θ, β); θ < 0 — то же, что |θ| (−2ℓ чётна по θ)."""
    k = len(d.groups)
    theta, beta = np.abs(params[:k]), params[k:]
    fit = _evaluate(d, theta, beta, n_agq, state)
    if fit is None:
        return 1e300, np.zeros(params.size)
    out = gradient(d, fit, _node_parts(d, fit, float(theta[0])) if n_agq > 1 else None)
    out[:k] *= np.where(params[:k] < 0, -1.0, 1.0)
    return fit["m2ll"], out


def _stage_one(d: GLMMData, beta0: np.ndarray, theta0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Первая стадия: только θ, β — из совместной моды (дёшево, хороший старт)."""
    state: dict = {"beta": beta0}

    def f(theta: np.ndarray) -> float:
        try:
            jm = joint_mode(d, theta, state["beta"], state.get("u"))
        except np.linalg.LinAlgError:
            return 1e300
        state.update(jm)
        return _m2ll(d, theta, jm["beta"], 1, {"u": jm["u"]})

    res = optimize.minimize(f, theta0, method="L-BFGS-B", bounds=[(0.0, None)] * theta0.size,
                            options={"maxiter": 100, "ftol": 1e-8})
    return res.x, joint_mode(d, res.x, state["beta"], state.get("u"))["beta"]


def _curvature(g: Callable[[np.ndarray], np.ndarray], params: np.ndarray) -> np.ndarray:
    """Гессиан −2ℓ: центральные разности четвёртого порядка точного градиента, четыре вызова на параметр."""
    steps = np.diag(1e-3 * np.maximum(1.0, np.abs(params)))
    rows = [(8 * (g(params + e) - g(params - e)) - (g(params + 2 * e) - g(params - 2 * e))) / (12 * e.sum()) for e in steps]
    return (np.array(rows) + np.array(rows).T) / 2


def _newton_polish(g: Callable[[np.ndarray], np.ndarray], params: np.ndarray, free: np.ndarray) -> np.ndarray:
    """Дойти до нуля градиента −2ℓ шагами Ньютона.

    L-BFGS останавливается за 1e-5…1e-4 относительных от минимума, и где именно — зависит от
    сборки NumPy: на Windows и Linux четвёртые знаки различались.
    """
    where = np.flatnonzero(free)
    curvature = _curvature(g, params)[np.ix_(where, where)]
    if not np.all(np.isfinite(curvature)) or np.linalg.eigvalsh(curvature)[0] <= 0:
        return params
    slope = g(params)[where]
    for _ in range(10):  # старт у самого минимума: кривизна уже не меняется
        step = np.zeros(params.size)
        step[where] = -np.linalg.solve(curvature, slope)
        after = g(params + step)[where]
        if not np.linalg.norm(after) < np.linalg.norm(slope):  # точность исчерпана: остаёмся на найденном
            break
        params, slope = params + step, after
    return params


def _search(d: GLMMData, start: np.ndarray, n_agq: int, state: dict) -> optimize.OptimizeResult:
    """L-BFGS-B по (θ ≥ 0, β) с точным градиентом; остановка при заметном градиенте — продолжаем с этой точки."""
    k = len(d.groups)
    for _ in range(_RESTARTS):
        res = optimize.minimize(lambda p: value_and_gradient(d, p, n_agq, state), start, jac=True, method="L-BFGS-B",
                                bounds=[(0.0, None)] * k + [(None, None)] * (start.size - k),
                                options={"maxiter": 3000, "ftol": 1e-13, "gtol": 1e-7, "maxls": 50})
        slope = np.where((res.x <= 0) & (np.arange(res.x.size) < k), np.minimum(res.jac, 0.0), res.jac)
        res.success = bool(np.max(np.abs(slope)) < _FLAT)
        if res.success:
            break
        start = res.x
    return res


def _from_inside(d: GLMMData, found: optimize.OptimizeResult, n_agq: int) -> optimize.OptimizeResult:
    """Повторный поиск изнутри, если какая-то θ_k оказалась нулём.

    −2ℓ чётна по θ, поэтому в нуле градиент нулевой и поиск, задевший границу, там и остаётся, хотя
    минимум внутри; иногда рядом с нулём есть и свой, менее глубокий минимум.
    """
    zero = np.r_[found.x[:len(d.groups)] <= _BOUNDARY, np.zeros(found.x.size - len(d.groups), bool)]
    if not zero.any():
        return found
    tries = [_search(d, np.where(zero, start, found.x), n_agq, {}) for start in _INSIDE]
    best = min(tries, key=lambda r: r.fun)
    return best if best.fun < found.fun - 1e-9 else found


def fit_glmm(d: GLMMData, beta0: np.ndarray, n_agq: int = 1,
             theta0: np.ndarray | None = None, polish: bool = True) -> dict:
    """Максимум приближённого правдоподобия по (θ ≥ 0, β): две стадии, как в lme4.

    polish=False — без шагов Ньютона в конце: −2ℓ у максимума верна до ~1e-6, а оценки не нужны.
    """
    k, state = len(d.groups), {}
    res = _search(d, np.r_[_stage_one(d, beta0, np.ones(k) if theta0 is None else theta0)], n_agq, state)
    res = _from_inside(d, res, n_agq)
    free = np.r_[res.x[:k] > _BOUNDARY, np.ones(beta0.size, bool)]
    point = _newton_polish(lambda p: value_and_gradient(d, p, n_agq, state)[1], res.x, free) if polish else res.x
    theta, beta = np.abs(point[:k]), point[k:]
    final = laplace(d, theta, beta, state.get("u"))
    m2ll = _m2ll(d, theta, beta, n_agq, {"u": final["u"]})
    return {"theta": theta, "beta": beta, "m2ll": float(m2ll), "u": final["u"],
            "eta": final["eta"], "mode": final, "n_agq": n_agq,
            "converged": bool(res.success) and np.isfinite(m2ll),
            "b": final["lam"] * final["u"]}


def conditional_covariance(d: GLMMData, fit: dict, plane: np.ndarray) -> np.ndarray:
    """Var(γ̂), β = plane·γ, из обращённой информации (β, u) в моде при фиксированных θ (RX в lme4)."""
    return np.linalg.pinv(plane.T @ schur(d, fit["mode"]) @ plane)


def hessian_covariance(d: GLMMData, fit: dict, plane: np.ndarray) -> np.ndarray:
    """Ковариация (θ, γ) = 2·H⁻¹, H — гессиан −2ℓ (как use.hessian в lme4), β = plane·γ."""
    state = {"u": fit["u"]}
    curvature = _curvature(lambda p: value_and_gradient(d, p, fit["n_agq"], state)[1], np.r_[fit["theta"], fit["beta"]])
    wide = block_diag(np.eye(len(fit["theta"])), plane)
    curvature = wide.T @ curvature @ wide
    return 2 * np.linalg.pinv(curvature) if np.all(np.isfinite(curvature)) else np.full(curvature.shape, np.nan)


def _plane(d: GLMMData, beta: np.ndarray) -> np.ndarray:
    """Направления β с конечной оценкой: все, если нет группы из одних нулей или одних успехов."""
    mean = inverse_link(d.x @ beta + d.offset, d.link)[0]
    plane = finite_plane(d.x, rows_at_limit(d.y, None if d.link == "log" else d.m, mean, d.link))
    return np.eye(beta.size) if plane is None else plane


def fit_scaled(d: GLMMData, beta0: np.ndarray, n_agq: int = 1) -> dict:
    """Подгонка на ортонормированном X (устойчивость), оценки и ковариации — в исходной шкале."""
    xs, m = orthonormal(d.x)
    ds = GLMMData(d.y, d.m, xs, d.z, d.groups, d.family, d.link, d.offset)
    fit = fit_glmm(ds, np.linalg.solve(m, beta0), n_agq)
    k = len(d.groups)
    plane = _plane(ds, fit["beta"])
    cov, conditional = hessian_covariance(ds, fit, plane), conditional_covariance(ds, fit, plane)
    hessian_ok = bool(np.all(np.isfinite(cov)) and np.linalg.eigvalsh(cov[k:, k:])[0] > 0)
    if not hessian_ok:  # как lme4: вместо негодного численного гессиана — ковариация при фиксированных θ
        cov = np.zeros_like(cov)
        cov[k:, k:] = conditional
    back = m @ plane
    t = block_diag(np.eye(k), back)
    return {**fit, "beta": m @ fit["beta"], "cov": t @ cov @ t.T,
            "cov_conditional": back @ conditional @ back.T, "hessian_ok": hessian_ok, "data": ds}
