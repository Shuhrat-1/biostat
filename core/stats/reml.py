"""REML для моделей компонент дисперсии и тесты фиксированных членов (гл. 16 книги).

V = Σ σ²_k Z_k Z_kᵀ + σ² I. Компоненты оцениваются методом Фишера (scoring) по
REML (Patterson, Thompson, 1971); отрицательные оценки допускаются, если V
остаётся положительно определённой (стр. 433–434). Фиксированные эффекты —
обобщённый МНК (eBLUE), случайные — eBLUP (стр. 436).

Тесты членов (стр. 431–432): статистика Вальда W = b̂ᵀ(LᵀΦL)⁻¹b̂ с χ²(q), и
приближённый F = W/q со знаменательными df по Кенварду–Роджеру (1997) —
как в GenStat, на котором построена книга: df считаются по матрице средней
информации (average information). В сбалансированных дизайнах F и df
совпадают с многострато́вой ANOVA (Example 16.1E).

kenward_roger — полная процедура статьи 1997 г. (как pbkrtest в R): ожидаемая информация,
ковариация Φ_A с поправкой на оценивание компонент и масштаб λ у F.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_MAX_ITER = 100
_TOL = 1e-10


def _projection(v_inv: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Φ = (XᵀV⁻¹X)⁻ и REML-проектор P = V⁻¹ − V⁻¹XΦXᵀV⁻¹."""
    vix = v_inv @ x
    phi = np.linalg.pinv(x.T @ vix)
    return phi, v_inv - vix @ phi @ vix.T


def _inverse_pd(v: np.ndarray) -> np.ndarray | None:
    """V⁻¹ через Холецкого; None, если V не положительно определена."""
    try:
        chol = np.linalg.cholesky(v)
    except np.linalg.LinAlgError:
        return None
    inv_l = np.linalg.inv(chol)
    return inv_l.T @ inv_l


def _score_info(y: np.ndarray, p: np.ndarray, vs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Градиент REML и ожидаемая информация I_ij = ½ tr(P V_i P V_j)."""
    py = p @ y
    pv = [p @ v for v in vs]
    score = np.array([-0.5 * (np.trace(a) - py @ v @ py) for a, v in zip(pv, vs)])
    info = np.array([[0.5 * np.sum(a * b.T) for b in pv] for a in pv])
    return score, info


@dataclass(frozen=True)
class _Reduced:
    """Задача REML в базисе Q столбцов [X, Z]: всё, что вне его, — чистый остаток σ²I.

    V не смешивает эти две части, поэтому правдоподобие распадается: внутри базиса — та же модель на
    p + q строках вместо n, снаружи — df остаточных квадратов с суммой ss. Без этого 1000 делянок
    считались в браузере больше минуты.
    """

    q: np.ndarray
    y: np.ndarray
    x: np.ndarray
    vs: list[np.ndarray]
    df: int
    ss: float


def _reduce(y: np.ndarray, x: np.ndarray, zs: list[np.ndarray]) -> _Reduced:
    n, together = len(y), np.column_stack([x, *zs])
    q = np.linalg.qr(together)[0] if together.shape[1] < n else np.eye(n)
    inside = q.T @ y
    outside = y - q @ inside
    df = n - q.shape[1]
    vs = [(q.T @ z) @ (q.T @ z).T for z in zs] + [np.eye(q.shape[1])]
    return _Reduced(q, inside, q.T @ x, vs, df, float(outside @ outside) if df else 0.0)


def reml_fit(y: np.ndarray, x: np.ndarray, zs: list[np.ndarray]) -> dict:
    """Fisher scoring с половинным шагом, пока V = Σ θ_k Z_k Z_kᵀ + θ_e I не станет положительно определённой."""
    part = _reduce(y, x, zs)
    theta = np.full(len(part.vs), float(np.var(y)) / len(part.vs))
    converged = False
    for it in range(_MAX_ITER):
        v_inv = _inverse_pd(sum(t * v for t, v in zip(theta, part.vs)))
        _, p = _projection(v_inv, part.x)
        score, info = _with_rest(part, theta, *_score_info(part.y, p, part.vs))
        step = np.linalg.lstsq(info, score, rcond=None)[0]
        new = _safe_step(theta, step, part.vs)
        if new is None:
            break
        # Мерится полный шаг: урезанный у границы, где V вырождается, мал сам по себе, а максимума там нет.
        if np.max(np.abs(step)) < _TOL * max(float(np.var(y)), np.max(np.abs(theta))):  # не 1.0: y бывает в молях
            theta, converged = new, True
            break
        theta = new
    return _finish(x, zs, part, theta, converged and not _singular(theta, part))


def _with_rest(part: _Reduced, theta: np.ndarray, score: np.ndarray, info: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Вклад строк вне базиса: там V = θ_e I."""
    score, info = score.copy(), info.copy()
    score[-1] -= 0.5 * (part.df / theta[-1] - part.ss / theta[-1] ** 2)
    info[-1, -1] += 0.5 * part.df / theta[-1] ** 2
    return score, info


def _singular(theta: np.ndarray, part: _Reduced) -> bool:
    """V вырождена: отрицательная компонента дошла до границы, правдоподобие там не ограничено."""
    values = np.linalg.eigvalsh(sum(t * v for t, v in zip(theta, part.vs)))
    mean = (values.sum() + part.df * theta[-1]) / (len(values) + part.df)
    return bool(values[0] < 1e-9 * mean)


def _safe_step(theta: np.ndarray, step: np.ndarray, vs: list[np.ndarray]) -> np.ndarray | None:
    """Шаг (с делением пополам), сохраняющий V положительно определённой."""
    for _ in range(30):
        new = theta + step
        if new[-1] > 0 and _inverse_pd(sum(t * v for t, v in zip(new, vs))) is not None:
            return new
        step = step / 2
    return None


def _finish(x: np.ndarray, zs: list[np.ndarray], part: _Reduced, theta: np.ndarray, converged: bool) -> dict:
    """GLS-оценки, ковариации и матрицы информации в точке оптимума; v_inv и vs — по строкам данных."""
    inside = _inverse_pd(sum(t * v for t, v in zip(theta, part.vs)))
    phi, p = _projection(inside, part.x)
    _, info = _with_rest(part, theta, *_score_info(part.y, p, part.vs))
    vpy = [v @ (p @ part.y) for v in part.vs]
    ai = np.array([[0.5 * (a @ p @ b) for b in vpy] for a in vpy])
    ai[-1, -1] += 0.5 * part.ss / theta[-1] ** 3
    v_inv = part.q @ (inside - np.eye(len(inside)) / theta[-1]) @ part.q.T + np.eye(len(x)) / theta[-1]
    rest = part.df * np.log(theta[-1]) + part.ss / theta[-1]
    return {"theta": theta, "beta": phi @ part.x.T @ inside @ part.y, "phi": phi, "v_inv": v_inv,
            "x": x, "vs": [z @ z.T for z in zs] + [np.eye(len(x))], "info": info, "ai": ai, "converged": converged,
            "loglik": _reml_loglik(part.y, part.x, inside, p) - 0.5 * float(rest)}


def _reml_loglik(y: np.ndarray, x: np.ndarray, v_inv: np.ndarray, p: np.ndarray) -> float:
    """Остаточное лог-правдоподобие с точностью до константы."""
    _, logdet_vinv = np.linalg.slogdet(v_inv)
    _, logdet_xvx = np.linalg.slogdet(x.T @ v_inv @ x)
    return float(-0.5 * (-logdet_vinv + logdet_xvx + y @ p @ y))


def refit_fixed(fit: dict, y: np.ndarray, x: np.ndarray) -> dict:
    """GLS для другой матрицы фиксированных эффектов при тех же компонентах."""
    phi, _ = _projection(fit["v_inv"], x)
    return {**fit, "x": x, "phi": phi, "beta": phi @ x.T @ fit["v_inv"] @ y}


def kenward_roger_df(fit: dict, contrast: np.ndarray) -> float:
    """Знаменательные df Кенварда–Роджера для гипотезы Lᵀβ = 0 (L: p × q)."""
    x, v_inv, phi, vs = fit["x"], fit["v_inv"], fit["phi"], fit["vs"]
    w = np.linalg.pinv(fit["ai"])
    p_mats = [-(x.T @ v_inv @ v @ v_inv @ x) for v in vs]
    return _kr_m(*_kr_traces(phi, p_mats, w, contrast), contrast.shape[1])[0]


def contrast_dfs(fit: dict, rows: np.ndarray) -> np.ndarray:
    """df Кенварда–Роджера для многих одиночных контрастов (строки) сразу: у них A1 = A2 = ΣW_ij·g_i·g_j,
    g_i = LᵀΦP_iΦL / LᵀΦL."""
    x, v_inv, phi = fit["x"], fit["v_inv"], fit["phi"]
    w, side = np.linalg.pinv(fit["ai"]), rows @ phi
    var = np.einsum("ij,ij->i", side, rows)
    g = np.array([-np.einsum("ij,jk,ik->i", side, x.T @ v_inv @ v @ v_inv @ x, side) / var for v in fit["vs"]])
    return np.array([_kr_m(a, a, 1)[0] for a in np.einsum("ik,ij,jk->k", g, w, g)])


def kenward_roger(fit: dict, contrast: np.ndarray) -> dict:
    """Полный Кенвард–Роджер: Φ_A, F = λ·W_A/q и df; V линейна по компонентам (вторые производные — 0)."""
    x, v_inv, phi, vs = fit["x"], fit["v_inv"], fit["phi"], fit["vs"]
    w, r, q = np.linalg.pinv(fit["info"]), range(len(vs)), contrast.shape[1]
    vx = [v_inv @ v @ v_inv @ x for v in vs]
    p_mats = [-(x.T @ a) for a in vx]
    u = sum(w[i, j] * (vx[i].T @ sum(t * v for t, v in zip(fit["theta"], vs)) @ vx[j] - p_mats[i] @ phi @ p_mats[j])
            for i in r for j in r)
    phi_a = phi + 2 * phi @ u @ phi
    df, scale = _kr_m(*_kr_traces(phi, p_mats, w, contrast), q)
    b = contrast.T @ fit["beta"]
    f = scale * float(b @ np.linalg.pinv(contrast.T @ phi_a @ contrast) @ b) / q
    return {"phi": phi_a, "F": f, "df": df}


def _kr_traces(phi: np.ndarray, p_mats: list[np.ndarray], w: np.ndarray, contrast: np.ndarray) -> tuple[float, float]:
    """A1 и A2 статьи: ΣW_ij tr(ΘΦP_iΦ) tr(ΘΦP_jΦ) и ΣW_ij tr(ΘΦP_iΦ ΘΦP_jΦ)."""
    theta_m = contrast @ np.linalg.pinv(contrast.T @ phi @ contrast) @ contrast.T
    m = [theta_m @ phi @ pm @ phi for pm in p_mats]
    r = range(len(p_mats))
    return (sum(w[i, j] * np.trace(m[i]) * np.trace(m[j]) for i in r for j in r),
            sum(w[i, j] * np.trace(m[i] @ m[j]) for i in r for j in r))


def _kr_m(a1: float, a2: float, q: int) -> tuple[float, float]:
    """Формулы Kenward & Roger (1997): df знаменателя и масштаб λ."""
    if a2 <= 0:
        return float("inf"), 1.0
    b = (a1 + 6 * a2) / (2 * q)
    g = ((q + 1) * a1 - (q + 4) * a2) / ((q + 2) * a2)
    d = 3 * q + 2 * (1 - g)
    c1, c2, c3 = g / d, (q - g) / d, (q + 2 - g) / d
    e_star = 1 / (1 - a2 / q)
    v_star = (2 / q) * (1 + c1 * b) / ((1 - c2 * b) ** 2 * (1 - c3 * b))
    rho = v_star / (2 * e_star ** 2)
    denom = q * rho - 1
    if abs(denom) <= 1e-12:
        return float("inf"), 1.0
    df = float(4 + (q + 2) / denom)
    return df, float(df / (e_star * (df - 2))) if df != 2 else 1.0


def wald(fit: dict, contrast: np.ndarray) -> float:
    """W = (Lᵀβ̂)ᵀ (LᵀΦL)⁻¹ (Lᵀβ̂)."""
    b = contrast.T @ fit["beta"]
    return float(b @ np.linalg.pinv(contrast.T @ fit["phi"] @ contrast) @ b)


def blups(fit: dict, y: np.ndarray, zs: list[np.ndarray]) -> list[np.ndarray]:
    """eBLUP случайных эффектов: ũ_k = σ²_k Z_kᵀ V⁻¹ (y − Xβ̂) (стр. 436)."""
    resid = fit["v_inv"] @ (y - fit["x"] @ fit["beta"])
    return [fit["theta"][k] * z.T @ resid for k, z in enumerate(zs)]
