"""Автопилот, цель «Проверить измерения» (решение 22.12.2026): согласны ли приборы или наблюдатели.

Колонки — одни и те же объекты, измеренные разными способами. Метод выбирают тип и число колонок:

- две числовые — Бланд–Альтман (можно ли заменить одно другим) и рядом ICC;
- три и больше числовых — ICC;
- две колонки оценок по одной шкале — каппа Коэна; у числовых баллов — с квадратичными весами.

Тексты — коды с параметрами, как в core/autopilot.py.
"""

from __future__ import annotations

from typing import Any

from core.autopilot import LEAVES, Step, _data, _errors, _execute, _note
from core.validation import column_names

ICC_LEVELS = ((0.5, "poor"), (0.75, "moderate"), (0.9, "good"))  # Koo & Li 2016
KAPPA_LEVELS = ((0.2, "slight"), (0.4, "fair"), (0.6, "moderate"), (0.8, "substantial"))  # Landis & Koch 1977


# --- До запуска ---------------------------------------------------------------------------------


def prepare_agreement(table: Any) -> dict:
    """Колонки приборов и наблюдателей, видные по именам («прибор 1», «эксперт А»); иначе выбирает человек."""
    named = [c for c in table.header if column_names.is_rater(c)]
    numeric = [c for c in named if _type(table, c) == "numeric"]
    labels = [c for c in named if _type(table, c) == "categorical"][:2]
    columns = numeric if len(numeric) >= 2 else labels if len(labels) == 2 else []
    return {"block": None, "block_source": None, "control": None, "levels": None, "columns": columns}


def _type(table: Any, column: str) -> str:
    return next(p.detected_type.value for p in table.profiles if p.name == column)


def method_for(table: Any, cols: list[str]) -> str:
    """Метод по типу и числу колонок; числовые баллы одной шкалы (1–5) у двух наблюдателей — каппа."""
    from core.validation import recognizers as rules
    from core.validation.recognize import Context

    types = {_type(table, c) for c in cols}
    if len(cols) < 2 or len(types) != 1 or not types <= {"numeric", "categorical"}:
        raise ValueError("Нужны хотя бы две колонки одного типа: числа или оценки")
    if types == {"categorical"}:
        if len(cols) > 2:
            raise ValueError("Каппа Коэна сравнивает двух наблюдателей: выберите две колонки оценок")
        return "cohen_kappa"
    if len(cols) == 2 and _whole(table, cols) and rules._same_scale(Context(table, {}), *cols):
        return "cohen_kappa"
    return "bland_altman" if len(cols) == 2 else "icc"


def _whole(table: Any, cols: list[str]) -> bool:
    return all(v != v or float(v).is_integer() for col in table.aligned_numeric(cols) for v in col)


# --- План ---------------------------------------------------------------------------------------


def plan_agreement(table: Any, cols: list[str], opts: dict) -> tuple[list[Step], list[dict]]:
    method, alpha = method_for(table, cols), {"alpha": opts["alpha"]}
    pair = dict(zip(("rater_a", "rater_b"), cols))
    if method == "cohen_kappa":
        weighted = _type(table, cols[0]) == "numeric" and len({v for c in cols for v in table.column_values(c)}) > 2
        return [Step(method, pair, {"weights": "quadratic" if weighted else "none", **alpha}, leaf=LEAVES[method])], \
            [_note("ag_kappa"), _note("ag_weights" if weighted else "ag_no_weights")]
    icc = Step("icc", {}, {"measures": "".join(f"{c}\n" for c in cols), "kind": "agreement", **alpha},
               "main" if method == "icc" else "companion", LEAVES["icc"])
    if method == "icc":
        return [icc], [_note("ag_icc", k=len(cols))]
    limit = str(opts.get("limit") or "").strip()
    main = Step(method, pair, {"scale": "difference", "limit": limit, **alpha}, leaf=LEAVES[method])
    return [main, icc], [_note("ag_bland"), _note("ag_limit" if limit else "ag_limit_none", limit=limit), _note("ag_icc_also")]


def run_agreement(table: Any, opts: dict, keep: list | None) -> dict:
    """Отчёт в той же форме, что у core.autopilot.run."""
    cols = [c for c in dict.fromkeys(opts.get("responses") or []) if c in table.header]
    steps, decisions = plan_agreement(table, cols, opts)
    done = [_execute(table, st, opts["alpha"], keep) for st in steps]
    return {"goal": "agreement", "options": opts | {"responses": cols}, "steps": done, "decisions": decisions,
            "data": _data(table, {c: c for c in cols}), "means": [], "checks": agreement_checks(done),
            "conclusions": agreement_conclusions(done, opts["alpha"]), "limitations": agreement_limitations(done, opts["alpha"])}


# --- Проверка, выводы, ограничения -----------------------------------------------------------------


def _parts(done: list[dict]) -> dict[str, dict]:
    """Метод → результат; отказавшие методы не попадают."""
    return {d["method"]: d["result"] for d in done if not _errors(d["result"])}


def _warnings(done: list[dict]) -> dict[str, dict]:
    return {w["code"]: w.get("params") or {} for d in done for w in d["result"].get("warnings") or []}


def agreement_checks(done: list[dict]) -> list[dict]:
    res, out = _parts(done), []
    if ba := res.get("bland_altman"):
        par = ba["parameters"]
        out += [_note(code, p=par[key]["p"]) for key, code in (("trend", "ag_trend"), ("spread_trend", "ag_spread")) if par.get(key)]
        if par.get("normality_p") is not None:
            out.append(_note("ag_normal", p=par["normality_p"]))
    if (icc := res.get("icc")) and icc["parameters"].get("rater_test"):
        out.append(_note("ag_raters", p=icc["parameters"]["rater_test"]["p"]))
    if (kappa := res.get("cohen_kappa")) and kappa["parameters"].get("marginal_test"):
        out.append(_note("ag_marginal", p=kappa["parameters"]["marginal_test"]["p"]))
    return out


def agreement_conclusions(done: list[dict], alpha: float) -> list[dict]:
    if _errors(done[0]["result"]):
        return [_note("refused")]
    res, out = _parts(done), []
    if ba := res.get("bland_altman"):
        out += _bland(ba, alpha)
    if icc := res.get("icc"):
        out += _icc(icc)
    if kappa := res.get("cohen_kappa"):
        a = kappa["parameters"]["agreement"]
        ci = _round(a["ci_lower"], a["ci_upper"])
        out.append(_note("ag_kappa_ci" if ci[0] is not None else "ag_kappa_only", kappa=_round(a["kappa"])[0], ci=ci,
                         level=f"kap.level.{_kappa_level(a['kappa'])}", share=round(100 * a["match_share"])))
    return out


def _bland(ba: dict, alpha: float) -> list[dict]:
    par, st = ba["parameters"], ba["statistics"]
    bias = next(r for r in par["limits"] if r["line"] == "bias")
    names = {"a": par["first"], "b": par["second"]}
    out = [_note("ag_bias" if (ba["p_value"] or 1) < alpha else "ag_no_bias", bias=bias["estimate"],
                 ci=[bias["ci_lower"], bias["ci_upper"]], p=ba["p_value"], **names),
           _note("ag_limits", lower=st["loa_lower"], upper=st["loa_upper"], **names)]
    if verdict := par.get("verdict"):
        out.append(_note(f"ag_replace_{verdict['answer']}", limit=verdict["allowed_upper"]))
    return out


def _icc(icc: dict) -> list[dict]:
    par, st = icc["parameters"], icc["statistics"]
    main = next(r for r in par["types"] if r["type"] == par["kind"])
    out = [_note("ag_icc", icc=_round(st["icc"])[0], ci=_round(main["ci_lower"], main["ci_upper"]), level=f"icc.level.{_icc_level(st['icc'])}")]
    if st.get("smallest_change") is not None:
        out.append(_note("ag_error", sem=st["measurement_error"], d=st["smallest_change"]))
    return out


def _round(*values: float | None) -> list[float | None]:
    """Коэффициенты согласия — три знака, как в таблицах сайта."""
    return [None if v is None else round(v, 3) for v in values]


def _icc_level(v: float) -> str:
    return next((name for top, name in ICC_LEVELS if v < top), "excellent")


def _kappa_level(k: float) -> str:
    return "less" if k < 0 else next((name for top, name in KAPPA_LEVELS if k <= top + 1e-9), "perfect")


def agreement_limitations(done: list[dict], alpha: float) -> list[dict]:
    """Что мешает верить пределам, ICC и каппе; без допустимой разницы вывода о замене нет."""
    seen = _warnings(done)
    out = [_note(code) for warn, code in (
        ("ba_no_limit", "ag_no_limit"), ("ba_spread_ratio", "ag_use_ratio"), ("ba_spread", "ag_uneven"),
        ("ba_not_normal", "ag_not_normal"), ("kappa_perfect", "ag_perfect"), ("icc_negative", "ag_icc_negative"),
        ("kappa_paradox", "ag_paradox"), ("kappa_small", "ag_small"), ("kappa_bias", "ag_marginal_differ")) if warn in seen]
    if "ba_trend" in seen:
        out.append(_note("ag_bias_changes", p=seen["ba_trend"].get("p")))
    if "icc_shift" in seen and "bland_altman" not in _parts(done):
        out.append(_note("ag_shift", **seen["icc_shift"]))
    if "icc_few_raters" in seen and "bland_altman" not in _parts(done):
        out.append(_note("ag_few_raters", k=seen["icc_few_raters"].get("k")))
    return out
