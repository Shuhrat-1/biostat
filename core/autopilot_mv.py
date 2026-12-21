"""Автопилот, многомерные цели (решение 21.12.2026).

- «Сравнить группы по многим откликам» (mcompare): MANOVA (вывод по Пиллаи); при
  P < α — канонический дискриминантный анализ; рядом сводная таблица по каждому отклику
  с поправкой Холма. Бокс M отверг равенство ковариаций (P < 0.001) — вывод остаётся по
  Пиллаи, в ограничениях — что классификация LDA менее надёжна.
- «Найти структуру» (structure): главные компоненты, затем кластеры Уорда на тех же
  колонках (k по силуэту); известная группа только сравнивается с кластерами (индекс Рэнда).

Тексты, как и в core/autopilot.py, — коды с параметрами; сайт переводит их.
"""

from __future__ import annotations

from typing import Any

from core.autopilot import LEAVES, Step, _batch_conclusions, _data, _errors, _execute, _note, prepare

BOX_ALPHA = 0.001  # как у MANOVA сайта: тест Бокса чувствителен, поэтому порог строгий
WEAK_SILHOUETTE, STRONG_SILHOUETTE = 0.25, 0.5  # Rousseeuw 1987: < 0.25 — слабая, > 0.5 — чёткая
STRONG_R = 0.5  # |корреляция с осью| ≥ 0.5 — колонка «задаёт» ось


def columns_of(table: Any, roles: dict, opts: dict) -> list[str]:
    """Числовые колонки из opts["responses"] (по умолчанию — все), без колонок ролей и без повторов."""
    numeric = [p.name for p in table.profiles if p.detected_type.value == "numeric"]
    skip = {roles.get(k) for k in ("group", "block", "label")}
    asked = opts.get("responses") or numeric
    return [c for i, c in enumerate(asked) if c in numeric and c not in skip and c not in asked[:i]]


def prepare_mv(table: Any, roles: dict) -> dict:
    """Блок для MANOVA: карта ищет его по группе и первой числовой колонке."""
    numeric = [p.name for p in table.profiles if p.detected_type.value == "numeric" and p.name != roles.get("group")]
    if not (roles.get("group") and numeric):
        return prepare(table, "relate", roles)
    return prepare(table, "compare", {**roles, "value": numeric[0]})


def run_mv(table: Any, goal: str, roles: dict, opts: dict, keep: list | None) -> dict:
    """Отчёт многомерной цели в той же форме, что у core.autopilot.run."""
    cols = columns_of(table, roles, opts)
    if len(cols) < 2:
        raise ValueError("Нужно хотя бы две числовые колонки")
    done, decisions = (_run_mcompare if goal == "mcompare" else _run_structure)(table, roles, cols, opts, keep)
    used = {**done[0]["columns"], **{c: c for c in cols}}
    report = {"goal": goal, "options": opts | {"responses": cols}, "steps": done, "decisions": decisions,
              "data": _data(table, used), "means": []}
    if goal == "mcompare":
        return report | {"checks": mcompare_checks(done), "conclusions": mcompare_conclusions(done, opts["alpha"]),
                         "limitations": mcompare_limitations(done, opts)}
    return report | {"checks": structure_checks(done), "conclusions": structure_conclusions(done),
                     "limitations": structure_limitations(done)}


# --- Сравнить по многим откликам ---------------------------------------------------------------


def plan_mcompare(table: Any, roles: dict, cols: list[str], opts: dict) -> tuple[list[Step], list[dict]]:
    """MANOVA и сводная таблица; LDA добавляется после MANOVA, если различие есть."""
    found = prepare_mv(table, roles)
    block = found["block"] if opts.get("use_block", True) and found["block"] not in cols else None
    decisions = [_note("block_used", c=block, source=found["block_source"]) if block else _note("block_none"),
                 _note("levels", k=found["levels"]), _note("mv_manova", m=len(cols)),
                 _note("batch_holm", m=len(cols))]
    where = {"group": roles["group"], **({"block": block} if block else {})}
    text = "\n".join(cols)
    steps = [Step("manova", where, {"responses": text, "alpha": opts["alpha"]}, leaf=LEAVES["manova"]),
             Step("batch_group_comparison", where, {"responses": text, "test": "welch", "correction": "holm",
                                                    "alpha": opts["alpha"]}, "companion", LEAVES["batch_group_comparison"])]
    return steps, decisions


def _run_mcompare(table: Any, roles: dict, cols: list[str], opts: dict, keep: list | None):
    steps, decisions = plan_mcompare(table, roles, cols, opts)
    alpha = opts["alpha"]
    done = [_execute(table, steps[0], alpha, keep)]
    p = _pillai(done[0]["result"]).get("p")
    if not _errors(done[0]["result"]) and p is not None and p < alpha:
        decisions.insert(-1, _note("mv_lda", p=p))
        lda = Step("discriminant_analysis", steps[0].columns, {"responses": steps[0].params["responses"],
                                                              "alpha": alpha}, "companion", LEAVES["discriminant_analysis"])
        done.append(_execute(table, lda, alpha, keep))
    else:
        decisions.insert(-1, _note("mv_lda_skipped", p=p))
    done.append(_execute(table, steps[1], alpha, keep))
    return done, decisions


def _pillai(res: dict) -> dict:
    return next((t for t in (res.get("parameters") or {}).get("tests") or [] if t["test"] == "pillai"), {})


def _result(done: list[dict], method: str) -> dict | None:
    return next((d["result"] for d in done if d["method"] == method), None)


def mcompare_checks(done: list[dict]) -> list[dict]:
    """Тест Бокса и наименьшая группа против числа откликов — диагностика, метод не меняется."""
    res = done[0]["result"]
    par = res.get("parameters") or {}
    out = []
    if box := par.get("box"):
        out.append(_note("box_m", chi2=box["chi2"], df=box["df"], p=box["p"]))
    if sizes := par.get("sizes"):
        out.append(_note("mv_sizes", n_min=min(sizes.values()), m=len(par.get("variables") or [])))
    return out


def mcompare_conclusions(done: list[dict], alpha: float) -> list[dict]:
    """Совместное различие (Пиллаи), что его несёт (LD1, структурные коэффициенты), ЛОО, отклики по одному."""
    res = done[0]["result"]
    if _errors(res):
        return [_note("refused")]
    test = _pillai(res)
    code = "mv_differ" if test.get("p") is not None and test["p"] < alpha else "mv_no_difference"
    out = [_note(code, V=test.get("value"), f=test.get("F"), df1=test.get("df1"), df2=test.get("df2"),
                 p=test.get("p"))]
    if (lda := _result(done, "discriminant_analysis")) and not _errors(lda):
        out += _lda_notes(lda, alpha)
    if (batch := _result(done, "batch_group_comparison")) and not _errors(batch):
        out += _batch_conclusions(batch, alpha)
    return out


def _lda_notes(lda: dict, alpha: float) -> list[dict]:
    par, st = lda["parameters"], lda["statistics"]
    ld1 = sorted(par.get("structure") or [], key=lambda r: -abs(r["LD1"]))
    strong = [r for r in ld1 if abs(r["LD1"]) >= STRONG_R][:3] or ld1[:1]
    names = ", ".join(f"{r['variable']} ({r['LD1']:+.2f})" for r in strong)
    sig = sum(1 for f in par.get("functions") or [] if f.get("p") is not None and f["p"] < alpha)
    sizes = par.get("sizes") or {}
    chance = 100 * max(sizes.values()) / sum(sizes.values()) if sizes else None
    return [_note("lda_ld1", pct=st.get("pct_ld1"), vars=names, sig=sig, nf=st.get("n_functions")),
            _note("lda_loo", acc=100 * st["loo_accuracy"] if st.get("loo_accuracy") is not None else None,
                  chance=chance)]


def mcompare_limitations(done: list[dict], opts: dict) -> list[dict]:
    """Бокс отверг; группы не больше числа откликов; наблюдение — не причинность."""
    out = []
    for check in mcompare_checks(done):
        p = check["params"]
        if check["code"] == "box_m" and p["p"] < BOX_ALPHA:
            out.append(_note("box_rejected", p=p["p"]))
        if check["code"] == "mv_sizes" and p["n_min"] <= p["m"]:
            out.append(_note("mv_small_groups", n_min=p["n_min"], m=p["m"]))
    if _result(done, "discriminant_analysis"):
        out.append(_note("lda_same_data"))
    if opts.get("context") == "observation":
        out.append(_note("causality"))
    return out


# --- Найти структуру -----------------------------------------------------------------------------


def plan_structure(roles: dict, cols: list[str]) -> tuple[list[Step], list[dict]]:
    """Главные компоненты на стандартизованных колонках, затем кластеры Уорда на тех же колонках."""
    text = "\n".join(cols)
    group, label = roles.get("group"), roles.get("label")
    decisions = [_note("st_pca", m=len(cols)), _note("st_cluster")]
    if label:
        decisions.append(_note("st_label", c=label))
    if group:
        decisions.append(_note("st_group", c=group))
    pca_cols = {"group": group} if group else {}
    cl_cols = {k: v for k, v in (("label", label), ("group", group)) if v}
    return [Step("principal_components", pca_cols, {"variables": text, "scale": "correlation"},
                 leaf=LEAVES["principal_components"]),
            Step("cluster_analysis", cl_cols, {"variables": text, "scale": "correlation", "linkage": "ward", "k": 0},
                 "companion", LEAVES["cluster_analysis"])], decisions


def _run_structure(table: Any, roles: dict, cols: list[str], opts: dict, keep: list | None):
    steps, decisions = plan_structure(roles, cols)
    return [_execute(table, st, opts["alpha"], keep) for st in steps], decisions


def structure_checks(done: list[dict]) -> list[dict]:
    """Сколько компонент по двум правилам, верность дерева, сила кластеров."""
    pca, cl = done[0]["result"], done[1]["result"]
    out = []
    if not _errors(pca):
        st = pca["statistics"]
        out.append(_note("st_rules", kaiser=st.get("n_kaiser"), stick=st.get("n_broken_stick")))
    if not _errors(cl):
        st = cl["statistics"]
        out += [_note("coph", r=st.get("cophenetic")), _note("silhouette", w=st.get("silhouette"), k=st.get("k"))]
    return out


def structure_conclusions(done: list[dict]) -> list[dict]:
    pca, cl = done[0]["result"], done[1]["result"]
    if _errors(pca) and _errors(cl):
        return [_note("refused")]
    out = []
    if not _errors(pca):
        st = pca["statistics"]
        load = sorted(pca["parameters"].get("loadings") or [], key=lambda r: -abs(r["PC1"]))
        strong = [r for r in load if abs(r["PC1"]) >= STRONG_R][:3] or load[:1]
        out.append(_note("st_pca", kaiser=st.get("n_kaiser"), stick=st.get("n_broken_stick"), pc1=st.get("pct_pc1"),
                         pc12=st.get("pct_pc1_pc2"), vars=", ".join(f"{r['variable']} ({r['PC1']:+.2f})" for r in strong)))
    if not _errors(cl):
        st, par = cl["statistics"], cl["parameters"]
        w = st.get("silhouette") or 0.0
        strength = "strong" if w > STRONG_SILHOUETTE else "weak" if w < WEAK_SILHOUETTE else "moderate"
        out.append(_note(f"st_clusters_{strength}", k=st.get("k"), w=w,
                         sizes=", ".join(str(n) for n in (par.get("sizes") or {}).values())))
        if st.get("ari") is not None:
            out.append(_note("st_ari", ari=st["ari"], c=done[1]["columns"].get("group")))
    return out


def structure_limitations(done: list[dict]) -> list[dict]:
    """Кластеры находятся всегда; слабый силуэт; строк не больше колонок; исключённые колонки."""
    pca, cl = done[0]["result"], done[1]["result"]
    out = [_note("st_description")]
    w = (cl.get("statistics") or {}).get("silhouette")
    if w is not None and w < WEAK_SILHOUETTE:
        out.append(_note("st_weak", w=w))
    for res in (pca, cl):
        for warn in res.get("warnings") or []:
            if warn.get("code") == "pca_wide":
                out.append(_note("st_wide", n=warn["params"]["n"], cols=warn["params"]["p"]))
            if warn.get("code") == "cluster_constant_dropped":
                out.append(_note("st_dropped", columns=warn["params"]["columns"]))
    return out
