"""Одна группировка × много откликов (core/stats/batch.py).

Каждая строка — тот же расчёт, что у формы метода для одного отклика; поправка на число
откликов — по определению Холма (Holm 1979), как p.adjust(method = "holm") в R.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from core.runner import run_method
from core.validation.parser import parse_file

ROOT = Path(__file__).resolve().parents[1]
FIELD = {"group": "сорт"}


def _example(name: str):
    d = json.loads((ROOT / "content" / "examples" / f"{name}.json").read_text(encoding="utf-8"))
    return parse_file("\n".join(["\t".join(d["columns"])] + ["\t".join(r) for r in d["rows"]]).encode())


def _batch(table, cols: dict, **params) -> dict:
    return run_method(table, "batch_group_comparison", cols, params,
                      module="core.stats.batch", kind="batch").to_dict()


def _single(table, method: str, value: str, group: str, module: str = "core.stats.anova") -> dict:
    return run_method(table, method, {"value": value, "group": group}, {},
                      module=module, kind="many_groups").to_dict()


def _holm(p: list[float]) -> list[float]:
    """Холм по определению: шаг вниз, max накопленный, не больше 1."""
    order = np.argsort(p)
    m, out, running = len(p), [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def test_welch_rows_repeat_the_single_response_form() -> None:
    table = _example("field_trial")
    res = _batch(table, FIELD)
    rows = {r["response"]: r for r in res["parameters"]["rows"]}
    assert set(rows) == {"урожай", "высота", "площадь"}
    for name, row in rows.items():
        one = _single(table, "welch_anova", name, "сорт", "core.stats.oneway")
        assert row["stat"] == pytest.approx(one["statistics"]["F"])
        assert row["p"] == pytest.approx(one["p_value"])
        assert row["letters"] == one["parameters"]["letters"]
        eta = _single(table, "one_way_anova", name, "сорт")["statistics"]["eta_squared"]
        assert row["effect"] == pytest.approx(eta)
    effects = [r["effect"] for r in res["parameters"]["rows"]]
    assert effects == sorted(effects, reverse=True)


@pytest.mark.parametrize("correction", ["holm", "bonferroni"])
def test_correction_by_definition(correction: str) -> None:
    rows = _batch(_example("field_trial"), FIELD, correction=correction)["parameters"]["rows"]
    p = [r["p"] for r in rows]
    expected = _holm(p) if correction == "holm" else [min(1.0, x * len(p)) for x in p]
    assert [r["p_adj"] for r in rows] == pytest.approx(expected)


def test_f_uses_tukey_letters_and_kw_uses_epsilon_squared() -> None:
    table = _example("field_trial")
    f_row = next(r for r in _batch(table, FIELD, test="f")["parameters"]["rows"] if r["response"] == "урожай")
    tukey = _single(table, "tukey_hsd", "урожай", "сорт")
    assert f_row["letters"] == tukey["parameters"]["letters"]
    res = _batch(table, FIELD, test="kw")
    row = next(r for r in res["parameters"]["rows"] if r["response"] == "урожай")
    h, n = _single(table, "kruskal_wallis", "урожай", "сорт")["statistics"]["H"], 18
    assert row["effect_kind"] == "epsilon2" and row["effect"] == pytest.approx(h * (n + 1) / (n * n - 1))
    kw = _single(table, "kruskal_wallis", "урожай", "сорт")
    assert row["letters"] == kw["parameters"]["letters"] and "batch_kw_dunn" in [w["code"] for w in res["warnings"]]


def test_block_switches_to_rcbd_with_tukey_letters() -> None:
    rng = np.random.default_rng(3)
    lines = ["вариант\tблок\tу1\tу2"] + [f"{t}\tb{b}\t{10 + i + rng.normal():.3f}\t{5 + rng.normal():.3f}"
                                           for b in range(3) for i, t in enumerate("ABCD")]
    table = parse_file("\n".join(lines).encode())
    res = _batch(table, {"group": "вариант", "block": "блок"})
    assert res["parameters"]["test"] == "rcbd"
    row = next(r for r in res["parameters"]["rows"] if r["response"] == "у1")
    one = run_method(table, "rcbd_anova", {"value": "у1", "group": "вариант", "block": "блок"}, {},
                     module="core.stats.blocking", kind="blocked").to_dict()
    treat = next(r for r in one["parameters"]["anova_table"] if r["term"] == "Treatment")
    assert (row["stat"], row["df1"], row["df2"]) == (pytest.approx(treat["F"]), treat["df"], 6)
    assert row["letters"] and set(row["letters"]) == set("ABCD")


def test_responses_list_and_errors() -> None:
    table = _example("field_trial")
    res = _batch(table, FIELD, responses="высота; урожай")
    assert {r["response"] for r in res["parameters"]["rows"]} == {"урожай", "высота"}
    with pytest.raises(ValueError):
        _batch(table, FIELD, responses="сорт")
    with pytest.raises(ValueError):
        _batch(table, FIELD, test="t")


def test_site_form_sends_one_response_per_line_names_may_hold_commas() -> None:
    """Форма сайта шлёт отклики по строке: имя «масса, г» не режется на два."""
    text = "сорт;масса, г;высота\nA;1,0;10\nA;1,2;11\nA;0,9;12\nB;2,0;15\nB;2,2;16\nB;1,9;18\n"
    table = parse_file(text.encode("utf-8"))
    out = _batch(table, {"group": "сорт"}, responses="масса, г\nвысота")
    assert {r["response"] for r in out["parameters"]["rows"]} == {"масса, г", "высота"}
    assert out["parameters"]["group"] == "сорт" and out["parameters"]["block"] is None


WEB = ROOT / "web" / "src"


def test_front_texts_messages_and_methods_exist() -> None:
    """Ключи BatchTable и формы — на трёх языках; заметки ядра — в coreMessages; методы строк — в каталоге."""
    import re

    from core.validation.catalog import CATALOG

    i18n = (WEB / "i18n.tsx").read_text(encoding="utf-8")
    src = (WEB / "BatchTable.tsx").read_text(encoding="utf-8")
    keys = set(re.findall(r't\("([\w.]+)"\)', src)) | {"batch.export", "param.responses", "param.responsesAll",
                                                       "map.eachResponse", "map.eachResponseHint"}
    keys |= {f"batch.{k}.{v}" for k, vs in {"stat": ("welch", "f", "kw", "rcbd"),
                                             "corr": ("holm", "bonferroni", "fdr"),
                                             "letters": ("welch", "f", "rcbd")}.items() for v in vs}
    assert all(i18n.count(f'"{k}": ') == 3 for k in keys), [k for k in keys if i18n.count(f'"{k}": ') != 3]
    messages = (WEB / "coreMessages.tsx").read_text(encoding="utf-8")
    batch_src = (ROOT / "core" / "stats" / "batch.py").read_text(encoding="utf-8")
    assert all(f"  {code}: {{" in messages for code in set(re.findall(r'add_warning\("(batch_\w+)"', batch_src)))
    single = dict(re.findall(r'(\w+): "(\w+)"', src[src.index("BATCH_SINGLE"):src.index("};", src.index("BATCH_SINGLE"))]))
    from core.stats.batch import TESTS
    assert single == {k: v[0] for k, v in TESTS.items()} and set(single.values()) <= {m.method for m in CATALOG}


@pytest.mark.parametrize("test, method, module", [("welch", "welch_anova", "core.stats.oneway"),
                                                  ("f", "tukey_hsd", "core.stats.anova")])
def test_letters_agree_with_the_pairwise_p_of_their_method(test: str, method: str, module: str) -> None:
    """Общая буква ⇔ P пары ≥ α — то же правило сверяет R-шаблон (cld_mismatch)."""
    import numpy as np

    from core.runner import run_method

    rng = np.random.default_rng(7)
    lines = ["g;y1;y2"] + [f"{g};{rng.normal(m1, 1):.3f};{rng.normal(m2, 2):.3f}"
                           for g, m1, m2 in [("A", 10, 5), ("B", 10.6, 5), ("C", 11.4, 7), ("D", 12, 7.5)]
                           for _ in range(8)]
    table = parse_file(("\n".join(lines) + "\n").encode())
    res = _batch(table, {"group": "g"}, test=test)
    shared = 0
    for row in res["parameters"]["rows"]:
        single = run_method(table, method, {"value": row["response"], "group": "g"}, {}, module=module,
                            kind="many_groups").to_dict()
        for c in single["parameters"]["comparisons"]:
            share = bool(set(row["letters"][c["group1"]]) & set(row["letters"][c["group2"]]))
            shared += share
            assert share == (c["p_adj"] >= 0.05), (row["response"], c)
    assert shared  # в данных есть и неразличимые пары, не только «все разные»
