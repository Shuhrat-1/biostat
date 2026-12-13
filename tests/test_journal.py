"""Журнал анализа (`web/src/journal.ts`): записи, вопрос, совпадение выводов, смена теста
после результата, подсказки формы. Функции запускаются настоящим Node (22.6+,
`--experimental-strip-types`); без него тесты пропускаются, как в test_front_escape.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[1] / "web" / "src"


def _node() -> str | None:
    exe = shutil.which("node")
    if not exe:
        return None
    version = subprocess.run([exe, "--version"], capture_output=True, text=True,
                             encoding="utf-8").stdout.strip()
    major, minor = (int(x) for x in version.lstrip("v").split(".")[:2])
    return exe if (major, minor) >= (22, 6) else None


def _js(body: str):
    """Выполнить body (тело async-функции с `j` — модулем journal.ts), вернуть его return."""
    exe = _node()
    if exe is None:
        pytest.skip("нужен Node 22.6+ для запуска web/src/journal.ts")
    script = (f"import({json.dumps((WEB / 'journal.ts').as_uri())}).then(async (j) => {{ {body} }})"
              ".then((v) => process.stdout.write(JSON.stringify(v)))")
    out = subprocess.run([exe, "--experimental-strip-types", "--no-warnings", "-e", script],
                         capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(out.stdout)


HELPERS = """
const res = (method, p, extra = {}) => ({ method, estimates: [], statistics: extra.statistics ?? {},
  p_value: p, warnings: extra.warnings ?? [], parameters: extra.parameters ?? {}, n: 12,
  seed: null, data_quality: null });
let seq = 0; const log = [];
const add = (method, columns, p, extra = {}) => {
  const e = j.makeEntry(log, { seq: ++seq, at: "2026-12-06T01:52:07+00:00", method, label: method,
    columns, params: extra.params ?? {}, result: res(method, p, extra) });
  log.push(e); return e;
};
"""


def test_question_is_the_set_of_used_columns() -> None:
    out = _js("return [j.questionKey({value: 'урожай', group: 'сорт'}),"
              " j.questionKey({y: 'урожай', group: 'сорт', block: ''}), j.questionKey({})];")
    assert out == ["сорт · урожай", "сорт · урожай", ""]


def test_entry_keeps_p_alpha_warnings_and_aic() -> None:
    e = _js(HELPERS + """return add("one_way_anova", {value: "y", group: "g"}, 0.003, {
      parameters: {alpha: 0.01}, statistics: {aic: 41.2},
      warnings: [{code: "heterogeneous", severity: "warning", message: ""},
                 {code: "missing_dropped", severity: "info", message: ""}]});""")
    assert (e["p"], e["alpha"], e["significant"], e["aic"]) == (0.003, 0.01, True, 41.2)
    assert e["warnings"] == ["heterogeneous"] and e["afterResult"] is False


def test_switching_main_test_after_a_result_is_marked() -> None:
    out = _js(HELPERS + """
      const a = add("one_way_anova", {value: "y", group: "g"}, 0.06);
      const k = add("kruskal_wallis", {value: "y", group: "g"}, 0.04);
      const other = add("kruskal_wallis", {value: "y2", group: "g"}, 0.5);
      const tukey = add("tukey_hsd", {value: "y", group: "g"}, null);
      return [a.afterResult, k.afterResult, other.afterResult, tukey.afterResult,
              j.verdict(j.sameQuestion(log, a)), j.verdict(j.sameQuestion(log, other))];""")
    assert out == [False, True, False, False, "disagree", None]


def test_verdict_agree_uses_the_last_run_of_each_test() -> None:
    out = _js(HELPERS + """
      add("one_way_anova", {value: "y", group: "g"}, 0.2);
      add("one_way_anova", {value: "y", group: "g"}, 0.01);
      const k = add("kruskal_wallis", {value: "y", group: "g"}, 0.02);
      return j.verdict(j.sameQuestion(log, k));""")
    assert out == "agree"


def test_selection_gives_the_submodel_hint_for_the_same_response() -> None:
    out = _js(HELPERS + """
      add("stepwise_selection", {y: "y"}, null, {params: {variables: "x1, x2, x6, x7, x9"},
        parameters: {selected: ["x1", "x2", "x6", "x9"]}});
      add("regression_subsets", {y: "z"}, null, {parameters: {subsets: [
        {terms: ["x1"], aic: 10}, {terms: ["x1", "x3"], aic: 8}, {terms: [], aic: 12}]}});
      const h = j.formHints(log, "multiple_regression", {y: "y"});
      return [h.submodel.value, h.variables.value, h.submodel.from.seq,
              j.formHints(log, "multiple_regression", {y: "z"}).submodel.value,
              Object.keys(j.formHints(log, "multiple_regression", {y: "w"})),
              Object.keys(j.formHints(log, "stepwise_selection", {y: "y"}))];""")
    assert out == ["x1, x2, x6, x9", "x1, x2, x6, x7, x9", 1, "x1, x3", [], []]


def test_clock_and_params_text() -> None:
    out = _js("return [j.clock('2026-12-06T01:52:07+00:00'),"
              " j.paramsText({alpha: 0.05, variables: '', models: ['a', 'b'], x: null})];")
    assert out == ["01:52", "alpha = 0.05; models = a, b"]


def test_journal_records_the_data_of_each_run() -> None:
    """Шаг C: файл, число строк и отпечаток — чтобы отчёт и сверка знали, на чём считали."""
    out = _js(HELPERS + """
      const e = j.makeEntry([], { seq: 1, at: "2026-12-06T16:00:00+00:00", method: "one_way_anova",
        label: "ANOVA", columns: {value: "y", group: "g"}, params: {}, result: res("one_way_anova", 0.01),
        data: {file: "урожай.csv", sha256: "1a2b3c4d5e6f", rows: 120} });
      const plan = j.makeEntry([], { seq: 2, at: "x", method: "replication_power", label: "P",
        columns: {}, params: {}, result: res("replication_power", null) });
      const t = (k) => ({"journal.rows": "строк", "journal.col.data": "Данные"})[k] ?? k;
      return [e.data, plan.data, j.dataText(e.data, t), j.journalRows([e], t)[0][2]];""")
    assert out[0] == {"file": "урожай.csv", "sha256": "1a2b3c4d5e6f", "rows": 120}
    assert out[1] is None
    assert out[2] == "урожай.csv · 120 строк · SHA 1a2b3c4d" and out[3] == "Данные"


def test_entry_notes_for_the_journal_notebook() -> None:
    """Заметки прогона в ноутбуке журнала: смена теста с причиной, план."""
    got = _js("""
      const t = (k) => ({"journal.after": "Тест сменён после результата", "journal.reasonPrefix": "Причина",
        "journal.planPrefix": "План", "plan.ok": "по плану", "plan.off": "отклонение",
        "plan.dev.alpha": "α"})[k] ?? k;
      const base = { afterResult: false, reason: "", plan: null };
      return [j.entryNotes(base, t), j.entryNotes({ ...base, afterResult: true, reason: "выброс" }, t),
              j.entryNotes({ ...base, afterResult: true }, t), j.entryNotes({ ...base, plan: [] }, t),
              j.entryNotes({ ...base, plan: ["alpha"] }, t)];
    """)
    assert got == [[], ["Тест сменён после результата. Причина: выброс"], ["Тест сменён после результата"],
                   ["План: по плану"], ["отклонение: α"]]
