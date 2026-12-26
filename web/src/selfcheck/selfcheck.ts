/// <reference types="vite/client" />
/**
 * Самопроверка (/selfcheck/): эталоны R и крайние таблицы — в том же Worker'е и на том же ядре, что у посетителя.
 *
 * Нужна потому, что WebAssembly трижды вёл себя иначе, чем компьютер (0334, 0338, 0342), и pytest этого не видит.
 * Код сверки — tools/r_check.py и tools/edge_check.py из архива selfcheck.zip (web/build-selfcheck.mjs).
 * Параметр ?only=n_zero_group,count_regression — только названные наборы и методы.
 */

import { initRuntime, runPython } from "../pyodide/runtime";

declare const __APP_VERSION__: string;
declare const __CORE_VERSION__: string;
declare const __SELFCHECK_VERSION__: string;

type Kind = "golden" | "edge";
type Checked = [count: number, differences: string[]];
interface Plan { golden: string[]; edge: string[]; pending: string[] }
interface Report { done: boolean; core: string; app: string; checked: Record<Kind, number>; found: string[]; seconds: number }

const element = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;
const only = new URLSearchParams(location.search).get("only")?.split(",") ?? null;
const report: Report = { done: false, core: __CORE_VERSION__, app: __APP_VERSION__, checked: { golden: 0, edge: 0 }, found: [], seconds: 0 };

/** Распаковать архив и отдать список наборов и методов. */
async function unpack(): Promise<Plan> {
  const response = await fetch(`/selfcheck/selfcheck.zip?v=${__SELFCHECK_VERSION__}`);
  if (!response.ok) throw new Error(`selfcheck.zip: HTTP ${response.status}`);
  return JSON.parse(await runPython<string>(`
import io, json, sys, zipfile
zipfile.ZipFile(io.BytesIO(bytes(__zip))).extractall("/selfcheck")
if "/selfcheck" not in sys.path:
    sys.path.insert(0, "/selfcheck")  # раньше пакетов: «tools» и «tests» встречаются и там
from tools import edge_check, r_check
_names = r_check.names()
json.dumps({"golden": _names, "edge": edge_check.groups(),
            "pending": [n for n in _names if r_check.load(n)["source"] == r_check.PENDING]})
`, { __zip: new Uint8Array(await response.arrayBuffer()) }));
}

/** Один набор эталонов: сколько чисел сверено и какие не совпали; сбой — тоже находка. */
const GOLDEN = `
import json, warnings
from tools import r_check
_case = r_check.load(__name)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    _now = r_check.numbers(r_check.script(__name, _case), len(_case["runs"]))
_found = [f"{__name}, прогон {d.run} ({_case['runs'][d.run - 1]['method']}), {d.what}: эталон {d.golden!r}, браузер {d.now!r}"
          for d in r_check.differences(_case, _now)]
json.dumps([sum(map(len, _case["numbers"])), _found])
`;
const EDGE = `
import json
from tools import edge_check
json.dumps(edge_check.check(__name))
`;

async function check(kind: Kind, name: string): Promise<Checked> {
  try {
    return JSON.parse(await runPython<string>(kind === "golden" ? GOLDEN : EDGE, { __name: name }));
  } catch (error) {
    const lines = (error instanceof Error ? error.message : String(error)).trim().split("\n");
    return [0, [`${name}: СБОЙ, ${lines[lines.length - 1]}`]];
  }
}

function show(verdict: string, state: "" | "ok" | "bad" = ""): void {
  element("verdict").textContent = verdict;
  element("verdict").className = state;
}

function showFound(): void {
  const { checked, found } = report;
  element("detail").textContent = `Чисел эталона: ${checked.golden}. Прогонов на крайних таблицах: ${checked.edge}. `
    + `Отличий: ${found.length}. Ядро ${report.core}, сайт ${report.app}.`;
  element("found").hidden = !found.length;
  element("found").textContent = found.slice(0, 200).join("\n");
}

function reportText(): string {
  return [element("verdict").textContent, element("detail").textContent, navigator.userAgent, ...report.found].join("\n");
}

async function main(): Promise<void> {
  const started = performance.now();
  Object.assign(window, { biostatSelfcheck: report });
  await initRuntime(({ message }) => { if (!report.done) show(message); });
  const plan = await unpack();
  const wanted = (name: string) => !only || only.includes(name);
  const tasks: [Kind, string][] = [
    ...plan.golden.filter(wanted).map((n): [Kind, string] => ["golden", n]),
    ...plan.edge.filter(wanted).map((n): [Kind, string] => ["edge", n]),
  ];
  for (const [i, [kind, name]] of tasks.entries()) {
    show(`Проверяю: ${name} (${i + 1} из ${tasks.length})`);
    const [count, differences] = await check(kind, name);
    report.checked[kind] += count;
    report.found.push(...differences);
    element<HTMLProgressElement>("bar").value = (i + 1) / tasks.length;
    showFound();
  }
  report.seconds = Math.round((performance.now() - started) / 1000);
  report.done = true;
  if (!tasks.length) show("Проверять нечего: такого набора или метода нет", "bad");
  else if (report.found.length) show(`Есть отличия: ${report.found.length}`, "bad");
  else show(`Всё совпало (${report.seconds} с)` + (plan.pending.length ? `; ждут сверки с R: ${plan.pending.join(", ")}` : ""), "ok");
  document.title = `${report.found.length || !tasks.length ? "✗" : "✓"} BioStat — самопроверка`;
}

element("copy").addEventListener("click", () => {
  navigator.clipboard.writeText(reportText()).then(() => { element("copy").textContent = "Скопировано"; });
});
main()
  .catch((error) => {
    report.done = true;
    report.found.push(String(error));
    show(`Проверка не запустилась: ${error instanceof Error ? error.message.split("\n").pop() : error}`, "bad");
  })
  .finally(() => { element("copy").hidden = false; });
