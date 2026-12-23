"""Сверка чисел BioStat с R: эталоны в tests/golden и R-скрипты с текущими числами.

Эталон (`tests/golden/*.json`) — данные, прогоны методов и числа, которые подтвердил R. Тест
`tests/test_golden.py` считает те же прогоны текущим кодом и сравнивает: R для этого не нужен.

R нужен, когда число изменилось намеренно или добавлен новый метод:

    python tools/r_check.py                       # все скрипты в r-check/ (числа — текущего кода)
    python tools/r_check.py --only e_ancova       # только названные наборы
    python tools/r_check.py --pending             # только наборы, которые R ещё не подтвердил
    Rscript run_all.R                             # в папке r-check: сверка, итог — r-check-result.tsv
    python tools/r_check.py --accept r-check      # подтверждённые числа становятся эталоном
    python tools/r_check.py --compare             # чем текущий код отличается от эталона, без R

--accept берёт числа из самих скриптов и только там, где R подтвердил все до одного и файл с тех пор
не менялся: закрепить непроверенное число нельзя.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.export_r import r_script  # noqa: E402
from core.runner import run_method  # noqa: E402
from core.validation.parser import parse_file  # noqa: E402

GOLDEN = ROOT / "tests" / "golden"
PENDING = "ждёт сверки с R"
RESULT = "r-check-result.tsv"
_BRIDGE = ROOT / "web" / "src" / "pyodide" / "bridge.ts"
_NAME, _VALUE = r'"((?:[^"\\]|\\.)*)"', r"(-?[\d.]+(?:e[-+]?\d+)?|NaN|-?Inf|NA)"
_LINE = re.compile(rf"\b(check|check_p|check_all)\((\d+), {_NAME}, (.*)$", re.M)
_ITEM = re.compile(rf"(?:{_NAME}|([\w.]+)|`([^`]*)`) = {_VALUE}(?:, )?")

Numbers = list[dict[str, tuple[float, float]]]


@dataclass(frozen=True)
class Difference:
    """Число эталона, которого текущий код не воспроизвёл (now = None — такого числа больше нет)."""

    run: int
    what: str
    golden: float
    now: float | None


def load(name: str) -> dict[str, Any]:
    """Набор: данные, прогоны и числа эталона."""
    return json.loads((GOLDEN / f"{name}.json").read_text(encoding="utf-8"))


def save(name: str, case: dict[str, Any]) -> None:
    """Набор в JSON: колонка, прогон и числа прогона — по строке, чтобы git показывал изменения."""
    def rows(items: list[str]) -> str:
        return ",\n".join(f"  {i}" for i in items)

    def dump(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False)

    columns = "null" if case["columns"] is None else "{\n" + rows(
        [f"{dump(k)}: {dump(v)}" for k, v in case["columns"].items()]) + "\n }"
    text = (f'{{"source": {dump(case["source"])},\n "columns": {columns},\n "runs": [\n{rows([dump(r) for r in case["runs"]])}\n ],\n'
            f' "numbers": [\n{rows([dump(n) for n in case["numbers"]])}\n ]}}\n')
    (GOLDEN / f"{name}.json").write_text(text, encoding="utf-8", newline="\n")


def names() -> list[str]:
    """Все наборы по алфавиту."""
    return sorted(p.stem for p in GOLDEN.glob("*.json"))


def _table(columns: dict[str, list[str]] | None) -> Any:
    """Таблица из колонок текста — через тот же разбор файла, что на сайте."""
    if columns is None:
        return None
    out = io.StringIO()
    writer = csv.writer(out, delimiter=";", lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(zip(*columns.values()))
    return parse_file(out.getvalue().encode(), delimiter=";", decimal=".", has_header=True)


def script(name: str, case: dict[str, Any]) -> str:
    """R-скрипт набора с числами текущего кода."""
    bridge, table, runs = _BRIDGE.read_text(encoding="utf-8"), _table(case["columns"]), []
    for run in case["runs"]:
        module = re.search(rf'\n  {run["method"]}: "([\w.]+)"', bridge)
        result = run_method(table, run["method"], run["columns"], dict(run["params"]), module=module[1], kind=run["kind"])
        runs.append({**run, "result": result.to_dict(), "label": run["method"]})
    return r_script(table, None, runs, {"file": name, "rows": table.n_rows if table else 0}, "ru")


def numbers(text: str, n_runs: int) -> Numbers:
    """Числа BioStat из вызовов check() скрипта: по прогонам {величина: (число, допуск)}."""
    out: Numbers = [{} for _ in range(n_runs)]
    for kind, run, what, rest in _LINE.findall(text):
        found = out[int(run) - 1]
        for label, value, tol in _values(kind, what, rest):
            key, k = label, 2
            while key in found:
                key, k = f"{label} #{k}", k + 1
            found[key] = (value, tol)
    return out


def _values(kind: str, what: str, rest: str) -> list[tuple[str, float, float]]:
    """Величина, число и допуск одного вызова; незнакомая запись — ошибка, а не пропуск."""
    if kind != "check_all":
        value, tol = re.match(_VALUE, rest), re.search(r", tol = ([\d.e+-]+)", rest)
        if not value:
            raise ValueError(f"Не разобран вызов {kind}: {what}")
        return [(what, _number(value[1]), float(tol[1]) if tol else 1e-6)]
    body = re.match(rf"c\(((?:{_ITEM.pattern})*)\)", rest)
    if not body or not body[1]:
        raise ValueError(f"Не разобран вызов {kind}: {what}")
    tail = rest[body.end():]
    single, each = re.search(r", tol = ([\d.e+-]+)", tail), re.search(rf", tol = c\(((?:{_ITEM.pattern})*)\)", tail)
    tols = {a or b or c: float(v) for a, b, c, v in _ITEM.findall(each[1])} if each else {}
    common = float(single[1]) if single else 1e-6
    return [(what + (a or b or c), _number(v), tols.get(a or b or c, common)) for a, b, c, v in _ITEM.findall(body[1])]


def _number(text: str) -> float:
    return {"NA": math.nan, "NaN": math.nan, "Inf": math.inf, "-Inf": -math.inf}.get(text) or float(text)


def differences(case: dict[str, Any], now: Numbers) -> list[Difference]:
    """Числа эталона, которые текущий код не повторил."""
    out = []
    for k, (old, new) in enumerate(zip(case["numbers"], now), start=1):
        for what, golden in old.items():
            value, tol = new.get(what, (None, 0.0))
            golden = math.nan if golden is None else golden
            if value is None or not _same(golden, value, tol):
                out.append(Difference(k, what, golden, value))
    return out


def _same(a: float, b: float, tol: float) -> bool:
    """Относительное совпадение; 1e-14 и меньше — ноль с точностью округления.

    Допуск — из скрипта, но не шире 1e-4: там он учитывает неточность R, а здесь сравниваются два
    расчёта одного кода (разные ОС и сборки NumPy расходятся в итеративных оценках на ~1e-7).
    """
    if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
        return a == b or (math.isnan(a) and math.isnan(b))
    return max(abs(a), abs(b)) < 1e-14 or abs(a - b) <= max(1e-6, min(tol, 1e-4)) * max(abs(a), abs(b))


def frozen(now: Numbers) -> list[dict[str, float | None]]:
    """Числа для JSON: без допусков, NaN — null."""
    return [{what: None if math.isnan(v) else v for what, (v, _) in run.items()} for run in now]


def build(out: Path, chosen: list[str]) -> None:
    """Скрипты с текущими числами и run_all.R."""
    out.mkdir(parents=True, exist_ok=True)
    for old in [*out.glob("*.R"), out / RESULT]:
        old.unlink(missing_ok=True)
    for name in chosen:
        (out / f"{name}.R").write_text(script(name, load(name)), encoding="utf-8", newline="\n")
        print(name)
    files = ", ".join(f'"{n}.R"' for n in chosen)
    (out / "run_all.R").write_text(_RUN_ALL.replace("@FILES@", files).replace("@RESULT@", RESULT), encoding="utf-8", newline="\n")
    print(f"Скриптов: {len(chosen)}. Запустите run_all.R в папке {out}")


def accept(folder: Path) -> list[str]:
    """Подтверждённые R числа — в эталон; возвращает принятые наборы."""
    accepted = []
    with (folder / RESULT).open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            path, name = folder / row["file"], Path(row["file"]).stem
            same_file = hashlib.md5(path.read_bytes()).hexdigest() == row["md5"]
            if row["mismatches"] != "0" or int(row["checks"]) == 0 or not same_file:
                print(f"НЕ принят {name}: " + ("файл изменён после сверки" if not same_file else f"не совпало {row['mismatches']}"))
                continue
            case = load(name)
            case |= {"source": f"{row['date']}, R {row['r']}",
                     "numbers": frozen(numbers(path.read_text(encoding="utf-8"), len(case["runs"])))}
            save(name, case)
            accepted.append(name)
    print(f"Принято наборов: {len(accepted)}")
    return accepted


def compare(chosen: list[str]) -> int:
    """Печатает расхождения текущего кода с эталоном; возвращает их число."""
    total = 0
    for name in chosen:
        case = load(name)
        found = differences(case, numbers(script(name, case), len(case["runs"])))
        total += len(found)
        for d in found:
            print(f"{name}, прогон {d.run} ({case['runs'][d.run - 1]['method']}), {d.what}: {d.golden!r} → {d.now!r}")
    print(f"Наборов: {len(chosen)}, расхождений: {total}")
    return total


_RUN_ALL = '''# Сверка BioStat с R: запустите в этой папке. Итог — @RESULT@; его читает tools/r_check.py --accept.
files <- c(@FILES@)
result <- NULL
details <- NULL
for (f in files) {
  cat("\\n==========", f, "==========\\n")
  e <- new.env(parent = parent.env(globalenv()))  # каждый файл — в чистом окружении
  stopped <- tryCatch({ source(f, encoding = "UTF-8", local = e); "" }, error = function(x) conditionMessage(x))
  failed <- nzchar(stopped)
  if (failed) cat("ОШИБКА:", stopped, "\\n")
  ok <- vapply(e$CHECKS, function(x) isTRUE(x[[5]]), NA)
  details <- c(details, lapply(e$CHECKS[!ok], function(x) paste0(f, ", прогон ", x[[1]], ", ", x[[2]], ": BioStat ", x[[3]], ", R ", x[[4]])),
               if (failed) paste0(f, " остановился после ", length(ok), " проверок: ", stopped))
  result <- rbind(result, data.frame(file = f, md5 = unname(tools::md5sum(f)), checks = length(ok), mismatches = sum(!ok) + failed,
                                     r = paste(R.version$major, R.version$minor, sep = "."), date = format(Sys.Date())))
}
write.table(result, "@RESULT@", sep = "\\t", quote = FALSE, row.names = FALSE)
bad <- result[result$mismatches > 0 | result$checks == 0, ]
cat("\\n==========\\nФайлов:", nrow(result), " чисел:", sum(result$checks), " не совпало:", sum(result$mismatches), "\\n")
if (nrow(bad)) {
  print(bad[, c("file", "checks", "mismatches")], row.names = FALSE)
  cat("", unlist(details), sep = "\\n")
} else cat("Все числа совпали с BioStat.\\n")
'''


def main() -> int:
    parser = argparse.ArgumentParser(description="Сверка чисел BioStat с R")
    parser.add_argument("--out", type=Path, default=ROOT / "r-check", help="папка для скриптов")
    parser.add_argument("--only", nargs="+", metavar="НАБОР", help="только эти наборы")
    parser.add_argument("--pending", action="store_true", help="только не подтверждённые R")
    parser.add_argument("--compare", action="store_true", help="сравнить текущий код с эталоном, без R")
    parser.add_argument("--accept", type=Path, metavar="ПАПКА", help="принять числа, подтверждённые R")
    args = parser.parse_args()
    if args.accept:
        accept(args.accept)
        return 0
    chosen = [n for n in args.only or names() if not args.pending or load(n)["source"] == PENDING]
    if args.compare:
        return int(compare(chosen) > 0)
    build(args.out, chosen)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
