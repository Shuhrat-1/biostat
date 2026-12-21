/**
 * BioStat — главный экран.
 *
 * Полный путь: загрузка файла -> предпросмотр и качество -> выбор метода
 * и колонок -> результат с диагностикой.
 *
 * Все расчёты идут в браузере через Pyodide: данные не покидают машину
 * пользователя.
 */

import { lazy, Suspense, useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import {
  MethodPanel,
  PreviewPanel,
  QualityPanel,
  ResultPanel,
  UnusableFile,
  WelcomeScreen,
} from "./components";
import { exampleFileBytes } from "./exampleData";
import {
  buildProvenance,
  isoWithOffset,
  sha256Hex,
  type InputFile,
  type Provenance,
} from "./provenance";
import {
  currentCall,
  deadEndR,
  exportJournal,
  exportR,
  getPlotData,
  getRows,
  parseFile,
  planningSuggestions,
  runMethod,
  runtimeVersions,
  tableSuggestions,
  type ColumnSelection,
  type ColumnType,
  type MethodSuggestion,
  type ParsedTable,
  type PlotBundle,
  type JournalRun,
  type StatResult,
  type AutopilotReport,
} from "./pyodide/bridge";
import { cancelRun, initRuntime, type LoadProgress } from "./pyodide/runtime";
import { RunStatus, slowHint } from "./RunStatus";
import { I18nContext, LANGUAGES, useLang, useT, type Lang } from "./i18n";
import { c, s } from "./styles";
import { SensoryMap } from "./SensoryMap";
import { GOAL_NODE, GoalCard, goalMethod, goalReady, type Goal } from "./GoalCard";
import { AutopilotPanel } from "./AutopilotPanel";
import { useMapSync } from "./useMapSync";
import { JournalPanel } from "./JournalPanel";
import { clock, entryNotes, makeEntry, type JournalEntry } from "./journal";
import { downloadBlob } from "./download";
import { scriptLabels } from "./resultExport";
import { deviations, type Plan } from "./plan";
import { PlanPanel } from "./PlanPanel";
import { statText } from "./conclusion";
import { launchParams, LinkedMethodNote, useLinkedMethod } from "./linkedMethod";
import { explainError } from "./userErrors";
import { MAX_FILE_BYTES, megabytes } from "./limits";

// ECharts тяжёлый — грузим отдельным чанком при первом показе графиков.
const Plots = lazy(() => import("./charts").then((m) => ({ default: m.Plots })));

/** Корень: держит выбранный язык и раздаёт его через контекст. */
export default function App() {
  // Язык из ссылки (?lang=) важнее сохранённого; неизвестное значение игнорируется.
  const [lang, setLang] = useState<Lang>(() => launchParams().lang ?? storedLang() ?? "ru");
  // Держим <html lang> в синхроне с UI-языком — для SEO и скринридеров.
  useEffect(() => {
    document.documentElement.lang = lang;
    saveLang(lang);
  }, [lang]);
  return (
    <I18nContext.Provider value={lang}>
      <AppInner lang={lang} setLang={setLang} />
    </I18nContext.Provider>
  );
}

const LANG_KEY = "biostat.lang";

/**
 * Язык прошлого визита (аудит 05-06). localStorage может быть недоступен
 * (приватный режим, запрет cookies) — тогда язык по умолчанию, без ошибки.
 */
function storedLang(): Lang | null {
  try {
    const v = window.localStorage.getItem(LANG_KEY);
    return LANGUAGES.some((l) => l.code === v) ? (v as Lang) : null;
  } catch {
    return null;
  }
}

function saveLang(lang: Lang): void {
  try {
    window.localStorage.setItem(LANG_KEY, lang);
  } catch {
    // хранилище недоступно — язык просто не запомнится
  }
}

function AppInner({
  lang,
  setLang,
}: {
  lang: Lang;
  setLang: (l: Lang) => void;
}) {
  const t = useT();
  const [progress, setProgress] = useState<LoadProgress>({
    stage: "idle",
    message: "",
  });
  const [fileBytes, setFileBytes] = useState<Uint8Array | null>(null);
  // Имя, размер и SHA-256 исходного файла — для provenance выгрузки (P4).
  const [inputFile, setInputFile] = useState<InputFile | null>(null);
  // Сведения о последнем расчёте: метод, колонки, параметры, время, версии.
  const [provenance, setProvenance] = useState<Provenance | null>(null);
  const [table, setTable] = useState<ParsedTable | null>(null);
  const [typeOverrides, setTypeOverrides] = useState<Record<string, ColumnType>>(
    {},
  );
  const [result, setResult] = useState<StatResult | null>(null);
  // Журнал анализа: расчёты по файлу в памяти вкладки; новый файл — новый журнал.
  const [journal, setJournal] = useState<JournalEntry[]>([]);
  // План анализа (этап 1): как журнал — только в памяти вкладки и в выгрузке.
  const [plan, setPlan] = useState<Plan | null>(null);
  const [planOpen, setPlanOpen] = useState(false);
  // Цель анализа («Что вы хотите узнать?») и её главные роли; форма метода
  // показывается, когда есть цель с ролями, запрос карты или выбор из полного списка.
  const [goal, setGoal] = useState<Goal | null>(null);
  const [goalRoles, setGoalRoles] = useState<ColumnSelection>({});
  const [formShown, setFormShown] = useState(false);
  // Вкладка: автопилот (по умолчанию — с него обычно начинают) или ручной режим; отчёт автопилота.
  const [mode, setMode] = useState<"auto" | "manual">("auto");
  const [apReport, setApReport] = useState<AutopilotReport | null>(null);
  const journalSeq = useRef(0);
  // Снимок вызова каждого прогона (seq → вызов, типы колонок, результат, подписи) — для ноутбука журнала.
  const snapshots = useRef(new Map<number, Omit<JournalRun, "stat" | "time" | "notes" | "label">>());
  const newJournal = () => {
    setApReport(null);
    setMode("auto");
    setGoal(null);
    setGoalRoles({});
    setFormShown(false);
    journalSeq.current = 0;
    snapshots.current.clear();
    setJournal([]);
  };
  const setReason = (seq: number, reason: string) =>
    setJournal((list) => list.map((e) => (e.seq === seq ? { ...e, reason } : e)));
  const [plots, setPlots] = useState<PlotBundle | null>(null);
  // Режим планирования без данных: список методов, которым файл не нужен.
  const [planning, setPlanning] = useState<MethodSuggestion[] | null>(null);
  const [busy, setBusy] = useState(false);
  // Расчёт пользователя идёт (для плашки «Остановить»), подсказка о долгом методе,
  // перезапуск Worker'а после отмены, рантайм хоть раз загрузился (UI не размонтируем).
  const [running, setRunning] = useState(false);
  const [hint, setHint] = useState<string | null>(null);
  const [restarting, setRestarting] = useState(false);
  const [booted, setBooted] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Предпросмотр сворачивается после первого расчёта по файлу: дальше он стоит на пути
  // к карте и форме (аудит 05-03). Ручной выбор пользователя держится до нового файла.
  const [previewFolded, setPreviewFolded] = useState(false);
  // Номер таблицы: растёт с новым файлом, примером, сменой типа и сбросом,
  // но не со сменой языка — форма метода тогда сохраняет выбор.
  const [tableKey, setTableKey] = useState(0);
  const nextTable = () => setTableKey((k) => k + 1);
  const previewTouched = useRef(false);
  const unfoldPreview = () => {
    setPreviewFolded(false);
    previewTouched.current = false;
  };
  const map = useMapSync(table, result);
  // Метод из ссылки со страницы-объяснения (?method=): применяется к первой таблице.
  const fileKey = inputFile ? `${inputFile.name}:${inputFile.sha256}` : null;
  const linked = useLinkedMethod(table?.suggestions ?? null, fileKey, map.requestMethod);
  // Запрос к форме (лист карты, ссылка, план) открывает форму.
  useEffect(() => {
    if (map.request) setFormShown(true);
  }, [map.request]);
  // Цель с заполненными ролями — метод в форме; без метода (доля, счёт, балл) роли
  // уходят в карту. Повтор после смены типа колонки: карта сбрасывает роли с таблицей.
  useEffect(() => {
    if (!table || !goal || !goalReady(goal, goalRoles)) return;
    const method = goalMethod(goal, goalRoles, table);
    if (method) map.requestMethod(method, undefined, goalRoles);
    else map.giveRoles(goalRoles);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [table, goal, JSON.stringify(goalRoles)]);
  const chooseGoal = (next: Goal) => {
    if (next === goal) return;
    setGoal(next);
    setGoalRoles({});
  };
  // После расчёта результат подводится под верх окна и получает фокус: иначе он
  // остаётся за нижним краем, и о завершении расчёта ничто не говорит (аудит 04-03, 05-05).
  const resultRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!result || !resultRef.current) return;
    resultRef.current.scrollIntoView({ block: "start" });
    resultRef.current.focus({ preventScroll: true });
  }, [result]);

  useEffect(() => {
    let cancelled = false;
    initRuntime((p) => {
      if (cancelled) return;
      setProgress(p);
      if (p.stage === "ready") setBooted(true);
    }).catch((e) => {
      if (!cancelled) {
        setError(explainError(e, t));
        setProgress({ stage: "error", message: "" });
      }
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const runParse = async (
    bytes: Uint8Array,
    overrides: Record<string, ColumnType>,
  ) => {
    setBusy(true);
    setError(null);
    try {
      setTable(await parseFile(bytes, { type_overrides: overrides, lang }));
    } catch (e) {
      setError(explainError(e, t));
      setTable(null);
    } finally {
      setBusy(false);
    }
  };

  // При смене языка подписи методов (они приходят из ядра) перезапрашиваются для
  // уже разобранной таблицы — без повторного разбора: вкладка, метод, колонки и
  // результат остаются (задание patch-132, п. 4).
  useEffect(() => {
    if (table) void relabel();
    if (planning) void openPlanning();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [lang]);

  const suggestionOf = (method: string) =>
    [...(table?.suggestions ?? []), ...(planning ?? [])].find((sg) => sg.method === method);
  const methodLabel = (method: string) => suggestionOf(method)?.label;
  // Все параметры метода для provenance: заданные в форме и значения по умолчанию.
  const effectiveParams = (method: string, kwargs: Record<string, unknown>) => ({
    ...Object.fromEntries((suggestionOf(method)?.params ?? []).map((p) => [p.name, p.default])),
    ...kwargs,
  });

  const relabel = async () => {
    try {
      const suggestions = await tableSuggestions(lang);
      setTable((cur) => (cur ? { ...cur, suggestions } : cur));
    } catch (e) {
      setError(explainError(e, t));
    }
  };

  const handleFile = async (file: File) => {
    nextTable();
    newJournal();
    unfoldPreview();
    setPlanning(null);
    setResult(null);
    setPlots(null);
    setTypeOverrides({});
    // Огромный файл не читаем вовсе: разбор упал бы с MemoryError через полминуты (аудит 03-05).
    if (file.size > MAX_FILE_BYTES) {
      setTable(null);
      setFileBytes(null);
      setError(t("error.fileOverLimit")
        .replace("{size}", megabytes(file.size))
        .replace("{limit}", megabytes(MAX_FILE_BYTES)));
      return;
    }
    const bytes = new Uint8Array(await file.arrayBuffer());
    setFileBytes(bytes);
    setInputFile({ name: file.name, size_bytes: file.size, sha256: await sha256Hex(bytes) });
    await runParse(bytes, {});
  };

  // Пример данных идёт тем же путём, что и загруженный файл.
  const handleExample = async () => {
    nextTable();
    newJournal();
    unfoldPreview();
    setPlanning(null);
    setResult(null);
    setPlots(null);
    setTypeOverrides({});
    const bytes = exampleFileBytes(lang);
    setFileBytes(bytes);
    setInputFile({ name: `biostat_example_${lang}.csv`, size_bytes: bytes.length, sha256: await sha256Hex(bytes) });
    await runParse(bytes, {});
  };

  // Смена типа колонки — переразбираем тот же файл с новым переопределением.
  const handleTypeChange = async (column: string, type: ColumnType) => {
    if (!fileBytes) return;
    const next = { ...typeOverrides, [column]: type };
    nextTable();
    setTypeOverrides(next);
    setResult(null);
    setPlots(null);
    await runParse(fileBytes, next);
  };

  /** Прогон → журнал (и снимок для ноутбука и R-скрипта): ручной режим и шаги автопилота. */
  const recordRun = (
    method: string, columns: ColumnSelection, kwargs: Record<string, unknown>, res: StatResult,
    call: { module: string; kind: string; columns: ColumnSelection; kwargs: Record<string, unknown> } | null,
    at: string, source: "manual" | "auto" = "manual",
  ) => {
    const seq = ++journalSeq.current;
    if (call) {
      snapshots.current.set(seq, { method, module: call.module, kind: call.kind, columns: call.columns,
        params: call.kwargs, overrides: { ...typeOverrides }, result: res, labels: { ...scriptLabels(res, t, lang) } });
    }
    const label = (methodLabel(method) ?? method) + (source === "auto" ? ` · ${t("ap.tab.auto")}` : "");
    setJournal((list) => [...list, makeEntry(list, {
      seq, at, method, label, columns: { ...columns }, params: effectiveParams(method, kwargs),
      stat: statText(res), result: res,
      data: planning || !inputFile || !table ? null
        : { file: inputFile.name, sha256: inputFile.sha256, rows: table.n_rows },
      plan: plan ? deviations(plan, method, effectiveParams(method, kwargs)) : null,
    })]);
  };

  /** Отчёт автопилота: каждый шаг — запись журнала, как ручной прогон. */
  const onAutopilot = (report: AutopilotReport) => {
    const at = isoWithOffset(new Date());
    // Сводная таблица: в журнал — она одна, без прогона проверки на каждый отклик.
    const batch = report.steps[0]?.method === "batch_group_comparison";
    for (const st of report.steps.filter((x) => !(batch && x.role === "diagnostics"))) {
      recordRun(st.method, st.columns, st.params, st.result,
        { module: st.module, kind: st.kind, columns: st.columns, kwargs: st.params }, at, "auto");
    }
    setApReport(report);
  };

  /** Из автопилота в ручной режим: форма метода с теми же колонками (журнал отметит отступление). */
  const toManual = (method: string, preset: Record<string, string>, columns: ColumnSelection) => {
    setMode("manual");
    map.requestMethod(method, preset, columns);
  };

  const handleRun = async (
    method: string,
    columns: ColumnSelection,
    kwargs: Record<string, unknown>,
  ) => {
    setBusy(true);
    setRunning(true);
    setHint(slowHint(method, table?.n_rows ?? 0));
    setError(null);
    setPlots(null);
    try {
      const computedAt = isoWithOffset(new Date());
      const res = await runMethod(method, columns, kwargs);
      setProvenance(buildProvenance({
        computed_at: computedAt,
        input_file: planning || !inputFile || !table ? null : {
          ...inputFile, encoding: table.dialect.encoding, delimiter: table.dialect.delimiter,
          decimal: table.dialect.decimal, has_header: table.dialect.has_header,
        },
        runtime: await runtimeVersions().catch(() => ({})),
        method: { id: method, name: methodLabel(method) ?? method },
        parameters: effectiveParams(method, kwargs),
        columns: { ...columns },
        language: lang,
        study_context: map.context,
      }));
      setResult(res);
      recordRun(method, columns, kwargs, res, currentCall(), computedAt);
      if (!previewTouched.current) setPreviewFolded(true);
      // Графики строим после результата и не роняем расчёт, если они не вышли.
      try {
        setPlots(await getPlotData(method, columns));
      } catch {
        setPlots(null);
      }
    } catch (e) {
      if (!isCancel(e)) setError(e instanceof Error ? e.message : String(e));
      setResult(null);
    } finally {
      setBusy(false);
      setRunning(false);
    }
  };

  // Отмена: Worker останавливается и запускается заново (таблица восстанавливается).
  const handleCancel = async () => {
    setRestarting(true);
    try {
      await cancelRun();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setRestarting(false);
    }
  };

  // R-скрипт журнала: те же снимки прогонов, расчёт средствами R со сверкой (core/export_r.py).
  const journalRuns = (): JournalRun[] => journal.flatMap((e) => {
    const snap = snapshots.current.get(e.seq);
    return snap ? [{ ...snap, label: e.label, stat: e.stat, time: clock(e.at), notes: entryNotes(e, t) }] : [];
  });
  // Планирование опыта (гл. 19): методы без колонок, файл не нужен.
  // Ноутбук журнала: снимки прогонов + заметки журнала; прогоны без снимка (до обновления) пропускаются.
  const exportJournalNotebook = async () => {
    const runs = journalRuns();
    if (!runs.length) throw new Error("empty journal");
    const zip = await exportJournal(runs, { file: inputFile?.name ?? null, rows: table?.n_rows ?? null, lang });
    downloadBlob(new Blob([zip], { type: "application/zip" }), `biostat-journal-${journal[0].at.slice(0, 10)}.zip`);
  };

  const rMeta = () => ({ file: inputFile?.name ?? null, rows: table?.n_rows ?? null, lang });
  const saveR = (text: string, name: string) =>
    downloadBlob(new Blob([text], { type: "text/plain;charset=utf-8" }), name);
  const exportRScript = async () => {
    const runs = journalRuns();
    if (!runs.length) throw new Error("empty journal");
    saveR(await exportR(runs, rMeta()), `biostat-journal-${journal[0].at.slice(0, 10)}.R`);
  };
  const exportDeadEnd = async (leaf: string) =>
    saveR(await deadEndR(leaf, map.roles, rMeta()), `biostat-${leaf}.R`);

  // Из плана без файла: сначала режим планирования (методы без данных), затем форма метода.
  const openFromPlan = async (method: string) => {
    if (!table && !planning) await openPlanning();
    map.requestMethod(method);
  };

  const openPlanning = async () => {
    newJournal();
    setBusy(true);
    setError(null);
    setResult(null);
    setPlots(null);
    try {
      setPlanning(await planningSuggestions(lang));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const reset = () => {
    nextTable();
    newJournal();
    unfoldPreview();
    setPlanning(null);
    setFileBytes(null);
    setTable(null);
    setResult(null);
    setPlots(null);
    setTypeOverrides({});
    setError(null);
  };

  // После первой загрузки интерфейс не прячем: перезапуск после отмены — плашка.
  const ready = booted;

  // Подписи слотов и параметров форм — чтобы черновик отчёта говорил словами формы.
  const reportLabels = useMemo(() => Object.fromEntries(
    [...(table?.suggestions ?? []), ...(planning ?? [])].map((m) => [m.method, {
      slots: m.slot_labels, params: Object.fromEntries(m.params.map((p) => [p.name, p.label])) }])),
  [table, planning]);

  // «План анализа»: открывается с этапа 1 полосы карты (или ссылкой в планировании).
  const planPanel = planOpen ? (
    <PlanPanel plan={plan} columns={table?.header ?? []} hasData={table !== null}
      onSave={(next) => { setPlan(next); setPlanOpen(false); }}
      onClear={() => { setPlan(null); setPlanOpen(false); }}
      onOpenMethod={(method) => void openFromPlan(method)} />
  ) : null;

  const journalPanel = (
    <JournalPanel entries={journal} onReason={setReason} plan={plan} context={map.context}
      labels={reportLabels} onNotebook={exportJournalNotebook} />
  );

  // Результат, графики и сброс — одинаковы для данных и для планирования.
  const resultsBlock = (
    <>
      <div ref={resultRef} tabIndex={-1} aria-live="polite" style={{ outline: "none", scrollMarginTop: "0.75rem" }}>
        {result && (
          <ResultPanel
            result={result}
            context={map.context}
            methodLabel={methodLabel(result.method)}
            provenance={provenance}
            journal={journal}
            plan={plan}
            onRScript={table ? exportRScript : undefined}
            onOpenMethod={(method, columns, preset) => map.requestMethod(method, preset, columns)}
          />
        )}
      </div>
      {plots && (
        <div style={s.panel}>
          <h2 style={s.h2}>{t("plots.title")}</h2>
          <Suspense
            fallback={
              <div style={{ color: c.muted }}>{t("plots.loading")}</div>
            }
          >
            <Plots bundle={plots} />
          </Suspense>
        </div>
      )}

      {journalPanel}

      {/* С файлом кнопка — в «Качестве данных», рядом с именем файла; здесь — для планирования. */}
      {!table && (
        <button
          onClick={reset}
          style={{
            ...s.button,
            background: "transparent",
            color: c.muted,
            padding: "0.4rem 0",
          }}
        >
          {t("reset")}
        </button>
      )}
    </>
  );

  return (
    <div style={s.page}>
      <div style={s.container}>
        {(table || planning) && <SkipLink />}
        <header
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "flex-start",
          }}
        >
          <div>
            <h1 style={s.h1}>BioStat</h1>
            <p style={s.sub}>{t("app.subtitle")}</p>
          </div>
          <div style={{ display: "flex", gap: "0.3rem" }}>
            {LANGUAGES.map((l) => (
              <button
                key={l.code}
                onClick={() => setLang(l.code)}
                aria-pressed={lang === l.code}
                lang={l.code}
                style={{
                  border: `1px solid ${lang === l.code ? c.accent : c.border}`,
                  background: lang === l.code ? c.selectedBg : c.panel,
                  color: lang === l.code ? c.accent : c.muted,
                  borderRadius: 6,
                  padding: "0.25rem 0.55rem",
                  fontSize: "0.8rem",
                  cursor: "pointer",
                  fontWeight: lang === l.code ? 600 : 400,
                }}
              >
                {l.code.toUpperCase()}
              </button>
            ))}
          </div>
        </header>

        <main>

        {!ready && <LoadingBar progress={progress} />}
        <RunStatus active={running} hint={hint} restarting={restarting} onCancel={handleCancel} />
        {error && <div style={s.error}>{error}</div>}

        {ready && (
          <>
            {!table && !planning && linked.names && linked.phase === "waiting" && (
              <LinkedMethodNote names={linked.names} text="selected" onCancel={linked.cancel} />
            )}

            {table && linked.names && linked.phase === "unfit" && (
              <LinkedMethodNote names={linked.names} text="unfit" onCancel={linked.cancel} />
            )}

            {!table && !planning && (
              <WelcomeScreen
                onFile={handleFile}
                onExample={handleExample}
                onPlanning={openPlanning}
                busy={busy}
              />
            )}

            {!table && planning && (
              <>
                <div style={{ ...s.panel, color: c.muted, fontSize: "0.9rem" }}>
                  {t("planning.lead")}{" "}
                  <button type="button" onClick={() => setPlanOpen(!planOpen)} style={{ border: "none",
                    background: "transparent", color: c.accent, textDecoration: "underline", cursor: "pointer",
                    padding: 0, font: "inherit" }}>{t("plan.open")}</button>
                </div>
                {planPanel}
                <MethodPanel
                  suggestions={planning}
                  summaryValues={{}}
                  onRun={handleRun}
                  busy={busy || restarting}
                  running={running}
                  onCancel={handleCancel}
                  journal={journal}
                  plan={plan}
                  request={map.request}
                />
                {resultsBlock}
              </>
            )}

            {table && table.usability?.ok === false && (
              <UnusableFile table={table} onReset={reset} />
            )}

            {table && table.usability?.ok !== false && (
              <>
                <QualityPanel table={table} fileName={inputFile?.name ?? ""} onReset={reset}
                  onMakeCategory={(column) => void handleTypeChange(column, "categorical")} />
                <PreviewPanel
                  table={table}
                  overrides={typeOverrides}
                  onTypeChange={handleTypeChange}
                  onLoadRows={getRows}
                  busy={busy}
                  folded={previewFolded}
                  onToggleFold={() => {
                    previewTouched.current = true;
                    setPreviewFolded(!previewFolded);
                  }}
                />
                <ModeTabs mode={mode} onMode={setMode} />
                {mode === "auto" ? (
                  <>
                    <AutopilotPanel table={table} goal={goal} roles={goalRoles} onGoal={chooseGoal}
                      onRoles={setGoalRoles} report={apReport} onReport={onAutopilot}
                      comparisons={plan?.comparisons === "control" ? "control" : "all"} context={map.context}
                      methodLabel={(m) => methodLabel(m) ?? m} toManual={toManual}
                      onRScript={table ? exportRScript : undefined}
                      renderPlots={(bundle) => (
                        <Suspense fallback={<div style={{ color: c.muted }}>{t("plots.loading")}</div>}>
                          <Plots bundle={bundle} />
                        </Suspense>
                      )} />
                    {journalPanel}
                  </>
                ) : (
                <>
                <GoalCard table={table} goal={goal} roles={goalRoles} onGoal={chooseGoal} onRoles={setGoalRoles} />
                <SensoryMap
                  suggestions={table.suggestions}
                  goalNode={goal ? GOAL_NODE[goal] : undefined}
                  onDeadEndScript={exportDeadEnd}
                  selection={map.selection}
                  recognition={map.recognition}
                  computing={map.computing}
                  hasRoles={map.hasRoles}
                  hasBlock={map.hasBlock}
                  context={map.context}
                  onContext={map.setContext}
                  onPickLeaf={map.onPickLeaf}
                  stage={map.stage}
                  onPlan={() => setPlanOpen(!planOpen)}
                  planned={plan !== null}
                />
                {planPanel}
                {!formShown && !result ? (
                  <FormWaiting onAll={() => setFormShown(true)} />
                ) : (
                <MethodPanel
                  suggestions={table.suggestions}
                  summaryValues={table.summary_values}
                  onRun={handleRun}
                  busy={busy || restarting}
                  running={running}
                  onCancel={handleCancel}
                  blockHint={map.blockHint}
                  tableKey={tableKey}
                  request={map.request}
                  onSelection={map.onSelection}
                  journal={journal}
                  plan={plan}
                />
                )}
                {resultsBlock}
                </>
                )}
              </>
            )}
          </>
        )}
        </main>
        <SiteFooter />
      </div>
    </div>
  );
}

/** Адрес статичной страницы на языке интерфейса: английская — без префикса. */
function pagePath(slug: string, lang: Lang): string {
  return lang === "en" ? `/${slug}/` : `/${lang}/${slug}/`;
}

/**
 * Подвал: «Конфиденциальность · Условия · Методы и проверка · Лицензия». Ссылки
 * открываются в новой вкладке: вкладка с файлом и расчётом остаётся как была.
 */
function SiteFooter() {
  const t = useT();
  const lang = useLang();
  const links: [string, string][] = [
    [pagePath("privacy", lang), t("footer.privacy")],
    [pagePath("terms", lang), t("footer.terms")],
    [pagePath("methods", lang), t("footer.methods")],
    ["/LICENSE.txt", t("footer.license")],
  ];
  return (
    <footer style={{ borderTop: `1px solid ${c.border}`, marginTop: "2rem", padding: "0.8rem 0",
      fontSize: "0.85rem", color: c.muted }}>
      {links.map(([href, label], i) => (
        <span key={href}>
          {i > 0 && " · "}
          <a href={href} target="_blank" rel="noopener" style={{ color: c.accent }}>
            {label}
            <span style={HIDDEN}> {t("footer.newTab")}</span>
          </a>
        </span>
      ))}
    </footer>
  );
}

/** Текст только для экранного диктора. */
const HIDDEN: CSSProperties = {
  position: "absolute", width: 1, height: 1, overflow: "hidden", clipPath: "inset(50%)",
  whiteSpace: "nowrap",
};

/**
 * Ссылка-пропуск «К расчёту» (аудит 04-04, WCAG 2.4.1): первая по Tab, видна
 * только в фокусе, ведёт к колонкам и кнопке «Рассчитать».
 */
/** Вкладки «Автопилот» и «Ручной режим» (этап 1 плана). */
function ModeTabs({ mode, onMode }: { mode: "auto" | "manual"; onMode: (m: "auto" | "manual") => void }) {
  const t = useT();
  const tab = (on: boolean): React.CSSProperties => ({
    border: "none", background: "transparent", padding: "0.55rem 0.9rem", fontSize: "0.95rem", cursor: "pointer",
    color: on ? c.accent : c.muted, fontWeight: on ? 600 : 400, borderBottom: `2px solid ${on ? c.accent : "transparent"}`,
  });
  return (
    <div role="tablist" style={{ display: "flex", gap: "0.3rem", borderBottom: `1px solid ${c.border}`, margin: "0 0 0.9rem" }}>
      {(["auto", "manual"] as const).map((m) => (
        <button key={m} role="tab" aria-selected={mode === m} style={tab(mode === m)} onClick={() => onMode(m)}>
          {t(`ap.tab.${m}`)}
        </button>
      ))}
    </div>
  );
}

/** Вместо формы, пока не выбрана цель: форма откроется на методе цели или листа карты. */
function FormWaiting({ onAll }: { onAll: () => void }) {
  const t = useT();
  return (
    <div id="calc" tabIndex={-1} style={{ ...s.panel, color: c.muted, fontSize: "0.9rem" }}>
      <h2 style={{ ...s.h2, color: c.text }}>{t("method.title")}</h2>
      {t("method.waiting")}{" "}
      <button type="button" onClick={onAll} style={{ border: "none", background: "transparent",
        color: c.accent, textDecoration: "underline", cursor: "pointer", padding: 0, font: "inherit" }}>
        {t("method.waiting.all")}</button>.
    </div>
  );
}

function SkipLink() {
  const t = useT();
  const [shown, setShown] = useState(false);
  return (
    <a
      href="#calc"
      onFocus={() => setShown(true)}
      onBlur={() => setShown(false)}
      onClick={(e) => {
        const target = document.getElementById("calc");
        if (!target) return;
        e.preventDefault();
        target.focus();
        target.scrollIntoView({ block: "start" });
      }}
      style={shown ? {
        position: "absolute", top: 8, left: 8, zIndex: 10, padding: "0.5rem 0.8rem",
        background: c.panel, color: c.accent, border: `2px solid ${c.accent}`, borderRadius: 6,
        fontWeight: 600,
      } : {
        position: "absolute", width: 1, height: 1, overflow: "hidden", clipPath: "inset(50%)",
        whiteSpace: "nowrap",
      }}
    >
      {t("skip.calc")}
    </a>
  );
}

function LoadingBar({ progress }: { progress: LoadProgress }) {
  const t = useT();
  const steps = ["loading-runtime", "loading-packages", "loading-core"];
  const index = steps.indexOf(progress.stage);
  const percent = index < 0 ? 5 : ((index + 1) / (steps.length + 1)) * 100;

  // Сообщение по стадии, а не по тексту из ядра — так оно локализуется.
  const stageKey: Record<string, string> = {
    idle: "load.runtime",
    "loading-runtime": "load.runtime",
    "loading-packages": "load.packages",
    "loading-core": "load.core",
    ready: "load.ready",
    error: "load.error",
  };
  const message = stageKey[progress.stage]
    ? t(stageKey[progress.stage])
    : progress.message;

  return (
    <div style={s.panel}>
      <div style={{ marginBottom: "0.6rem" }}>{message}</div>
      <div
        style={{
          height: 6,
          background: c.border,
          borderRadius: 3,
          overflow: "hidden",
        }}
      >
        <div
          style={{
            width: `${percent}%`,
            height: "100%",
            background: c.accent,
            transition: "width 0.4s ease",
          }}
        />
      </div>
      <div style={{ marginTop: "0.6rem", fontSize: "0.82rem", color: c.muted }}>
        {t("load.note")}
      </div>
    </div>
  );
}

/** Расчёт остановлен пользователем — не ошибка. */
function isCancel(e: unknown): boolean {
  return e instanceof Error && e.name === "CancelledError";
}
