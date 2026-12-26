/**
 * Вкладка «Автопилот» (этап 1): цель и главные роли → методы по карте → отчёт из шести шагов.
 * Расчёт и правила — core/autopilot.py; здесь только запуск и текст на языке интерфейса.
 */

import { useEffect, useState, type CSSProperties, type ReactNode } from "react";
import type {
  ApNote, ApStep, AutopilotPrep, AutopilotReport, ColumnSelection, ParsedTable, PlotBundle,
} from "./pyodide/bridge";
import { autopilotPlots, prepareAutopilot, runAutopilot } from "./pyodide/bridge";
import { TWO_WAY_METHOD, TwoWayTables } from "./TwoWayTables";
import { GoalCard, factorColumns, goalReady, type Goal } from "./GoalCard";
import { BATCH_METHOD, BatchTable } from "./BatchTable";
import { ResultPanel } from "./components";
import { ManovaTables } from "./ManovaTables";
import { LdaTables } from "./LdaTables";
import { PcaTables } from "./PcaTables";
import { ClusterTables } from "./ClusterTables";
import { SurvivalTables } from "./SurvivalTables";
import { CoxTables } from "./CoxTables";
import { BlandTables } from "./BlandTables";
import { IccTables } from "./IccTables";
import { KappaTables } from "./KappaTables";
import { agreementProblem, LimitField, pickable, SurvivalOptions } from "./AutopilotExtras";
import { pText } from "./conclusion";
import { errorText } from "./errorText";
import { useCoreMessage } from "./coreMessages";
import { useLang, useT } from "./i18n";
import { fmtValue, useTf, type Tf } from "./textParams";
import { c, s } from "./styles";

export const AUTOPILOT_GOALS: Goal[] = ["compare", "relate", "mcompare", "structure", "survival", "agreement"];
/** Многомерные цели (core/autopilot_mv.py): колонки — чипами, по умолчанию все числовые. */
const MV_GOALS: Goal[] = ["mcompare", "structure"];
/** Цели, где отчёт показывает таблицы каждого метода, а не средние групп. */
const TABLE_GOALS: Goal[] = [...MV_GOALS, "survival", "agreement"];

/** Два фактора: средние и разности — из «Простых эффектов» (Тьюки); у основного метода остаются графики остатков. */
const MEANS_PLOTS = ["means_ci", "differences", "interaction", "superplot", "group_curves"] as const;

/** Переход в ручной режим: метод, пресет параметров и колонки. */
export type ToManual = (method: string, preset: Record<string, string>, columns: ColumnSelection) => void;

const link: CSSProperties = {
  border: "none", background: "transparent", color: c.accent, textDecoration: "underline",
  cursor: "pointer", padding: 0, font: "inherit", fontSize: "0.85rem",
};

export interface AutopilotProps {
  table: ParsedTable;
  goal: Goal | null;
  roles: ColumnSelection;
  onGoal: (goal: Goal) => void;
  onRoles: (roles: ColumnSelection) => void;
  report: AutopilotReport | null;
  onReport: (report: AutopilotReport) => void;
  comparisons: "all" | "control";
  context: string;
  methodLabel: (method: string) => string;
  toManual: ToManual;
  onRScript?: () => Promise<void>;
  /** Графики — тем же компонентом, что в ручном режиме (ленивая загрузка в App). */
  renderPlots?: (bundle: PlotBundle) => ReactNode;
}

export function AutopilotPanel(props: AutopilotProps) {
  const t = useT();
  const { goal, roles, table } = props;
  const usable = goal !== null && AUTOPILOT_GOALS.includes(goal);
  return (
    <>
      <GoalCard table={table} goal={goal} roles={roles} onGoal={props.onGoal} onRoles={props.onRoles}
        goals={AUTOPILOT_GOALS} />
      {!usable && <p style={{ color: c.muted, fontSize: "0.88rem", margin: "0 0 1rem" }}>{t("ap.goalsOnly")}</p>}
      {usable && goalReady(goal, roles) && <RunBox {...props} goal={goal} />}
      {props.report && <Report {...props} report={props.report} />}
    </>
  );
}

/** Строка «найдено картой» и кнопка запуска: роли проверяются до расчёта. */
function RunBox(props: AutopilotProps & { goal: Goal }) {
  const t = useT();
  const lang = useLang();
  const tf = useTf();
  const [prep, setPrep] = useState<AutopilotPrep | null>(null);
  const [useBlock, setUseBlock] = useState(true);
  const [factorB, setFactorB] = useState("");
  const [whole, setWhole] = useState("");
  const [extra, setExtra] = useState<string[]>([]);
  const [dropped, setDropped] = useState<string[]>([]);
  const [useUnit, setUseUnit] = useState(true);
  const [eventValue, setEventValue] = useState("");
  const [limit, setLimit] = useState("");
  const [state, setState] = useState<{ busy: boolean; error: string | null }>({ busy: false, error: null });
  const mv = MV_GOALS.includes(props.goal);
  const survival = props.goal === "survival", agreement = props.goal === "agreement";
  const { value, group, block, label, event } = props.roles;
  const key = JSON.stringify([props.goal, value, group, block, event, factorB, props.table.n_rows]);
  useEffect(() => {
    let live = true;
    setExtra([]);
    setDropped([]);
    prepareAutopilot(props.goal, { ...props.roles, factor_b: factorB || undefined }).then((p) => {
      if (!live) return;
      setPrep(p);
      setExtra(p.columns ?? []);
      setEventValue(p.event_value ?? "");
    }).catch(() => live && setPrep(null));
    return () => { live = false; };
  }, [key]);
  // Блок, угаданный по раскладке, может оказаться дозой: его можно выбрать вторым фактором. Названный блоком — нет.
  const isBlock = (x: string) => useBlock && x === prep?.block && (prep.block_named || prep.block_source === "role");
  const factors = props.goal === "compare" ? factorColumns(props.table).filter((x) => x !== value && x !== group && !isBlock(x)) : [];
  const second = factors.includes(factorB) ? factorB : "";
  const placed = second && useBlock && prep?.block && [group, second].includes(whole) ? whole : "";
  const taken = [value, group, block, label, event, useBlock ? prep?.block : null];
  const others = props.goal === "relate" ? [] : pickable(props.goal, props.table, [...taken, second]);
  // Многомерная цель: выбраны все, кроме снятых; сравнение групп: отмечены дополнительные.
  const picked = mv ? others.filter((x) => !dropped.includes(x)) : extra.filter((x) => others.includes(x));
  const pick = mv ? (next: string[]) => setDropped(others.filter((x) => !next.includes(x))) : setExtra;
  const problem = mv && picked.length < 2 ? "ap.mv.needTwo" : agreement ? agreementProblem(props.table, picked)
    : survival && !eventValue ? "ap.sv.needEvent" : null;
  const numbers = agreement && picked.length === 2
    && props.table.profiles.every((p) => !picked.includes(p.name) || p.detected_type === "numeric");
  const start = async () => {
    setState({ busy: true, error: null });
    try {
      props.onReport(await runAutopilot(props.goal, props.roles, {
        use_block: useBlock, comparisons: props.comparisons, context: props.context, responses: picked,
        ...(second ? { factor_b: second, whole_plot: placed || null } : {}),
        ...(survival ? { use_unit: useUnit, event_value: eventValue } : {}), ...(numbers ? { limit } : {}),
      }));
      setState({ busy: false, error: null });
    } catch (e) {
      setState({ busy: false, error: errorText(e, t, lang) });
    }
  };
  return (
    <section style={{ ...s.panel, display: "flex", flexDirection: "column", gap: "0.6rem" }}>
      {prep?.block && (
        <label style={{ fontSize: "0.88rem", display: "flex", gap: "0.4rem", alignItems: "center" }}>
          <input type="checkbox" checked={useBlock} onChange={(e) => setUseBlock(e.target.checked)} />
          {tf(prep.block_source === "role" ? "ap.block.role" : "ap.block.found", { c: prep.block })}
        </label>
      )}
      {prep?.control && (
        <span style={{ fontSize: "0.85rem", color: c.muted }}>
          {tf(props.comparisons === "control" ? "ap.control.plan" : "ap.control.all", { c: prep.control })}
        </span>
      )}
      {factors.length > 0 && (
        <SecondFactor columns={factors} value={second} onChange={setFactorB} hints={prep?.factors ?? []} group={group ?? ""}
          blocks={Boolean(useBlock && prep?.block)} whole={placed} onWhole={setWhole} />
      )}
      {props.goal === "structure" && <StructureRoles {...props} />}
      {survival && <SurvivalOptions prep={prep} event={eventValue} onEvent={setEventValue} useUnit={useUnit} onUnit={setUseUnit} />}
      {others.length > 0 && (
        <MoreResponses others={others} picked={picked} onChange={pick} goal={props.goal} />
      )}
      {numbers && <LimitField value={limit} onChange={setLimit} />}
      {problem && <span style={{ fontSize: "0.85rem", color: c.warn }}>{tf(problem)}</span>}
      <div style={{ display: "flex", gap: "0.8rem", alignItems: "center", flexWrap: "wrap" }}>
        <button style={s.button} onClick={start} disabled={state.busy || problem !== null}>
          {tf(state.busy ? "ap.running" : props.report ? "ap.rerun" : "ap.run")}
        </button>
        {state.error && <span role="alert" style={{ color: c.warn, fontSize: "0.85rem" }}>
          {tf("ap.failed", { msg: state.error })}</span>}
      </div>
    </section>
  );
}

/** Второй фактор и — если есть блоки — кто из двух стоял на крупных делянках. */
function SecondFactor({ columns, value, onChange, hints, group, blocks, whole, onWhole }: {
  columns: string[]; value: string; onChange: (name: string) => void; hints: string[]; group: string;
  blocks: boolean; whole: string; onWhole: (name: string) => void;
}) {
  const tf = useTf();
  const field: CSSProperties = { display: "flex", flexDirection: "column", gap: "0.2rem", fontSize: "0.85rem", minWidth: 220 };
  const select: CSSProperties = { ...s.select, padding: "0.3rem 0.5rem" };
  return (
    <div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "1rem" }}>
        <label style={field}>
          <span style={{ color: c.muted }}>{tf("ap.two.label")}</span>
          <select style={select} value={value} onChange={(e) => onChange(e.target.value)}>
            <option value="">{tf("ap.two.none")}</option>
            {columns.map((name) => <option key={name} value={name}>{name}</option>)}
          </select>
        </label>
        {value && blocks && (
          <label style={field}>
            <span style={{ color: c.muted }}>{tf("ap.two.place")}</span>
            <select style={select} value={whole} onChange={(e) => onWhole(e.target.value)}>
              <option value="">{tf("ap.two.random")}</option>
              {[group, value].map((name) => <option key={name} value={name}>{tf("ap.two.whole", { c: name })}</option>)}
            </select>
          </label>
        )}
      </div>
      {!value && hints.length > 0 && (
        <p style={{ margin: "0.3rem 0 0", fontSize: "0.8rem", color: c.muted }}>{tf("ap.two.hint", { cols: hints.join(", ") })}</p>
      )}
    </div>
  );
}

/** Цель «Найти структуру»: метки объектов и известные группы — по желанию. */
function StructureRoles(props: AutopilotProps) {
  const t = useT();
  const cats = props.table.profiles.filter((p) => p.detected_type === "categorical").map((p) => p.name);
  if (!cats.length) return null;
  const select = (slot: "label" | "group", hint: string) => (
    <label style={{ display: "flex", flexDirection: "column", gap: "0.2rem", fontSize: "0.85rem", minWidth: 220 }}>
      <span style={{ color: c.muted }}>{t(`ap.st.${slot}`)}</span>
      <select style={{ ...s.select, padding: "0.3rem 0.5rem" }} value={props.roles[slot] ?? ""}
        onChange={(e) => props.onRoles({ ...props.roles, [slot]: e.target.value || undefined })}>
        <option value="">{t("ap.st.none")}</option>
        {cats.map((name) => <option key={name} value={name}>{name}</option>)}
      </select>
      <span style={{ fontSize: "0.78rem", color: c.muted }}>{t(hint)}</span>
    </label>
  );
  return (
    <div style={{ display: "flex", flexWrap: "wrap", gap: "1rem" }}>
      {select("label", "ap.st.labelHint")}{select("group", "ap.st.groupHint")}
    </div>
  );
}

/** Чипы числовых колонок. Сравнение групп — «ещё отклики» (сводная таблица); многомерные цели —
 *  все колонки анализа, по умолчанию выбраны все. */
function MoreResponses({ others, picked, onChange, goal }: {
  others: string[]; picked: string[]; onChange: (next: string[]) => void; goal: Goal;
}) {
  const t = useT();
  const tf = useTf();
  const chip = (on: boolean): CSSProperties => ({
    border: `1px ${on ? "solid" : "dashed"} ${on ? c.accent : c.borderInput}`, borderRadius: 999,
    background: on ? c.selectedBg : c.panel, color: c.text, padding: "0.15rem 0.6rem", minHeight: 28,
    fontSize: "0.82rem", cursor: "pointer",
  });
  const toggle = (col: string) => onChange(picked.includes(col) ? picked.filter((x) => x !== col)
    : others.filter((x) => x === col || picked.includes(x)));
  const all = picked.length === others.length;
  return (
    <fieldset style={{ border: "none", padding: 0, margin: 0 }}>
      <legend style={{ fontSize: "0.85rem", color: c.muted, marginBottom: "0.3rem" }}>
        {t({ mcompare: "ap.mv.responses", structure: "ap.st.columns", survival: "ap.sv.covariates", agreement: "ap.ag.columns" }[goal as string]
          ?? "ap.more")}</legend>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "0.35rem" }}>
        {others.map((col) => (
          <button key={col} type="button" aria-pressed={picked.includes(col)} onClick={() => toggle(col)}
            style={chip(picked.includes(col))}>{col}{picked.includes(col) ? " ✓" : ""}</button>
        ))}
        <button type="button" aria-pressed={all} style={chip(false)} onClick={() => onChange(all ? [] : others)}>
          {t(all ? "ap.moreClear" : "ap.moreAll")}
        </button>
      </div>
      {(goal === "compare" || MV_GOALS.includes(goal)) && picked.length > (goal === "compare" ? 0 : 1) && (
        <p style={{ margin: "0.35rem 0 0", fontSize: "0.82rem", color: c.muted }}>
          {goal === "compare" ? tf("ap.moreSelected", { m: picked.length + 1 })
            : tf(goal === "mcompare" ? "ap.mv.selected" : "ap.st.selected", { m: picked.length })}
        </p>
      )}
    </fieldset>
  );
}

function Section({ n, title, children, action }: {
  n: number; title: string; children: ReactNode; action?: ReactNode;
}) {
  return (
    <section style={{ ...s.panel, padding: "0.9rem 1.1rem" }} aria-label={title}>
      <div style={{ display: "flex", alignItems: "baseline", gap: "0.6rem", marginBottom: "0.5rem" }}>
        <span style={{ color: c.muted, fontSize: "0.85rem" }}>{n}</span>
        <h3 style={{ margin: 0, fontSize: "1rem" }}>{title}</h3>
        {action && <span style={{ marginLeft: "auto" }}>{action}</span>}
      </div>
      <div style={{ fontSize: "0.88rem", lineHeight: 1.55 }}>{children}</div>
    </section>
  );
}

/** Почему метод отказал — словами ядра на языке сайта. */
function refusal(steps: ApStep[], core: ReturnType<typeof useCoreMessage>): string {
  const why = steps.flatMap((st) => st.result.warnings ?? []).find((w) => w.severity === "error");
  return why ? core(why) : "";
}

function Report(props: AutopilotProps & { report: AutopilotReport }) {
  const t = useT();
  const tf = useTf();
  const { report } = props;
  const main = report.steps.find((st) => st.role === "main") as ApStep;
  const batch = main.method === BATCH_METHOD;
  const core = useCoreMessage();
  const mv = TABLE_GOALS.includes(report.goal);
  const two = twoStep(report);
  const edit = () => props.toManual(main.method, stringParams(main.params), main.columns);
  return (
    <>
      <Section n={1} title={t("ap.s.plan")}>{planText(report, tf)}</Section>
      <Section n={2} title={t("ap.s.data")}><DataText report={report} /></Section>
      <Section n={3} title={`${t("ap.s.model")}: ${props.methodLabel(main.method)}`}
        action={<button style={link} onClick={edit}>{t("ap.edit")}</button>}>
        <Notes notes={report.decisions} prefix="ap.d." ordered />
        {mv ? <MvTables {...props} /> : batch ? <BatchTable result={main.result}
          onOpenMethod={(method, columns) => props.toManual(method, {}, columns)} /> : two ? <TwoWayTables result={two.result} /> : <Means report={report} />}
        {!batch && !mv && <StepPlots {...props} roles={[two ? "pairs" : "main"]} />}
      </Section>
      <Section n={4} title={t("ap.s.check")}>
        {batch ? <ResponseChecks report={report} /> : <Notes notes={report.checks} prefix="ap.c." />}
        {(batch && !main.columns.block && !main.columns.factor_b) || main.method.startsWith("welch") || main.method === "two_sample_t"
          ? <p style={{ margin: "0.3rem 0 0", color: c.muted }}>{t("ap.c.welchNote")}</p> : null}
        {!batch && !mv && <StepPlots {...props} roles={two ? ["main"] : ["diagnostics", "companion"]} without={two ? MEANS_PLOTS : []} />}
      </Section>
      <Section n={5} title={t("ap.s.concl")}><Notes notes={report.conclusions} prefix="ap.r." extra={{ ...report.steps[0].columns, why: refusal(report.steps, core) }} /></Section>
      <Section n={6} title={t("ap.s.limits")}>
        {report.limitations.length ? <Limits {...props} /> : <span style={{ color: c.muted }}>{t("ap.noLimits")}</span>}
      </Section>
      <Footer {...props} main={main} />
      <Details {...props} />
    </>
  );
}

/** Цели без средних по группам: таблицы каждого метода (как в ручном режиме) и под ними его графики. */
function MvTables(props: AutopilotProps & { report: AutopilotReport }) {
  const open = (method: string, columns: ColumnSelection, preset?: Record<string, string>) =>
    props.toManual(method, preset ?? {}, columns);
  const table = (st: ApStep) => {
    switch (st.method) {
      case "manova": return <ManovaTables result={st.result} onOpenMethod={open} />;
      case "discriminant_analysis": return <LdaTables result={st.result} />;
      case BATCH_METHOD: return <BatchTable result={st.result} onOpenMethod={(m, cols) => open(m, cols)} />;
      case "principal_components": return <PcaTables result={st.result} />;
      case "cluster_analysis": return <ClusterTables result={st.result} />;
      case "kaplan_meier": return <SurvivalTables result={st.result} />;
      case "cox_regression": return <CoxTables result={st.result} />;
      case "bland_altman": return <BlandTables result={st.result} />;
      case "icc": return <IccTables result={st.result} />;
      case "cohen_kappa": return <KappaTables result={st.result} />;
      default: return null;
    }
  };
  // Кривые Каплана–Мейера понятнее отношений рисков, поэтому стоят первыми и когда вывод — по Коксу.
  const ordered = props.report.steps.map((st, i) => [st, i] as const)
    .sort((a, b) => Number(b[0].method === "kaplan_meier") - Number(a[0].method === "kaplan_meier"));
  return (
    <>
      {ordered.map(([st, i], k) => (
        <div key={i} style={{ marginTop: k ? "1rem" : "0.3rem" }}>
          <h4 style={{ margin: "0 0 0.3rem", fontSize: "0.95rem" }}>{props.methodLabel(st.method)}</h4>
          {table(st)}
          <StepPlots {...props} roles={[]} index={i} />
        </div>
      ))}
    </>
  );
}

/** Графики шагов с этими ролями (или одного шага — index); отчёт перезапущен — графики строятся заново. */
function StepPlots(props: AutopilotProps & { report: AutopilotReport; roles: ApStep["role"][]; index?: number;
  /** Какие графики шага не показывать. */
  without?: readonly (keyof PlotBundle)[];
}) {
  const t = useT();
  const [bundles, setBundles] = useState<PlotBundle[] | null>(null);
  const { report, roles, renderPlots, index, without = [] } = props;
  useEffect(() => {
    if (!renderPlots) return;
    let live = true;
    setBundles(null);
    const picked = report.steps.map((st, i) => [st, i] as const)
      .filter(([st, i]) => (index === undefined ? roles.includes(st.role) : i === index));
    (async () => {
      const out: PlotBundle[] = [];
      for (const [st, i] of picked) {
        try {
          out.push(await autopilotPlots(i, st));
        } catch {
          /* график не вышел — отчёт остаётся без него */
        }
      }
      if (live) setBundles(out);
    })();
    return () => { live = false; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [report]);
  if (!renderPlots) return null;
  if (bundles === null) return <p style={{ color: c.muted, margin: "0.4rem 0 0" }}>{t("plots.loading")}</p>;
  return <>{bundles.map((b, i) => <div key={i} style={{ marginTop: "0.5rem" }}>{renderPlots(Object.fromEntries(Object.entries(b)
    .filter(([k]) => !without.includes(k as keyof PlotBundle))) as PlotBundle)}</div>)}</>;
}

function stringParams(params: Record<string, unknown>): Record<string, string> {
  return Object.fromEntries(Object.entries(params).map(([k, v]) => [k, String(v)]));
}

/** Роли смешанной модели (фактор A, структура) — теми же словами, что у остальных методов: группы и блоки. */
function plainRoles(columns: ColumnSelection): ColumnSelection {
  if (!columns.factor_a) return columns;
  return { value: columns.value, group: columns.factor_a, factor_b: columns.factor_b, block: columns.stratum_1 ?? columns.block };
}

/** Шаг со сравнениями двух факторов: его роли — как выбрал пользователь (у split-plot A и B переставлены). */
const twoStep = (report: AutopilotReport) => report.steps.find((st) => st.method === TWO_WAY_METHOD);

function planText(report: AutopilotReport, tf: Tf): string {
  const cols = plainRoles(report.steps[0].columns);
  const m = report.options.responses?.length ?? 0;
  if (report.goal === "mcompare") return tf("ap.plan.mcompare", { ...cols, m, alpha: report.options.alpha });
  if (report.goal === "structure") return tf("ap.plan.structure", { m });
  if (report.goal === "survival") return tf(cols.group ? "ap.plan.survival" : "ap.plan.survivalOne", { ...cols, alpha: report.options.alpha });
  if (report.goal === "agreement") return tf("ap.plan.agreement", { cols: (report.options.responses ?? []).map((x) => `«${x}»`).join(", ") });
  if (report.options.responses && report.options.responses.length > 1) {
    return tf(cols.factor_b ? "ap.plan.twoBatch" : "ap.plan.batch", { ...cols, m: report.options.responses.length, alpha: report.options.alpha });
  }
  const two = twoStep(report);
  if (two) return tf("ap.plan.two", { ...plainRoles(two.columns), alpha: report.options.alpha });
  const pairs = tf(report.options.comparisons === "control" ? "ap.pairs.control" : "ap.pairs.all");
  return report.goal === "compare"
    ? tf("ap.plan.compare", { ...cols, alpha: report.options.alpha, pairs })
    : tf("ap.plan.relate", { ...cols, alpha: report.options.alpha });
}

function DataText({ report }: { report: AutopilotReport }) {
  const tf = useTf();
  const missing = Object.values(report.data.missing).reduce((a, b) => a + b, 0);
  return (
    <>
      {tf("ap.data.rows", { rows: report.data.rows, missing })}
      {report.data.unused_numeric.length > 0 && (
        <span style={{ color: c.muted }}> {tf("ap.data.unused", { cols: report.data.unused_numeric.join(", ") })}</span>
      )}
    </>
  );
}

/** Код + числа → строка; P — как в выводах сайта («< 0.001» или «= 0.012»). */
function noteText(note: ApNote, prefix: string, tf: Tf, extra: Record<string, unknown> = {}): string {
  const p = { ...extra, ...note.params } as Record<string, unknown>;
  if (typeof p.p === "number") p.p = pText(p.p);
  if (Array.isArray(p.ci)) [p.lo, p.hi] = p.ci as number[];
  if (typeof p.level === "string") p.level = tf(p.level);
  if (typeof p.source === "string") p.source = tf(`ap.src.${p.source}`);
  const variant = prefix === "ap.r." && ("t" in p ? "_t" : "F" in p ? "_F" : "");
  return tf(`${prefix}${note.code}${variant || ""}`, p);
}

function Notes({ notes, prefix, ordered = false, extra }: {
  notes: ApNote[]; prefix: string; ordered?: boolean; extra?: Record<string, unknown>;
}) {
  const tf = useTf();
  const items = notes.map((n, i) => <li key={i}>{noteText(n, prefix, tf, extra)}</li>);
  const style = { margin: "0.1rem 0 0.4rem", paddingLeft: "1.2rem" };
  return ordered ? <ol style={style}>{items}</ol> : <ul style={style}>{items}</ul>;
}

function Means({ report }: { report: AutopilotReport }) {
  const t = useT();
  if (!report.means.length) return null;
  const cell: CSSProperties = { padding: "0.25rem 0.6rem", borderBottom: `1px solid ${c.border}`, textAlign: "right" };
  const head = ["ap.col.group", "ap.col.mean", "ap.col.se", "ap.col.n", "ap.col.letter"];
  return (
    <table style={{ borderCollapse: "collapse", fontSize: "0.84rem", margin: "0.3rem 0" }}>
      <thead><tr>{head.map((h, i) => (
        <th key={h} style={{ ...cell, color: c.muted, fontWeight: 500, textAlign: i ? "right" : "left" }}>{t(h)}</th>
      ))}</tr></thead>
      <tbody>{report.means.map((m) => (
        <tr key={m.level}>
          <td style={{ ...cell, textAlign: "left" }}>{m.level}</td>
          <td style={cell}>{fmtValue(m.mean)}</td><td style={cell}>{m.se == null ? "—" : fmtValue(m.se)}</td>
          <td style={cell}>{m.n}</td><td style={cell}>{m.letter ?? ""}</td>
        </tr>
      ))}</tbody>
    </table>
  );
}

/** Проверка по каждому отклику: Шапиро остатков, Левене, выбросы; P < α — выделено. */
function ResponseChecks({ report }: { report: AutopilotReport }) {
  const t = useT();
  const tf = useTf();
  const rows = report.checks.filter((n) => n.code === "response_check").map((n) => n.params);
  const alpha = report.options.alpha;
  const low = (p: unknown) => typeof p === "number" && p < alpha;
  const cell: CSSProperties = { padding: "0.25rem 0.6rem", borderBottom: `1px solid ${c.border}`, textAlign: "right" };
  const pc = (p: unknown) => (typeof p === "number" ? pText(p).replace(/^= /, "") : "—");
  const head = ["ap.c.col.response", "ap.c.col.normality", "ap.c.col.variances", "ap.c.col.outliers"];
  return (
    <>
      <div style={{ overflowX: "auto" }}>
        <table style={{ borderCollapse: "collapse", fontSize: "0.84rem", margin: "0.1rem 0 0.4rem" }}>
          <thead><tr>{head.map((h, i) => (
            <th key={h} style={{ ...cell, color: c.muted, fontWeight: 500, textAlign: i ? "right" : "left" }}>{t(h)}</th>
          ))}</tr></thead>
          <tbody>{rows.map((r) => (
            <tr key={String(r.response)}>
              <td style={{ ...cell, textAlign: "left" }}>{String(r.response)}</td>
              <td style={{ ...cell, fontWeight: low(r.normality) ? 600 : 400 }}>{pc(r.normality)}</td>
              <td style={{ ...cell, fontWeight: low(r.variances) ? 600 : 400 }}>{pc(r.variances)}</td>
              <td style={cell}>{String(r.outliers ?? "—")}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      <p style={{ margin: 0 }}>{tf("ap.c.batchSummary", {
        v: rows.filter((r) => low(r.variances)).length, n: rows.filter((r) => low(r.normality)).length,
        m: rows.length,
      })}</p>
    </>
  );
}

/** Ограничение → метод ручного режима, где он есть. */
function limitTarget(note: ApNote, report: AutopilotReport): [string, Record<string, string>, ColumnSelection] | null {
  const responses = report.options.responses ?? [];
  const cols = responses.length > 1 ? { value: responses[0], ...report.steps[0].columns } : plainRoles(report.steps[0].columns);
  if (note.code === "other_factors") {
    return ["unbalanced_anova", {}, { value: cols.value, factor_a: cols.group, factor_b: String(note.params.first), block: cols.block }];
  }
  if (note.code === "normality_many" && !note.params.blocks) {
    return [BATCH_METHOD, { test: "kw", responses: responses.join("\n") }, { group: cols.group }];
  }
  if (note.code === "not_multivariate" && !report.steps[0].columns.factor_b) {
    return ["manova", { responses: responses.join("\n") }, { group: cols.group, block: cols.block }];
  }
  if (note.code === "control_dunnett") {
    return ["mean_comparisons", { procedure: "dunnett", control: String(note.params.control) }, cols];
  }
  if (note.code === "ag_use_ratio") return ["bland_altman", { scale: "ratio" }, cols];
  if (note.code === "ancova") return ["ancova", {}, { ...cols, covariate: String(note.params.c) }];
  if (note.code === "not_straight") return ["polynomial_regression", {}, cols];
  if (note.code === "normality_doubt" && report.goal === "compare" && !cols.block && !cols.factor_b) return ["kruskal_wallis", {}, cols];
  return null;
}

function Limits(props: AutopilotProps & { report: AutopilotReport }) {
  const t = useT();
  const tf = useTf();
  return (
    <ul style={{ margin: 0, paddingLeft: "1.1rem" }}>
      {props.report.limitations.map((note, i) => {
        const target = limitTarget(note, props.report);
        return (
          <li key={i}>{noteText(note, "ap.l.", tf)}
            {target && <> <button style={link} onClick={() => props.toManual(...target)}>
              {t(note.code === "normality_many" ? "ap.kwAll" : "ap.manual")}</button></>}
          </li>
        );
      })}
    </ul>
  );
}

function Footer(props: AutopilotProps & { main: ApStep }) {
  const t = useT();
  const all = () => props.toManual(props.main.method, stringParams(props.main.params), props.main.columns);
  return (
    <div style={{ display: "flex", gap: "1rem", flexWrap: "wrap", margin: "0.2rem 0 1rem" }}>
      {props.onRScript && <button style={link} onClick={() => void props.onRScript?.()}>{t("export.r")}</button>}
      <button style={link} onClick={all}>{t("ap.allManual")}</button>
      <span style={{ fontSize: "0.85rem", color: c.muted }}>{t("ap.journalNote")}</span>
    </div>
  );
}

/** Результаты методов целиком — те же панели, что в ручном режиме (без графиков). */
function Details(props: AutopilotProps & { report: AutopilotReport }) {
  const t = useT();
  return (
    <details style={{ margin: "0 0 1.5rem" }}>
      <summary style={{ cursor: "pointer", color: c.accent }}>{t("ap.details")}</summary>
      {props.report.steps.map((st, i) => (
        <ResultPanel key={i} result={st.result} context={props.context as any}
          methodLabel={props.methodLabel(st.method)}
          onOpenMethod={(method, columns, preset) => props.toManual(method, preset ?? {}, columns)} />
      ))}
    </details>
  );
}
