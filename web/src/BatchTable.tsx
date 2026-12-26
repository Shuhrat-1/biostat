/**
 * Пакетный режим (batch_group_comparison): одна группировка × много откликов.
 *
 * Строка — отклик: средние групп с буквами, статистика и df теста, P, P с поправкой на число
 * откликов и η² (ε² у Краскела–Уоллиса) с полоской. Имя отклика открывает форму его метода
 * (с диагностикой, которой в сводной таблице нет).
 */
import type { ColumnSelection, StatResult } from "./pyodide/bridge";
import { useT } from "./i18n";
import { c, s } from "./styles";
import { TwoBatchTable, twoRows } from "./TwoBatchTable";

export interface BatchRow {
  response: string;
  /** Тест этой строки: при неполной раскладке блоков — "mixed", даже если у таблицы "rcbd". */
  test?: string;
  /** Смешанная модель: в ячейке «блок × группа» несколько строк — ячейка тоже случайный уровень. */
  layered?: boolean;
  means: Record<string, number>;
  letters: Record<string, string> | null;
  stat: number | null;
  df1: number | null;
  df2: number | null;
  p: number | null;
  p_adj: number | null;
  effect: number | null;
  effect_kind: "eta2" | "epsilon2";
}

export const BATCH_METHOD = "batch_group_comparison";

/** Тест строки → метод сайта для одного отклика. */
export const BATCH_SINGLE: Record<string, string> = {
  welch: "welch_anova", f: "one_way_anova", kw: "kruskal_wallis", rcbd: "rcbd_anova",
  mixed: "mixed_model",
};

const num = (v: number | null): string =>
  v == null || !Number.isFinite(v) ? "—" : Math.abs(v) >= 100 ? v.toFixed(1) : String(Number(v.toPrecision(4)));
const pCell = (p: number | null): string => (p == null ? "—" : p < 0.001 ? "< 0.001" : p.toFixed(3));
const df = (r: BatchRow): string =>
  r.df1 == null ? "—" : r.df2 == null ? num(r.df1) : `${num(r.df1)}; ${num(r.df2)}`;

function Bar({ value }: { value: number | null }) {
  if (value == null) return <span>—</span>;
  const w = Math.max(2, Math.round(Math.min(1, Math.max(0, value)) * 56));
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
      <span aria-hidden style={{ display: "inline-block", width: w, height: 8, borderRadius: 2, background: c.accent }} />
      {value.toFixed(3)}
    </span>
  );
}

/** Вывод из чисел: сколько откликов различаются после поправки; сильнейшие и слабейшие по η². */
export function batchConclusion(rows: BatchRow[], alpha: number, t: (k: string) => string): string {
  const done = rows.filter((r) => r.p_adj != null);
  const k = done.filter((r) => (r.p_adj as number) < alpha).length;
  const m = done.length;
  const key = k === m ? "batch.all" : k === 0 ? "batch.none" : "batch.some";
  const head = t(key).replace("{k}", String(k)).replace("{m}", String(m));
  const ranked = done.filter((r) => r.effect != null);
  if (ranked.length < 3) return head;
  const top = ranked.slice(0, 3).map((r) => r.response).join(", ");
  const weak = ranked.slice(-2).map((r) => r.response).join(", ");
  return `${head} ${t("batch.strongest").replace("{top}", top).replace("{weak}", weak)}`;
}

/** Таблица для CSV и Excel: средние и буквы групп отдельными колонками, числа без округления. */
export function batchExportRows(result: StatResult, t: (k: string) => string): (string | number)[][] {
  const par = result.parameters as Record<string, unknown>;
  const rows = (par.rows as BatchRow[] | undefined) ?? [];
  const levels = (par.levels as string[] | undefined) ?? [];
  const test = String(par.test ?? "welch");
  const eff = rows[0]?.effect_kind === "epsilon2" ? "ε²" : "η²";
  const head = [t("batch.response"), ...levels, ...levels.map((lv) => `${t("batch.lettersCol")} ${lv}`),
    t(`batch.stat.${test}`), "df1", "df2", "P", t(`batch.corr.${String(par.correction ?? "holm")}`), eff];
  const v = (x: number | null | undefined) => (x == null ? "" : x);
  return [head, ...rows.map((r) => [r.response, ...levels.map((lv) => v(r.means[lv])),
    ...levels.map((lv) => r.letters?.[lv] ?? ""), v(r.stat), v(r.df1), v(r.df2), v(r.p), v(r.p_adj), v(r.effect)])];
}

/** Сводная таблица: со вторым фактором — своя (взаимодействие и оба фактора). */
export function BatchTable(props: {
  result: StatResult;
  onOpenMethod?: (method: string, columns: ColumnSelection) => void;
}) {
  return twoRows(props.result) ? <TwoBatchTable {...props} /> : <OneFactorTable {...props} />;
}

function OneFactorTable({ result, onOpenMethod }: {
  result: StatResult;
  /** Отклик подробно: форма метода для одного отклика с теми же группами (и блоками). */
  onOpenMethod?: (method: string, columns: ColumnSelection) => void;
}) {
  const t = useT();
  const par = result.parameters as Record<string, unknown>;
  const rows = (par.rows as BatchRow[] | undefined) ?? [];
  const levels = (par.levels as string[] | undefined) ?? [];
  const test = String(par.test ?? "welch");
  const corr = String(par.correction ?? "holm");
  const alpha = typeof par.alpha === "number" ? par.alpha : 0.05;
  const group = String(par.group ?? "");
  const block = par.block ? String(par.block) : undefined;
  if (!rows.length) return null;
  const effectName = rows[0].effect_kind === "epsilon2" ? "ε²" : "η²";
  const open = (r: BatchRow) => onOpenMethod?.(BATCH_SINGLE[r.test ?? test], r.test === "mixed"
    ? { value: r.response, factor_a: group, stratum_1: block, ...(r.layered ? { stratum_2: group } : {}) }
    : { value: r.response, group, ...(block ? { block } : {}) });
  const note = t("batch.note").replace("{eff}", effectName).replace("{corr}", t(`batch.corr.${corr}`))
    .replace("{m}", String(rows.length))
    + (test === "kw" ? "" : " " + t(par.grouping === "scott_knott" ? "batch.letters.sk" : `batch.letters.${test}`)
      .replace("{a}", String(alpha)));

  return (
    <div style={{ marginBottom: "0.9rem" }}>
      <h3 style={{ fontSize: "0.95rem", margin: "0 0 0.3rem" }}>
        {t("batch.title").replace("{m}", String(rows.length)).replace("{group}", group)}
      </h3>
      <p style={{ fontSize: "0.82rem", color: c.muted, margin: "0 0 0.5rem" }}>{note}</p>
      <div style={{ overflowX: "auto" }}>
        <table style={s.table}>
          <thead>
            <tr>
              <th style={s.th}>{t("batch.response")}</th>
              {levels.map((lv) => <th key={lv} style={{ ...s.th, textAlign: "right" }}>{lv}</th>)}
              <th style={{ ...s.th, textAlign: "right" }}>{t(`batch.stat.${test}`)}</th>
              <th style={{ ...s.th, textAlign: "right" }}>df</th>
              <th style={{ ...s.th, textAlign: "right" }}>P</th>
              <th style={{ ...s.th, textAlign: "right" }}>{t(`batch.corr.${corr}`)}</th>
              <th style={s.th}>{effectName}</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.response}>
                <th scope="row" style={{ ...s.td, fontWeight: 600, textAlign: "left" }}>
                  {onOpenMethod ? (
                    <button type="button" onClick={() => open(r)}
                      title={t("batch.open").replace("{r}", r.response)}
                      style={{ border: "none", background: "transparent", color: c.accent, padding: 0,
                        font: "inherit", fontWeight: 600, cursor: "pointer", minHeight: 24, textAlign: "left" }}>
                      {r.response}
                    </button>
                  ) : r.response}
                </th>
                {levels.map((lv) => (
                  <td key={lv} style={{ ...s.td, ...s.mono, textAlign: "right", whiteSpace: "nowrap" }}>
                    {num(r.means[lv] ?? null)}
                    {r.letters?.[lv] && <sup style={{ color: c.accent, marginLeft: 2 }}>{r.letters[lv]}</sup>}
                  </td>
                ))}
                <td style={{ ...s.td, ...s.mono, textAlign: "right" }}>{num(r.stat)}</td>
                <td style={{ ...s.td, ...s.mono, textAlign: "right", whiteSpace: "nowrap" }}>{df(r)}</td>
                <td style={{ ...s.td, ...s.mono, textAlign: "right" }}>{pCell(r.p)}</td>
                <td style={{ ...s.td, ...s.mono, textAlign: "right",
                  fontWeight: r.p_adj != null && r.p_adj < alpha ? 600 : 400 }}>{pCell(r.p_adj)}</td>
                <td style={{ ...s.td, ...s.mono }}><Bar value={r.effect} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p style={{ fontSize: "0.9rem", margin: "0.5rem 0 0" }}>{batchConclusion(rows, alpha, t)}</p>
      {onOpenMethod && <p style={{ fontSize: "0.8rem", color: c.muted, margin: "0.2rem 0 0" }}>{t("batch.openHint")}</p>}
    </div>
  );
}
