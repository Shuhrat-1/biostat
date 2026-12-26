/**
 * Сводная таблица со вторым фактором (batch_group_comparison, core/stats/batch_two.py): два фактора × много откликов.
 *
 * Строка — отклик: взаимодействие, оба фактора (F, df, P с поправкой) и вывод словами. Взаимодействие стоит первым:
 * если оно есть, средние по второму фактору смешивают разные различия. Средние и буквы — под таблицей, по отклику.
 */
import type { ColumnSelection, StatResult } from "./pyodide/bridge";
import { useT } from "./i18n";
import { c, s } from "./styles";
import { fmtValue, useTf } from "./textParams";
import { TWO_WAY_METHOD, TwoWayTables } from "./TwoWayTables";

type Effect = "ab" | "a" | "b";
interface Test { F: number; df1: number; df2: number; p: number; p_adj: number }
export interface TwoRow {
  response: string;
  n: number;
  effects: Record<Effect, Test> | null;
  detail: { statistics: Record<string, number>; parameters: Record<string, unknown> } | null;
}
interface Cell { a: string; b: string; n: number; mean: number; letters?: string }

const ORDER: Effect[] = ["ab", "a", "b"];
const pCell = (p: number) => (p < 0.001 ? "< 0.001" : p.toFixed(3));
const dfText = (e: Test) => `${fmtValue(e.df1)}; ${fmtValue(Number(e.df2.toFixed(1)))}`;

export const twoRows = (result: StatResult): TwoRow[] | null =>
  (result.parameters as { two_rows?: TwoRow[] }).two_rows ?? null;

function rolesOf(result: StatResult) {
  const p = result.parameters as Record<string, unknown>;
  const text = (key: string) => (p[key] ? String(p[key]) : undefined);
  return { a: text("group") ?? "", b: text("factor_b") ?? "", block: text("block"), whole_plot: text("whole_plot"),
    alpha: typeof p.alpha === "number" ? p.alpha : 0.05, correction: text("correction") ?? "holm" };
}

/** CSV и Excel: проверки всех откликов и средние сочетаний с буквами. */
export function twoBatchSections(result: StatResult, t: (key: string) => string): { title: string; rows: (string | number)[][] }[] {
  const rows = twoRows(result) ?? [];
  const { a, b, correction } = rolesOf(result);
  const names: Record<Effect, string> = { ab: `${a} × ${b}`, a, b };
  const head = [t("batch.response"), "n", ...ORDER.flatMap((e) => ["F", "df1", "df2", "P", t(`batch.corr.${correction}`)].map((h) => `${names[e]}: ${h}`))];
  const tests = rows.map((r) => [r.response, r.n, ...ORDER.flatMap((e): (string | number)[] => {
    const x = r.effects?.[e];
    return x ? [x.F, x.df1, x.df2, x.p, x.p_adj] : ["", "", "", "", ""];
  })]);
  const cells = rows.flatMap((r): (string | number)[][] => ((r.detail?.parameters.cell_means ?? []) as Cell[])
    .map((x) => [r.response, x.a, x.b, x.n, x.mean, x.letters ?? ""]));
  return [{ title: t("batch.export"), rows: [head, ...tests] },
    { title: t("tbatch.means"), rows: [[t("batch.response"), a, b, "n", t("ap.col.mean"), `${t("batch.lettersCol")}: ${a} | ${b}`], ...cells] }];
}

export function TwoBatchTable({ result, onOpenMethod }: {
  result: StatResult;
  onOpenMethod?: (method: string, columns: ColumnSelection) => void;
}) {
  const t = useT();
  const tf = useTf();
  const rows = twoRows(result) ?? [];
  const { a, b, block, whole_plot, alpha, correction } = rolesOf(result);
  const names: Record<Effect, string> = { ab: `${a} × ${b}`, a, b };
  const verdict = ({ effects }: TwoRow): string => {
    if (!effects) return "—";
    if (effects.ab.p_adj < alpha) return tf("tbatch.depends", { a, b });
    const acts = (["a", "b"] as const).filter((e) => effects[e].p_adj < alpha).map((e) => names[e]);
    return acts.length ? tf("tbatch.acts", { factors: acts.join(", ") }) : t("tbatch.nothing");
  };
  const open = (r: TwoRow) => onOpenMethod?.(TWO_WAY_METHOD, {
    value: r.response, factor_a: a, factor_b: b, ...(block ? { block } : {}), ...(whole_plot ? { whole_plot } : {}) });
  const right = { ...s.td, ...s.mono, textAlign: "right", whiteSpace: "nowrap" } as const;
  return (
    <div style={{ marginBottom: "0.9rem" }}>
      <h3 style={{ fontSize: "0.95rem", margin: "0 0 0.3rem" }}>{tf("tbatch.title", { a, b, m: rows.length })}</h3>
      <p style={{ fontSize: "0.82rem", color: c.muted, margin: "0 0 0.5rem" }}>
        {tf("tbatch.note", { corr: t(`batch.corr.${correction}`), m: rows.length })}
      </p>
      <div style={{ overflowX: "auto" }}>
        <table style={s.table}>
          <thead>
            <tr>
              <th style={s.th} rowSpan={2}>{t("batch.response")}</th>
              {ORDER.map((e) => <th key={e} colSpan={2} scope="colgroup" style={{ ...s.th, textAlign: "center" }}>{names[e]}</th>)}
              <th style={s.th} rowSpan={2}>{t("tbatch.verdict")}</th>
            </tr>
            <tr>
              {ORDER.flatMap((e) => ["F (df)", t(`batch.corr.${correction}`)].map((h) => (
                <th key={`${e}${h}`} style={{ ...s.th, textAlign: "right" }}>{h}</th>)))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.response}>
                <th scope="row" style={{ ...s.td, fontWeight: 600, textAlign: "left" }}>
                  {onOpenMethod ? (
                    <button type="button" onClick={() => open(r)} title={tf("batch.open", { r: r.response })}
                      style={{ border: "none", background: "transparent", color: c.accent, padding: 0,
                        font: "inherit", fontWeight: 600, cursor: "pointer", minHeight: 24, textAlign: "left" }}>
                      {r.response}
                    </button>
                  ) : r.response}
                </th>
                {ORDER.flatMap((e) => {
                  const x = r.effects?.[e];
                  return [
                    <td key={`${e}F`} style={right}>{x ? <>{fmtValue(x.F)} <span style={{ color: c.muted }}>({dfText(x)})</span></> : "—"}</td>,
                    <td key={`${e}P`} style={{ ...right, fontWeight: x && x.p_adj < alpha ? 600 : 400 }}>{x ? pCell(x.p_adj) : "—"}</td>,
                  ];
                })}
                <td style={{ ...s.td, whiteSpace: "normal", minWidth: 170 }}>{verdict(r)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <h4 style={{ margin: "0.8rem 0 0.2rem", fontSize: "0.95rem" }}>{t("tbatch.means")}</h4>
      {rows.filter((r) => r.detail && r.effects).map((r) => (
        <details key={r.response} style={{ margin: "0.2rem 0" }}>
          <summary style={{ cursor: "pointer", fontSize: "0.88rem", minHeight: 24 }}>{r.response}</summary>
          <TwoWayTables result={{ ...result, statistics: r.detail!.statistics, parameters: r.detail!.parameters } as StatResult}
            depends={r.effects!.ab.p_adj < alpha} />
        </details>
      ))}
      {onOpenMethod && <p style={{ fontSize: "0.8rem", color: c.muted, margin: "0.2rem 0 0" }}>{t("batch.openHint")}</p>}
    </div>
  );
}
