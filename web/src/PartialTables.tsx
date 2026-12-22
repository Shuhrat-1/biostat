/** Частная корреляция (core/stats/partial.py): связь без учёта и с учётом, вклад каждой учтённой переменной. */
import { pText } from "./conclusion";
import { useT } from "./i18n";
import type { StatResult } from "./pyodide/bridge";
import { c } from "./styles";
import { Table } from "./SurvivalTables";

type Raw = Record<string, any>;
export const PARTIAL_METHOD = "partial_correlation";

const known = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const r2 = (v: unknown) => (known(v) ? v.toFixed(2).replace("-", "−") : "—");
const p = (v: unknown) => (known(v) ? pText(v).replace(/^= /, "") : "—");

export function PartialTables({ result }: { result: StatResult }) {
  const t = useT();
  const par = result.parameters as Raw;
  if (!par.comparison) return null;
  const ci = t("km.ci").replace("{level}", String(Number((100 * (1 - Number(par.alpha ?? 0.05))).toFixed(1))));
  const sym = par.coefficient === "spearman" ? "ρ" : "r";
  const names = par.controls.map((r: Raw) => r.control).join(", ");
  const alone = par.controls.length > 1;
  const pct = (v: number) => `${Math.round(100 * v)}%`;
  return (
    <div style={{ margin: "0.4rem 0 0.9rem" }}>
      <Table title={t("pc.title").replace("{x}", par.x_name).replace("{y}", par.y_name)}
        head={["", sym, ci, "df", "P"]}
        rows={par.comparison.map((r: Raw) => [r.kind === "simple" ? t("pc.simple") : t("pc.partial").replace("{z}", names),
          r2(r.r), known(r.ci_lower) ? `${r2(r.ci_lower)} … ${r2(r.ci_upper)}` : "—", r.df, p(r.p)])} />
      <p style={{ fontSize: "0.86rem", color: c.muted, margin: "0.5rem 0 0" }}>
        {t(par.coefficient === "spearman" ? "pc.explainedRanks" : "pc.explained")
          .replace("{x}", par.x_name).replace("{y}", par.y_name).replace("{a}", pct(par.explained[0])).replace("{b}", pct(par.explained[1]))}
      </p>
      <Table title={t("pc.controls")} note={t(par.group_name ? "pc.controlsNoteGroups" : "pc.controlsNote")}
        head={[t("pc.control"), t("pc.link").replace("{v}", par.x_name), t("pc.link").replace("{v}", par.y_name),
          ...(alone ? [t("pc.alone").replace("{r}", sym), "P"] : [])]}
        rows={par.controls.map((r: Raw) => [r.control, r2(r.link_x), r2(r.link_y), ...(alone ? [r2(r.r_alone), p(r.p_alone)] : [])])} />
    </div>
  );
}
