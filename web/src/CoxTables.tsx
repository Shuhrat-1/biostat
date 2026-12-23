/**
 * Регрессия Кокса (core/stats/cox.py): отношения рисков, вклад переменных, пары групп и проверка
 * постоянства отношения рисков. LinkToCox — переход сюда из Каплана–Мейера.
 */
import { pText } from "./conclusion";
import { useT } from "./i18n";
import { fixedOrSmall } from "./numberText";
import type { ColumnSelection, StatResult } from "./pyodide/bridge";
import { c } from "./styles";
import { SURVIVAL_METHOD, Table } from "./SurvivalTables";

type Raw = Record<string, any>;
export const COX_METHOD = "cox_regression";

const known = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const f3 = (v: unknown) => (known(v) ? v.toFixed(3).replace("-", "−") : "—");
const coef = (v: unknown) => (known(v) ? fixedOrSmall(v, 3).replace("-", "−") : "—"); // зависит от единиц переменной
/** HR: у маленьких шагов (доза в мг) важны четыре значащие цифры, а не знаки после точки. */
const hr = (v: unknown) => (known(v) ? (v >= 1000 || v < 0.001 ? v.toExponential(2) : String(Number(v.toPrecision(4)))) : "—");
const p = (v: unknown) => (known(v) ? pText(v).replace(/^= /, "") : "—");
const range = (r: Raw) => (known(r.ci_lower) ? `${hr(r.ci_lower)} … ${hr(r.ci_upper)}` : "—");

export function CoxTables({ result }: { result: StatResult }) {
  const t = useT();
  const par = result.parameters as Raw;
  if (!par.hazard_ratios?.length) return null;
  const alpha = Number(par.alpha ?? 0.05);
  const ci = t("km.ci").replace("{level}", String(Number((100 * (1 - alpha)).toFixed(1))));
  const robust = par.overall_test === "wald";
  const note = [t("cox.ratiosNote"), par.reference ? t("cox.reference").replace("{ref}", par.reference) : "",
    par.n_strata ? t("cox.strata").replace("{n}", String(par.n_strata)) : "",
    par.n_clusters ? t("cox.clusters").replace("{n}", String(par.n_clusters)) : ""].filter(Boolean).join(" ");
  const terms: Raw[] = par.term_tests ?? [];
  const tests = (rows: Raw[]) => rows.map((r) => [r.term || t("cox.global"), f3(r.chi2), r.df, p(r.p)]);
  return (
    <div style={{ margin: "0.4rem 0 0.9rem" }}>
      <Table title={t("cox.ratios")} note={note} head={[t("cox.term"), t("cox.hr"), ci, "P", "β", "SE"]}
        rows={par.hazard_ratios.map((r: Raw) => [r.term, r.direction ? t(`cox.${r.direction}`) : hr(r.hr), range(r), p(r.p),
          coef(r.coef), coef(r.se)])} />
      {(terms.length > 1 || terms.some((r) => r.df > 1)) && (
        <Table title={t("cox.terms")} note={t(robust ? "cox.termsNoteWald" : "cox.termsNoteLr")}
          head={[t("cox.term"), "χ²", "df", "P"]} rows={tests(terms)} />
      )}
      {par.pairwise && (
        <Table title={t("cox.pairs")} head={[t("km.pair"), t("cox.hr"), ci, "P", t("km.pAdj")]}
          rows={par.pairwise.map((r: Raw) => [`${r.group2} / ${r.group1}`, hr(r.hr), range(r), p(r.p), p(r.p_adjusted)])} />
      )}
      {par.proportional_hazards && (
        <Table title={t("cox.ph")} note={t("cox.phNote").replace("{alpha}", String(alpha))}
          head={[t("cox.term"), "χ²", "df", "P"]} rows={tests(par.proportional_hazards)} />
      )}
    </div>
  );
}

/** Кнопка под Капланом–Мейером: те же время, событие, группа и блок. */
export function LinkToCox({ result, columns, onOpenMethod }: {
  result: StatResult; columns?: Record<string, unknown>;
  onOpenMethod: (method: string, columns: ColumnSelection, preset?: Record<string, string>) => void;
}) {
  const t = useT();
  const eventValue = (result.parameters as Raw).event_value;
  if (result.method !== SURVIVAL_METHOD || !columns || result.p_value === null) return null;
  return (
    <p style={{ margin: "0.4rem 0 0.8rem", fontSize: "0.88rem" }}>
      <button type="button" onClick={() => onOpenMethod(COX_METHOD, columns as ColumnSelection, { event_value: String(eventValue ?? "") })}
        style={{ border: "none", background: "transparent", color: c.accent, textDecoration: "underline",
          cursor: "pointer", padding: 0, font: "inherit" }}>{t("cox.fromKm")}</button>
    </p>
  );
}
