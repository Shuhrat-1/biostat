/**
 * Регрессия с автокорреляцией AR(1) (core/stats/serial.py): связь соседних ошибок, коэффициенты рядом
 * с обычной регрессией, вклад факторов.
 */
import { pText } from "./conclusion";
import { useT } from "./i18n";
import type { StatResult } from "./pyodide/bridge";
import { Table } from "./SurvivalTables";

type Raw = Record<string, any>;
export const SERIAL_METHOD = "serial_regression";

const known = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const num = (v: unknown) => (known(v) ? String(Number(v.toPrecision(4))).replace("-", "−") : "—");
const f3 = (v: unknown) => (known(v) ? v.toFixed(3).replace("-", "−") : "—");
const edge = (v: unknown) => (known(v) && Number.isInteger(v) ? String(v).replace("-", "−") : f3(v)); // ДИ дошёл до края области ρ
const p = (v: unknown) => (known(v) ? pText(v).replace(/^= /, "") : "—");

export function SerialTables({ result }: { result: StatResult }) {
  const t = useT();
  const par = result.parameters as Raw;
  const auto = par.autocorrelation as Raw | undefined;
  if (!auto) return null;
  const ci = t("km.ci").replace("{level}", String(Number((100 * (1 - Number(par.alpha ?? 0.05))).toFixed(1))));
  const box = par.ljung_box as Raw | undefined;
  const per = ["year", "month", "day"].includes(par.time_unit) ? `, ${t(`ar.time.${par.time_unit}`)}` : "";
  const label = (name: string) => (name === "intercept" ? t("ar.intercept") : name === par.time_name ? `${name}${per}` : name);
  const factors = (par.term_tests ?? []).filter((r: Raw) => r.df1 > 1);
  return (
    <div style={{ margin: "0.4rem 0 0.9rem" }}>
      <Table title={t("ar.title")} note={t("ar.note") + (box ? ` ${t("ar.noteBox")}` : "")} head={[t("ar.what"), t("ar.value"), ci, "P"]}
        rows={[
          [t("ar.rho"), f3(auto.rho), `${edge(auto.ci_lower)} … ${edge(auto.ci_upper)}`, p(auto.p)],
          [t("ar.dw"), f3(auto.dw), "—", p(auto.dw_p)],
          ...(box ? [[t("ar.box").replace("{k}", String(box.lags)), num(box.q), "—", p(box.p)]] : []),
        ]} />
      <Table title={t("ar.coefs")} note={t("ar.coefsNote") + (par.reference ? ` ${t("ar.reference").replace("{ref}", par.reference)}` : "")}
        head={[t("cox.term"), t("ar.coef"), ci, "SE", "P", t("ar.olsSe"), t("ar.olsP")]}
        rows={par.coefficients_table.map((r: Raw) => [label(r.term), num(r.estimate), `${num(r.ci_lower)} … ${num(r.ci_upper)}`,
          num(r.se), p(r.p), num(r.ols_se), p(r.ols_p)])} />
      {factors.length > 0 && (
        <Table title={t("ar.terms")} head={[t("cox.term"), "F", "df", "P"]}
          rows={factors.map((r: Raw) => [r.term, f3(r.f), `${r.df1}, ${r.df2}`, p(r.p)])} />
      )}
    </div>
  );
}
