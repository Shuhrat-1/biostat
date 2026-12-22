/** ICC (core/stats/icc.py): согласие одного измерения и среднего, источники разброса, сдвиг наблюдателей. */
import { pText } from "./conclusion";
import { useT } from "./i18n";
import type { StatResult } from "./pyodide/bridge";
import { c } from "./styles";
import { Table } from "./SurvivalTables";

type Raw = Record<string, any>;
export const ICC_METHOD = "icc";

const known = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const f3 = (v: unknown) => (known(v) ? v.toFixed(3).replace("-", "−") : "—");
const num = (v: unknown) => (known(v) ? String(Number(v.toPrecision(4))).replace("-", "−") : "—");
const range = (a: unknown, b: unknown) => `${f3(a)} … ${f3(b)}`;

/** Условная шкала Koo & Li (2016). */
export function iccLevel(v: number): string {
  return v < 0.5 ? "poor" : v < 0.75 ? "moderate" : v < 0.9 ? "good" : "excellent";
}

export function IccTables({ result }: { result: StatResult }) {
  const t = useT();
  const par = result.parameters as Raw;
  const st = result.statistics as Raw;
  if (!par.types) return null;
  const ci = t("km.ci").replace("{level}", String(Number((100 * (1 - Number(par.alpha ?? 0.05))).toFixed(1))));
  const test = par.rater_test as Raw | undefined;
  const line = { fontSize: "0.86rem", color: c.muted, margin: "0.5rem 0 0" };
  const reach = par.needed.filter((r: Raw) => known(r.measurements));
  return (
    <div style={{ margin: "0.4rem 0 0.9rem" }}>
      <Table title={t("icc.title")} note={t("icc.note") + (par.types.length > 1 ? ` ${t("icc.main")}` : "")}
        head={[t("icc.kind"), t("icc.one"), ci, t("icc.words"), t("icc.mean").replace("{k}", String(par.k)), ci]}
        rows={par.types.map((r: Raw) => [
          `${t(`icc.type.${r.type}`)}${par.types.length > 1 && r.type === par.kind ? " ✓" : ""}`,
          f3(r.icc), range(r.ci_lower, r.ci_upper), t(`icc.level.${iccLevel(r.icc)}`), f3(r.icc_mean), range(r.mean_lower, r.mean_upper)])} />
      <p style={line}>{t("icc.sem").replace("{sem}", num(st.measurement_error)).replace("{d}", num(st.smallest_change))}</p>
      {reach.map((r: Raw) => (
        <p key={r.target} style={{ ...line, margin: "0.15rem 0 0" }}>
          {t("icc.needed").replace("{t}", String(r.target)).replace("{n}", String(r.measurements))}
        </p>
      ))}
      <Table title={t("icc.sources")} head={[t("icc.source"), t("icc.variance"), t("icc.share")]}
        rows={par.components.map((r: Raw) => [t(`icc.src.${r.source}`), num(r.variance), `${Math.round(100 * r.share)}%`])} />
      {test && (
        <>
          <Table title={t("icc.raters")} head={[t("icc.rater"), t("icc.avg"), t("icc.shift")]}
            rows={par.rater_means.map((r: Raw) => [r.rater, num(r.mean), num(r.shift)])} />
          <p style={line}>
            {t("icc.raterTest").replace("{a}", String(test.df1)).replace("{b}", String(test.df2)).replace("{f}", f3(test.f))
              .replace("{p}", pText(test.p))}
          </p>
        </>
      )}
    </div>
  );
}
