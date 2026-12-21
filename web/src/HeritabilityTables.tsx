/**
 * Наследуемость H² (core/stats/heritability.py): показатели разделены по назначению —
 * компоненты (описание дисперсий), H² стандартная (классическая интерпретация), H² по Каллису
 * (точность ранжирования), BLUP и ранги (отбор), LRT (есть ли генотипическая изменчивость).
 */
import { pText } from "./conclusion";
import { useT } from "./i18n";
import { c, s } from "./styles";

type Raw = Record<string, any>;

const num = (v?: number | null, digits = 4) => {
  if (v == null || !Number.isFinite(v)) return "—";
  return Math.abs(v) >= 1000 ? v.toFixed(0) : v.toPrecision(digits).replace(/\.?0+$/, "");
};

function Card({ title, value, purpose }: { title: string; value: string; purpose: string }) {
  return (
    <div style={{ border: `1px solid ${c.border}`, borderRadius: 8, padding: "0.6rem 0.8rem", minWidth: 200, flex: 1 }}>
      <div style={{ fontSize: "0.82rem", color: c.muted }}>{title}</div>
      <div style={{ fontSize: "1.3rem", fontWeight: 700, margin: "0.15rem 0" }}>{value}</div>
      <div style={{ fontSize: "0.8rem", color: c.muted }}>{purpose}</div>
    </div>
  );
}

export function HeritabilityTables({ params, statistics }: { params: Raw; statistics: Raw }) {
  const t = useT();
  const std = params.h2_standard ?? {};
  const lrt = params.lrt ?? {};
  const comps: Raw[] = params.components ?? [];
  const blups: Raw[] = params.blups ?? [];
  const right = { ...s.th, textAlign: "right" as const };
  const cell = { ...s.td, ...s.mono, textAlign: "right" as const };
  const envText = std.balanced ? "" : ` ${t("h2.approx")}`;
  return (
    <div style={{ margin: "0.6rem 0 0.9rem" }}>
      <div style={{ display: "flex", flexWrap: "wrap", gap: "0.6rem", marginBottom: "0.8rem" }}>
        <Card title={t("h2.standard")} value={num(std.h2, 3)}
          purpose={`${t("h2.standardFor")} (e = ${num(std.e, 3)}, r = ${num(std.r, 3)})${envText}`} />
        <Card title={t("h2.cullis")} value={num(params.h2_cullis, 3)} purpose={t("h2.cullisFor")} />
        <Card title={t("h2.lrt")} value={`P ${pText(lrt.p ?? 1).replace(/^= /, "= ")}`}
          purpose={`${t("h2.lrtFor")} (LRT = ${num(lrt.statistic, 3)}, ½χ²₀ + ½χ²₁)`} />
      </div>
      <h3 style={{ fontSize: "0.95rem", margin: "0.3rem 0" }}>{t("h2.components")}</h3>
      <div style={{ overflowX: "auto" }}>
        <table style={s.table}>
          <thead><tr>{[t("h2.component"), t("h2.variance"), "SE"].map((h, i) => (
            <th key={h} style={i ? right : s.th}>{h}</th>))}</tr></thead>
          <tbody>{comps.map((r) => (
            <tr key={r.component}>
              <td style={s.td}>{t(`h2.comp.${r.component}`)}</td>
              <td style={cell}>{num(r.variance)}</td>
              <td style={cell}>{num(r.se)}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      <h3 style={{ fontSize: "0.95rem", margin: "0.8rem 0 0.3rem" }}>{t("h2.blups")}</h3>
      <div style={{ overflowX: "auto", maxHeight: 420 }}>
        <table style={s.table}>
          <thead><tr>{[t("h2.rank"), String(params.genotype_name ?? t("h2.genotype")), "BLUP",
            t("h2.sePred"), t("h2.rawMean"), "n"].map((h, i) => (
            <th key={h} style={i === 1 ? s.th : right}>{h}</th>))}</tr></thead>
          <tbody>{blups.map((r) => (
            <tr key={r.genotype}>
              <td style={cell}>{r.rank}</td>
              <td style={s.td}>{r.genotype}</td>
              <td style={cell}>{num(r.blup)}</td>
              <td style={cell}>{num(r.se_pred)}</td>
              <td style={cell}>{num(r.mean)}</td>
              <td style={cell}>{r.n}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      <p style={{ fontSize: "0.8rem", color: c.muted, margin: "0.3rem 0 0" }}>
        {t(params.multi_environment ? "h2.noteMet" : "h2.noteSingle")}
        {statistics.h2_cullis == null ? ` ${t("h2.noGenetic")}` : ""}
      </p>
    </div>
  );
}
