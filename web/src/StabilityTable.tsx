/**
 * Регрессия стабильности: сорта с наклоном bᵢ (Финли–Уилкинсон) и отклонениями S²d
 * (Эберхарт–Расселл), отсортированы по среднему. ANOVA — общей таблицей ANOVA панели.
 */
import { pText } from "./conclusion";
import { useT } from "./i18n";
import { c, s } from "./styles";

type Raw = Record<string, any>;

const num = (v?: number | null) => {
  if (v == null || !Number.isFinite(v)) return "—";
  return Math.abs(v) >= 1000 ? v.toFixed(0) : v.toPrecision(4).replace(/\.?0+$/, "");
};
const p = (v?: number | null) => (v == null ? "—" : pText(v).replace(/^= /, ""));

export function StabilityTable({ params }: { params: Raw }) {
  const t = useT();
  const rows: Raw[] = [...(params.stability_rows ?? [])].sort((a, b) => b.mean - a.mean);
  const tested = rows.some((r) => r.F_dev != null);
  const alpha = Number(params.alpha ?? 0.05);
  const right = { ...s.th, textAlign: "right" as const };
  const cell = { ...s.td, ...s.mono, textAlign: "right" as const };
  const head = [t("stab.genotype"), t("cmp.mean"), "b", "SE b", "P (b = 1)",
    tested ? "S²d" : t("stab.msDev"), ...(tested ? ["P (S²d = 0)"] : []), "R²"];
  return (
    <div style={{ marginTop: "0.6rem", marginBottom: "0.8rem" }}>
      <h3 style={{ fontSize: "0.95rem", margin: "0.3rem 0" }}>{t("stab.title")}</h3>
      <div style={{ overflowX: "auto" }}>
        <table style={s.table}>
          <thead><tr>{head.map((h, i) => <th key={h} style={i ? right : s.th}>{h}</th>)}</tr></thead>
          <tbody>{rows.map((r) => (
            <tr key={r.genotype}>
              <td style={s.td}>{r.genotype}</td>
              <td style={cell}>{num(r.mean)}</td>
              <td style={{ ...cell, fontWeight: r.p_b1 != null && r.p_b1 < alpha ? 700 : 400 }}>{num(r.b)}</td>
              <td style={cell}>{num(r.se_b)}</td>
              <td style={cell}>{p(r.p_b1)}</td>
              <td style={cell}>{num(tested ? r.s2d : r.ms_dev)}</td>
              {tested && <td style={{ ...cell, fontWeight: r.p_dev != null && r.p_dev < alpha ? 700 : 400 }}>
                {p(r.p_dev)}</td>}
              <td style={cell}>{num(r.r2)}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      <p style={{ fontSize: "0.8rem", color: c.muted, margin: "0.3rem 0 0" }}>
        {t(tested ? "stab.note" : "stab.noteNoReps")}
      </p>
    </div>
  );
}
