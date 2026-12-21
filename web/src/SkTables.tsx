/**
 * Группы Скотта–Нотта (процедура «Сравнений средних»): средние с буквой группы и шаги
 * разбиения (B₀, λ, df, P). Группы не пересекаются — у каждого среднего одна буква.
 */
import { pText } from "./conclusion";
import { useT } from "./i18n";
import { c, s } from "./styles";

type Raw = Record<string, any>;

/** Как formatNumber результата: значимые знаки без длинных хвостов. */
function formatNumber(v: number): string {
  if (!Number.isFinite(v)) return "—";
  if (Number.isInteger(v)) return v.toString();
  if (Math.abs(v) < 0.0001) return v.toExponential(3);
  return v.toPrecision(6).replace(/\.?0+$/, "");
}

export function SkTables({ params }: { params: Raw }) {
  const t = useT();
  const means: Raw[] = [...(params.means ?? [])].sort((a, b) => b.mean - a.mean);
  const steps: Raw[] = params.sk_steps ?? [];
  const num = (v?: number) => (v == null ? "—" : formatNumber(v));
  // Часть упорядоченных средних: короткая — целиком, длинная — «k: первое … последнее».
  const part = (lv: string[]) => (lv.length <= 4 ? lv.join(", ") : `${lv.length}: ${lv[0]} … ${lv[lv.length - 1]}`);
  return (
    <div style={{ marginBottom: "0.8rem" }}>
      <h3 style={{ fontSize: "0.95rem", margin: "0.4rem 0" }}>{t("sk.title")}</h3>
      <div style={{ overflowX: "auto" }}>
        <table style={s.table}>
          <thead><tr>
            {[t("cmp.level"), t("cmp.mean"), "SE", "n", t("sk.group")].map((h) => <th key={h} style={s.th}>{h}</th>)}
          </tr></thead>
          <tbody>{means.map((r) => (
            <tr key={r.level}>
              <td style={s.td}>{r.level}</td>
              <td style={{ ...s.td, ...s.mono }}>{num(r.mean)}</td>
              <td style={{ ...s.td, ...s.mono }}>{num(r.se)}</td>
              <td style={{ ...s.td, ...s.mono }}>{r.n}</td>
              <td style={{ ...s.td, fontWeight: 600 }}>{r.letters}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      {steps.length > 0 && (
        <>
          <h3 style={{ fontSize: "0.95rem", margin: "0.8rem 0 0.4rem" }}>{t("sk.steps")}</h3>
          <div style={{ overflowX: "auto" }}>
            <table style={s.table}>
              <thead><tr>
                {[t("sk.subset"), t("sk.cut"), "B₀", "λ", "df", "P", t("sk.split")].map((h) => (
                  <th key={h} style={s.th}>{h}</th>))}
              </tr></thead>
              <tbody>{steps.map((st, i) => (
                <tr key={i}>
                  <td style={s.td} title={(st.levels as string[]).join(", ")}>{part(st.levels as string[])}</td>
                  <td style={s.td}>{st.cut_after}</td>
                  <td style={{ ...s.td, ...s.mono }}>{num(st.B0)}</td>
                  <td style={{ ...s.td, ...s.mono }}>{num(st.lambda)}</td>
                  <td style={{ ...s.td, ...s.mono }}>{num(st.df)}</td>
                  <td style={{ ...s.td, ...s.mono }}>{pText(st.p).replace(/^= /, "")}</td>
                  <td style={{ ...s.td, fontWeight: st.split ? 600 : 400 }}>{t(st.split ? "sk.yes" : "sk.no")}</td>
                </tr>
              ))}</tbody>
            </table>
          </div>
        </>
      )}
      <p style={{ fontSize: "0.8rem", color: c.muted, margin: "0.3rem 0 0" }}>
        {t("sk.note")} {t("sk.r").replace("{r}", num(params.sk_r))}
      </p>
    </div>
  );
}
