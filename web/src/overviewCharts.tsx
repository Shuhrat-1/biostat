/**
 * Обзор файла графиками — сводная описательная статистика (этап «Данные»):
 * гистограммы, коробки на общей оси z, корреляции, матрица рассеяния,
 * пропуски, частоты категорий. Одна диаграмма ECharts на вид — мелкие
 * графики сеткой внутри неё, чтобы выгрузка PNG/SVG давала один файл.
 */

import type * as echarts from "echarts/core";
import { useState } from "react";
import { Chart } from "./charts";
import { escapeHtml as esc } from "./escape";
import { useT } from "./i18n";
import type { CorrCell, Overview } from "./pyodide/bridge";
import { c, chart } from "./styles";

type Option = echarts.EChartsCoreOption;
type T = (key: string) => string;

/** Число на оси без разделителя тысяч: годы 1935, а не 1,935. */
const tick = (v: number | string) => (typeof v === "number" ? String(Number(v.toPrecision(6))) : v);
const AXIS = {
  axisLine: { lineStyle: { color: chart.axisLine } },
  axisLabel: { color: chart.axis, fontSize: 10, hideOverlap: true, formatter: tick },
  splitLine: { lineStyle: { color: chart.grid } },
  nameTextStyle: { color: chart.axis },
};
const fmt = (v: number) => (Math.abs(v) >= 1000 || v === 0 ? String(Math.round(v)) : String(Number(v.toPrecision(3))));
const narrow = () => typeof window !== "undefined" && window.innerWidth < 640;

/** Сетка мелких графиков: k панелей по cols в ряд, высота ряда rowH px. */
function panels(k: number, cols: number, rowH: number) {
  const w = 100 / cols;
  return Array.from({ length: k }, (_, n) => ({
    left: `${(n % cols) * w + 4}%`, width: `${w - 7}%`,
    top: Math.floor(n / cols) * rowH + 34, height: rowH - 64,
  }));
}

function histogramsOption(hs: Overview["histograms"], t: T): [Option, number] {
  const cols = narrow() ? 2 : 4;
  const rowH = 170;
  const grids = panels(hs.length, cols, rowH);
  return [{
    title: hs.map((h, n) => ({ text: h.name, left: grids[n].left, top: (grids[n].top as number) - 26,
      textStyle: { fontSize: 12, fontWeight: 600, color: c.text } })),
    grid: grids,
    tooltip: { trigger: "item" },
    xAxis: hs.map((_, n) => ({ type: "value", scale: true, gridIndex: n, ...AXIS })),
    yAxis: hs.map((_, n) => ({ type: "value", gridIndex: n, ...AXIS, axisLabel: { ...AXIS.axisLabel } })),
    series: hs.map((h, n) => ({
      type: "bar", xAxisIndex: n, yAxisIndex: n, barWidth: "99%",
      data: h.bin_centers.map((x, i) => [x, h.counts[i]]),
      itemStyle: { color: c.accent, opacity: 0.75 },
      // Среднее — сплошная, медиана — пунктир: их взаимное положение — направление асимметрии
      markLine: { silent: true, symbol: "none", label: { show: false }, data: [
        { xAxis: h.mean, lineStyle: { color: chart.fit, type: "solid", width: 1.5 }, name: t("ov.mean") },
        { xAxis: h.median, lineStyle: { color: chart.fit, type: "dashed", width: 1.5 }, name: t("ov.median") },
      ] },
    })),
  }, Math.ceil(hs.length / cols) * rowH + 10];
}

function zBoxesOption(b: NonNullable<Overview["z_boxes"]>, t: T): Option {
  const raw = (label: string, z: number) => b.scale[label][0] + z * b.scale[label][1];
  return {
    grid: { left: 48, right: 20, top: 24, bottom: 56 },
    tooltip: { trigger: "item", formatter: (p: any) => {
      const label = b.labels[p.seriesType === "boxplot" ? p.dataIndex : p.value[0]];
      if (p.seriesType !== "boxplot") return `${esc(label)}: ${fmt(raw(label, p.value[1]))} (z = ${fmt(p.value[1])})`;
      const [lo, q1, med, q3, hi] = (p.value as number[]).slice(-5).map((z) => fmt(raw(label, z)));
      return `${esc(label)}<br/>${t("ov.median")}: ${med}<br/>Q1–Q3: ${q1} – ${q3}<br/>${t("ov.whiskers")}: ${lo} – ${hi}`;
    } },
    xAxis: { type: "category", data: b.labels, ...AXIS, axisLabel: { ...AXIS.axisLabel, rotate: 30, hideOverlap: false } },
    yAxis: { type: "value", name: t("axis.z"), ...AXIS },
    series: [
      { type: "boxplot", data: b.boxes,
        itemStyle: { color: `${c.accent}2e`, borderColor: c.accent, borderWidth: 1.5 } },
      { type: "scatter", data: b.outliers, symbolSize: 6, itemStyle: { color: chart.outlier } },
    ],
  };
}

function corrOption(names: string[], cells: CorrCell[]): Option {
  // Нижний треугольник: строки — колонки 2…k, столбцы — 1…k−1.
  const data = cells.filter((cell) => cell[2] !== null).map(([i, j, r, n]) => ({
    value: [j, i - 1, r, n], label: { color: Math.abs(r as number) > 0.6 ? c.panel : c.text } }));
  return {
    grid: { left: 12, right: 24, top: 16, bottom: 64, containLabel: true },
    tooltip: { trigger: "item", formatter: (p: any) => {
      const [j, row, r, n] = p.value as number[];
      return `${esc(names[row + 1])} × ${esc(names[j])}: r = ${r.toFixed(2)} (n = ${n})`;
    } },
    xAxis: { type: "category", data: names.slice(0, -1), ...AXIS,
      axisLabel: { ...AXIS.axisLabel, rotate: 30, hideOverlap: false }, splitArea: { show: false } },
    yAxis: { type: "category", data: names.slice(1), inverse: true, ...AXIS,
      axisLabel: { ...AXIS.axisLabel, hideOverlap: false } },
    visualMap: { min: -1, max: 1, calculable: false, orient: "horizontal", left: "center", bottom: 0,
      dimension: 2, text: ["+1", "−1"], inRange: { color: [...chart.diverging] }, textStyle: { color: chart.axis } },
    series: [{ type: "heatmap", data, itemStyle: { borderColor: c.panel, borderWidth: 1 },
      label: { show: names.length <= 16, fontSize: 10, formatter: (p: any) => (p.value[2] as number).toFixed(2) } }],
  };
}

function scatterMatrixOption(sm: NonNullable<Overview["scatter_matrix"]>): [Option, number] {
  const k = sm.names.length - 1;
  const cell = 94 / k;  // 6 % слева — подписи y
  // Клетка примерно квадратная: высота ряда — от ширины экрана, но не меньше 40 px.
  const width = typeof window !== "undefined" ? Math.min(window.innerWidth, 1000) - 60 : 900;
  const size = Math.max(40, Math.min(150, Math.floor((width * 0.94) / k)));
  const grids = sm.panels.map(({ i, j }) => ({
    left: `${j * cell + 6}%`, width: `${cell - 1.2}%`, top: (i - 1) * size + 10, height: size - 8 }));
  return [{
    grid: grids,
    tooltip: { trigger: "item", formatter: (p: any) => {
      const { i, j } = sm.panels[p.seriesIndex];
      return `${esc(sm.names[j])} = ${fmt(p.value[0])}<br/>${esc(sm.names[i])} = ${fmt(p.value[1])}`;
    } },
    // Подписи — только у крайних клеток: снизу имя x, слева имя y.
    xAxis: sm.panels.map(({ i, j }, n) => ({ type: "value", scale: true, gridIndex: n, ...AXIS,
      name: i === k ? sm.names[j] : "", nameLocation: "middle", nameGap: 8,
      axisLabel: { show: false }, splitLine: { show: false } })),
    yAxis: sm.panels.map(({ i, j }, n) => ({ type: "value", scale: true, gridIndex: n, ...AXIS,
      name: j === 0 ? sm.names[i] : "", nameLocation: "middle", nameGap: 8, nameRotate: 90,
      axisLabel: { show: false }, splitLine: { show: false } })),
    series: sm.panels.map((p, n) => ({ type: "scatter", xAxisIndex: n, yAxisIndex: n, data: p.points,
      symbolSize: 3, itemStyle: { color: c.accent, opacity: 0.6 } })),
  }, k * size + 30];
}

function missingOption(m: NonNullable<Overview["missing"]>, t: T): Option {
  const last = (row: number) => `${m.rows[row]}–${m.rows[row] + m.step - 1}`;
  return {
    grid: { left: 12, right: 24, top: 16, bottom: 64, containLabel: true },
    tooltip: { trigger: "item", formatter: (p: any) => {
      const [col, row, share] = p.value as number[];
      const where = m.step > 1 ? `${t("ov.rows")} ${last(row)}` : `${t("ov.row")} ${m.rows[row]}`;
      return `${esc(m.columns[col])}, ${where}: ${Math.round(share * 100)}%`;
    } },
    xAxis: { type: "category", data: m.columns.map((name) => `${name} (${m.totals[name]})`), ...AXIS,
      axisLabel: { ...AXIS.axisLabel, rotate: 30, hideOverlap: false } },
    yAxis: { type: "category", data: m.rows.map(String), inverse: true, name: t("ov.row"), ...AXIS },
    visualMap: { min: 0, max: 1, calculable: false, orient: "horizontal", left: "center", bottom: 0,
      dimension: 2, text: ["100%", "0"], inRange: { color: [chart.sequential[1], chart.sequential[5]] },
      textStyle: { color: chart.axis } },
    series: [{ type: "heatmap", data: m.cells }],
  };
}

function categoriesOption(cs: Overview["categories"], t: T): [Option, number] {
  const cols = narrow() ? 1 : 2;
  const rowH = Math.max(...cs.map((cat) => cat.items.length)) * 18 + 70;
  const grids = panels(cs.length, cols, rowH).map((g) => ({ ...g, left: `${parseFloat(g.left) + 8}%`,
    width: `${parseFloat(g.width) - 8}%` }));
  const label = (it: { label: string; levels?: number }) =>
    it.levels ? t("ov.other").replace("{k}", String(it.levels)) : it.label;
  return [{
    title: cs.map((cat, n) => ({ text: cat.name, left: grids[n].left, top: (grids[n].top as number) - 26,
      textStyle: { fontSize: 12, fontWeight: 600, color: c.text } })),
    grid: grids,
    tooltip: { trigger: "item" },
    xAxis: cs.map((_, n) => ({ type: "value", gridIndex: n, ...AXIS })),
    yAxis: cs.map((cat, n) => ({ type: "category", gridIndex: n, inverse: true, data: cat.items.map(label),
      ...AXIS, axisLabel: { ...AXIS.axisLabel, hideOverlap: false } })),
    series: cs.map((cat, n) => ({ type: "bar", xAxisIndex: n, yAxisIndex: n, barWidth: "60%",
      data: cat.items.map((it) => it.count), itemStyle: { color: c.accent } })),
  }, Math.ceil(cs.length / cols) * rowH + 10];
}

function Block({ title, note, children }: { title: string; note?: string; children: React.ReactNode }) {
  return (
    <div>
      <div style={{ fontSize: "0.9rem", fontWeight: 600, marginBottom: "0.3rem", color: c.text }}>{title}</div>
      {note && <div style={{ fontSize: "0.8rem", color: c.muted, marginBottom: "0.4rem" }}>{note}</div>}
      {children}
    </div>
  );
}

function Correlations({ cr }: { cr: NonNullable<Overview["correlations"]> }) {
  const t = useT();
  const [kind, setKind] = useState<"pearson" | "spearman">("pearson");
  const height = Math.max(220, 34 * (cr.names.length - 1) + 110);
  const btn = (k: "pearson" | "spearman") => ({
    border: `1px solid ${c.accent}`, borderRadius: 6, padding: "0.2rem 0.6rem", cursor: "pointer",
    background: kind === k ? c.accent : c.panel, color: kind === k ? c.panel : c.accent, fontSize: "0.82rem",
  });
  return (
    <Block title={t("plots.ov_corr")} note={t("ov.corr_note")}>
      <div role="group" aria-label={t("plots.ov_corr")} style={{ display: "flex", gap: 6, marginBottom: 6 }}>
        {(["pearson", "spearman"] as const).map((k) => (
          <button key={k} style={btn(k)} aria-pressed={kind === k} onClick={() => setKind(k)}>{t(`ov.${k}`)}</button>
        ))}
      </div>
      <Chart option={corrOption(cr.names, cr[kind])} height={height} title={t("plots.ov_corr")}
        fileName={`biostat_correlation_${kind}`} label={t("plots.ov_corr")} />
    </Block>
  );
}

/** Все графики обзора; блок без данных не показывается. */
export function OverviewPlots({ ov }: { ov: Overview }) {
  const t = useT();
  const blocks: React.ReactNode[] = [];
  if (ov.histograms.length) {
    const [option, height] = histogramsOption(ov.histograms, t);
    blocks.push(<Block key="h" title={t("plots.ov_hist")} note={t("ov.hist_note")}>
      <Chart option={option} height={height} title={t("plots.ov_hist")} fileName="biostat_histograms"
        label={t("plots.ov_hist")} /></Block>);
  }
  if (ov.z_boxes) {
    blocks.push(<Block key="b" title={t("plots.ov_box")} note={t("ov.box_note")}>
      <Chart option={zBoxesOption(ov.z_boxes, t)} height={320} title={t("plots.ov_box")}
        fileName="biostat_boxes_z" label={t("plots.ov_box")} /></Block>);
  }
  if (ov.correlations) blocks.push(<Correlations key="c" cr={ov.correlations} />);
  if (ov.scatter_matrix) {
    const [option, height] = scatterMatrixOption(ov.scatter_matrix);
    blocks.push(<Block key="s" title={t("plots.ov_scatter")} note={t("ov.scatter_note")}>
      <Chart option={option} height={height} title={t("plots.ov_scatter")} fileName="biostat_scatter_matrix"
        label={t("plots.ov_scatter")} /></Block>);
  }
  blocks.push(ov.missing
    ? <Block key="m" title={t("plots.ov_missing")} note={t("ov.missing_note")}>
        <Chart option={missingOption(ov.missing, t)} height={Math.max(240, 6 * ov.missing.rows.length + 120)}
          title={t("plots.ov_missing")} fileName="biostat_missing" label={t("plots.ov_missing")} /></Block>
    : <Block key="m" title={t("plots.ov_missing")} note={t("ov.no_missing")}>{null}</Block>);
  if (ov.categories.length) {
    const [option, height] = categoriesOption(ov.categories, t);
    blocks.push(<Block key="k" title={t("plots.ov_cat")}>
      <Chart option={option} height={height} title={t("plots.ov_cat")} fileName="biostat_categories"
        label={t("plots.ov_cat")} /></Block>);
  }
  return (
    <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr)", gap: "1.5rem", marginTop: "1rem" }}>
      {blocks}
    </div>
  );
}
