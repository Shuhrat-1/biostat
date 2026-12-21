/**
 * Графики PCA: каменистая осыпь (λ, линия Кайзера, сломанная трость), биплот PC1 × PC2
 * (счета наблюдений и стрелки нагрузок) и круг корреляций. Оси биплота и круга — в одном
 * масштабе (квадратная сетка), иначе углы между стрелками лгут.
 */
import type * as echarts from "echarts/core";
import { escapeHtml as esc } from "./escape";
import type { PlotBundle } from "./pyodide/bridge";
import { chart, seriesStyle } from "./styles";

type T = (key: string) => string;
type Option = echarts.EChartsCoreOption;
export type Pca = NonNullable<PlotBundle["pca"]>;
export interface PcaItem { key: string; title: string; option: Option; height: number }

const side = () => Math.max(260, Math.min(440, (typeof window === "undefined" ? 1000 : window.innerWidth) - 80));
const AXIS = { axisLabel: { color: chart.axis }, splitLine: { lineStyle: { color: chart.grid } },
  nameTextStyle: { color: chart.axis }, axisLine: { lineStyle: { color: chart.axisLine } } };
const pcName = (p: Pca, i: number) => `PC${i + 1} (${(p.pct[i] ?? 0).toFixed(1)}%)`;
const fmt = (x: number) => (Math.abs(x) >= 100 ? x.toFixed(0) : x.toPrecision(3));

function scree(p: Pca, t: T): Option {
  const names = p.eigen.map((_, i) => `PC${i + 1}`);
  return {
    animation: false, grid: { left: 52, right: 20, top: 36, bottom: 40 },
    legend: { top: 0, textStyle: { color: chart.axis } },
    tooltip: { trigger: "axis" },
    xAxis: { type: "category", data: names, ...AXIS },
    yAxis: { type: "value", name: "λ", nameLocation: "middle", nameGap: 36, ...AXIS },
    series: [
      { name: t("plots.pca.eigen"), type: "bar", data: p.eigen, itemStyle: { color: chart.categorical[0] },
        markLine: { silent: true, symbol: "none", label: { formatter: `${t("plots.pca.kaiser")} ${fmt(p.kaiser)}`,
          color: chart.ref, position: "insideEndTop" }, lineStyle: { color: chart.ref, type: "dashed" },
        data: [{ yAxis: p.kaiser }] } },
      { name: t("plots.pca.stick"), type: "line", data: p.stick, symbol: "circle", symbolSize: 5,
        lineStyle: { color: chart.fit, type: "dotted" }, itemStyle: { color: chart.fit } },
    ],
  };
}

/** Квадратная сетка с равными пределами по всем точкам. */
function square(p: Pca, pts: number[][], pad = 1.15): Option {
  const m = Math.max(...pts.flat().map(Math.abs), 1e-9) * pad;
  const s = side();
  const axis = (i: number) => ({ type: "value", min: -m, max: m, name: pcName(p, i), nameLocation: "middle",
    nameGap: 26, ...AXIS, axisLabel: { color: chart.axis, showMinLabel: false, showMaxLabel: false,
      formatter: (v: number) => fmt(v) } });
  return { animation: false, grid: { width: s, height: s, left: "center", top: 30 }, xAxis: axis(0), yAxis: axis(1),
    tooltip: { trigger: "item", formatter: (q: any) => (q.name ? esc(String(q.name)) : "") } };
}

function arrows(p: Pca, k: number) {
  return { type: "scatter", symbolSize: 0, z: 5, silent: true,
    data: p.loadings.map((l, j) => ({ value: [l[0] * k, l[1] * k], name: p.variables[j] })),
    label: { show: true, fontSize: 11, color: chart.fit, fontWeight: 600, position: "right",
      formatter: (q: any) => q.name },
    labelLayout: { moveOverlap: "shiftY" },
    markLine: { silent: true, symbol: ["none", "arrow"], symbolSize: 7, label: { show: false },
      lineStyle: { color: chart.fit, type: "solid", width: 1 },
      data: p.loadings.map((l) => [{ coord: [0, 0] }, { coord: [l[0] * k, l[1] * k] }]) } };
}

function scoreSeries(p: Pca) {
  if (!p.groups) {
    return [{ type: "scatter", symbolSize: 5, itemStyle: { color: chart.ref, opacity: 0.7 }, data: p.scores }];
  }
  const levels = [...new Set(p.groups)];
  return levels.map((g, i) => ({
    name: g, type: "scatter", symbolSize: 5, symbol: seriesStyle(i).symbol,
    itemStyle: { color: seriesStyle(i).color, opacity: 0.75 },
    data: p.scores.filter((_, r) => p.groups![r] === g).map((v) => ({ value: v, name: g })),
  }));
}

/** Биплот: стрелки нагрузок растянуты до 80 % размаха счетов (масштаб — только для глаза). */
function biplot(p: Pca): Option {
  const reach = Math.max(...p.scores.flat().map(Math.abs), 1e-9);
  const longest = Math.max(...p.loadings.map((l) => Math.hypot(l[0], l[1])), 1e-9);
  const k = (0.8 * reach) / longest;
  const base = square(p, p.scores) as any;
  return { ...base, legend: p.groups ? { top: 0, textStyle: { color: chart.axis } } : undefined,
    series: [...scoreSeries(p), arrows(p, k)] };
}

/** Круг корреляций: нагрузка = корреляция переменной с компонентой, круг радиуса 1. */
function circle(p: Pca): Option {
  const ring = Array.from({ length: 121 }, (_, i) => [Math.cos(i * Math.PI / 60), Math.sin(i * Math.PI / 60)]);
  const base = square(p, [[1, 1]], 1.08);
  return { ...base, series: [
    { type: "line", data: ring, symbol: "none", silent: true, lineStyle: { color: chart.grid, width: 1 } },
    { type: "line", data: ring.map(([x, y]) => [x / 2, y / 2]), symbol: "none", silent: true,
      lineStyle: { color: chart.grid, width: 1, type: "dashed" } },
    arrows(p, 1),
  ] };
}

export function pcaItems(p: Pca, t: T): PcaItem[] {
  const items: PcaItem[] = [{ key: "pca_scree", title: t("plots.pca_scree"), option: scree(p, t), height: 300 }];
  if (p.scores.length) {
    items.push({ key: "pca_biplot", title: t("plots.pca_biplot"), option: biplot(p), height: side() + 90 },
      { key: "pca_circle", title: t("plots.pca_circle"), option: circle(p), height: side() + 70 });
  }
  return items;
}

/** Сводка для диктора: доли первых компонент и самые длинные стрелки. */
export function pcaSummary(key: string, p: Pca, t: T): string | null {
  const pct = `PC1 = ${fmt(p.pct[0] ?? 0)}%, PC2 = ${fmt(p.pct[1] ?? 0)}%`;
  if (key === "pca_scree") return `${pct}. ${t("plots.sum.pcaKaiser")}: ${p.eigen.filter((e) => e > p.kaiser).length}`;
  const top = p.loadings.map((l, j) => ({ v: p.variables[j], r: Math.hypot(l[0], l[1]) }))
    .sort((a, b) => b.r - a.r).slice(0, 4).map((x) => x.v).join(", ");
  return key === "pca_biplot" || key === "pca_circle" ? `${pct}. ${t("plots.sum.pcaLong")}: ${top}` : null;
}
