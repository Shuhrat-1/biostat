/**
 * Графики PCA: каменистая осыпь (λ, линия Кайзера, сломанная трость), биплот PC1 × PC2
 * (счета наблюдений и стрелки нагрузок) и круг корреляций. Оси биплота и круга — в одном
 * масштабе (квадратная сетка), иначе углы между стрелками лгут.
 */
import type * as echarts from "echarts/core";
import { escapeHtml as esc } from "./escape";
import type { PlotBundle } from "./pyodide/bridge";
import { c, chart, seriesStyle } from "./styles";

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

/* ------------------------- Дискриминантный анализ ------------------------- */

export type Lda = NonNullable<PlotBundle["lda"]>;
const ldName = (l: Lda, i: number) => `LD${i + 1} (${(l.pct[i] ?? 0).toFixed(1)}%)`;

function ldGroups(l: Lda, value: (row: number[], r: number) => number[]) {
  return l.levels.map((g, i) => ({
    name: g, type: "scatter", symbolSize: 5, symbol: seriesStyle(i).symbol,
    itemStyle: { color: seriesStyle(i).color, opacity: 0.7 },
    data: l.scores.map((v, r) => [v, r] as const).filter(([, r]) => l.groups[r] === g)
      .map(([v, r]) => ({ value: value(v, r), name: g })),
  }));
}

/** LD1 × LD2: точки по группам, центроиды крупно, стрелки структурных коэффициентов. */
function ldPlane(l: Lda): Option {
  const reach = Math.max(...l.scores.flat().map(Math.abs), 1e-9);
  const k = 0.8 * reach;
  const base = square({ pct: l.pct } as Pca, l.scores) as any;
  base.xAxis.name = ldName(l, 0);
  base.yAxis.name = ldName(l, 1);
  const centroids = { type: "scatter", symbol: "diamond", symbolSize: 16, z: 6,
    data: l.centroids.map((c, i) => ({ value: c, name: l.levels[i],
      itemStyle: { color: seriesStyle(i).color, borderColor: "#fff", borderWidth: 1.5 } })),
    label: { show: true, position: "top", fontWeight: 700, color: chart.fit, formatter: (q: any) => q.name } };
  const arrows = { type: "scatter", symbolSize: 0, z: 5, silent: true,
    data: l.structure.map((s, j) => ({ value: [s[0] * k, s[1] * k], name: l.variables[j] })),
    label: { show: true, fontSize: 10, color: chart.ref, position: "right", formatter: (q: any) => q.name },
    labelLayout: { moveOverlap: "shiftY" },
    markLine: { silent: true, symbol: ["none", "arrow"], symbolSize: 6, label: { show: false },
      lineStyle: { color: chart.ref, type: "solid", width: 1 },
      data: l.structure.map((s) => [{ coord: [0, 0] }, { coord: [s[0] * k, s[1] * k] }]) } };
  return { ...base, legend: { top: 0, textStyle: { color: chart.axis } },
    series: [...ldGroups(l, (v) => v), arrows, centroids] };
}

/** Одна функция (две группы): LD1 по горизонтали, группы — по строкам с разбросом. */
function ldLine(l: Lda): Option {
  const jitter = (r: number) => ((r * 7919) % 100) / 100 * 0.5 - 0.25;
  return { animation: false, grid: { left: 80, right: 20, top: 30, bottom: 44 },
    legend: { top: 0, textStyle: { color: chart.axis } },
    tooltip: { trigger: "item", formatter: (q: any) => (q.name ? esc(String(q.name)) : "") },
    xAxis: { type: "value", name: ldName(l, 0), nameLocation: "middle", nameGap: 26, ...AXIS },
    yAxis: { type: "value", min: -0.6, max: l.levels.length - 0.4, interval: 1, ...AXIS,
      axisLabel: { color: chart.axis, formatter: (v: number) => l.levels[v] ?? "" } },
    series: ldGroups(l, (v, r) => [v[0], l.levels.indexOf(l.groups[r]) + jitter(r)]) };
}

export function ldaItems(l: Lda, t: T): PcaItem[] {
  return l.dims >= 2
    ? [{ key: "lda_plane", title: t("plots.lda_plane"), option: ldPlane(l), height: side() + 90 }]
    : [{ key: "lda_line", title: t("plots.lda_line"), option: ldLine(l), height: 120 + 40 * l.levels.length }];
}

export function ldaSummary(key: string, l: Lda): string | null {
  const pct = `LD1 = ${fmt(l.pct[0] ?? 0)}%` + (l.dims >= 2 ? `, LD2 = ${fmt(l.pct[1] ?? 0)}%` : "");
  const cents = l.centroids.map((c, i) => `${l.levels[i]} (${c.map(fmt).join("; ")})`).join(", ");
  return key.startsWith("lda_") ? `${pct}. ${cents}` : null;
}

/* --------------------------------- Кластеры --------------------------------- */

export type Cluster = NonNullable<PlotBundle["cluster"]>;
const LABEL_LEAVES = 60;

/** Дендрограмма горизонтально: листья по вертикали, высота слияния — по горизонтали. */
function dendro(cl: Cluster, t: T): Option {
  const n = cl.leaves.length;
  const pos = (v: number) => (v - 5) / 10; // scipy: лист i — на 10·i + 5
  const segs = cl.icoord.map((xs, i) => ({ type: "line", symbol: "none", silent: true, animation: false,
    lineStyle: { color: chart.fit, width: 1 }, data: xs.map((x, j) => [cl.dcoord[i][j], pos(x)]) }));
  const cut = cl.cut == null ? [] : [{ type: "line", data: [], silent: true, markLine: { silent: true, symbol: "none",
    label: { formatter: `k = ${cl.k}`, color: c.accent, position: "start" }, lineStyle: { color: c.accent, type: "dashed" },
    data: [{ xAxis: cl.cut }] } }];
  return { animation: false, grid: { left: n <= LABEL_LEAVES ? 90 : 20, right: 40, top: 16, bottom: 40 },
    xAxis: { type: "value", name: t("plots.cluster.height"), nameLocation: "middle", nameGap: 26, ...AXIS },
    yAxis: { type: "value", min: -0.5, max: n - 0.5, inverse: true, interval: 1, ...AXIS, splitLine: { show: false },
      axisLabel: n <= LABEL_LEAVES ? { color: chart.axis, fontSize: 10, formatter: (v: number) => cl.leaves[v] ?? "" }
        : { show: false }, axisTick: { show: false } },
    series: [...segs, ...cut] };
}

function silhouette(cl: Cluster, t: T): Option {
  return { animation: false, grid: { left: 52, right: 20, top: 20, bottom: 40 }, tooltip: { trigger: "axis" },
    xAxis: { type: "category", data: cl.silhouette.map((s) => `k = ${s[0]}`), ...AXIS },
    yAxis: { type: "value", name: t("plots.cluster.width"), nameLocation: "middle", nameGap: 36, ...AXIS },
    series: [{ type: "bar", data: cl.silhouette.map((s) => ({ value: s[1],
      itemStyle: { color: s[0] === cl.k ? c.accent : chart.grid } })) }] };
}

export function clusterItems(cl: Cluster, t: T): PcaItem[] {
  const items: PcaItem[] = [];
  if (cl.leaves.length) {
    items.push({ key: "cluster_dendro", title: t("plots.cluster_dendro"), option: dendro(cl, t),
      height: Math.max(260, Math.min(1400, cl.leaves.length * (cl.leaves.length <= LABEL_LEAVES ? 16 : 3) + 80)) });
  }
  if (cl.silhouette.length) {
    items.push({ key: "cluster_silhouette", title: t("plots.cluster_silhouette"), option: silhouette(cl, t), height: 260 });
  }
  return items;
}

export function clusterSummary(key: string, cl: Cluster): string | null {
  const best = cl.silhouette.find((s) => s[0] === cl.k);
  return key.startsWith("cluster_") ? `k = ${cl.k}${best ? `, ${fmt(best[1])}` : ""}` : null;
}
