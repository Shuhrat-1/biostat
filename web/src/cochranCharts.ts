/** Q Кокрена (core/stats/cochran.py): доли по условиям с ДИ и буквами, ответы каждого объекта. */
import type * as echarts from "echarts/core";
import { escapeHtml as esc } from "./escape";
import type { PlotBundle } from "./pyodide/bridge";
import { c, chart, seriesStyle } from "./styles";

type T = (key: string) => string;
export type Cochran = NonNullable<PlotBundle["cochran"]>;

const pct = (v: number) => `${Math.round(1000 * v) / 10}%`;
const axis = { axisLabel: { color: chart.axis, hideOverlap: true }, nameTextStyle: { color: chart.axis },
  axisLine: { lineStyle: { color: chart.axisLine } }, axisTick: { show: false }, splitLine: { show: false } };

function sharesOption(p: Cochran, t: T): echarts.EChartsCoreOption {
  const { color } = seriesStyle(0);
  const whisker = (_p: unknown, api: any) => {
    const [x, y0] = api.coord([api.value(0), api.value(1)]);
    const y1 = api.coord([api.value(0), api.value(2)])[1];
    const line = (x1: number, a: number, x2: number, b: number) => ({ type: "line", shape: { x1, y1: a, x2, y2: b }, style: { stroke: color, lineWidth: 1.6 } });
    return { type: "group", children: [line(x, y0, x, y1), line(x - 6, y0, x + 6, y0), line(x - 6, y1, x + 6, y1)] };
  };
  return {
    animation: false,
    grid: { left: 16, right: 16, top: 34, bottom: 8, containLabel: true },
    tooltip: { trigger: "item", formatter: (q: any) => { const s = p.shares[q.dataIndex]; return `${esc(p.conditions[q.dataIndex])}: ${pct(s[0])} [${pct(s[1])}; ${pct(s[2])}]`; } },
    xAxis: { type: "category", data: p.conditions, ...axis },
    yAxis: { type: "value", min: 0, max: 1, name: t("plots.cochran.share").replace("{level}", p.success), ...axis,
      nameTextStyle: { color: chart.axis, align: "left" }, axisLabel: { color: chart.axis, formatter: (v: number) => pct(v) }, splitLine: { lineStyle: { color: chart.grid } } },
    series: [
      { type: "custom", z: 2, renderItem: whisker, data: p.shares.map((s, i) => [i, s[1], s[2]]), encode: { x: 0, y: [1, 2] } },
      { type: "scatter", z: 3, symbolSize: 11, itemStyle: { color }, data: p.shares.map((s) => s[0]),
        label: { show: true, position: "right", distance: 10, color: c.text, fontWeight: 600, formatter: (q: any) => p.letters[q.dataIndex] ?? "" } },
    ],
  };
}

function answersOption(p: Cochran, t: T): echarts.EChartsCoreOption {
  const { color } = seriesStyle(0);
  const total = (row: number[]) => row.reduce((a, b) => a + b, 0);
  const order = p.values.map((_, i) => i).sort((a, b) => total(p.values[b]) - total(p.values[a]) || p.values[b].join("").localeCompare(p.values[a].join("")));
  const cells = (yes: number) => order.flatMap((i, row) => p.values[i].map((v, j) => [j, row, v])).filter((q) => q[2] === yes);
  const series = (name: string, yes: number, fill: string) => ({ name, type: "heatmap", data: cells(yes),
    itemStyle: { color: fill, borderColor: c.panel, borderWidth: p.objects.length > 60 ? 0 : 1 } });
  const named = order.length <= 40;
  const labels = named ? Math.min(80, 7 * Math.max(...p.objects.map((o) => o.length))) : 0; // ширина меток, px
  return {
    animation: false,
    legend: { top: 0, textStyle: { color: chart.axis } },
    grid: { left: 24, right: 16, top: 32, bottom: 8, containLabel: true },
    tooltip: { trigger: "item", formatter: (q: any) => `${esc(p.objects[order[q.value[1]]])}, ${esc(p.conditions[q.value[0]])}: ${esc(q.seriesName)}` },
    xAxis: { type: "category", data: p.conditions, ...axis },
    yAxis: { type: "category", inverse: true, data: order.map((i) => p.objects[i]), name: t("plots.cochran.objects"), nameLocation: "middle", nameRotate: 90, nameGap: labels + 14, ...axis,
      axisLabel: { show: named, color: chart.axis, hideOverlap: true, width: 80, overflow: "truncate" } },
    series: [series(t("plots.cochran.yes"), 1, color), series(t("plots.cochran.no"), 0, chart.grid)],
  };
}

export function cochranItems(p: Cochran, t: T) {
  return [
    { key: "cochran_shares", title: t("plots.cochran_shares"), option: sharesOption(p, t), height: 320 },
    { key: "cochran_answers", title: t("plots.cochran_answers"), option: answersOption(p, t), height: Math.min(560, Math.max(200, 14 * p.objects.length + 70)) },
  ];
}

/** Сводка для диктора. */
export function cochranSummary(key: string, p: Cochran, t: T): string {
  if (key === "cochran_answers") return `${t("plots.cochran.objects")}: ${p.objects.length}, ${p.conditions.join(", ")}`;
  return p.conditions.map((name, i) => `${name}: ${pct(p.shares[i][0])} ${p.letters[i]}`.trim()).join("; ");
}
