/** ICC (core/stats/icc.py): измерения по объектам и отклонения наблюдателей от среднего объекта. */
import type * as echarts from "echarts/core";
import { escapeHtml as esc } from "./escape";
import type { PlotBundle } from "./pyodide/bridge";
import { chart, seriesStyle } from "./styles";

type T = (key: string) => string;
export type Icc = NonNullable<PlotBundle["icc"]>;

const SHAPES = ["circle", "triangle", "rect", "diamond", "pin", "roundRect"]; // прибор узнаётся и без цвета
const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
const short = (v: number) => String(Number(v.toPrecision(4)));
const signed = (v: number) => `${v > 0 ? "+" : ""}${Number(v.toPrecision(3))}`.replace("-", "−");
const axis = { axisLabel: { color: chart.axis, hideOverlap: true }, nameTextStyle: { color: chart.axis },
  axisLine: { lineStyle: { color: chart.axisLine } }, splitLine: { lineStyle: { color: chart.grid } } };

function objectsOption(p: Icc, t: T): echarts.EChartsCoreOption {
  const rows = p.values.map((v, i) => ({ name: p.objects[i], v, mean: mean(v) })).sort((a, b) => a.mean - b.mean);
  return {
    animation: false,
    legend: { type: "scroll", top: 0, textStyle: { color: chart.axis } },
    grid: { left: 16, right: 16, top: 36, bottom: 44, containLabel: true },
    tooltip: { trigger: "axis", valueFormatter: (v: any) => (v == null ? "—" : short(Number(v))) },
    xAxis: { type: "category", data: rows.map((r) => r.name), name: t("plots.icc.object"), nameLocation: "middle", nameGap: 28,
      ...axis, axisTick: { show: false }, axisLine: { onZero: false, lineStyle: { color: chart.axisLine } } },
    yAxis: { type: "value", scale: true, ...axis },
    series: [
      ...p.raters.map((name, j) => {
        const { color } = seriesStyle(j);
        return { name, type: "scatter", z: 3, data: rows.map((r) => r.v[j]), symbol: SHAPES[j % SHAPES.length], symbolSize: 9, itemStyle: { color, opacity: 0.85 } };
      }),
      { name: t("plots.icc.mean"), type: "line", z: 2, showSymbol: false, data: rows.map((r) => r.mean),
        itemStyle: { color: chart.axisLine }, lineStyle: { color: chart.axisLine, width: 1.5 } },
    ],
  };
}

/** Отклонения измерений наблюдателя j от среднего своего объекта. */
const deviations = (p: Icc, j: number) => p.values.map((v) => v[j] - mean(v));

function shiftOption(p: Icc, t: T): echarts.EChartsCoreOption {
  const spread = (i: number) => 0.18 * (((i * 7) % 11) / 5 - 1); // разнос точек в столбике без случайности
  return {
    animation: false,
    grid: { left: 16, right: 16, top: 34, bottom: 8, containLabel: true },
    tooltip: { trigger: "item", formatter: (q: any) => `${esc(q.seriesName)}: ${short(q.value[1])}` },
    // первая ось — подписи под столбиками, вторая, невидимая, — места точек внутри них
    xAxis: [
      { type: "category", position: "bottom", data: p.raters.map((name, j) => `${name}\n${signed(mean(deviations(p, j)))}`), ...axis,
        splitLine: { show: false }, axisTick: { show: false }, axisLine: { onZero: false, lineStyle: { color: chart.axisLine } } },
      { type: "value", show: false, min: -0.5, max: p.raters.length - 0.5 },
    ],
    yAxis: { type: "value", name: t("plots.icc.dev"), nameTextStyle: { color: chart.axis, align: "left" }, axisLabel: axis.axisLabel,
      splitLine: axis.splitLine, axisLine: { show: false, onZero: false }, axisTick: { show: false } },
    series: p.raters.flatMap((name, j) => {
      const { color } = seriesStyle(j);
      const d = deviations(p, j);
      const zero = { silent: true, symbol: "none", label: { show: false }, lineStyle: { color: chart.ref, type: "solid", width: 1 }, data: [{ yAxis: 0 }] };
      return [
        { name, type: "scatter", xAxisIndex: 1, data: d.map((v, i) => [j + spread(i), v]), symbol: SHAPES[j % SHAPES.length], symbolSize: 7,
          itemStyle: { color, opacity: 0.6 }, ...(j === 0 ? { markLine: zero } : {}) },
        { name, type: "line", xAxisIndex: 1, z: 4, showSymbol: false, data: [[j - 0.3, mean(d)], [j + 0.3, mean(d)]],
          lineStyle: { color, width: 3 }, itemStyle: { color } },
      ];
    }),
  };
}

export function iccItems(p: Icc, t: T) {
  return [
    { key: "icc_objects", title: t("plots.icc_objects"), option: objectsOption(p, t), height: 340 },
    ...(p.known ? [{ key: "icc_shift", title: t("plots.icc_shift"), option: shiftOption(p, t), height: 300 }] : []),
  ];
}

/** Сводка для диктора. */
export function iccSummary(key: string, p: Icc, t: T): string {
  if (key === "icc_shift") return p.raters.map((name, j) => `${name}: ${short(mean(deviations(p, j)))}`).join("; ");
  const means = p.values.map(mean);
  return `${t("plots.icc.mean")}: n = ${means.length}, ${short(Math.min(...means))} – ${short(Math.max(...means))}`;
}
