/**
 * Обёртка ECharts и построение опций под статистические графики.
 *
 * Импортируем только нужные модули ECharts (не весь пакет) — это держит
 * бандл в разумных пределах. Каждая функция строит опции для своего типа
 * графика из данных, подготовленных ядром.
 */

import * as echarts from "echarts/core";
import {
  BarChart,
  BoxplotChart,
  CustomChart,
  HeatmapChart,
  LineChart,
  ScatterChart,
} from "echarts/charts";
import {
  GridComponent,
  LegendComponent,
  MarkAreaComponent, MarkLineComponent,
  TitleComponent,
  TooltipComponent,
  VisualMapComponent,
} from "echarts/components";
import { LabelLayout } from "echarts/features";
import { CanvasRenderer, SVGRenderer } from "echarts/renderers";
import { useEffect, useRef, useState } from "react";
import { escapeHtml as esc } from "./escape";
import { useT } from "./i18n";
import { groupDigits } from "./numberText";
import { ammiItems, ammiSummary, ggeItems, ggeSummary, stabilityItems, stabilitySummary } from "./ggeCharts";
import { pathItems, pathSummary } from "./pathCharts";
import { blandItems, blandSummary } from "./blandCharts";
import { cochranItems, cochranSummary } from "./cochranCharts";
import { kendallItems, kendallSummary } from "./kendallCharts";
import { partialItems, partialNote, partialSummary } from "./partialCharts";
import { iccItems, iccSummary } from "./iccCharts";
import { raterItems, raterSummary } from "./kappaCharts";
import { serialItems, serialSummary } from "./serialCharts";
import { cdfItems, cdfSummary, censoredItems, censoredSummary } from "./censoredCharts";
import { survivalItems, survivalSummary } from "./survivalCharts";
import { clusterItems, clusterSummary, ldaItems, ldaSummary, pcaItems, pcaSummary } from "./pcaCharts";
import type { PlotBundle } from "./pyodide/bridge";
import { c, chart, groupColor, seriesStyle } from "./styles";
import { downloadBlob } from "./download";
import { OverviewPlots } from "./overviewCharts";

echarts.use([
  BarChart,
  BoxplotChart,
  ScatterChart,
  LineChart,
  CustomChart,
  HeatmapChart,
  GridComponent,
  VisualMapComponent,
  TooltipComponent,
  LegendComponent,
  TitleComponent,
  MarkAreaComponent, MarkLineComponent,
  LabelLayout,
  CanvasRenderer, SVGRenderer,
]);

/** Общие правила чисел: ECharts по умолчанию пишет «2,015» и у года, и в подсказках. */
const digits = (v: unknown) => (typeof v === "number" ? groupDigits(v) : String(v));
const THEME = {
  valueAxis: { axisLabel: { formatter: digits } },
  tooltip: { valueFormatter: (v: unknown) => (Array.isArray(v) ? v.map(digits).join(", ") : digits(v)) },
};

const BASE_GRID = { left: 48, right: 20, top: 40, bottom: 40 };
const AXIS_STYLE = {
  axisLine: { lineStyle: { color: chart.axisLine } },
  axisLabel: { color: chart.axis },
  // Имя оси по умолчанию берёт цвет линии оси (1.27:1 на белом) — задаём явно (аудит 04-06).
  nameTextStyle: { color: chart.axis },
  splitLine: { lineStyle: { color: chart.grid } },
};

/** Один график ECharts. Пересоздаёт опции при смене данных. */
/** PNG вдвое крупнее экрана, на белом фоне (аудит 05-07). */
const PNG_SCALE = 2;
/** Ширина выгрузки, px: при PNG_SCALE = 2 — 2000 px, полоса журнала 170 мм при 300 dpi. */
const EXPORT_WIDTH = 1000;
const EXPORT_TITLE = 30;  // место под заголовок над графиком, px

/** Больше точек — рисуем на canvas: в SVG каждая точка — узел страницы, 20 000 строк вешали её на секунды. */
const SVG_POINTS = 3000;

/** Число точек во всех сериях графика. */
function pointCount(option: echarts.EChartsCoreOption): number {
  const series = [(option as { series?: unknown }).series ?? []].flat() as { data?: unknown[] }[];
  return series.reduce((n, s) => n + (Array.isArray(s.data) ? s.data.length : 0), 0);
}

/** Большие графики рисуются по одному, а между ними страница успевает ответить на прокрутку и щелчки. */
const drawQueue: (() => void)[] = [];
function drawNext(): void {
  drawQueue.shift()?.();
  if (drawQueue.length) setTimeout(drawNext);
}

/** Поставить рисование в очередь; возвращает отмену. */
function enqueueDraw(draw: () => void): () => void {
  let live = true;
  drawQueue.push(() => { if (live) draw(); });
  if (drawQueue.length === 1) setTimeout(drawNext);
  return () => { live = false; };
}

/** Сдвинуть сетку вниз под заголовок (число px у top или нет top). */
function shiftGrid(grid: unknown): unknown {
  const one = (g: Record<string, unknown>) => ({ ...g,
    top: typeof g.top === "number" ? g.top + EXPORT_TITLE : g.top ?? 60 + EXPORT_TITLE });
  if (Array.isArray(grid)) return grid.map(one);
  return grid && typeof grid === "object" ? one(grid as Record<string, unknown>) : { top: 60 + EXPORT_TITLE };
}

/**
 * Опция для публикации: фиксированная ширина (не зависит от экрана — с
 * телефона тоже 2000 px), белый фон, без анимации, заголовок в самом файле,
 * шрифт без засечек 12 px. Легенда сдвигается вместе с сеткой.
 */
export function exportOption(option: echarts.EChartsCoreOption, title?: string): echarts.EChartsCoreOption {
  const o = option as Record<string, unknown>;
  const legend = o.legend as Record<string, unknown> | undefined;
  return {
    ...o,
    animation: false,
    backgroundColor: c.panel,
    textStyle: { fontFamily: "Arial, Helvetica, sans-serif", fontSize: 12 },
    ...(title ? {
      title: { text: title, left: 8, top: 6, textStyle: { fontSize: 15, fontWeight: 600, color: c.text } },
      grid: shiftGrid(o.grid),
      ...(legend ? { legend: { ...legend, top: (typeof legend.top === "number" ? legend.top : 8) + EXPORT_TITLE } } : {}),
    } : {}),
  };
}

/** SVG графика в размере выгрузки: отдельный невидимый экземпляр ECharts. */
function renderForExport(option: echarts.EChartsCoreOption, height: number, title?: string): string {
  const host = document.createElement("div");
  const h = height + (title ? EXPORT_TITLE : 0);
  host.style.cssText = `position:fixed;left:-20000px;top:0;width:${EXPORT_WIDTH}px;height:${h}px`;
  document.body.appendChild(host);
  const chart = echarts.init(host, THEME, { renderer: "svg", width: EXPORT_WIDTH, height: h });
  try {
    chart.setOption(exportOption(option, title), true);
    return chart.renderToSVGString();
  } finally {
    chart.dispose();
    host.remove();
  }
}

/** SVG-строка графика → PNG через canvas; всё в браузере, без сети. */
function svgToPng(svg: string, width: number, height: number, filename: string): void {
  const url = URL.createObjectURL(new Blob([svg], { type: "image/svg+xml;charset=utf-8" }));
  const img = new Image();
  img.onload = () => {
    const canvas = document.createElement("canvas");
    canvas.width = Math.round(width * PNG_SCALE);
    canvas.height = Math.round(height * PNG_SCALE);
    const ctx = canvas.getContext("2d");
    URL.revokeObjectURL(url);
    if (!ctx) return;
    ctx.fillStyle = c.panel;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    canvas.toBlob((blob) => blob && downloadBlob(blob, filename), "image/png");
  };
  img.src = url;
}

export function Chart({
  option,
  height = 300,
  label,
  title,
  fileName,
  onPick,
}: {
  option: echarts.EChartsCoreOption;
  height?: number;
  /** Текстовая альтернатива для диктора (аудит 04-04). */
  label?: string;
  /** Заголовок для подписей кнопок выгрузки. */
  title?: string;
  /** Имя файла без расширения; нет — кнопок PNG/SVG нет. */
  fileName?: string;
  /** Щелчок по точке: значение точки (для связанной подсветки строки). */
  onPick?: (value: unknown) => void;
}) {
  const t = useT();
  const ref = useRef<HTMLDivElement>(null);
  const instance = useRef<echarts.ECharts | null>(null);
  const pick = useRef(onPick);
  pick.current = onPick;
  const save = (kind: "png" | "svg") => {
    if (!fileName) return;
    const svg = renderForExport(option, height, title);
    const h = height + (title ? EXPORT_TITLE : 0);
    if (kind === "svg") downloadBlob(new Blob([svg], { type: "image/svg+xml" }), `${fileName}.svg`);
    else svgToPng(svg, EXPORT_WIDTH, h, `${fileName}.png`);
  };

  const large = pointCount(option) > SVG_POINTS;

  useEffect(() => {
    const host = ref.current;
    if (!host) return;
    const chart = echarts.init(host, THEME, { renderer: large ? "canvas" : "svg" });
    instance.current = chart;
    chart.on("click", (p: any) => pick.current?.(p.value ?? p.data?.value));
    // Наблюдатель срабатывает и сразу после подключения: тот же размер — второй раз не рисуем.
    const onResize = () => {
      if (chart.getWidth() !== host.clientWidth || chart.getHeight() !== host.clientHeight) chart.resize();
    };
    window.addEventListener("resize", onResize);
    // Контейнер меняет размер и без окна: другая высота графика на том же месте (тепловая карта
    // ↔ матрица рассеяния), раскрытая панель. Без resize ECharts рисует в старом размере.
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(onResize);
    observer?.observe(host);
    return () => {
      window.removeEventListener("resize", onResize);
      observer?.disconnect();
      chart.dispose();
    };
  }, [large]);

  useEffect(() => {
    const chart = instance.current;
    if (!chart) return;
    const draw = () => {
      if (chart.isDisposed()) return;
      chart.resize();  // новая высота уже в DOM: сначала размер, потом разметка новой опции
      chart.setOption(large ? { ...option, animation: false, progressive: 0 } : option, true);
    };
    if (large) return enqueueDraw(draw);
    draw();
  }, [option, height, large]);

  const btn = { border: "none", background: "transparent", color: c.accent, cursor: "pointer",
    padding: "0.2rem 0.6rem 0.2rem 0", minHeight: 24, fontSize: "0.82rem" };
  return (
    <>
      {/* Для диктора график — одна картинка с подписью: заголовок и сводка. */}
      <div role={label ? "img" : undefined} aria-label={label}>
        <div ref={ref} style={{ width: "100%", height }} />
      </div>
      {fileName && (
        <div>
          {(["png", "svg"] as const).map((kind) => (
            <button key={kind} style={btn} onClick={() => save(kind)}
              aria-label={t("plots.save").replace("{title}", title ?? "").replace("{fmt}", kind.toUpperCase())}>
              {kind.toUpperCase()}
            </button>
          ))}
        </div>
      )}
    </>
  );
}

/* ------------------------- Построители опций ------------------------- */

type T = (key: string) => string;
type Option = echarts.EChartsCoreOption;
/** Подписи осей: имя колонки из формы, иначе запасная подпись. */
type AxisNames = NonNullable<PlotBundle["axis_names"]>;

/** Цвет группы по её имени — один на весь результат (аудит 04-07). */
type ColorOf = (label: string, index: number, count: number) => string;

/**
 * Порядок групп берётся из первого графика, где они стоят по оси (боксплот,
 * средние); остальные графики красят ту же группу тем же цветом.
 */
function groupPalette(bundle: PlotBundle): { colorOf: ColorOf; order: string[] } {
  const order = bundle.boxplot?.labels ?? bundle.bar_means?.labels
    ?? (bundle.means_ci && !bundle.means_ci.numeric ? bundle.means_ci.items.map((it) => it.label) : undefined)
    ?? bundle.group_curves?.curves.map((cv) => cv.name) ?? [];
  const colorOf: ColorOf = (label, index, count) => {
    const i = order.indexOf(label);
    return i >= 0 ? groupColor(i, order.length) : groupColor(index, count);
  };
  return { colorOf, order };
}

/** Заливка фигуры группы — тот же цвет, прозрачность 18 %; контур сплошной. */
const fill = (hex: string) => `${hex}2e`;

/**
 * Планка погрешности custom-серии: value = [позиция, низ, верх].
 * vertical — вдоль оси y (средние), иначе вдоль x (forest разностей).
 */
function whisker(api: any, vertical: boolean) {
  const [pos, lo, hi] = [api.value(0), api.value(1), api.value(2)];
  const a = api.coord(vertical ? [pos, lo] : [lo, pos]);
  const b = api.coord(vertical ? [pos, hi] : [hi, pos]);
  const w = 6;
  const cap = (p: number[]) => (vertical
    ? { x1: p[0] - w, y1: p[1], x2: p[0] + w, y2: p[1] }
    : { x1: p[0], y1: p[1] - w, x2: p[0], y2: p[1] + w });
  const style = { stroke: c.text, lineWidth: 1.5 };
  return {
    type: "group",
    children: [
      { type: "line", shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style },
      { type: "line", shape: cap(a), style },
      { type: "line", shape: cap(b), style },
    ],
  };
}

function histogramOption(h: NonNullable<PlotBundle["histogram"]>, t: T, names: AxisNames = {}): Option {
  const bars = h.bin_centers.map((x, i) => [x, h.counts[i]]);
  const series: Record<string, unknown>[] = [
    { type: "bar", data: bars, barWidth: "99%", itemStyle: { color: c.accent, opacity: 0.75 },
      name: t("axis.frequency") },
  ];
  if (h.normal_curve) {
    series.push({
      type: "line", data: h.normal_curve.x.map((x, i) => [x, h.normal_curve!.y[i]]),
      smooth: true, symbol: "none", lineStyle: { color: chart.fit, width: 2 }, itemStyle: { color: chart.fit }, name: t("axis.normal"),
    });
  }
  return {
    grid: BASE_GRID,
    tooltip: { trigger: "axis" },
    legend: { top: 8, textStyle: { color: c.muted } },
    xAxis: { type: "value", scale: true, name: names.y ?? undefined, nameLocation: "middle",
      nameGap: 26, ...AXIS_STYLE },
    yAxis: { type: "value", name: t("axis.frequency"), ...AXIS_STYLE },
    series,
  };
}

/**
 * Скрытая числовая ось x поверх категориальной: категория i — значение i
 * (−0.5…n − 0.5 при boundaryGap). Категориальная ось округляет x точек,
 * а сдвиги полосы точек дробные.
 */
const stripAxis = (n: number) => ({ type: "value", min: -0.5, max: n - 0.5, show: false });
/** Ось y у левого края, а не в нуле скрытой оси x. */
const Y_EDGE = { axisLine: { ...AXIS_STYLE.axisLine, show: false, onZero: false }, axisTick: { show: false } };

/** Сами значения групп полосой точек; подсказка — строка Excel (Weissgerber et al. 2015). */
function stripSeries(points: number[][], labels: string[], colorOf: ColorOf, t: T,
  boxes?: number[][]) {
  const n = labels.length;
  // Точка за усами коробки — выброс: красная и крупнее, на своём месте в полосе.
  const out = (p: number[]) => {
    const box = boxes?.[Math.round(p[0])];
    return box !== undefined && (p[1] < box[0] || p[1] > box[4]);
  };
  return {
    type: "scatter", z: 3, xAxisIndex: 1,
    data: points.map((p) => ({ value: p, symbolSize: out(p) ? 7 : 5, itemStyle: out(p)
      ? { color: chart.outlier, opacity: 1 }
      : { color: colorOf(labels[Math.round(p[0])], Math.round(p[0]), n), opacity: 0.55 } })),
    tooltip: { formatter: (p: any) => `${esc(labels[Math.round(p.value[0])])}: ${fmt(p.value[1])}`
      + (p.value[2] ? `<br>${t("plot.row").replace("{row}", String(p.value[2]))}` : "") },
  };
}

/**
 * Estimation plot Гарднера–Альтмана (Ho et al. 2019): слева — значения двух
 * групп, справа — их разность с ДИ на собственной оси, ноль которой совпадает
 * с центром первой группы (средним; у Манна–Уитни — медианой). Разность видна
 * в единицах данных рядом с разбросом, а не отдельным числом P.
 */
function estimationOption(b: PlotBundle, t: T): Option | null {
  const box = b.boxplot;
  const d = b.differences;
  if (!box?.points || !box.means || !d || d.title !== "two" || d.items.length !== 1 || box.labels.length !== 2) {
    return null;
  }
  const it = d.items[0];
  const centers = d.center === "median" ? box.boxes.map((x) => x[2]) : box.means;
  const [c1] = centers;
  const ys = [...box.points.map((p) => p[1]), c1 + it.lower, c1 + it.upper];
  const { min, max } = bounds(ys);
  const { colorOf } = groupPalette(b);
  const tick = (i: number) => ({ type: "line", silent: true, xAxisIndex: 1, yAxisIndex: 0, symbol: "none",
    data: [[i - 0.3, centers[i]], [i + 0.3, centers[i]]], lineStyle: { color: c.text, width: 2.5 } });
  return {
    grid: [{ left: 48, right: "40%", top: 36, bottom: 44 }, { left: "66%", right: 56, top: 36, bottom: 44 }],
    tooltip: { trigger: "item" },
    xAxis: [
      { type: "category", data: box.labels, gridIndex: 0, ...AXIS_STYLE },
      { ...stripAxis(2), gridIndex: 0 },
      { type: "category", data: [it.label], gridIndex: 1, ...AXIS_STYLE },
    ],
    yAxis: [
      { type: "value", gridIndex: 0, min, max, name: b.axis_names?.y ?? undefined, ...AXIS_STYLE, ...Y_EDGE },
      { type: "value", gridIndex: 1, min: min - c1, max: max - c1, position: "right",
        name: t(d.center === "median" ? "axis.shift" : "axis.difference"), ...AXIS_STYLE,
        axisLine: { show: true, lineStyle: { color: chart.axisLine } },
        // Ось сдвинута на центр первой группы: края дробные, подписи только у делений.
        axisLabel: { color: chart.axis, showMinLabel: false, showMaxLabel: false,
          formatter: (v: number) => String(Number(v.toPrecision(6))) } },
    ],
    series: [
      { ...stripSeries(box.points, box.labels, colorOf, t, box.boxes), xAxisIndex: 1, yAxisIndex: 0 },
      tick(0), tick(1),
      { type: "custom", xAxisIndex: 2, yAxisIndex: 1, z: 2, data: [[0, it.lower, it.upper]],
        renderItem: (_p: unknown, api: any) => whisker(api, true),
        tooltip: { formatter: () => `${esc(it.label)}: ${fmt(it.diff)} [${fmt(it.lower)}; ${fmt(it.upper)}]` } },
      { type: "scatter", xAxisIndex: 2, yAxisIndex: 1, z: 3, symbolSize: 11, data: [[0, it.diff]],
        itemStyle: { color: c.text }, tooltip: { formatter: () => `${esc(it.label)}: ${fmt(it.diff)}` },
        markLine: { silent: true, symbol: "none", label: { show: false }, lineStyle: { color: chart.ref, type: "dashed" },
          data: [{ yAxis: 0 }, { yAxis: it.diff }] } },
    ],
  };
}

/**
 * Raincloud (Allen et al. 2019) для больших групп: справа от коробки —
 * половина ядерной плотности, ширина по максимуму группы.
 */
function cloudSeries(density: number[][][], colorOf: ColorOf, labels: string[]) {
  return {
    type: "custom", z: 0, silent: true, data: density.map((_, i) => [i]),
    renderItem: (_p: unknown, api: any) => {
      const i = api.value(0);
      const curve = density[i];
      if (!curve?.length) return null;
      const band = api.size([1, 0])[0];
      const half = Math.min(Math.max(band * 0.8 - 2, 7), 50) / 2;
      const x0 = api.coord([i, curve[0][0]])[0] + half + 3;
      const width = Math.max(0, Math.min(band / 2 - half - 6, 48));
      const pts = curve.map(([y, d]) => [x0 + d * width, api.coord([i, y])[1]]);
      const color = colorOf(labels[i], i, labels.length);
      return { type: "polygon", shape: { points: [[x0, pts[0][1]], ...pts, [x0, pts[pts.length - 1][1]]] },
        style: { fill: fill(color), stroke: color, lineWidth: 1 } };
    },
  };
}

/** Среднее на коробке — пунктир во всю ширину коробки (ширина как в макете ECharts). */
function meanTicks(means: number[], t: T) {
  return {
    type: "custom", z: 4, name: t("axis.mean"),
    data: means.map((m, i) => [i, m]),
    renderItem: (_p: unknown, api: any) => {
      const [x, y] = api.coord([api.value(0), api.value(1)]);
      const half = Math.min(Math.max(api.size([1, 0])[0] * 0.8 - 2, 7), 50) / 2;
      return { type: "line", shape: { x1: x - half, y1: y, x2: x + half, y2: y },
        style: { stroke: c.text, lineWidth: 1.5, lineDash: [4, 3] } };
    },
    tooltip: { formatter: (p: any) => `${t("axis.mean")}: ${fmt(p.value[1])}` },
  };
}

function boxplotOption(b: NonNullable<PlotBundle["boxplot"]>, t: T, colorOf: ColorOf,
  names: AxisNames = {}): Option {
  const n = b.labels.length;
  return {
    grid: BASE_GRID,
    tooltip: { trigger: "item" },
    xAxis: [{ type: "category", data: b.labels, ...AXIS_STYLE }, stripAxis(n)],
    yAxis: { type: "value", scale: true, name: names.y ?? undefined, ...AXIS_STYLE, ...Y_EDGE },
    series: [
      { type: "boxplot", data: b.boxes.map((box, i) => {
        const color = colorOf(b.labels[i], i, n);
        return { value: box, itemStyle: { color: fill(color), borderColor: color, borderWidth: 1.5 } };
      }) },
      ...(b.means ? [meanTicks(b.means, t)] : []),
      ...(b.density ? [cloudSeries(b.density, colorOf, b.labels)] : []),
      // С точками выбросы красные в самой полосе; без точек — отдельной серией.
      ...(b.points ? [stripSeries(b.points, b.labels, colorOf, t, b.boxes)]
        : [{ type: "scatter", z: 5, data: b.outliers, symbolSize: 6, itemStyle: { color: chart.outlier } }]),
    ],
  };
}

/**
 * Средние ± SE точками, а не столбцами (Witte 2.11, Fig. 14.5): столбец с
 * основанием не от нуля искажает пропорции, а от нуля — прячет различия.
 */
/** Буквы CLD над точками: [x, y, метка] → подпись над y. */
function letterSeries(at: (string | number)[][], letters: Record<string, string>) {
  return {
    type: "scatter", symbolSize: 0, silent: true, z: 3,
    data: at.map(([x, y, lab]) => ({ value: [x, y],
      label: { show: true, position: "top", distance: 4, color: c.text, fontWeight: 600,
        fontSize: 13, formatter: () => letters[String(lab)] ?? "" } })),
  };
}

/** Подпись лишней категории с планкой НСР: «НСР (α = 0.05)». */
const lsdLabel = (lsd: { alpha: number }, t: T) => t("plot.lsd").replace("{alpha}", String(lsd.alpha));

/**
 * Одна планка НСР (LSD) справа от средних, отдельной категорией: два средних,
 * разность которых больше планки, различаются на уровне α (Welham, стр. 140–141).
 * Центр — общее среднее, чтобы планку было удобно прикладывать к точкам.
 */
function lsdSeries(lsd: { value: number; alpha: number }, at: number, means: number[], t: T) {
  const mid = means.reduce((a, v) => a + v, 0) / means.length;
  return {
    type: "custom", z: 2, data: [[at, mid - lsd.value / 2, mid + lsd.value / 2]],
    renderItem: (_p: unknown, api: any) => whisker(api, true),
    tooltip: { formatter: () => `${lsdLabel(lsd, t)} = ${fmt(lsd.value)}` },
  };
}

function barMeansOption(b: NonNullable<PlotBundle["bar_means"]>, t: T, colorOf: ColorOf): Option {
  const lo = b.means.map((m, i) => m - b.errors[i]);
  const hi = b.means.map((m, i) => m + b.errors[i]);
  const n = b.labels.length;
  const tip = (p: any) => (p.dataIndex < n ? `${esc(b.labels[p.dataIndex])}: ${fmt(b.means[p.dataIndex])}`
    + ` ± ${fmt(b.errors[p.dataIndex])}` : "");
  const cats = b.lsd ? [...b.labels, lsdLabel(b.lsd, t)] : b.labels;
  const mid = b.means.reduce((a, v) => a + v, 0) / n;
  const lsdEnds = b.lsd ? [mid - b.lsd.value / 2, mid + b.lsd.value / 2] : [];
  const all = [...lo, ...hi, ...(b.points ?? []).map((p) => p[1])];
  const room = b.letters ? [Math.max(...all) + (Math.max(...all) - Math.min(...all)) * 0.08] : [];
  return {
    grid: BASE_GRID,
    tooltip: { trigger: "item", formatter: tip },
    xAxis: [{ type: "category", data: cats, ...AXIS_STYLE }, stripAxis(cats.length)],
    yAxis: { type: "value", name: t("axis.mean"), ...AXIS_STYLE, ...Y_EDGE,
      ...bounds([...all, ...lsdEnds, ...room]) },
    series: [
      ...(b.lsd ? [lsdSeries(b.lsd, n, b.means, t)] : []),
      // Значения — бледным роем под средними ± SE (как у боксплота).
      ...(b.points ? [{ ...stripSeries(b.points, b.labels, colorOf, t), z: 0 }] : []),
      { type: "custom", data: b.means.map((_, i) => [i, lo[i], hi[i]]),
        renderItem: (_p: unknown, api: any) => whisker(api, true), z: 1 },
      { type: "scatter", symbolSize: 10, z: 2, data: b.means.map((m, i) => ({
        value: [i, m], itemStyle: { color: colorOf(b.labels[i], i, b.labels.length) } })) },
      ...(b.letters ? [letterSeries(b.labels.map((lab, i) => [i, b.points
        ? Math.max(hi[i], ...b.points.filter((p) => Math.round(p[0]) === i).map((p) => p[1])) : hi[i], lab]),
        b.letters)] : []),
    ],
  };
}

function scatterOption(sc: NonNullable<PlotBundle["scatter"]>, names: AxisNames = {}): Option {
  return {
    grid: BASE_GRID,
    tooltip: { trigger: "item" },
    xAxis: { type: "value", scale: true, name: names.x_model ?? names.x ?? "x", nameLocation: "middle", nameGap: 26,
      ...AXIS_STYLE },
    yAxis: { type: "value", scale: true, name: names.y_model ?? names.y ?? "y", ...AXIS_STYLE },
    series: [
      { type: "scatter", data: sc.points, symbolSize: 7, itemStyle: { color: c.accent, opacity: 0.6 } },
      // Линия подгонки нейтральная: красный на графиках значит только «выброс».
      { type: "line", data: sc.line, symbol: "none", lineStyle: { color: chart.fit, width: 2 } },
      // Доверительная полоса кривой: две пунктирные границы.
      ...(sc.band ? [sc.band.lower, sc.band.upper] : []).map((data) => ({
        type: "line", data, symbol: "none", silent: true,
        lineStyle: { color: chart.ref, width: 1.5, type: "dashed" },
      })),
    ],
  };
}

function qqOption(qq: NonNullable<PlotBundle["qq"]>, t: T): Option {
  const xs = qq.theoretical_quantiles;
  const points = xs.map((x, i) => [x, qq.sample_quantiles[i]]);
  const lo = Math.min(...xs);
  const hi = Math.max(...xs);
  // Опорная линия по выборке (среднее + SD·z); без неё — прежняя y = x.
  const { intercept: a, slope: b } = qq.line ?? { intercept: 0, slope: 1 };
  const band = qq.band;
  const edge = (ys: number[]) => ({
    type: "line", data: xs.map((x, i) => [x, ys[i]]), symbol: "none", silent: true,
    lineStyle: { color: chart.ref, width: 1.2 },
  });
  return {
    grid: BASE_GRID,
    tooltip: { trigger: "item" },
    xAxis: { type: "value", scale: true, name: t("axis.theoretical"), ...AXIS_STYLE },
    yAxis: { type: "value", scale: true, name: t("axis.sample"), ...AXIS_STYLE },
    series: [
      ...(band ? [edge(band.lower), edge(band.upper)] : []),
      { type: "line", data: [[lo, a + b * lo], [hi, a + b * hi]], symbol: "none", silent: true,
        lineStyle: { color: chart.ref, type: "dashed" } },
      { type: "scatter", data: points, symbolSize: 6, z: 3,
        itemStyle: { color: c.accent, opacity: 0.7 } },
    ],
  };
}

/** «строка 17» второй строкой подсказки; нет номера — пусто. */
const rowLine = (row: unknown, t: T) =>
  (typeof row === "number" && row > 0 ? `<br>${t("plot.row").replace("{row}", String(row))}` : "");

/**
 * Остатки по порядку строк файла (index plot) и против предыдущего остатка
 * (lag plot): дрейф по времени или месту измерений и зависимость соседних
 * наблюдений. Только когда модель передала строки — иначе порядок неизвестен.
 */
function orderOptions(r: NonNullable<PlotBundle["residual_vs_fitted"]>, t: T): [Option, Option] | null {
  if (!r.rows || r.rows.length < 8) return null;
  const pts = r.rows.map((row, i) => [row, r.residuals[i]]).sort((a, b) => a[0] - b[0]);
  const lag = pts.slice(1).map(([row, y], i) => [pts[i][1], y, row]);
  const ref = { silent: true, symbol: "none", lineStyle: { color: chart.ref, type: "dashed" },
    label: { show: false } };
  const scatter = (data: number[][], fmtTip: (p: any) => string) => ({
    type: "scatter", data, symbolSize: 6, itemStyle: { color: c.accent, opacity: 0.6 },
    tooltip: { formatter: fmtTip },
  });
  const index: Option = {
    grid: BASE_GRID, tooltip: { trigger: "item" },
    xAxis: { type: "value", scale: true, name: t("axis.row"), ...AXIS_STYLE },
    yAxis: { type: "value", scale: true, name: t("axis.residuals"), ...AXIS_STYLE },
    series: [
      { ...scatter(pts, (p: any) => `${t("axis.residuals")} ${fmt(p.value[1])}${rowLine(p.value[0], t)}`),
        markLine: { ...ref, data: [{ yAxis: 0 }] } },
      { type: "line", data: pts, symbol: "none", silent: true,
        lineStyle: { color: chart.ref, width: 1, opacity: 0.5 } },
    ],
  };
  const previous: Option = {
    grid: BASE_GRID, tooltip: { trigger: "item" },
    xAxis: { type: "value", scale: true, name: t("axis.prev_residual"), ...AXIS_STYLE },
    yAxis: { type: "value", scale: true, name: t("axis.residuals"), ...AXIS_STYLE },
    series: [{ ...scatter(lag, (p: any) => `${fmt(p.value[0])} → ${fmt(p.value[1])}${rowLine(p.value[2], t)}`),
      markLine: { ...ref, data: [{ yAxis: 0 }, { xAxis: 0 }] } }],
  };
  return [index, previous];
}

/**
 * Карта остатков на поле (как desplot): клетка — делянка, цвет — остаток
 * (синий − / красный +), подпись — вариант. Пятно одного цвета — градиент
 * поля, который блоки не сняли.
 */
function fieldMapOption(f: NonNullable<PlotBundle["field_map"]>, t: T): Option {
  const lim = Math.max(2.5, ...f.cells.map((x) => Math.abs(x[2])));
  const small = f.cols.length > 10;
  return {
    grid: { left: 56, right: 72, top: 16, bottom: 44 },
    tooltip: { trigger: "item", formatter: (p: any) => `${esc(p.value[3])}<br>${esc(f.row_name)} ${esc(f.rows[p.value[1]])}, `
      + `${esc(f.col_name)} ${esc(f.cols[p.value[0]])}<br>${t("axis.residuals")} ${fmt(p.value[2])}${rowLine(p.value[4], t)}` },
    xAxis: { type: "category", data: f.cols, name: f.col_name, nameLocation: "middle", nameGap: 26,
      ...AXIS_STYLE, splitArea: { show: false } },
    yAxis: { type: "category", data: f.rows, name: f.row_name, inverse: true, ...AXIS_STYLE },
    visualMap: { min: -lim, max: lim, dimension: 2, calculable: false, orient: "vertical", right: 0,
      top: "middle", itemHeight: 120, text: [`+${fmt(lim)}`, `−${fmt(lim)}`],
      inRange: { color: [...chart.diverging] }, textStyle: { color: chart.axis } },
    series: [{ type: "heatmap", data: f.cells, itemStyle: { borderColor: c.panel, borderWidth: 2 },
      label: { show: !small, color: c.text, fontSize: 11,
        formatter: (p: any) => `${p.value[3]}\n${p.value[2] > 0 ? "+" : ""}${Number(p.value[2]).toFixed(1)}` } }],
  };
}

/**
 * Висячая ротограмма (Kleiber & Zeileis 2016): столбик √наблюдённой частоты
 * подвешен к кривой √ожидаемой; низ столбика ниже 0 — модель недооценивает
 * это значение, выше 0 — переоценивает.
 */
function rootogramOption(r: NonNullable<PlotBundle["rootogram"]>, t: T): Option {
  const top = r.expected.map(Math.sqrt);
  const bars = r.k.map((k, i) => [k, top[i] - Math.sqrt(r.observed[i]), top[i], r.observed[i], r.expected[i]]);
  return {
    grid: BASE_GRID,
    tooltip: { trigger: "item", formatter: (p: any) => (p.seriesIndex === 0
      ? `${t("axis.count")} ${p.value[0]}: ${t("axis.observed")} ${p.value[3]} · ${t("axis.expected")} ${fmt(p.value[4])}` : "") },
    xAxis: { type: "value", name: t("axis.count"), nameLocation: "middle", nameGap: 26,
      min: -0.5, max: r.k[r.k.length - 1] + 0.5, ...AXIS_STYLE,
      axisLabel: { color: chart.axis, formatter: (v: number) => (Number.isInteger(v) ? String(v) : "") } },
    yAxis: { type: "value", name: t("axis.sqrtFreq"), ...AXIS_STYLE,
      ...bounds([0, ...bars.map((b) => b[1]), ...top]) },
    series: [
      { type: "custom", data: bars, z: 1, renderItem: (_p: unknown, api: any) => {
        const a = api.coord([api.value(0) - 0.4, api.value(2)]);
        const b = api.coord([api.value(0) + 0.4, api.value(1)]);
        return { type: "rect", shape: { x: a[0], y: a[1], width: b[0] - a[0], height: b[1] - a[1] },
          style: { fill: c.accent, opacity: 0.55 } };
      } },
      { type: "line", data: r.k.map((k, i) => [k, top[i]]), symbol: "circle", symbolSize: 5, z: 2,
        silent: true, lineStyle: { color: chart.fit, width: 2 }, itemStyle: { color: chart.fit } },
      { type: "line", data: [[-0.5, 0], [r.k[r.k.length - 1] + 0.5, 0]], symbol: "none", silent: true,
        lineStyle: { color: chart.ref, type: "dashed" } },
    ],
  };
}

/**
 * Закон Тейлора (Taylor 1961): lg s² против lg ȳ по ячейкам. Наклон b — степень
 * функции дисперсии V(μ) = μ^b: пунктиры — b = 1 (счёты), 2 (гамма), 3 (обратное
 * гауссовское) через центр точек, сплошная — подогнанная прямая.
 */
function meanVarianceOption(mv: NonNullable<PlotBundle["mean_variance"]>, t: T): Option {
  const pts = mv.cells.map((r) => [Math.log10(r.mean), Math.log10(r.variance), r.cell, r.n]);
  const xs = pts.map((p) => p[0] as number);
  const ys = pts.map((p) => p[1] as number);
  const xb = bounds(xs);
  const [lo, hi] = [xb.min, xb.max];
  const cx = xs.reduce((a, b) => a + b, 0) / xs.length;
  const cy = ys.reduce((a, b) => a + b, 0) / ys.length;
  const fitLine = [lo, hi].map((x) => [x, mv.intercept + mv.slope * x]);
  // Ось — по точкам и подогнанной прямой; опорные наклоны обрезаются по ней (подпись — в сетке).
  const yb = bounds([...ys, ...fitLine.map((p) => p[1])]);
  const clip = (b: number) => {
    const xAt = (y: number) => cx + (y - cy) / b;
    const a = Math.max(lo, xAt(yb.min));
    const e = Math.min(hi, xAt(yb.max));
    return a < e ? [[a, cy + b * (a - cx)], [e, cy + b * (e - cx)]] : [];
  };
  const ref = (b: number) => ({ type: "line", data: clip(b), symbol: "none", silent: true,
    lineStyle: { color: chart.ref, type: "dashed", width: 1 },
    endLabel: { show: true, formatter: `b = ${b}`, color: chart.axis, fontSize: 11 } });
  return {
    grid: { ...BASE_GRID, right: 56 },
    tooltip: { trigger: "item", formatter: (p: any) => (p.seriesIndex === 0
      ? `${esc(String(p.value[2]))} (n = ${p.value[3]}): ȳ = ${fmt(10 ** p.value[0])} · s² = ${fmt(10 ** p.value[1])}`
      : "") },
    xAxis: { type: "value", name: t("axis.lgMean"), nameLocation: "middle", nameGap: 26,
      min: lo, max: hi, ...AXIS_STYLE },
    yAxis: { type: "value", name: t("axis.lgVariance"), ...AXIS_STYLE, min: yb.min, max: yb.max },
    series: [
      { type: "scatter", data: pts, symbolSize: 9, z: 3, itemStyle: { color: c.accent } },
      { type: "line", data: fitLine, symbol: "none", silent: true, z: 2,
        lineStyle: { color: chart.fit, width: 2 },
        endLabel: { show: true, formatter: `b̂ = ${fmt(mv.slope)}`, color: chart.fit, fontSize: 11 } },
      ref(1), ref(2), ref(3),
    ],
  };
}

/** Профиль правдоподобия по степени p Твиди: максимум p̂, граница χ²₁ и ДИ. */
function tweedieProfileOption(tp: NonNullable<PlotBundle["tweedie_profile"]>, t: T): Option {
  const data = tp.points.map((r) => [r.var_power, r.loglik]);
  const lines: any[] = [{ xAxis: tp.p_hat, lineStyle: { color: chart.fit, type: "solid" } },
    { yAxis: tp.cut, lineStyle: { color: chart.ref, type: "dashed" } }];
  tp.ci.forEach((v) => { if (v !== null) lines.push({ xAxis: v, lineStyle: { color: chart.ref, type: "dotted" } }); });
  return {
    grid: BASE_GRID,
    tooltip: { trigger: "axis", formatter: (ps: any) => {
      const p = ps[0];
      return p ? `p = ${fmt(p.value[0])} · log L = ${fmt(p.value[1])}` : "";
    } },
    xAxis: { type: "value", name: t("axis.tweedieP"), nameLocation: "middle", nameGap: 26,
      min: 1, max: 2, ...AXIS_STYLE },
    yAxis: { type: "value", name: t("axis.logLik"), scale: true, ...AXIS_STYLE },
    series: [{ type: "line", data, symbol: "circle", symbolSize: 5, itemStyle: { color: c.accent },
      lineStyle: { color: c.accent, width: 2 },
      markLine: { silent: true, symbol: "none", label: { show: false }, data: lines } }],
  };
}

/** Доля нулей по ячейкам: наблюдаемая и средняя P(Y = 0) по модели Твиди. */
function zeroShareOption(z: NonNullable<PlotBundle["zero_share"]>, t: T): Option {
  const cells = z.cells.map((r) => r.cell);
  const bar = (name: string, values: number[], color: string) => ({ type: "bar", name,
    data: values, barMaxWidth: 26, itemStyle: { color } });
  return {
    grid: { ...BASE_GRID, top: 48 },
    legend: { top: 8, textStyle: { color: c.muted } },
    tooltip: { trigger: "axis", valueFormatter: (v: number) => fmt(v) },
    xAxis: { type: "category", data: cells, ...AXIS_STYLE },
    yAxis: { type: "value", name: t("axis.zeroShare"), ...AXIS_STYLE,
      ...bounds([0, ...z.cells.flatMap((r) => [r.observed, r.expected])]) },
    series: [bar(t("axis.observed"), z.cells.map((r) => r.observed), c.accent),
      bar(t("axis.modelExpected"), z.cells.map((r) => r.expected), chart.ref)],
  };
}

/** Остатки по интервалам предсказанной доли (Gelman & Hill 2007) с границами ±2 SE. */
function binnedOption(b: NonNullable<PlotBundle["binned"]>, t: T): Option {
  const edge = (sign: number) => ({ type: "line", data: b.bins.map((x) => [x[0], sign * x[2]]),
    symbol: "none", silent: true, lineStyle: { color: chart.ref, width: 1.2 } });
  return {
    grid: BASE_GRID,
    tooltip: { trigger: "item", formatter: (p: any) => (p.seriesIndex === 2
      ? `${t("axis.fittedShare")} ${fmt(p.value[0])} · ${t("axis.residuals")} ${fmt(p.value[1])}`
        + ` (±${fmt(p.value[2])}) · n = ${p.value[3]}` : "") },
    xAxis: { type: "value", name: t("axis.fittedShare"), nameLocation: "middle", nameGap: 26,
      scale: true, ...AXIS_STYLE },
    yAxis: { type: "value", name: t("axis.residuals"), ...AXIS_STYLE,
      ...bounds(b.bins.flatMap((x) => [x[1], x[2], -x[2]])) },
    series: [edge(1), edge(-1),
      { type: "scatter", data: b.bins, symbolSize: 8, z: 3, itemStyle: { color: c.accent },
        markLine: { silent: true, symbol: "none", label: { show: false },
          lineStyle: { color: chart.ref, type: "dashed" }, data: [{ yAxis: 0 }] } }],
  };
}

/**
 * SuperPlot (Lord et al. 2020): мелкие точки — измерения, крупные — средние
 * экспериментальных единиц, цвет — повторность; планка — среднее варианта ± SE
 * по единицам (то же n, что в анализе).
 */
function superplotOption(sp: NonNullable<PlotBundle["superplot"]>, t: T): Option {
  const n = sp.labels.length;
  const colorOf = (k: number) => (sp.reps.length && sp.reps.length <= chart.categorical.length
    ? chart.categorical[k] : c.accent);
  const ys = [...sp.points.map((p) => p[1]), ...sp.means.flatMap((m) => [m[1] - m[2], m[1] + m[2]])];
  const byRep = (sp.reps.length ? sp.reps : [""]).map((name, k) => ({ name, k }));
  return {
    grid: { ...BASE_GRID, top: sp.reps.length ? 56 : 40 },
    tooltip: { trigger: "item" },
    legend: sp.reps.length && sp.reps.length <= chart.categorical.length
      ? { top: 8, data: sp.reps, textStyle: { color: c.muted } } : undefined,
    xAxis: [{ type: "category", data: sp.labels, ...AXIS_STYLE }, stripAxis(n)],
    yAxis: { type: "value", ...AXIS_STYLE, ...Y_EDGE, ...bounds(ys) },
    series: [
      ...byRep.flatMap(({ name, k }) => [
        { type: "scatter", xAxisIndex: 1, z: 1, symbolSize: 4, name: name || undefined,
          data: sp.points.filter((p) => p[2] === k),
          itemStyle: { color: colorOf(k), opacity: 0.35 },
          tooltip: { formatter: (p: any) => `${fmt(p.value[1])}${rowLine(p.value[3], t)}` } },
        { type: "scatter", xAxisIndex: 1, z: 3, symbolSize: 11, name: name || undefined,
          data: sp.units.filter((u) => u[2] === k),
          itemStyle: { color: colorOf(k), borderColor: c.panel, borderWidth: 1.5 },
          tooltip: { formatter: (p: any) => `${esc(p.value[3])}: ${t("plots.unitMean")} ${fmt(p.value[1])}` } },
      ]),
      { type: "custom", xAxisIndex: 1, z: 4, data: sp.means.map((m) => [m[0], m[1] - m[2], m[1] + m[2], m[1], m[3]]),
        renderItem: (_p: unknown, api: any) => {
          const w = whisker(api, true);
          const [x, y] = api.coord([api.value(0), api.value(3)]);
          const half = api.size([0.32, 0])[0];
          return { type: "group", children: [...w.children,
            { type: "line", shape: { x1: x - half, y1: y, x2: x + half, y2: y }, style: { stroke: c.text, lineWidth: 2.5 } }] };
        },
        tooltip: { formatter: (p: any) => `${esc(sp.labels[p.value[0]])}: ${fmt(p.value[3])} ± ${fmt((p.value[2] - p.value[1]) / 2)} (n = ${p.value[4]})` } },
    ],
  };
}

/** Caterpillar: оценки уровней случайного члена по возрастанию с ± 1.96 SE. */
function caterpillarOption(cat: NonNullable<PlotBundle["caterpillar"]>[number], t: T): Option {
  const labels = cat.items.map((it) => it[0]);
  return {
    grid: { ...BASE_GRID, left: Math.min(140, 16 + 7 * Math.max(...labels.map((l) => l.length))) },
    tooltip: { trigger: "item", formatter: (p: any) => {
      const it = cat.items[p.dataIndex];
      return it ? `${esc(it[0])}: ${fmt(it[1])} [${fmt(it[2])}; ${fmt(it[3])}]` : "";
    } },
    xAxis: { type: "value", name: t("axis.randomEffect"), nameLocation: "middle", nameGap: 26,
      ...AXIS_STYLE, ...bounds(cat.items.flatMap((it) => [it[2], it[3]])) },
    yAxis: { type: "category", data: labels, ...AXIS_STYLE },
    series: [
      { type: "custom", data: cat.items.map((it, i) => [i, it[2], it[3]]),
        renderItem: (_p: unknown, api: any) => whisker(api, false), z: 1 },
      { type: "scatter", data: cat.items.map((it, i) => [it[1], i]), symbolSize: 8, z: 2,
        itemStyle: { color: c.accent },
        markLine: { silent: true, symbol: "none", label: { show: false },
          lineStyle: { color: chart.ref, type: "dashed" }, data: [{ xAxis: 0 }] } },
    ],
  };
}

/** Частные остатки (component + residual): ê + b·x против x, прямая b·x и loess. */
function partialOption(pr: NonNullable<PlotBundle["partial_residuals"]>[number], t: T, yKey = "axis.partial",
  level = 0): Option {
  const xs = pr.points.map((p) => p[0]);
  const lo = Math.min(...xs);
  const hi = Math.max(...xs);
  return {
    grid: BASE_GRID,
    tooltip: { trigger: "item", formatter: (p: any) => (p.seriesIndex === 0
      ? `${esc(pr.name)} ${fmt(p.value[0])} · ${t(yKey)} ${fmt(p.value[1])}` : "") },
    xAxis: { type: "value", scale: true, name: pr.name, nameLocation: "middle", nameGap: 26, ...AXIS_STYLE },
    yAxis: { type: "value", scale: true, name: t(yKey), ...AXIS_STYLE },
    series: [
      { type: "scatter", data: pr.points, symbolSize: 5, itemStyle: { color: c.accent, opacity: 0.6 } },
      { type: "line", silent: true, symbol: "none", data: [[lo, level + pr.slope * lo], [hi, level + pr.slope * hi]],
        lineStyle: { color: chart.ref, type: "dashed", width: 1.5 } },
      ...(pr.smooth ? [{ type: "line", silent: true, symbol: "none", smooth: true, data: pr.smooth,
        lineStyle: { color: chart.fit, width: 2 } }] : []),
    ],
  };
}

/** VIF по переменным: линии 5 и 10 — ориентиры коллинеарности (Welham, стр. 362). */
function vifOption(v: NonNullable<PlotBundle["vif"]>): Option {
  const max = Math.ceil(Math.max(12, ...v.map((x) => x.vif * 1.1)) / 2) * 2;
  return {
    grid: { left: 12, right: 24, top: 20, bottom: 36, containLabel: true },
    tooltip: { trigger: "item", formatter: (p: any) => `${esc(v[p.dataIndex].name)}: VIF = ${fmt(v[p.dataIndex].vif)}` },
    xAxis: { type: "value", min: 0, max, name: "VIF", nameLocation: "middle", nameGap: 24, ...AXIS_STYLE },
    yAxis: { type: "category", data: v.map((x) => x.name), inverse: true, ...AXIS_STYLE },
    series: [{ type: "bar", data: v.map((x) => x.vif), barMaxWidth: 18, itemStyle: { color: c.accent },
      label: { show: true, position: "right", color: c.text, formatter: (p: any) => fmt(p.value) },
      markLine: { silent: true, symbol: "none", label: { show: false },
        lineStyle: { color: chart.ref, type: "dashed" }, data: [{ xAxis: 5 }, { xAxis: 10 }] } }],
  };
}

/** Проверка симуляцией: тонкие — плотности откликов из модели, толстая — данные. */
function predictiveOption(pc: NonNullable<PlotBundle["predictive"]>, t: T): Option {
  const line = (ys: number[]) => pc.grid.map((x, i) => [x, ys[i]]);
  return {
    grid: { ...BASE_GRID, top: 48 },
    tooltip: { show: false },
    legend: { top: 8, data: [t("plots.ppcData"), t("plots.ppcModel")], textStyle: { color: c.muted } },
    xAxis: { type: "value", scale: true, name: t("axis.response"), nameLocation: "middle", nameGap: 26, ...AXIS_STYLE },
    yAxis: { type: "value", min: 0, ...AXIS_STYLE, ...Y_EDGE },
    series: [
      ...pc.simulated.map((ys, i) => ({ type: "line", name: i === 0 ? t("plots.ppcModel") : undefined,
        data: line(ys), symbol: "none", silent: true, smooth: true,
        lineStyle: { color: chart.ref, width: 1, opacity: 0.35 }, itemStyle: { color: chart.ref } })),
      { type: "line", name: t("plots.ppcData"), data: line(pc.observed), symbol: "none", silent: true, smooth: true,
        z: 3, lineStyle: { color: c.accent, width: 3 }, itemStyle: { color: c.accent } },
    ],
  };
}

function residualOption(r: NonNullable<PlotBundle["residual_vs_fitted"]>, t: T): Option {
  // Третье значение точки — строка Excel (если модель её передала).
  const points = r.fitted.map((f, i) => (r.rows ? [f, r.residuals[i], r.rows[i]] : [f, r.residuals[i]]));
  const tip = (p: any) => `${t("axis.fitted")} ${fmt(p.value[0])} · ${t("axis.residuals")} ${fmt(p.value[1])}`
    + rowLine(p.value[2], t);
  const series: Record<string, unknown>[] = [{
    type: "scatter",
    data: points.filter((_, i) => i !== r.outlier),
    symbolSize: 6,
    tooltip: { formatter: tip },
    itemStyle: { color: c.accent, opacity: 0.6 },
    markLine: { silent: true, symbol: "none", label: { show: false },
      lineStyle: { color: chart.ref, type: "dashed" }, data: [{ yAxis: 0 }] },
  }];
  if (r.smooth) {
    // Loess: изгиб — признак пропущенного члена или неверной шкалы (как в plot.lm).
    series.push({ type: "line", name: t("plot.loess"), data: r.smooth, symbol: "none", silent: true,
      smooth: true, lineStyle: { color: chart.fit, width: 2 } });
  }
  if (r.outlier !== undefined && points[r.outlier]) {
    // Кандидат в выбросы: крупная красная точка с подписью — сначала проверить запись.
    series.push({
      type: "scatter", name: t("plot.outlier"), data: [points[r.outlier]], symbolSize: 12,
      itemStyle: { color: chart.outlier },
      label: { show: true, position: "right", color: chart.outlier, formatter: t("plot.outlier") },
      tooltip: { formatter: (p: any) => `${t("plot.outlierHint")}${rowLine(p.value[2], t)}` },
    });
  }
  return {
    grid: BASE_GRID,
    tooltip: { trigger: "item" },
    xAxis: { type: "value", scale: true, name: t("axis.fitted"), ...AXIS_STYLE },
    yAxis: { type: "value", scale: true, name: t("axis.residuals"), ...AXIS_STYLE },
    series,
  };
}

/**
 * Границы оси по концам планок: scale: true смотрит только на точки, и концы
 * ДИ (custom-серия) вылезали бы за сетку. 5 % запаса с каждой стороны.
 */
function bounds(values: number[]): { min: number; max: number } {
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const pad = (hi - lo || Math.abs(hi) || 1) * 0.05;
  // Округляем до «круглого» шага, иначе крайние подписи вида −290.289.
  // Шаг 1 / 2 / 5 × 10^k, как у делений ECharts: крайние подписи совпадают с сеткой.
  const raw = (hi - lo + 2 * pad) / 5 || 1;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((k) => k * mag).find((v) => v >= raw) ?? 10 * mag;
  // toPrecision убирает хвосты плавающей точки (1.4000000000000001).
  const round = (v: number) => Number(v.toPrecision(12));
  const min = round(Math.floor((lo - pad) / step) * step);
  // Неотрицательные данные (частоты, вероятности, рычаги) — ось не уходит ниже 0.
  return { min: lo >= 0 ? Math.max(0, min) : min, max: round(Math.ceil((hi + pad) / step) * step) };
}

const fmt = (v: number) =>
  (Math.abs(v) >= 100 ? v.toFixed(1) : String(Number(v.toPrecision(4))));

/** Средние с ДИ: точка и планка; у доз — числовая ось (гл. 8.4). */
/**
 * Средние по числовой оси (дозы, сроки): линия через средние и лента ДИ —
 * ось непрерывна, поэтому показывается ход отклика, а не набор отдельных усов.
 */
function numericMeanSeries(m: NonNullable<PlotBundle["means_ci"]>) {
  const items = [...m.items].sort((a, b) => a.x! - b.x!);
  const xs = items.map((it) => it.x!);
  return [
    ribbonSeries(xs, items.map((it) => it.lower), items.map((it) => it.upper)),
    { type: "line", z: 2, data: items.map((it) => [it.x!, it.mean]), symbolSize: 8,
      lineStyle: { color: c.accent, width: 2 }, itemStyle: { color: c.accent },
      tooltip: { formatter: (p: any) => {
        const it = items[p.dataIndex];
        return `${esc(it.label)}: ${fmt(it.mean)} [${fmt(it.lower)}; ${fmt(it.upper)}]`;
      } } },
  ];
}

/** Лента 95% ДИ вокруг линии (числовая ось: дозы, время) — одним многоугольником. */
function ribbonSeries(xs: number[], lower: number[], upper: number[], xAxisIndex = 0) {
  return {
    type: "custom", z: 0, silent: true, xAxisIndex, data: [[0]],
    renderItem: (_p: unknown, api: any) => {
      const top = xs.map((x, i) => api.coord([x, upper[i]]));
      const bottom = xs.map((x, i) => api.coord([x, lower[i]])).reverse();
      return { type: "polygon", shape: { points: [...top, ...bottom] },
        style: { fill: c.accent, opacity: 0.18 } };
    },
  };
}

/** «Среднее, ln(урожай)» — если числа на шкале анализа. */
const withScale = (name: string, scale?: string) => (scale ? `${name}, ${scale}` : name);

function meansCiOption(m: NonNullable<PlotBundle["means_ci"]>, t: T, colorOf: ColorOf): Option {
  const pos = (i: number) => (m.numeric ? m.items[i].x! : i);
  const tip = (i: number) => {
    const it = m.items[i];
    return it ? `${esc(it.label)}: ${fmt(it.mean)} [${fmt(it.lower)}; ${fmt(it.upper)}]` : "";
  };
  // НСР — только на категориальной оси (у доз своё место для планки не выделить).
  const lsd = m.numeric ? undefined : m.lsd;
  // Запас сверху под буквы: ~8 % размаха.
  const span = Math.max(...m.items.map((it) => it.upper)) - Math.min(...m.items.map((it) => it.lower));
  const headroom = m.letters ? [Math.max(...m.items.map((it) => it.upper)) + span * 0.08] : [];
  const means = m.items.map((it) => it.mean);
  const mid = means.reduce((a, v) => a + v, 0) / means.length;
  const labels = m.items.map((it) => it.label);
  return {
    grid: { ...BASE_GRID, bottom: m.numeric ? 40 : 60 },
    tooltip: { trigger: "item", formatter: (p: any) => tip(p.dataIndex) },
    xAxis: m.numeric
      ? { type: "value", scale: true, ...AXIS_STYLE }
      : { type: "category", data: lsd ? [...labels, lsdLabel(lsd, t)] : labels, ...AXIS_STYLE,
          axisLabel: { color: chart.axis, interval: 0, rotate: m.items.length > 6 ? 35 : 0 } },
    yAxis: { type: "value", name: withScale(t("axis.mean"), m.scale), ...AXIS_STYLE,
      ...bounds([...m.items.flatMap((it) => [it.lower, it.upper]),
        ...(lsd ? [mid - lsd.value / 2, mid + lsd.value / 2] : []), ...headroom]) },
    series: m.numeric ? numericMeanSeries(m) : [
      ...(lsd ? [lsdSeries(lsd, m.items.length, means, t)] : []),
      { type: "custom", data: m.items.map((it, i) => [pos(i), it.lower, it.upper]),
        renderItem: (_p: unknown, api: any) => whisker(api, true), z: 1 },
      // Буквы (CLD) над верхним концом интервала: общая буква — различие не доказано.
      ...(m.letters ? [letterSeries(m.items.map((it, i) => [pos(i), it.upper, it.label]), m.letters)] : []),
      // Дозы (числовая ось) — одна кривая, цвет акцента; группы — цветом группы.
      { type: "scatter", symbolSize: 10, z: 2, data: m.items.map((it, i) => ({
        value: [pos(i), it.mean],
        itemStyle: { color: m.numeric ? c.accent : colorOf(it.label, i, m.items.length) } })) },
    ],
  };
}

/** Взаимодействие: x — уровни A, линии — уровни B; ДИ — в подсказке. */
function interactionOption(g: NonNullable<PlotBundle["interaction"]>): Option {
  const tip = (p: any) => {
    const s = g.series[p.seriesIndex];
    const i = p.dataIndex;
    if (s.values[i] === null) return "";
    return `${esc(g.factor_a)}=${esc(g.levels_a[i])}, ${esc(g.factor_b)}=${esc(s.name)}: ${fmt(s.values[i]!)}`
      + ` [${fmt(s.lower[i]!)}; ${fmt(s.upper[i]!)}]`;
  };
  return {
    grid: { ...BASE_GRID, top: 56 },
    tooltip: { trigger: "item", formatter: tip },
    legend: { top: 8, textStyle: { color: c.muted }, data: g.series.map((s) => s.name) },
    xAxis: { type: "category", name: g.factor_a, data: g.levels_a, ...AXIS_STYLE },
    yAxis: { type: "value", scale: true, ...AXIS_STYLE },
    series: g.series.map((s, i) => {
      const st = seriesStyle(i);
      return { type: "line", name: s.name, data: s.values, connectNulls: false, symbol: st.symbol,
        symbolSize: 8, lineStyle: { width: 2, color: st.color, type: st.lineType }, itemStyle: { color: st.color } };
    }),
  };
}

/** Forest разностей (или отношений): опорная линия и границы TOST. */
/**
 * Горизонтальный forest: строки в порядке пар (уровни — в естественном
 * порядке), квадрат — оценка, размер — вес 1/SE² (SE из ширины ДИ), справа —
 * числа «оценка [ДИ]». Отношения — на логарифмической оси с линией 1:
 * 0.5 и 2 симметричны. Ромба итоговой оценки нет: это попарные сравнения,
 * а не метаанализ — общего эффекта у них нет.
 */
function differencesOption(d: NonNullable<PlotBundle["differences"]>, t: T): Option {
  const labels = d.items.map((it) => it.label);
  const ratio = d.kind === "ratio" && d.items.every((it) => it.lower > 0);
  const lines: Record<string, unknown>[] = [
    { xAxis: d.reference, lineStyle: { color: chart.ref, type: "dashed" }, label: { show: false } },
  ];
  const edges = d.items.flatMap((it) => [it.lower, it.upper]).concat(d.reference);
  if (d.margin !== undefined) {
    for (const x of [d.reference - d.margin, d.reference + d.margin]) {
      edges.push(x);
      lines.push({ xAxis: x, lineStyle: { color: chart.fit, type: "dotted", width: 1.5 },
        label: { formatter: `${t("axis.margin")}${fmt(d.margin)}`, color: chart.fit, position: "start" } });
    }
  }
  const scale = (v: number) => (ratio ? Math.log(v) : v);
  const weights = d.items.map((it) => {
    const se = (scale(it.upper) - scale(it.lower)) / (2 * 1.96);
    return se > 0 ? 1 / (se * se) : 0;
  });
  const wmax = Math.max(...weights, 1e-12);
  const numbers = d.items.map((it) => `${fmt(it.diff)} [${fmt(it.lower)}; ${fmt(it.upper)}]`);
  const tip = (p: any) => {
    const it = d.items[p.dataIndex];
    return it ? `${esc(it.label)}: ${numbers[p.dataIndex]}` : "";
  };
  const lo = Math.min(...edges);
  const hi = Math.max(...edges);
  // Деления отношений — степени двойки (0.5, 1, 2, 4); при размахе в сотни раз — десятки.
  const base = hi / lo > 200 ? 10 : 2;
  const wide = hi / lo > 3; // делений хватает и без подписей краёв оси
  return {
    grid: { left: 12, right: 12, top: d.margin !== undefined ? 36 : 20, bottom: 36, containLabel: true },
    animation: false,
    tooltip: { trigger: "item", formatter: tip },
    xAxis: ratio
      ? { type: "log", name: t(d.axis ?? "axis.ratio"), nameLocation: "middle", nameGap: 24, ...AXIS_STYLE,
          min: lo / 1.15, max: hi * 1.15, logBase: base,
          axisLabel: { color: chart.axis, showMinLabel: !wide, showMaxLabel: !wide, hideOverlap: true, formatter: (v: number) => String(Number(v.toPrecision(3))) } }
      : { type: "value", name: withScale(t(d.axis ?? "axis.difference"), d.scale), nameLocation: "middle", nameGap: 24,
          ...AXIS_STYLE, ...bounds(edges) },
    yAxis: [
      { type: "category", data: labels, inverse: true, ...AXIS_STYLE },
      // Числа справа — как колонка таблицы рядом с forest.
      { type: "category", data: numbers, inverse: true, position: "right", ...AXIS_STYLE,
        axisLine: { show: false }, axisTick: { show: false },
        axisLabel: { color: c.text, fontFamily: "ui-monospace, monospace", fontSize: 11 } },
    ],
    series: [
      { type: "custom", data: d.items.map((it, i) => [i, it.lower, it.upper]),
        renderItem: (_p: unknown, api: any) => {
          // в custom-серии на горизонтальном forest позиция — индекс категории оси y
          const [i, lo2, hi2] = [api.value(0), api.value(1), api.value(2)];
          const a = api.coord([lo2, i]);
          const b = api.coord([hi2, i]);
          const style = { stroke: c.text, lineWidth: 1.5 };
          return { type: "group", children: [
            { type: "line", shape: { x1: a[0], y1: a[1], x2: b[0], y2: b[1] }, style },
            { type: "line", shape: { x1: a[0], y1: a[1] - 5, x2: a[0], y2: a[1] + 5 }, style },
            { type: "line", shape: { x1: b[0], y1: b[1] - 5, x2: b[0], y2: b[1] + 5 }, style },
          ] };
        }, z: 1 },
      { type: "scatter", symbol: "rect", z: 2,
        data: d.items.map((it, i) => ({ value: [it.diff, i],
          symbolSize: 6 + 10 * Math.sqrt(weights[i] / wmax) })),
        itemStyle: { color: c.accent },
        markLine: { silent: true, symbol: "none", lineStyle: { type: "dashed" }, data: lines } },
    ],
  };
}

/** Кривые по группам: точки (цветом группы, если известна) и линии. */
function groupCurvesOption(g: NonNullable<PlotBundle["group_curves"]>, t: T, order: string[],
  axes: AxisNames = {}): Option {
  const names = g.curves.map((cv) => cv.name);
  // Номер группы — по общему порядку результата; сверх 8 групп цвет повторяется, меняются линия и маркер.
  const index = (name: string) => (order.includes(name) ? order.indexOf(name) : names.indexOf(name));
  const style = (name: string) => seriesStyle(Math.max(0, index(name)));
  const color = (name: string | null) => style(name ?? "").color;
  const byGroup = new Map<string | null, number[][]>();
  for (const [x, y, grp] of g.points) {
    const key = grp !== null && names.includes(grp) ? grp : null;
    byGroup.set(key, [...(byGroup.get(key) ?? []), [x, y]]);
  }
  const points = [...byGroup].map(([grp, data]) => ({
    type: "scatter", name: grp ?? t("axis.all_groups"), data, symbolSize: 7,
    symbol: grp === null ? "circle" : style(grp).symbol,
    itemStyle: { color: grp === null ? chart.ref : color(grp), opacity: 0.7 },
  }));
  const curves = g.curves.flatMap((cv) => [
    { type: "line", name: cv.name, data: cv.line, symbol: "none",
      lineStyle: { color: color(cv.name), width: 2, type: style(cv.name).lineType },
      itemStyle: { color: color(cv.name) } },
    ...(cv.band ? [cv.band.lower, cv.band.upper] : []).map((data) => ({
      type: "line", name: cv.name, data, symbol: "none", silent: true,
      lineStyle: { color: color(cv.name), width: 1, type: "dashed", opacity: 0.7 } })),
  ]);
  return {
    grid: { ...BASE_GRID, top: 56 },
    tooltip: { trigger: "item" },
    legend: { top: 8, textStyle: { color: c.muted }, data: [...new Set([...names, ...points.map((p) => p.name)])] },
    xAxis: { type: "value", scale: true, name: axes.x ?? "x", nameLocation: "middle", nameGap: 26,
      ...AXIS_STYLE },
    yAxis: { type: "value", scale: true, name: axes.y_model ?? axes.y ?? "y", ...AXIS_STYLE },
    series: [...points, ...curves],
  };
}

const EXTRA_AXES: Record<string, [string, string]> = {
  residual_vs_x: ["x", "axis.residuals"],
  discrepancy_vs_x: ["x", "axis.discrepancy"],
  abs_residual_vs_fitted: ["axis.fitted", "axis.abs_residuals"],
  leverage_vs_x: ["x", "axis.leverage"],
  cook_vs_fitted: ["axis.fitted", "axis.cook"],
  observed_vs_fitted: ["axis.fitted", "axis.observed"],
  power_vs_n: ["axis.n", "axis.power"],
  cp_vs_p: ["axis.p", "axis.cp"],
  adj_r2_vs_p: ["axis.p", "axis.adj_r2"],
};

/** Точечный график против x / подгонки с опорными линиями (0, пороги, y = x). */
function extraScatterOption(e: NonNullable<PlotBundle["extra_scatter"]>[number], t: T): Option {
  const [xKey, yKey] = EXTRA_AXES[e.kind];
  const xName = e.x_name || (xKey === "x" ? "x" : t(xKey));
  const marks: Record<string, unknown>[] = e.ref.map((y) => ({ yAxis: y }));
  const series: Record<string, unknown>[] = [{
    type: e.line ? "line" : "scatter", data: e.points, symbolSize: 6,
    itemStyle: { color: c.accent, opacity: e.line ? 1 : 0.6 },
    markLine: marks.length ? { silent: true, symbol: "none",
      lineStyle: { color: chart.ref, type: "dashed" }, label: { show: false }, data: marks } : undefined,
  }];
  if (e.diagonal || e.kind === "observed_vs_fitted") {
    // y = x по диапазону оси x (Cp = p; наблюдённое = подогнанное).
    const v = e.points.map((p) => p[0]);
    const lo = Math.min(...v);
    const hi = Math.max(...v);
    series.push({ type: "line", data: [[lo, lo], [hi, hi]], symbol: "none", silent: true,
      lineStyle: { color: chart.ref, type: "dashed" } });
  }
  if (e.series) return seriesOption(e, xName, t(yKey), t);
  const ys = e.points.map((p) => p[1]).concat(e.ref);
  const tip = (p: any) => {
    const [x, y, row] = e.points[p.dataIndex] ?? [];
    const label = e.labels?.[p.dataIndex];
    return `${label ? `${esc(label)}<br/>` : ""}${esc(xName)} ${fmt(x)} · ${t(yKey)} ${fmt(y)}`
      + rowLine(row, t);
  };
  return {
    grid: BASE_GRID,
    tooltip: { trigger: "item", formatter: (p: any) => (p.seriesIndex === 0 ? tip(p) : "") },
    xAxis: { type: "value", scale: true, name: xName, ...AXIS_STYLE },
    yAxis: { type: "value", name: t(yKey), ...AXIS_STYLE,
      ...(e.kind === "power_vs_n" ? { min: 0, max: 1 } : bounds(ys)) },
    series,
  };
}

/** Несколько линий мощности с легендой (split-plot): цвета групп, опорная — цель. */
function seriesOption(e: NonNullable<PlotBundle["extra_scatter"]>[number], xName: string, yName: string,
  t: T): Option {
  const named = (e.series ?? []).map((sr) => ({ ...sr, label: t(`plots.series.${sr.name}`) }));
  return {
    grid: { ...BASE_GRID, top: 56 },
    color: [...chart.categorical],
    legend: { top: 8, textStyle: { color: c.muted } },
    tooltip: { trigger: "axis", valueFormatter: (v: number) => fmt(v) },
    xAxis: { type: "value", scale: true, name: xName, minInterval: 1, ...AXIS_STYLE },
    yAxis: { type: "value", name: yName, min: 0, max: 1, ...AXIS_STYLE },
    series: named.map((sr, i) => ({
      type: "line", name: sr.label, data: sr.points, symbolSize: 5,
      markLine: i === 0 && e.ref.length ? { silent: true, symbol: "none", label: { show: false },
        lineStyle: { color: chart.ref, type: "dashed" }, data: e.ref.map((y) => ({ yAxis: y })) } : undefined,
    })),
  };
}

/** Вероятности категорий: составные столбцы (порядок категорий сохранён). */
function stackedOption(st: NonNullable<PlotBundle["stacked"]>, t: T): Option {
  return {
    grid: { ...BASE_GRID, top: 56 },
    color: [...chart.categorical],
    tooltip: { trigger: "axis", axisPointer: { type: "shadow" },
      valueFormatter: (v: number) => `${(v * 100).toFixed(1)}%` },
    legend: { top: 8, textStyle: { color: c.muted } },
    xAxis: { type: "category", data: st.rows.map((r) => r.label), ...AXIS_STYLE },
    yAxis: { type: "value", min: 0, max: 1, name: t("axis.probability"), ...AXIS_STYLE },
    series: st.categories.map((cat, j) => ({
      type: "bar", name: cat, stack: "p", barWidth: "55%",
      data: st.rows.map((r) => r.values[j]),
    })),
  };
}

/** Теплокарта скорректированных остатков: синий — меньше ожидаемого, красный — больше. */
function heatmapOption(h: NonNullable<PlotBundle["heatmap"]>, t: T): Option {
  const limit = Math.max(3, ...h.cells.map((cell) => Math.abs(cell[2])));
  return {
    grid: { left: 12, right: 24, top: 16, bottom: 64, containLabel: true },
    tooltip: { trigger: "item", formatter: (p: any) => {
      const [col, row, res, obs, exp] = p.value as number[];
      return `${esc(h.rows[row])} × ${esc(h.columns[col])}: ${obs} (${t("axis.expected")} ${fmt(exp)}),`
        + ` ${t("axis.adj_residual")} ${fmt(res)}`;
    } },
    xAxis: { type: "category", data: h.columns, ...AXIS_STYLE },
    yAxis: { type: "category", data: h.rows, inverse: true, ...AXIS_STYLE },
    visualMap: { min: -limit, max: limit, calculable: false, orient: "horizontal", left: "center",
      bottom: 0, dimension: 2, text: [`+${fmt(limit)}`, `−${fmt(limit)}`],
      inRange: { color: [...chart.diverging] }, textStyle: { color: chart.axis } },
    // Число в тёмной ячейке — белым: тёмный текст на синем давал 2.64:1 (аудит 04-06).
    series: [{ type: "heatmap",
      data: h.cells.map((cell) => ({ value: cell,
        label: { color: Math.abs(cell[2]) > 0.55 * limit ? c.panel : c.text } })),
      label: { show: true, formatter: (p: any) => String(p.value[3]) },
      itemStyle: { borderColor: c.panel, borderWidth: 2 } }],
  };
}

/**
 * Мозаика (Hartigan & Kleiner; Friendly 1994): ширина столбца — доля столбца
 * в итоге, высота плитки — доля строки внутри столбца, площадь — частота;
 * цвет — скорректированный остаток, как на теплокарте. Плитки, у которых
 * границы «ступенькой» не совпадают между столбцами, — признак связи.
 */
function mosaicOption(h: NonNullable<PlotBundle["heatmap"]>, t: T): Option {
  const nr = h.rows.length;
  const nc = h.columns.length;
  const obs = Array.from({ length: nc }, () => Array(nr).fill(0) as number[]);
  const res = Array.from({ length: nc }, () => Array(nr).fill(0) as number[]);
  const exp = Array.from({ length: nc }, () => Array(nr).fill(0) as number[]);
  for (const [ci, ri, r, o, e] of h.cells) {
    obs[ci][ri] = o;
    res[ci][ri] = r;
    exp[ci][ri] = e;
  }
  const colTotals = obs.map((col) => col.reduce((a, b) => a + b, 0));
  const total = colTotals.reduce((a, b) => a + b, 0) || 1;
  const gap = 0.012;
  const tiles: number[][] = [];
  let x = 0;
  obs.forEach((col, ci) => {
    const w = colTotals[ci] / total;
    let y = 0;
    col.forEach((o, ri) => {
      const hgt = colTotals[ci] ? o / colTotals[ci] : 0;
      tiles.push([x, y, w, hgt, res[ci][ri], ci, ri, o, exp[ci][ri]]);
      y += hgt;
    });
    x += w;
  });
  const limit = Math.max(3, ...h.cells.map((cell) => Math.abs(cell[2])));
  return {
    grid: { left: 90, right: 24, top: 16, bottom: 86 },
    tooltip: { trigger: "item", formatter: (p: any) => {
      const v = p.value as number[];
      return `${esc(h.rows[v[6]])} × ${esc(h.columns[v[5]])}: ${v[7]} (${t("axis.expected")} ${fmt(v[8])}),`
        + ` ${t("axis.adj_residual")} ${fmt(v[4])}`;
    } },
    xAxis: { type: "value", min: 0, max: 1 + gap * (nc - 1), show: false },
    yAxis: { type: "value", min: 0, max: 1 + gap * (nr - 1), show: false, inverse: true },
    visualMap: { min: -limit, max: limit, calculable: false, orient: "horizontal", left: "center",
      bottom: 0, dimension: 4, text: [`+${fmt(limit)}`, `−${fmt(limit)}`],
      inRange: { color: [...chart.diverging] }, textStyle: { color: chart.axis } },
    series: [{ type: "custom", data: tiles, renderItem: (_p: unknown, api: any) => {
      const [x0, y0, w, hgt, , ci, ri] = [0, 1, 2, 3, 4, 5, 6].map((k) => api.value(k));
      const a = api.coord([x0 + gap * ci, y0 + gap * ri]);
      const b = api.coord([x0 + w + gap * ci, y0 + hgt + gap * ri]);
      const children: Record<string, unknown>[] = [{ type: "rect",
        shape: { x: a[0], y: a[1], width: b[0] - a[0], height: b[1] - a[1] },
        style: { fill: api.visual("color"), stroke: c.panel, lineWidth: 1 } }];
      if (ri === nr - 1) {
        children.push({ type: "text", style: { text: h.columns[ci], x: (a[0] + b[0]) / 2, y: b[1] + 8,
          align: "center", verticalAlign: "top", fill: chart.axis, fontSize: 11 } });
      }
      if (ci === 0) {
        children.push({ type: "text", style: { text: h.rows[ri], x: a[0] - 6, y: (a[1] + b[1]) / 2,
          align: "right", verticalAlign: "middle", fill: chart.axis, fontSize: 11 } });
      }
      return { type: "group", children };
    } }],
  };
}

/** До/после: линия на объект; рост — бирюзовым, падение — ржавым (красный — только выброс). */
function pairedOption(pd: NonNullable<PlotBundle["paired"]>): Option {
  const pairs = pd.pairs ?? [];
  return {
    grid: { ...BASE_GRID, left: 56, right: 56 },
    tooltip: { trigger: "item", formatter: (p: any) => {
      const [b, a] = pairs[p.seriesIndex];
      return `${esc(pd.labels[0])} ${fmt(b)} → ${esc(pd.labels[1])} ${fmt(a)}`;
    } },
    xAxis: { type: "category", data: pd.labels, boundaryGap: false, ...AXIS_STYLE },
    yAxis: { type: "value", ...AXIS_STYLE, ...bounds(pairs.flat()) },
    series: pairs.map(([b, a]) => ({
      type: "line", data: [b, a], symbolSize: 6,
      lineStyle: { width: 1.5, opacity: 0.7, color: a >= b ? c.accent : chart.categorical[1] },
      itemStyle: { color: a >= b ? c.accent : chart.categorical[1] },
    })),
  };
}

/** Горизонтальные столбцы (MSEP моделей): лучшая модель — цветом акцента. */
/** Подпись оси значений столбиков: MSEP моделей, критерий шагов отбора, мощность схем. */
const BARS_AXIS = { msep: "axis.msep", steps_aic: "axis.aic", steps_f: "axis.f_step", power: "axis.power" };

function barsOption(b: NonNullable<PlotBundle["bars"]>, t: T): Option {
  const power = b.kind === "power";
  const steps = b.kind === "steps_aic" || b.kind === "steps_f";
  return {
    grid: { left: 12, right: 40, top: 16, bottom: 36, containLabel: true },
    tooltip: { trigger: "item", formatter: (p: any) => `${esc(b.items[p.dataIndex].label)}: ${fmt(p.value)}` },
    xAxis: { type: "value", name: t(BARS_AXIS[b.kind]), nameLocation: "middle", nameGap: 24, ...AXIS_STYLE,
      ...(power ? { min: 0, max: 1 } : {}),
      // AIC пути отбора: ось не с нуля — видна разница между шагами (это не частоты)
      ...(b.kind === "steps_aic" ? { scale: true } : {}) },
    yAxis: { type: "category", data: b.items.map((it) => it.label), inverse: true, ...AXIS_STYLE },
    series: [{
      // Путь отбора — точки с линией: ось AIC не с нуля, столбики там исказили бы
      // разницу длиной [Witte, стр. 40]; MSEP и мощность — столбики от нуля.
      ...(steps ? { type: "line", symbolSize: 8, lineStyle: { color: chart.ref },
        itemStyle: { color: c.accent } } : { type: "bar", barWidth: "55%" }),
      data: b.items.map((it) => ({ value: it.value,
        itemStyle: { color: it.label === b.best || steps ? c.accent : chart.ref } })),
      label: { show: true, position: "right", color: c.muted,
        formatter: (p: any) => (b.items[p.dataIndex].label === b.best ? t("axis.best") : "") },
      // Целевая мощность 0.8 [Witte, стр. 214]
      ...(power ? { markLine: { silent: true, symbol: "none", data: [{ xAxis: 0.8 }],
        lineStyle: { color: chart.ref, type: "dashed" }, label: { show: false } } } : {}),
    }],
  };
}

/** Поверхность отклика: теплокарта подгонки на сетке x1 × x2. */
function surfaceOption(sf: NonNullable<PlotBundle["surface"]>, t: T): Option {
  const z = sf.cells.map((cell) => cell[2]);
  const label = (v: number) => fmt(v);
  return {
    grid: { left: 12, right: 24, top: 16, bottom: 72, containLabel: true },
    tooltip: { trigger: "item", formatter: (p: any) => {
      const [i, j, v] = p.value as number[];
      return `${esc(sf.names[0])} ${fmt(sf.x1[i])}, ${esc(sf.names[1])} ${fmt(sf.x2[j])}: ${fmt(v)}`;
    } },
    xAxis: { type: "category", name: sf.names[0], data: sf.x1.map(label), ...AXIS_STYLE },
    yAxis: { type: "category", name: sf.names[1], data: sf.x2.map(label), ...AXIS_STYLE },
    visualMap: { min: Math.min(...z), max: Math.max(...z), calculable: true, orient: "horizontal",
      left: "center", bottom: 0, dimension: 2, text: [t("axis.fitted_value"), ""],
      inRange: { color: [...chart.sequential] }, textStyle: { color: chart.axis } },
    series: [{ type: "heatmap", data: sf.cells }],
  };
}

/** Профили повторных измерений: тонкая линия на субъект, жирная — средние. */
/** 95% ДИ среднего по субъектам в каждой точке профиля (t по n − 1). */
function profileBand(pr: NonNullable<PlotBundle["profiles"]>): [number[], number[]] | null {
  const lower: number[] = [];
  const upper: number[] = [];
  for (let k = 0; k < pr.means.length; k++) {
    const v = pr.lines.map((row) => row[k]).filter((x): x is number => typeof x === "number" && Number.isFinite(x));
    if (v.length < 2) return null;
    const mean = v.reduce((a, b) => a + b, 0) / v.length;
    const sd = Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (v.length - 1));
    const half = tQuantile975(v.length - 1) * sd / Math.sqrt(v.length);
    lower.push(mean - half);
    upper.push(mean + half);
  }
  return [lower, upper];
}

/** Квантиль t(0.975, df): таблица для малых df, дальше — нормальная поправка. */
function tQuantile975(df: number): number {
  const table = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.16, 2.145, 2.131, 2.12, 2.11, 2.101, 2.093, 2.086];
  if (df <= table.length) return table[df - 1];
  const z = 1.959964;
  return z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df * df);
}

function profilesOption(pr: NonNullable<PlotBundle["profiles"]>, t: T): Option {
  const band = profileBand(pr);
  const all = pr.lines.flat().concat(pr.means, ...(band ?? []));
  return {
    grid: { ...BASE_GRID, left: 56, right: 40 },
    tooltip: { trigger: "item" },
    xAxis: { type: "category", data: pr.conditions, boundaryGap: false, ...AXIS_STYLE },
    yAxis: { type: "value", ...AXIS_STYLE, ...bounds(all) },
    series: [
      ...pr.lines.map((row) => ({ type: "line", data: row, symbolSize: 4, silent: true,
        lineStyle: { width: 1, opacity: 0.45, color: chart.ref }, itemStyle: { color: chart.ref } })),
      // Лента 95% ДИ среднего — категориальная ось: x = индекс условия.
      ...(band ? [ribbonSeries(pr.means.map((_, i) => i), band[0], band[1])] : []),
      { type: "line", name: t("axis.mean_line"), data: pr.means, symbolSize: 9,
        lineStyle: { width: 3, color: c.accent }, itemStyle: { color: c.accent } },
    ],
  };
}

/** Наблюдаемые и ожидаемые частоты рядом (одномерный χ²); ось от 0 (Witte 2.11). */
function observedExpectedOption(oe: NonNullable<PlotBundle["observed_expected"]>, t: T): Option {
  return {
    grid: { ...BASE_GRID, top: 56 },
    tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
    legend: { top: 8, textStyle: { color: c.muted } },
    xAxis: { type: "category", data: oe.labels, ...AXIS_STYLE },
    yAxis: { type: "value", min: 0, name: t("axis.frequency"), ...AXIS_STYLE },
    series: [
      { type: "bar", name: t("axis.observed_f"), data: oe.observed, itemStyle: { color: c.accent } },
      { type: "bar", name: t("axis.expected_f"), data: oe.expected,
        itemStyle: { color: c.panel, borderColor: c.text, borderType: "dashed", borderWidth: 1.5 } },
    ],
  };
}

/** Таблица частот: классы — смежные столбцы, категории — с зазорами (Witte 2.8–2.10). */
function frequencyOption(fr: NonNullable<PlotBundle["frequency"]>, t: T): Option {
  return {
    grid: { ...BASE_GRID, bottom: 60 },
    tooltip: { trigger: "axis", axisPointer: { type: "shadow" } },
    xAxis: { type: "category", data: fr.labels, ...AXIS_STYLE,
      axisLabel: { color: chart.axis, rotate: fr.labels.length > 10 ? 35 : 0 } },
    yAxis: { type: "value", min: 0, name: t("axis.frequency"), ...AXIS_STYLE },
    series: [{ type: "bar", data: fr.f, barCategoryGap: fr.adjacent ? "0%" : "40%",
      itemStyle: { color: c.accent, opacity: 0.8, borderColor: fr.adjacent ? c.panel : undefined,
        borderWidth: fr.adjacent ? 1 : 0 } }],
  };
}

/* --------------------------- Публичный вид --------------------------- */

interface Item {
  key: string;
  title: string;
  option: Option;
  height?: number;
}

/** Итоговые виды (мощность, отбор подмножеств) — к итогам; прочие — к диагностике. */
const SUMMARY_KINDS = new Set(["power_vs_n", "cp_vs_p", "adj_r2_vs_p"]);

function extraItems(bundle: PlotBundle, t: T, summary: boolean): Item[] {
  return (bundle.extra_scatter ?? [])
    .map((e, i) => ({ e, i }))
    .filter(({ e }) => SUMMARY_KINDS.has(e.kind) === summary)
    .map(({ e, i }) => ({
      key: `extra_${i}`,
      title: t(`plots.${e.kind}`) + (e.x_name ? `: ${e.x_name}` : ""),
      option: extraScatterOption(e, t),
    }));
}

/** Графики-итоги идут первыми: это вывод анализа; диагностика — следом. */
function summaryItems(bundle: PlotBundle, t: T): Item[] {
  const items: Item[] = bundle.gge ? ggeItems(bundle.gge, t) : bundle.ammi ? ammiItems(bundle.ammi, t)
    : bundle.pca ? pcaItems(bundle.pca, t) : bundle.lda ? ldaItems(bundle.lda, t)
    : bundle.cluster ? clusterItems(bundle.cluster, t)
    : bundle.path ? pathItems(bundle.path, t)
    : bundle.survival ? survivalItems(bundle.survival, t)
    : bundle.censored ? censoredItems(bundle.censored, t)
    : bundle.cdf ? cdfItems(bundle.cdf, t)
    : bundle.serial ? serialItems(bundle.serial, t)
    : bundle.raters ? raterItems(bundle.raters, t)
    : bundle.icc ? iccItems(bundle.icc, t)
    : bundle.bland ? blandItems(bundle.bland, t)
    : bundle.cochran ? cochranItems(bundle.cochran, t)
    : bundle.partial ? partialItems(bundle.partial, t)
    : bundle.kendall ? kendallItems(bundle.kendall, t, bundle.axis_names)
    : bundle.stability ? stabilityItems(bundle.stability, t) : [];
  if (bundle.interaction) {
    const g = bundle.interaction;
    items.push({ key: "interaction", title: `${t("plots.interaction")} (${g.factor_a} × ${g.factor_b})`,
      option: interactionOption(bundle.interaction) });
  }
  if (bundle.paired) {
    if (bundle.paired.pairs) {
      items.push({ key: "paired", title: t("plots.paired"), option: pairedOption(bundle.paired) });
    }
    items.push({ key: "paired_diff", title: t("plots.paired_diff"),
      option: histogramOption(bundle.paired.diff_hist, t) });
  }
  if (bundle.stacked) {
    items.push({ key: "stacked", title: t("plots.stacked"), option: stackedOption(bundle.stacked, t) });
  }
  items.push(...extraItems(bundle, t, true));
  if (bundle.frequency) {
    items.push({ key: "frequency", title: t("plots.frequency"), option: frequencyOption(bundle.frequency, t) });
  }
  if (bundle.observed_expected) {
    items.push({ key: "observed_expected", title: t("plots.observed_expected"),
      option: observedExpectedOption(bundle.observed_expected, t) });
  }
  if (bundle.profiles) {
    items.push({ key: "profiles", title: t("plots.profiles"), option: profilesOption(bundle.profiles, t) });
  }
  if (bundle.surface) {
    items.push({ key: "surface", title: t("plots.surface"), option: surfaceOption(bundle.surface, t),
      height: 420 });
  }
  if (bundle.bars) {
    items.push({ key: "bars", title: t(`plots.${bundle.bars.kind}`), option: barsOption(bundle.bars, t),
      height: Math.max(160, 34 * bundle.bars.items.length + 70) });
  }
  if (bundle.heatmap) {
    items.push({ key: "heatmap", title: t("plots.heatmap"), option: heatmapOption(bundle.heatmap, t),
      height: Math.max(200, 48 * bundle.heatmap.rows.length + 110) });
    items.push({ key: "mosaic", title: t("plots.mosaic"), option: mosaicOption(bundle.heatmap, t), height: 360 });
  }
  if (bundle.means_ci) {
    const m = bundle.means_ci;
    const title = m.title === "predictions"
      ? t(m.interval === "none" ? "plots.predictions_noci" : "plots.predictions")
      : t(m.interval === "se" ? "plots.means_se" : "plots.means_ci");
    items.push({ key: "means_ci", title: bundle.means_ci.term ? `${title}: ${bundle.means_ci.term}` : title,
      option: meansCiOption(bundle.means_ci, t, groupPalette(bundle).colorOf) });
  }
  if (bundle.group_curves) {
    const models = bundle.group_curves.title === "models";
    items.push({ key: "group_curves", title: t(models ? "plots.group_curves_models" : "plots.group_curves"),
      option: groupCurvesOption(bundle.group_curves, t, groupPalette(bundle).order, bundle.axis_names),
      height: 340 });
  }
  if (bundle.coefficients) {
    const d = { ...bundle.coefficients, axis: "axis.stdBeta" };
    items.push({ key: "coefficients", title: t("plots.coefficients"), option: differencesOption(d, t),
      height: Math.max(180, 26 * d.items.length + 70) });
  }
  const est = estimationOption(bundle, t);
  if (est) items.push({ key: "estimation", title: t("plots.estimation"), option: est, height: 320 });
  if (bundle.differences && !est) {
    const d = bundle.differences;
    const key = d.margin !== undefined ? "plots.equivalence"
      : d.title === "two" ? "plots.difference_two" : d.title === "contrasts" ? "plots.contrasts" : d.title === "hazard" ? "plots.hazard"
        : d.kind === "ratio" ? "plots.ratios" : "plots.differences";
    items.push({ key: "differences", title: t(key), option: differencesOption(d, t),
      height: Math.max(180, 26 * d.items.length + 70) });
  }
  return items;
}

function diagnosticItems(bundle: PlotBundle, t: T): Item[] {
  const items: Item[] = [];
  const add = (key: string, option: Option) => items.push({ key, title: t(`plots.${key}`), option });
  const { colorOf } = groupPalette(bundle);
  const names = bundle.axis_names ?? {};
  if (bundle.histogram) add("histogram", histogramOption(bundle.histogram, t, names));
  if (bundle.boxplot) add("boxplot", boxplotOption(bundle.boxplot, t, colorOf, names));
  if (bundle.bar_means) {
    add(bundle.bar_means.pooled ? "bar_means_pooled" : "bar_means", barMeansOption(bundle.bar_means, t, colorOf));
  }
  if (bundle.scatter) add("scatter", scatterOption(bundle.scatter, names));
  if (bundle.superplot) add("superplot", superplotOption(bundle.superplot, t));
  if (bundle.qq) add("qq", qqOption(bundle.qq, t));
  if (bundle.quantile_qq) add("quantile_qq", qqOption(bundle.quantile_qq, t));
  if (bundle.rootogram) add("rootogram", rootogramOption(bundle.rootogram, t));
  if (bundle.binned) add("binned", binnedOption(bundle.binned, t));
  if (bundle.mean_variance) add("mean_variance", meanVarianceOption(bundle.mean_variance, t));
  if (bundle.tweedie_profile) add("tweedie_profile", tweedieProfileOption(bundle.tweedie_profile, t));
  if (bundle.zero_share) add("zero_share", zeroShareOption(bundle.zero_share, t));
  if (bundle.predictive) add("predictive", predictiveOption(bundle.predictive, t));
  (bundle.partial_residuals ?? []).forEach((pr, i) => items.push({ key: `partial_${i}`,
    title: `${t("plots.partial")}: ${pr.name}`, option: partialOption(pr, t) }));
  (bundle.schoenfeld ?? []).forEach((r, i) => items.push({ key: `schoenfeld_${i}`,
    title: `${t("plots.schoenfeld")}: ${r.name}`,
    option: partialOption({ name: r.time_name, points: r.points, slope: 0, smooth: r.smooth }, t, "axis.schoenfeld", r.level) }));
  if (bundle.vif) {
    items.push({ key: "vif", title: t("plots.vif"), option: vifOption(bundle.vif),
      height: Math.max(160, 30 * bundle.vif.length + 70) });
  }
  (bundle.caterpillar ?? []).forEach((cat, i) => items.push({ key: `caterpillar_${i}`,
    title: `${t("plots.caterpillar")}: ${cat.term}`, option: caterpillarOption(cat, t),
    height: Math.min(560, Math.max(220, 22 * cat.items.length + 80)) }));
  if (bundle.blup_qq) add("blup_qq", qqOption(bundle.blup_qq, t));
  if (bundle.residual_vs_fitted) {
    add("residual_vs_fitted", residualOption(bundle.residual_vs_fitted, t));
    if (bundle.field_map) {
      const f = bundle.field_map;
      items.push({ key: "field_map", title: t("plots.field_map"), option: fieldMapOption(f, t),
        height: Math.min(520, Math.max(220, 40 * f.rows.length + 70)) });
    }
    const order = orderOptions(bundle.residual_vs_fitted, t);
    if (order) {
      add("residual_vs_order", order[0]);
      add("residual_vs_previous", order[1]);
    }
  }
  items.push(...extraItems(bundle, t, false));
  return items;
}

/** Число для словесной сводки: три значащие цифры. */
const short = (v: number) => String(Number(v.toPrecision(3)));

/** «пшеница 5.3, ячмень 4.75, …» — не больше восьми групп. */
function listed(labels: string[], values: number[]): string {
  const items = labels.slice(0, 8).map((l, i) => `${l} ${short(values[i])}`);
  return items.join(", ") + (labels.length > 8 ? ", …" : "");
}

/**
 * Краткая сводка графика словами — текстовая альтернатива для экранного диктора
 * (аудит 04-04, WCAG 1.1.1). Нет сводки — подпись из одного заголовка.
 */
export function chartSummary(key: string, bundle: PlotBundle, t: T): string | null {
  if (key.startsWith("gge_") && bundle.gge) return ggeSummary(key, bundle.gge, t);
  if (key.startsWith("ammi") && bundle.ammi) return ammiSummary(key, bundle.ammi, t);
  if (key.startsWith("stab_") && bundle.stability) return stabilitySummary(key, bundle.stability, t);
  if (key.startsWith("pca_") && bundle.pca) return pcaSummary(key, bundle.pca, t);
  if (key.startsWith("lda_") && bundle.lda) return ldaSummary(key, bundle.lda);
  if (key.startsWith("path_") && bundle.path) return pathSummary(key, bundle.path, t);
  if (key.startsWith("bland_") && bundle.bland) return blandSummary(key, bundle.bland, t);
  if (key === "kendall_line" && bundle.kendall) return kendallSummary(bundle.kendall, t);
  if (key.startsWith("partial_") && bundle.partial) return partialSummary(key, bundle.partial);
  if (key.startsWith("cochran_") && bundle.cochran) return cochranSummary(key, bundle.cochran, t);
  if (key.startsWith("icc_") && bundle.icc) return iccSummary(key, bundle.icc, t);
  if (key.startsWith("raters_") && bundle.raters) return raterSummary(key, bundle.raters, t);
  if (key.startsWith("serial_") && bundle.serial) return serialSummary(key, bundle.serial, t);
  if (key === "cdf" && bundle.cdf) return cdfSummary(bundle.cdf, t);
  if (key === "censored" && bundle.censored) return censoredSummary(bundle.censored, t);
  if (key === "survival" && bundle.survival) return survivalSummary(bundle.survival, t);
  if (key.startsWith("cluster_") && bundle.cluster) return clusterSummary(key, bundle.cluster);
  const n = (k: string, v: number) => t(k).replace("{n}", String(v));
  switch (key) {
    case "boxplot": {
      const b = bundle.boxplot!;
      return `${n("plots.sum.groups", b.labels.length)}; ${t("plots.sum.medians")}: `
        + listed(b.labels, b.boxes.map((box) => box[2]));
    }
    case "bar_means":
    case "bar_means_pooled": {
      const b = bundle.bar_means!;
      return `${n("plots.sum.groups", b.labels.length)}; ${t("plots.sum.means")}: ${listed(b.labels, b.means)}`;
    }
    case "means_ci": {
      const m = bundle.means_ci!;
      return `${n("plots.sum.groups", m.items.length)}; ${t("plots.sum.means")}: `
        + listed(m.items.map((it) => it.label), m.items.map((it) => it.mean));
    }
    case "histogram": {
      const h = bundle.histogram!;
      const total = h.counts.reduce((a, b) => a + b, 0);
      return `${n("plots.sum.obs", total)}; ${t("plots.sum.range")
        .replace("{a}", short(h.bin_edges[0])).replace("{b}", short(h.bin_edges[h.bin_edges.length - 1]))}`;
    }
    case "scatter": return n("plots.sum.points", bundle.scatter!.points.length);
    case "qq": return n("plots.sum.points", bundle.qq!.sample_quantiles.length);
    case "residual_vs_fitted": return n("plots.sum.points", bundle.residual_vs_fitted!.residuals.length);
    case "group_curves": return n("plots.sum.curves", bundle.group_curves!.curves.length);
    case "paired": return n("plots.sum.pairs", bundle.paired!.pairs?.length ?? 0);
    case "frequency": return n("plots.sum.categories", bundle.frequency!.labels.length);
    case "differences": return n("plots.sum.comparisons", bundle.differences!.items.length);
    default: return null;
  }
}

/** Отрисовать все графики из набора, каждый со своим заголовком. */
/** Видимая подсказка под заголовком: как читать новые элементы графика. */
function noteOf(key: string, bundle: PlotBundle, t: T, letters = true): string | null {
  const notes: string[] = [];
  const means = key === "means_ci" ? bundle.means_ci : key.startsWith("bar_means") ? bundle.bar_means : undefined;
  if (letters && means?.letters) {
    notes.push(t(means.letters_kind === "scott_knott" ? "plots.note.cldSk"
      : means.letters_adjusted ? "plots.note.cldAdjusted" : "plots.note.cldLsd"));
  }
  if (key === "boxplot" && bundle.boxplot?.means) {
    notes.push(t(bundle.boxplot.points ? "plots.note.boxPoints" : "plots.note.box"));
  }
  if (key.startsWith("bar_means") && bundle.bar_means?.points) notes.push(t("plots.note.meanPoints"));
  if (key === "qq" && bundle.qq?.band) notes.push(t("plots.note.qqBand"));
  if (key === "residual_vs_fitted" && bundle.residual_vs_fitted?.smooth) notes.push(t("plots.note.loess"));
  if (key === "residual_vs_fitted" && bundle.field_note) {
    const f = bundle.field_note;
    notes.push(t(`plots.note.field_${f.reason}`).replace("{row}", f.cell?.[0] ?? "").replace("{col}", f.cell?.[1] ?? "")
      .replace("{lines}", f.lines.join(", ")));
  }
  if (key === "residual_vs_order") notes.push(t("plots.note.order"));
  if (key === "field_map") notes.push(t("plots.note.field"));
  if (key === "quantile_qq") notes.push(t("plots.note.quantile"));
  if (key === "rootogram") notes.push(t("plots.note.rootogram"));
  if (key === "mean_variance") notes.push(t("plots.note.mean_variance"));
  if (key === "tweedie_profile") notes.push(t("plots.note.tweedie_profile"));
  if (key === "zero_share") notes.push(t("plots.note.zero_share"));
  if (key === "superplot") notes.push(t("plots.note.superplot"));
  if (key === "profiles") notes.push(t("plots.note.profilesBand"));
  if (key === "coefficients") notes.push(t("plots.note.coefficients"));
  if (key === "mosaic") notes.push(t("plots.note.mosaic"));
  if (key === "survival") notes.push(t("plots.note.survival"));
  if ((key === "partial_before" || key === "partial_after") && bundle.partial) notes.push(partialNote(key, bundle.partial, t));
  if (key === "censored") notes.push(t("plots.note.censored"));
  if (key === "cdf") notes.push(t("plots.note.cdf"));
  if (key === "serial_line" || key === "serial_acf" || key === "raters_table" || key === "raters_use"
    || key === "icc_objects" || key === "icc_shift" || key === "bland_limits" || key === "bland_line"
    || key === "kendall_line" || key === "cochran_shares" || key === "cochran_answers") notes.push(t(`plots.note.${key}`));
  if (key === "qq" && bundle.censored) notes.push(t("plots.note.censoredQq"));
  if (key === "predictive") notes.push(t("plots.note.predictive"));
  if (key === "schoenfeld_0") notes.push(t("plots.note.schoenfeld"));
  if (key === "partial_0") notes.push(t("plots.note.partial"));
  if (key === "vif") notes.push(t("plots.note.vif"));
  if (key.startsWith("gge_") || key.startsWith("ammi") || key.startsWith("pca_")
    || key.startsWith("lda_") || key.startsWith("cluster_") || key.startsWith("path_")) notes.push(t(`plots.note.${key}`));
  if (key === "means_ci" && bundle.means_ci?.numeric) notes.push(t("plots.note.numericMeans"));
  if (key === "differences" && bundle.differences?.kind === "ratio") notes.push(t("plots.note.ratioLog"));
  if (key === "differences" && bundle.differences?.axis === "axis.rankDiff") notes.push(t("plots.note.rankDiff"));
  if (key === "estimation") notes.push(t(bundle.differences?.center === "median" ? "plots.note.estimationMedian" : "plots.note.estimation"));
  if (key === "boxplot" && bundle.boxplot?.density) notes.push(t("plots.note.cloud"));
  if (key.startsWith("caterpillar")) notes.push(t("plots.note.caterpillar"));
  if (key === "blup_qq") notes.push(t("plots.note.blupQq"));
  if (key === "binned") notes.push(t("plots.note.binned"));
  if (key === "residual_vs_previous") notes.push(t("plots.note.previous"));
  if ((key === "means_ci" && bundle.means_ci?.lsd) || (key.startsWith("bar_means") && bundle.bar_means?.lsd)) {
    notes.push(t("plots.note.lsd"));
  }
  return notes.length ? notes.join(" ") : null;
}

/** Где в значении точки номер строки Excel — у графиков, точки которых его несут. */
function rowSlot(key: string, bundle: PlotBundle): number | null {
  if (key === "residual_vs_order") return 0;
  if (key === "superplot") return 3;
  if (key === "field_map") return 4;
  if (key === "residual_vs_fitted" || key === "residual_vs_previous") {
    return bundle.residual_vs_fitted?.rows ? 2 : null;
  }
  if (key.startsWith("extra_") || key === "boxplot" || key.startsWith("bar_means") || key === "estimation") return 2;
  return null;
}

/**
 * Связанная подсветка: кольцо вокруг точек выбранной строки на каждом графике,
 * где эта строка есть (те же оси, что у исходной серии).
 */
function withRowRing(option: Option, slot: number, row: number): Option {
  const series = ((option as any).series ?? []) as any[];
  const rings: Record<string, unknown>[] = [];
  for (const s of series) {
    const pts = (s.data ?? []).map((d: any) => (Array.isArray(d) ? d : d?.value))
      .filter((v: unknown) => Array.isArray(v) && (v as number[])[slot] === row);
    if (pts.length) {
      rings.push({ type: "scatter", silent: true, z: 20, xAxisIndex: s.xAxisIndex ?? 0, yAxisIndex: s.yAxisIndex ?? 0,
        data: pts.map((v: number[]) => [v[0], v[1]]), symbolSize: 17,
        itemStyle: { color: "transparent", borderColor: c.text, borderWidth: 2.5 } });
    }
  }
  return rings.length ? { ...(option as any), series: [...series, ...rings] } : option;
}

/** Тот же набор без букв CLD (переключатель «Буквы» выключен). */
function withoutLetters(b: PlotBundle): PlotBundle {
  const strip = <X extends { letters?: unknown }>(x: X | undefined) => (x ? { ...x, letters: undefined } : x);
  return { ...b, means_ci: strip(b.means_ci), bar_means: strip(b.bar_means) };
}

export function Plots({ bundle: full }: { bundle: PlotBundle }) {
  const t = useT();
  const [letters, setLetters] = useState(true);
  const [picked, setPicked] = useState<number | null>(null);
  const hasLetters = !!(full.means_ci?.letters || full.bar_means?.letters);
  const bundle = letters ? full : withoutLetters(full);
  const items = [...summaryItems(bundle, t), ...diagnosticItems(bundle, t)];
  if (bundle.overview) return <OverviewPlots ov={bundle.overview} />;
  if (items.length === 0) return null;

  return (
    // minmax(0, 1fr): колонка не шире контейнера, иначе после сужения окна (поворота
    // телефона) она держит ширину уже нарисованного графика и chart.resize() её не уменьшит.
    <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr)", gap: "1.5rem", marginTop: "1rem" }}>
      {picked !== null && (
        <div role="status" style={{ position: "sticky", top: 0, zIndex: 2, background: c.panel, fontSize: "0.85rem",
          border: `1px solid ${c.border}`, borderRadius: 6, padding: "0.3rem 0.6rem" }}>
          {t("plots.picked").replace("{row}", String(picked))}{" "}
          <button type="button" onClick={() => setPicked(null)} style={{ border: "none", background: "transparent",
            color: c.accent, cursor: "pointer", padding: 0 }}>{t("plots.unpick")}</button>
        </div>
      )}
      {items.map(({ key, title, option: base, height }) => {
        const slot = rowSlot(key, bundle);
        const option = slot !== null && picked !== null ? withRowRing(base, slot, picked) : base;
        const onPick = slot === null ? undefined : (v: unknown) => {
          const row = Array.isArray(v) ? v[slot] : undefined;
          if (typeof row === "number" && row > 0) setPicked(row === picked ? null : row);
        };
        const summary = chartSummary(key, bundle, t);
        const note = noteOf(key, full, t, letters);
        const lettersHere = hasLetters && ((key === "means_ci" && full.means_ci?.letters)
          || (key.startsWith("bar_means") && full.bar_means?.letters));
        return (
          <div key={key}>
            <div style={{ fontSize: "0.9rem", fontWeight: 600, marginBottom: "0.4rem", color: c.text }}>
              {title}
            </div>
            {lettersHere && (
              <label style={{ fontSize: "0.82rem", color: c.text, display: "block", margin: "0 0 0.3rem" }}>
                <input type="checkbox" checked={letters} onChange={(e) => setLetters(e.target.checked)} />{" "}
                {t("plots.lettersToggle")}
              </label>
            )}
            {note && <p style={{ fontSize: "0.8rem", color: c.muted, margin: "-0.2rem 0 0.4rem" }}>{note}</p>}
            <Chart option={option} height={height} title={title} fileName={`biostat_${key}`}
              label={summary ? `${title}. ${summary}` : title} onPick={onPick} />
          </div>
        );
      })}
    </div>
  );
}
