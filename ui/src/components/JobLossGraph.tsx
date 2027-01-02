'use client';

import { Job } from '@prisma/client';
import useJobLossLog, { LossSeries } from '@/hooks/useJobLossLog';
import { useMemo, useState, useEffect, useRef, useCallback } from 'react';
import uPlot from 'uplot';
import 'uplot/dist/uPlot.min.css';
import { openConfirm } from '@/components/ConfirmModal';

interface Props {
  job: Job;
}

function formatNum(v: number) {
  if (!Number.isFinite(v)) return '';
  if (v === 0) return '0';
  const abs = Math.abs(v);
  // Very small / very large magnitudes read better as exponents (e.g. 1.00e-5)
  // than as long decimal strings like 0.0000100.
  if (abs < 1e-3 || abs >= 1e6) return v.toExponential(2);
  if (abs >= 1000) return v.toFixed(0);
  if (abs >= 10) return v.toFixed(3);
  if (abs >= 1) return v.toFixed(4);
  return v.toPrecision(4);
}

function clamp01(x: number) {
  return Math.max(0, Math.min(1, x));
}

// Fallback canvas height used before the container has been measured.
const FALLBACK_CANVAS_HEIGHT = 360;
const MIN_CANVAS_HEIGHT = 160;

// Compute canvas size so uPlot's canvas + its HTML legend fit inside `host`.
// `host` should be a layout-controlled wrapper (NOT the uPlot mount node, since
// uPlot's stylesheet sets `width: min-content` on its mount node).
function computeCanvasSize(host: HTMLElement): { width: number; height: number } | null {
  const { width, height } = host.getBoundingClientRect();
  if (width <= 0 || height <= 0) return null;
  const legend = host.querySelector('.u-legend') as HTMLElement | null;
  const legendH = legend?.getBoundingClientRect().height ?? 0;
  return { width, height: Math.max(MIN_CANVAS_HEIGHT, height - legendH) };
}

// One-directional bias-corrected EMA. The accumulator starts at 0 and each
// output is divided by w = 1-(1-alpha)^n (n = valid points seen so far) so early
// outputs reflect the running mean rather than the raw accumulator. `w` doubles
// as a confidence weight (→0 with one point seen, →1 once warmed up) used to
// combine the two passes below. Nulls are preserved as gaps and do not advance
// the average. `reverse` walks the series back-to-front (the backward pass).
function emaPass(
  ys: (number | null)[],
  alpha: number,
  reverse: boolean,
): { vals: (number | null)[]; weights: number[] } {
  const vals: (number | null)[] = new Array(ys.length).fill(null);
  const weights: number[] = new Array(ys.length).fill(0);
  let s = 0; // raw EMA accumulator
  let n = 0; // valid points incorporated so far
  const start = reverse ? ys.length - 1 : 0;
  const step = reverse ? -1 : 1;
  for (let i = start; i >= 0 && i < ys.length; i += step) {
    const v = ys[i];
    if (v === null || !Number.isFinite(v)) continue;
    s = alpha * (v as number) + (1 - alpha) * s;
    n += 1;
    const w = 1 - Math.pow(1 - alpha, n);
    vals[i] = s / w;
    weights[i] = w;
  }
  return { vals, weights };
}

// Zero-phase (forward-backward) EMA, combined by each pass's confidence weight.
// A one-sided EMA pins the first point to its raw value and the last point is a
// pure causal (lagging) estimate. Running a forward and backward pass and
// blending them by how much data each has seen at that index gives the best of
// both: at the start the forward pass has ~1 point (distrusted) so the
// backward, future-informed pass dominates; at the latest points the backward
// pass has ~1 point so the forward (causal) estimate dominates; the middle is
// ~50/50, which also cancels EMA's lag. Nulls stay null (both passes align).
function emaWithNulls(ys: (number | null)[], alpha: number): (number | null)[] {
  const fwd = emaPass(ys, alpha, false);
  const bwd = emaPass(ys, alpha, true);
  const out: (number | null)[] = new Array(ys.length);
  for (let i = 0; i < ys.length; i++) {
    const f = fwd.vals[i];
    const b = bwd.vals[i];
    if (f === null || b === null) {
      out[i] = null;
      continue;
    }
    const wf = fwd.weights[i];
    const wb = bwd.weights[i];
    const wsum = wf + wb;
    out[i] = wsum > 0 ? (wf * (f as number) + wb * (b as number)) / wsum : ((f as number) + (b as number)) / 2;
  }
  return out;
}

// Hue order is deliberate: adjacent slots are maximally separated for
// colorblind viewers, validated against the gray-950 chart surface.
const PALETTE = [
  'rgba(57,135,229,1)', // blue
  'rgba(0,131,0,1)', // green
  'rgba(213,81,129,1)', // magenta
  'rgba(201,133,0,1)', // yellow
  'rgba(25,158,112,1)', // aqua
  'rgba(217,89,38,1)', // orange
  'rgba(144,133,233,1)', // violet
  'rgba(230,103,103,1)', // red
];

// Persisted, per-URL graph settings. Sliders + display toggles + which loss
// series are visible. Zoom / highlighted window is intentionally NOT persisted.
interface PersistedSettings {
  useLogScale: boolean;
  showTrend: boolean;
  smoothing: number;
  plotStride: number;
  clipOutliers: boolean;
  enabled: Record<string, boolean>;
}

// Key by the exact URL so each job remembers its own settings independently.
function settingsStorageKey(): string | null {
  if (typeof window === 'undefined') return null;
  return `jobLossGraph:${window.location.pathname}${window.location.search}`;
}

function dulledColor(rgba: string): string {
  const m = rgba.match(/rgba?\((\d+),(\d+),(\d+)/);
  if (!m) return 'rgba(120,120,120,1)';
  const r = Math.round(Number(m[1]) * 0.55);
  const g = Math.round(Number(m[2]) * 0.55);
  const b = Math.round(Number(m[3]) * 0.55);
  return `rgba(${r},${g},${b},1)`;
}

export default function JobLossGraph({ job }: Props) {
  const { series, lossKeys, status, refreshLoss, deleteRange } = useJobLossLog(job.id, 2000);

  // Controls
  const [useLogScale, setUseLogScale] = useState(false);
  const [showTrend, setShowTrend] = useState(false);

  // 0..100 slider. 100 = no smoothing, 0 = heavy smoothing.
  const [smoothing, setSmoothing] = useState(80);

  // UI-only downsample for rendering speed
  const [plotStride, setPlotStride] = useState(1);

  // show only last N points in the chart (0 = all)
  const [windowSize] = useState<number>(0);

  // quick y clipping for readability
  const [clipOutliers, setClipOutliers] = useState(false);

  // which loss series are enabled (default: all enabled)
  const [enabled, setEnabled] = useState<Record<string, boolean>>({});

  const [isZoomed, setIsZoomed] = useState(false);
  const [hoveredKey, setHoveredKey] = useState<string | null>(null);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [seriesSearch, setSeriesSearch] = useState('');
  const [highlightIdx, setHighlightIdx] = useState(0);
  const pickerRef = useRef<HTMLDivElement>(null);
  const searchInputRef = useRef<HTMLInputElement>(null);
  // Refs keep zoom window and hover state accessible to uPlot hooks without recreating.
  const isZoomedRef = useRef(false);
  const zoomRangeRef = useRef<{ min: number; max: number } | null>(null);
  const hoveredKeyRef = useRef<string | null>(null);

  // Gate persistence writes until we've loaded any stored settings, so the
  // initial defaults don't clobber what was saved before the load effect runs.
  const [hydrated, setHydrated] = useState(false);

  // Restored series selection, kept so the lossKeys-sync effect can honor it for
  // keys that arrive after load rather than falling back to the default.
  const persistedEnabledRef = useRef<Record<string, boolean> | null>(null);

  // Load persisted settings for this job's URL. Re-runs when the job changes
  // (navigating between jobs) so each URL restores its own saved state.
  useEffect(() => {
    setHydrated(false);
    persistedEnabledRef.current = null;
    zoomRangeRef.current = null;
    isZoomedRef.current = false;
    hoveredKeyRef.current = null;
    setIsZoomed(false);
    setHoveredKey(null);
    setPickerOpen(false);
    setSeriesSearch('');
    const key = settingsStorageKey();
    if (!key) {
      setHydrated(true);
      return;
    }
    try {
      const raw = localStorage.getItem(key);
      if (raw) {
        const s = JSON.parse(raw) as Partial<PersistedSettings>;
        if (typeof s.useLogScale === 'boolean') setUseLogScale(s.useLogScale);
        if (typeof s.showTrend === 'boolean') setShowTrend(s.showTrend);
        if (typeof s.smoothing === 'number') setSmoothing(s.smoothing);
        if (typeof s.plotStride === 'number') setPlotStride(s.plotStride);
        if (typeof s.clipOutliers === 'boolean') setClipOutliers(s.clipOutliers);
        if (s.enabled && typeof s.enabled === 'object') {
          persistedEnabledRef.current = s.enabled;
          setEnabled(s.enabled);
        }
      }
    } catch {
      // ignore malformed / unavailable storage
    }
    setHydrated(true);
  }, [job.id]);

  // Persist settings whenever they change (after the initial load).
  useEffect(() => {
    if (!hydrated) return;
    const key = settingsStorageKey();
    if (!key) return;
    try {
      const payload: PersistedSettings = { useLogScale, showTrend, smoothing, plotStride, clipOutliers, enabled };
      localStorage.setItem(key, JSON.stringify(payload));
    } catch {
      // ignore unavailable storage
    }
  }, [hydrated, useLogScale, showTrend, smoothing, plotStride, clipOutliers, enabled]);

  // keep enabled map in sync with discovered keys. "loss/loss" and "val/loss"
  // are on by default; every other metric starts deactivated (user can toggle
  // it on).
  useEffect(() => {
    // Nothing discovered yet — don't prune, or we'd wipe a restored selection
    // before the keys have loaded.
    if (lossKeys.length === 0) return;
    setEnabled(prev => {
      const next = { ...prev };
      for (const k of lossKeys) {
        if (next[k] === undefined)
          next[k] = persistedEnabledRef.current?.[k] ?? (k === 'loss/loss' || k === 'val/loss');
      }
      for (const k of Object.keys(next)) {
        if (!lossKeys.includes(k)) delete next[k];
      }
      return next;
    });
  }, [lossKeys]);

  // Keys not yet in `enabled` (data and keys now arrive in the same render,
  // before the sync effect above has run) take their default here rather than
  // rendering as enabled and getting pruned a frame later.
  const activeKeys = useMemo(
    () =>
      lossKeys.filter(
        k => enabled[k] ?? persistedEnabledRef.current?.[k] ?? (k === 'loss/loss' || k === 'val/loss'),
      ),
    [lossKeys, enabled],
  );

  // Assign palette slots sequentially across activeKeys so displayed series get
  // distinct colors in order instead of colliding via inactive slots.
  const colorByKey = useMemo(() => {
    const m: Record<string, string> = {};
    activeKeys.forEach((k, i) => {
      m[k] = PALETTE[i % PALETTE.length];
    });
    return m;
  }, [activeKeys]);

  const activeSet = useMemo(() => new Set(activeKeys), [activeKeys]);

  const filteredPickerKeys = useMemo(() => {
    const tokens = seriesSearch.trim().toLowerCase().split(/\s+/).filter(Boolean);
    if (tokens.length === 0) return lossKeys;
    return lossKeys.filter(k => {
      const lower = k.toLowerCase();
      return tokens.every(t => lower.includes(t));
    });
  }, [lossKeys, seriesSearch]);

  useEffect(() => {
    setHighlightIdx(0);
  }, [seriesSearch, pickerOpen]);

  useEffect(() => {
    if (!pickerOpen) {
      setHoveredKey(null);
      return;
    }
    searchInputRef.current?.focus();
    const onPointerDown = (e: MouseEvent) => {
      if (pickerRef.current && !pickerRef.current.contains(e.target as Node)) {
        setPickerOpen(false);
      }
    };
    document.addEventListener('mousedown', onPointerDown);
    return () => document.removeEventListener('mousedown', onPointerDown);
  }, [pickerOpen]);

  useEffect(() => {
    if (hoveredKey && !activeSet.has(hoveredKey)) {
      setHoveredKey(null);
    }
  }, [activeSet, hoveredKey]);

  const toggleSeries = useCallback((k: string) => {
    setEnabled(prev => {
      const current = prev[k] ?? persistedEnabledRef.current?.[k] ?? (k === 'loss/loss' || k === 'val/loss');
      return { ...prev, [k]: !current };
    });
  }, []);

  const removeSeries = useCallback((k: string) => {
    setEnabled(prev => ({ ...prev, [k]: false }));
    setHoveredKey(prev => (prev === k ? null : prev));
  }, []);

  // Build uPlot-aligned data + series configs.
  const built = useMemo(() => {
    const stride = Math.max(1, plotStride | 0);
    const t = clamp01(smoothing / 100);
    const alpha = 1.0 - t * 0.98; // 1.0 -> 0.02
    const fullAlpha = 0.005;

    // Union of all steps across active series.
    const stepSet = new Set<number>();
    for (const key of activeKeys) {
      const s: LossSeries | undefined = series[key];
      if (!s) continue;
      for (let i = 0; i < s.steps.length; i++) {
        if (useLogScale && s.values[i] <= 0) continue;
        stepSet.add(s.steps[i]);
      }
    }
    let xs = Array.from(stepSet).sort((a, b) => a - b);
    if (stride > 1) xs = xs.filter((_, i) => i % stride === 0);
    if (windowSize > 0 && xs.length > windowSize) xs = xs.slice(xs.length - windowSize);

    const xsSet = new Set(xs);

    const data: (number[] | (number | null)[])[] = [xs];
    const seriesConfigs: uPlot.Series[] = [{}]; // x
    const sparseFlags: boolean[] = [];

    // Each metric gets its own y-scale (so unrelated magnitudes auto-range
    // independently) plus a matching colored axis.
    const scales: uPlot.Scales = { x: { time: false } };
    const axes: uPlot.Axis[] = [
      {
        stroke: 'rgba(255,255,255,0.55)',
        grid: { stroke: 'rgba(255,255,255,0.06)' },
        ticks: { stroke: 'rgba(255,255,255,0.15)' },
      },
    ];

    // Data columns belonging to each scale, for per-scale clip percentiles.
    const scaleArrays: Record<string, (number | null)[][]> = {};

    for (let ki = 0; ki < activeKeys.length; ki++) {
      const key = activeKeys[ki];
      const scaleKey = `y::${key}`;
      const s: LossSeries = series[key] ?? { steps: [], values: [] };
      const map = new Map<number, number>();
      for (let i = 0; i < s.steps.length; i++) {
        const v = s.values[i];
        if (useLogScale && v <= 0) continue;
        if (!xsSet.has(s.steps[i])) continue;
        map.set(s.steps[i], v);
      }
      const raw: (number | null)[] = xs.map(s => (map.has(s) ? (map.get(s) as number) : null));
      // Metrics logged less often than every step are null at most x positions.
      // With spanGaps:false and points hidden they'd render as nothing, so
      // sparse series bridge their gaps and fall back to uPlot's default point
      // markers (auto-shown when points are far apart, incl. isolated ones).
      const sparse = map.size < xs.length;
      sparseFlags.push(sparse);
      const smooth = emaWithNulls(raw, alpha);
      const fullSmooth = emaWithNulls(raw, fullAlpha);

      const color = colorByKey[key] ?? PALETTE[0];
      const colorDull = dulledColor(color);

      const colArrays: (number | null)[][] = [];

      // Main series: smoothed by the slider (slider at 100% = raw), always shown.
      data.push(smooth);
      seriesConfigs.push({
        label: key,
        scale: scaleKey,
        stroke: color,
        width: 2,
        spanGaps: sparse,
        points: sparse ? { size: 6 } : { show: false },
        value: (_u, value) => formatNum(value),
      });
      colArrays.push(smooth);

      if (showTrend) {
        data.push(fullSmooth);
        seriesConfigs.push({
          label: `${key} (trend)`,
          scale: scaleKey,
          stroke: colorDull,
          width: 2.5,
          spanGaps: sparse,
          points: { show: false },
          value: (_u, value) => formatNum(value),
        });
        colArrays.push(fullSmooth);
      }

      scaleArrays[scaleKey] = colArrays;

      scales[scaleKey] = {
        distr: useLogScale ? 3 : 1,
        range: (_u, dataMin, dataMax) => {
          const c = yClipRef.current?.[scaleKey];
          const min = c ? c.min : dataMin;
          const max = c ? c.max : dataMax;
          if (min == null || max == null) return [null, null];
          // uPlot's log tick generator (logAxisSplits) assumes the scale min
          // sits on a magnitude boundary — its default log range snaps via
          // rangeLog before ticks are computed. Handing it raw data extents
          // can wedge its split loop into an endless push (RangeError:
          // Invalid array length + frozen UI) when the min lands just below
          // a power of 10. Snap the same way uPlot's default does.
          if (useLogScale) return uPlot.rangeLog(min, max, 10, false);
          return [min, max];
        },
      };

      axes.push({
        scale: scaleKey,
        side: ki % 2 === 0 ? 3 : 1, // alternate left / right
        stroke: color,
        label: key,
        labelSize: 14,
        // Only the first scale draws gridlines; overlaying grids from multiple
        // independent scales would be unreadable.
        grid: { show: ki === 0, stroke: 'rgba(255,255,255,0.06)' },
        ticks: { stroke: 'rgba(255,255,255,0.15)' },
        size: 60,
        values: (_u, ticks) => ticks.map(tk => formatNum(tk)),
      });
    }

    // y-domain clipping (2nd–98th percentile), computed per scale.
    let yClip: Record<string, { min: number; max: number }> | null = null;
    if (clipOutliers && xs.length >= 10) {
      yClip = {};
      for (const scaleKey of Object.keys(scaleArrays)) {
        const vals: number[] = [];
        for (const arr of scaleArrays[scaleKey]) {
          for (const v of arr) {
            if (v !== null && Number.isFinite(v)) vals.push(v as number);
          }
        }
        if (vals.length >= 10) {
          vals.sort((a, b) => a - b);
          const lo = vals[Math.floor(vals.length * 0.02)];
          const hi = vals[Math.ceil(vals.length * 0.98) - 1];
          if (Number.isFinite(lo) && Number.isFinite(hi) && lo !== hi) {
            yClip[scaleKey] = { min: lo, max: hi };
          }
        }
      }
    }

    return { data: data as uPlot.AlignedData, seriesConfigs, scales, axes, yClip, sparseFlags };
  }, [series, activeKeys, colorByKey, smoothing, plotStride, windowSize, useLogScale, showTrend, clipOutliers]);

  // Layout wrapper we measure for sizing — uPlot collapses its own mount node
  // to width:min-content, so we can't read sizes off it.
  const chartHostRef = useRef<HTMLDivElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const uplotRef = useRef<uPlot | null>(null);

  // Latest per-scale yClip read by the y-scale range fns — kept current via effect.
  const yClipRef = useRef<Record<string, { min: number; max: number }> | null>(null);
  useEffect(() => {
    yClipRef.current = built.yClip;
  }, [built.yClip]);

  useEffect(() => {
    isZoomedRef.current = isZoomed;
  }, [isZoomed]);

  // Structural recreate key — recreate uPlot only when the series shape or
  // axis distribution changes. Data updates go through setData.
  const hasData = (built.data[0]?.length ?? 0) > 1;
  // Sparsity is part of the key because spanGaps/points live in the series
  // configs, which setData alone won't refresh.
  const sparseKey = built.sparseFlags.map(s => (s ? 1 : 0)).join('');
  const structuralKey = useMemo(
    () => `${activeKeys.join('|')}|trend=${showTrend}|log=${useLogScale}|has=${hasData}|sparse=${sparseKey}`,
    [activeKeys, showTrend, useLogScale, hasData, sparseKey],
  );

  useEffect(() => {
    if (uplotRef.current) {
      uplotRef.current.destroy();
      uplotRef.current = null;
    }
    if (!containerRef.current || !chartHostRef.current) return;
    if (!hasData) return;

    const savedZoom = zoomRangeRef.current;
    // Ignore the initial full-range setScale emitted inside `new uPlot` so it doesn't wipe savedZoom.
    let initializing = true;

    const host = chartHostRef.current;
    const rect = host.getBoundingClientRect();
    const initialHeight = rect.height > 0 ? Math.max(MIN_CANVAS_HEIGHT, rect.height - 40) : FALLBACK_CANVAS_HEIGHT;
    const opts: uPlot.Options = {
      width: rect.width || 800,
      height: initialHeight,
      padding: [12, 16, 0, 4],
      series: built.seriesConfigs,
      scales: built.scales,
      axes: built.axes,
      cursor: {
        drag: { x: true, y: false, setScale: true },
        points: { size: 6 },
      },
      legend: { show: true },
      hooks: {
        setScale: [
          (u, key) => {
            if (initializing || key !== 'x') return;
            const xs = u.data[0] as number[];
            if (!xs || !xs.length) return;
            const sx = u.scales.x;
            const zoomed = sx.min != null && sx.max != null && (sx.min !== xs[0] || sx.max !== xs[xs.length - 1]);
            zoomRangeRef.current = zoomed ? { min: sx.min as number, max: sx.max as number } : null;
            isZoomedRef.current = zoomed;
            setIsZoomed(zoomed);
          },
        ],
        draw: [
          u => {
            const key = hoveredKeyRef.current;
            if (!key) return;
            const targetScale = `y::${key}`;
            const xs = u.data[0] as number[];
            if (!xs || xs.length === 0) return;

            const xMin = u.scales.x.min;
            const xMax = u.scales.x.max;
            if (xMin == null || xMax == null) return;

            const { ctx, bbox } = u;
            const dpr = u.width > 0 ? ctx.canvas.width / u.width : 1;

            let lo = 0;
            let hi = xs.length - 1;
            while (lo < hi) {
              const mid = (lo + hi) >> 1;
              if (xs[mid] < xMin) lo = mid + 1;
              else hi = mid;
            }
            const startIdx = Math.max(0, lo - 1);

            lo = startIdx;
            hi = xs.length - 1;
            while (lo < hi) {
              const mid = (lo + hi + 1) >> 1;
              if (xs[mid] > xMax) hi = mid - 1;
              else lo = mid;
            }
            const endIdx = Math.min(xs.length - 1, lo + 1);

            ctx.save();
            ctx.beginPath();
            ctx.rect(bbox.left, bbox.top, bbox.width, bbox.height);
            ctx.clip();
            ctx.globalAlpha = 1;
            ctx.lineJoin = 'round';
            ctx.lineCap = 'round';

            for (let si = 1; si < u.series.length; si++) {
              const s = u.series[si];
              if (!s.show || s.scale !== targetScale) continue;
              const ys = u.data[si] as (number | null)[];
              if (!ys) continue;

              const stroke = typeof s.stroke === 'function' ? s.stroke(u, si) : s.stroke;
              if (!stroke) continue;

              const spanGaps = s.spanGaps === true;
              const baseWidth = typeof s.width === 'number' ? s.width : 2;
              const pts: { px: number; py: number }[] = [];

              ctx.beginPath();
              let drawing = false;

              // Include nearest non-null neighbors outside the zoom window so bridged sparse segments cross edges cleanly.
              if (spanGaps) {
                for (let p = startIdx - 1; p >= 0; p--) {
                  const y = ys[p];
                  if (y != null && Number.isFinite(y)) {
                    const px = u.valToPos(xs[p], 'x', true);
                    const py = u.valToPos(y, targetScale, true);
                    if (Number.isFinite(px) && Number.isFinite(py)) {
                      ctx.moveTo(px, py);
                      drawing = true;
                    }
                    break;
                  }
                }
              }

              for (let i = startIdx; i <= endIdx; i++) {
                const y = ys[i];
                if (y == null || !Number.isFinite(y)) {
                  if (!spanGaps) drawing = false;
                  continue;
                }
                const px = u.valToPos(xs[i], 'x', true);
                const py = u.valToPos(y, targetScale, true);
                if (!Number.isFinite(px) || !Number.isFinite(py)) {
                  if (!spanGaps) drawing = false;
                  continue;
                }
                if (spanGaps) pts.push({ px, py });
                if (!drawing) {
                  ctx.moveTo(px, py);
                  drawing = true;
                } else {
                  ctx.lineTo(px, py);
                }
              }

              if (spanGaps && drawing) {
                for (let q = endIdx + 1; q < xs.length; q++) {
                  const y = ys[q];
                  if (y != null && Number.isFinite(y)) {
                    const px = u.valToPos(xs[q], 'x', true);
                    const py = u.valToPos(y, targetScale, true);
                    if (Number.isFinite(px) && Number.isFinite(py)) {
                      ctx.lineTo(px, py);
                    }
                    break;
                  }
                }
              }

              ctx.strokeStyle = stroke;
              ctx.lineWidth = (baseWidth + 0.75) * dpr;
              ctx.stroke();

              if (spanGaps && pts.length > 0 && s.points?.show !== false) {
                const spacing = pts.length > 1 ? bbox.width / dpr / pts.length : Infinity;
                if (spacing >= 12 || pts.length === 1) {
                  const r = 3 * dpr;
                  ctx.fillStyle = stroke;
                  for (const pt of pts) {
                    ctx.beginPath();
                    ctx.arc(pt.px, pt.py, r, 0, Math.PI * 2);
                    ctx.fill();
                  }
                }
              }
            }

            ctx.restore();
          },
        ],
      },
    };

    const u = new uPlot(opts, built.data, containerRef.current);
    uplotRef.current = u;
    initializing = false;

    const xs = built.data[0] as number[];
    if (savedZoom && xs && xs.length > 1) {
      const min = Math.max(xs[0], savedZoom.min);
      const max = Math.min(xs[xs.length - 1], savedZoom.max);
      if (min < max && (min !== xs[0] || max !== xs[xs.length - 1])) {
        u.setScale('x', { min, max });
      } else {
        zoomRangeRef.current = null;
        isZoomedRef.current = false;
        setIsZoomed(false);
      }
    } else {
      zoomRangeRef.current = null;
      isZoomedRef.current = false;
      setIsZoomed(false);
    }

    // Right-size the canvas against the legend height so it fills the remaining
    // vertical space. Defer to the next frame: the legend's height depends on
    // how many series wrap, and that layout isn't settled synchronously after
    // construction — measuring now would read a stale height (the bug that
    // previously required a manual resize to correct).
    const raf = requestAnimationFrame(() => {
      const inst = uplotRef.current;
      if (!inst) return;
      const fitted = computeCanvasSize(host);
      if (fitted) inst.setSize(fitted);
    });

    return () => {
      cancelAnimationFrame(raf);
      uplotRef.current?.destroy();
      uplotRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [structuralKey]);

  // Bring hovered active series to front without recreating uPlot or altering zoom.
  useEffect(() => {
    hoveredKeyRef.current = hoveredKey;
    const u = uplotRef.current;
    if (!u) return;
    const targetScale = hoveredKey ? `y::${hoveredKey}` : null;
    for (let i = 1; i < u.series.length; i++) {
      const s = u.series[i];
      s.alpha = !targetScale || s.scale === targetScale ? 1 : 0.22;
    }
    u.redraw(false, false);
  }, [hoveredKey, structuralKey]);

  // Push new data without recreating — preserves zoom & cursor state.
  useEffect(() => {
    const u = uplotRef.current;
    if (!u || u.data === built.data) return;
    // When zoomed, pass resetScales=false so the user's view stays put. uPlot
    // skips its commit() in that branch though, so force a redraw to actually
    // re-render the new smoothed/strided values within the zoom window.
    if (isZoomedRef.current) {
      u.setData(built.data, false);
      u.redraw(true, true);
    } else {
      u.setData(built.data, true);
    }
  }, [built]);

  // Resize observer — fit canvas to the wrapper's available space minus the
  // HTML legend uPlot renders below it. Observe the layout wrapper, not the
  // uPlot mount node (which uPlot pins to width:min-content).
  // Re-runs on `hasData` because the observed element only exists once data
  // has loaded (see the `!hasData` branch below).
  useEffect(() => {
    const el = chartHostRef.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      const u = uplotRef.current;
      if (!u) return;
      const fitted = computeCanvasSize(el);
      if (fitted) u.setSize(fitted);
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [hasData]);

  const handleResetZoom = useCallback(() => {
    const u = uplotRef.current;
    zoomRangeRef.current = null;
    isZoomedRef.current = false;
    setIsZoomed(false);
    if (!u) return;
    const xs = u.data[0] as number[];
    if (!xs || !xs.length) return;
    u.setScale('x', { min: xs[0], max: xs[xs.length - 1] });
  }, []);

  const [deleting, setDeleting] = useState(false);

  // Delete every logged step inside the current zoom window, then zoom back out.
  const handleDeleteSelectedRange = useCallback(() => {
    const u = uplotRef.current;
    if (!u) return;
    const xs = u.data[0] as number[];
    if (!xs || !xs.length) return;
    const sx = u.scales.x;
    if (sx.min == null || sx.max == null) return;
    // Snap the visible window to whole steps that actually fall inside it.
    const minStep = Math.ceil(sx.min);
    const maxStep = Math.floor(sx.max);
    if (minStep > maxStep) return;
    const count = xs.filter(x => x >= minStep && x <= maxStep).length;

    openConfirm({
      title: 'Delete Selected Range',
      message: `Permanently delete steps ${minStep.toLocaleString()}–${maxStep.toLocaleString()} (${count.toLocaleString()} plotted points) from the loss log for all metrics? This cannot be undone.`,
      type: 'danger',
      confirmText: 'Delete',
      onConfirm: async () => {
        setDeleting(true);
        try {
          await deleteRange(minStep, maxStep);
          // Zoom out: clear the zoom flag first so the data-update effect
          // refits the x-scale to the remaining data instead of holding the
          // old window.
          zoomRangeRef.current = null;
          isZoomedRef.current = false;
          setIsZoomed(false);
          handleResetZoom();
        } catch (e) {
          console.error('Error deleting loss range:', e);
        } finally {
          setDeleting(false);
        }
      },
    });
  }, [deleteRange, handleResetZoom]);

  const totalPoints = built.data[0]?.length ?? 0;

  return (
    <div className="bg-gray-900 rounded-xl shadow-lg overflow-hidden border border-gray-800 flex flex-col h-full">
      <div className="bg-gray-800 px-4 py-3 flex items-center justify-between shrink-0">
        <div className="flex items-center gap-2">
          <div className="h-2 w-2 rounded-full bg-blue-400" />
          <h2 className="text-gray-100 text-sm font-medium">Loss graph</h2>
          <span className="text-xs text-gray-400">
            {status === 'loading' && 'Loading...'}
            {status === 'refreshing' && 'Refreshing...'}
            {status === 'error' && 'Error'}
            {status === 'success' && hasData && `${totalPoints.toLocaleString()} steps`}
            {status === 'success' && !hasData && 'No data yet'}
          </span>
        </div>

        <button
          type="button"
          onClick={refreshLoss}
          className="px-3 py-1 rounded-md text-xs bg-gray-700/60 hover:bg-gray-700 text-gray-200 border border-gray-700"
        >
          Refresh
        </button>
      </div>

      {/* Chart */}
      <div className="px-4 pt-4 pb-4 flex-1 min-h-0 flex flex-col">
        <div
          className="bg-gray-950 rounded-lg border border-gray-800 relative select-none flex-1 min-h-0"
          style={{ minHeight: 240 }}
        >
          {!hasData ? (
            <div className="absolute inset-0 flex items-center justify-center text-sm text-gray-400">
              {status === 'error' ? 'Failed to load loss logs.' : 'Waiting for loss points...'}
            </div>
          ) : (
            <>
              {isZoomed && (
                <div className="absolute top-2 right-2 z-10 flex items-center gap-2">
                  <button
                    type="button"
                    onClick={handleDeleteSelectedRange}
                    disabled={deleting}
                    className="px-2 py-1 rounded text-xs bg-red-600/80 hover:bg-red-600 disabled:opacity-50 disabled:cursor-not-allowed text-white border border-red-500/50"
                  >
                    {deleting ? 'Deleting...' : 'Delete Selected Range'}
                  </button>
                  <button
                    type="button"
                    onClick={handleResetZoom}
                    className="px-2 py-1 rounded text-xs bg-blue-600/80 hover:bg-blue-600 text-white border border-blue-500/50"
                  >
                    Reset zoom
                  </button>
                </div>
              )}
              <div ref={chartHostRef} className="absolute top-0 left-0 right-0 bottom-2 overflow-hidden">
                <div ref={containerRef} />
              </div>
            </>
          )}
        </div>
      </div>

      {/* Controls */}
      <div className="px-4 pb-2 shrink-0">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          <div className="bg-gray-950 border border-gray-800 rounded-lg p-3">
            <label className="block text-xs text-gray-400 mb-2">Display</label>
            <div className="flex flex-wrap gap-2">
              <ToggleButton checked={showTrend} onClick={() => setShowTrend(v => !v)} label="Trend" />
              <ToggleButton checked={useLogScale} onClick={() => setUseLogScale(v => !v)} label="Log Y" />
              <ToggleButton checked={clipOutliers} onClick={() => setClipOutliers(v => !v)} label="Clip outliers" />
            </div>
          </div>

          <div ref={pickerRef} className="bg-gray-950 border border-gray-800 rounded-lg p-3 relative">
            <div className="flex items-center justify-between gap-2 mb-2">
              <div className="flex items-center gap-2">
                <label className="text-xs text-gray-400">Series</label>
                {lossKeys.length > 0 && (
                  <span className="text-[11px] text-gray-500 tabular-nums">
                    {activeKeys.length}/{lossKeys.length}
                  </span>
                )}
              </div>
              {lossKeys.length > 0 && (
                <button
                  type="button"
                  onClick={() => setPickerOpen(v => !v)}
                  className={[
                    'inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs border transition-colors',
                    pickerOpen
                      ? 'bg-blue-500/15 text-blue-300 border-blue-500/40'
                      : 'bg-gray-900 text-gray-200 border-gray-700/80 hover:bg-gray-800 hover:border-gray-600',
                  ].join(' ')}
                  aria-expanded={pickerOpen}
                >
                  <svg className="w-3.5 h-3.5" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.75">
                    <path d="M8 3.5v9M3.5 8h9" strokeLinecap="round" />
                  </svg>
                  <span>Add series</span>
                </button>
              )}
            </div>

            {lossKeys.length === 0 ? (
              <div className="text-sm text-gray-400">No loss keys found yet.</div>
            ) : activeKeys.length === 0 ? (
              <button
                type="button"
                onClick={() => setPickerOpen(true)}
                className="text-xs text-gray-400 hover:text-gray-200 transition-colors"
              >
                No active series — click to select metrics.
              </button>
            ) : (
              <div className="flex flex-wrap gap-1.5">
                {activeKeys.map(k => {
                  const isHovered = hoveredKey === k;
                  const dimmed = hoveredKey !== null && !isHovered;
                  const color = colorByKey[k];
                  return (
                    <div
                      key={k}
                      onMouseEnter={() => setHoveredKey(k)}
                      onMouseLeave={() => setHoveredKey(prev => (prev === k ? null : prev))}
                      className={[
                        'inline-flex items-center gap-1.5 pl-2.5 pr-1.5 py-1 rounded-md text-xs border transition-all cursor-default select-none',
                        isHovered
                          ? 'bg-gray-800/95 text-white border-gray-600 shadow-sm'
                          : 'bg-gray-900 text-gray-200 border-gray-800 hover:border-gray-700',
                        dimmed ? 'opacity-50' : '',
                      ].join(' ')}
                      title={k}
                    >
                      <span
                        className="inline-block h-2 w-2 rounded-full shrink-0 transition-shadow"
                        style={{
                          background: color,
                          boxShadow: isHovered ? `0 0 8px ${color}` : undefined,
                        }}
                      />
                      <span className="max-w-[220px] truncate">{k}</span>
                      <button
                        type="button"
                        onClick={() => removeSeries(k)}
                        aria-label={`Remove ${k}`}
                        className="ml-0.5 p-0.5 rounded text-gray-500 hover:text-gray-100 hover:bg-gray-700/80 transition-colors"
                      >
                        <svg className="w-3 h-3" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="1.75">
                          <path d="M3 3l6 6M9 3l-6 6" strokeLinecap="round" />
                        </svg>
                      </button>
                    </div>
                  );
                })}
              </div>
            )}

            {pickerOpen && lossKeys.length > 0 && (
              <div
                className="absolute right-0 bottom-full mb-2 w-full sm:w-80 z-30 bg-gray-900/95 backdrop-blur-md border border-gray-700/80 rounded-xl shadow-2xl overflow-hidden flex flex-col"
                onKeyDown={e => {
                  if (e.key === 'Escape') {
                    e.preventDefault();
                    setPickerOpen(false);
                  } else if (e.key === 'ArrowDown') {
                    e.preventDefault();
                    setHighlightIdx(i => (filteredPickerKeys.length ? (i + 1) % filteredPickerKeys.length : 0));
                  } else if (e.key === 'ArrowUp') {
                    e.preventDefault();
                    setHighlightIdx(i =>
                      filteredPickerKeys.length ? (i - 1 + filteredPickerKeys.length) % filteredPickerKeys.length : 0,
                    );
                  } else if (e.key === 'Enter' && filteredPickerKeys[highlightIdx]) {
                    e.preventDefault();
                    toggleSeries(filteredPickerKeys[highlightIdx]);
                  }
                }}
              >
                <div className="flex items-center gap-2 px-3 py-2 border-b border-gray-800 bg-gray-950/60">
                  <svg
                    className="w-3.5 h-3.5 text-gray-500 shrink-0"
                    viewBox="0 0 16 16"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.75"
                  >
                    <circle cx="7" cy="7" r="4.5" />
                    <path d="M10.5 10.5L14 14" strokeLinecap="round" />
                  </svg>
                  <input
                    ref={searchInputRef}
                    type="text"
                    value={seriesSearch}
                    onChange={e => setSeriesSearch(e.target.value)}
                    placeholder="Filter series..."
                    className="w-full bg-transparent text-xs text-gray-100 placeholder-gray-500 focus:outline-none"
                  />
                  {seriesSearch && (
                    <button
                      type="button"
                      onClick={() => {
                        setSeriesSearch('');
                        searchInputRef.current?.focus();
                      }}
                      aria-label="Clear search"
                      className="text-gray-500 hover:text-gray-200 p-0.5 rounded"
                    >
                      <svg className="w-3 h-3" viewBox="0 0 12 12" fill="none" stroke="currentColor" strokeWidth="1.75">
                        <path d="M3 3l6 6M9 3l-6 6" strokeLinecap="round" />
                      </svg>
                    </button>
                  )}
                </div>

                <div className="max-h-52 overflow-y-auto p-1">
                  {filteredPickerKeys.length === 0 ? (
                    <div className="px-3 py-4 text-center text-xs text-gray-500">No matching series</div>
                  ) : (
                    filteredPickerKeys.map((k, idx) => {
                      const isActive = activeSet.has(k);
                      const isHighlighted = idx === highlightIdx;
                      return (
                        <button
                          key={k}
                          type="button"
                          onClick={() => toggleSeries(k)}
                          onMouseEnter={() => {
                            setHighlightIdx(idx);
                            if (isActive) setHoveredKey(k);
                          }}
                          onMouseLeave={() => {
                            if (isActive) setHoveredKey(prev => (prev === k ? null : prev));
                          }}
                          className={[
                            'w-full flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-left text-xs transition-colors',
                            isHighlighted ? 'bg-gray-800/90' : 'hover:bg-gray-800/60',
                            isActive ? 'text-gray-100' : 'text-gray-400',
                          ].join(' ')}
                          title={k}
                        >
                          <span
                            className={[
                              'w-3.5 h-3.5 rounded flex items-center justify-center shrink-0 border transition-colors',
                              isActive
                                ? 'bg-blue-500/20 border-blue-400/70 text-blue-300'
                                : 'border-gray-700 bg-gray-950/60',
                            ].join(' ')}
                          >
                            {isActive && (
                              <svg
                                className="w-2.5 h-2.5"
                                viewBox="0 0 12 12"
                                fill="none"
                                stroke="currentColor"
                                strokeWidth="2"
                              >
                                <path d="M2.5 6.2l2.3 2.3L9.5 3.8" strokeLinecap="round" strokeLinejoin="round" />
                              </svg>
                            )}
                          </span>
                          <span
                            className="h-2 w-2 rounded-full shrink-0"
                            style={{ background: isActive ? colorByKey[k] : 'rgba(107,114,128,0.35)' }}
                          />
                          <span className="truncate flex-1">{k}</span>
                        </button>
                      );
                    })
                  )}
                </div>

                <div className="flex items-center justify-between px-2.5 py-1.5 border-t border-gray-800 bg-gray-950/70 text-[11px] text-gray-400">
                  <span className="tabular-nums">
                    {filteredPickerKeys.length} of {lossKeys.length}
                  </span>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => {
                        setEnabled(prev => {
                          const next = { ...prev };
                          for (const k of filteredPickerKeys) next[k] = true;
                          return next;
                        });
                      }}
                      className="hover:text-gray-200 transition-colors"
                    >
                      {seriesSearch.trim() ? 'Select matches' : 'All'}
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setEnabled(prev => {
                          const next = { ...prev };
                          for (const k of lossKeys) next[k] = false;
                          return next;
                        });
                        setHoveredKey(null);
                      }}
                      className="hover:text-gray-200 transition-colors"
                    >
                      Clear
                    </button>
                    <button
                      type="button"
                      onClick={() => setPickerOpen(false)}
                      className="text-blue-400 hover:text-blue-300 font-medium transition-colors"
                    >
                      Done
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className="bg-gray-950 border border-gray-800 rounded-lg p-3">
            <div className="flex items-center justify-between mb-1">
              <label className="block text-xs text-gray-400">Smoothing</label>
              <span className="text-xs text-gray-300">{smoothing}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={100}
              value={smoothing}
              onChange={e => setSmoothing(Number(e.target.value))}
              className="w-full accent-blue-500"
            />
          </div>

          <div className="bg-gray-950 border border-gray-800 rounded-lg p-3">
            <div className="flex items-center justify-between mb-1">
              <label className="block text-xs text-gray-400">Plot stride</label>
              <span className="text-xs text-gray-300">every {plotStride} pt</span>
            </div>
            <input
              type="range"
              min={1}
              max={20}
              value={plotStride}
              onChange={e => setPlotStride(Number(e.target.value))}
              className="w-full accent-blue-500"
            />
            <div className="mt-2 text-[11px] text-gray-500">UI downsample for huge runs.</div>
          </div>
        </div>
      </div>

      <style jsx global>{`
        .uplot,
        .uplot * {
          font-family: inherit;
        }
        .uplot .u-legend {
          color: rgba(255, 255, 255, 0.85);
          font-size: 12px;
          margin-top: 4px;
        }
        .uplot .u-legend th,
        .uplot .u-legend td {
          color: rgba(255, 255, 255, 0.85);
        }
        .uplot .u-legend .u-marker {
          border-radius: 2px;
        }
        .uplot .u-select {
          background: rgba(59, 130, 246, 0.15);
          border: 1px solid rgba(59, 130, 246, 0.4);
        }
      `}</style>
    </div>
  );
}

function ToggleButton({ checked, onClick, label }: { checked: boolean; onClick: () => void; label: string }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={[
        'px-3 py-1 rounded-md text-xs border transition-colors',
        checked
          ? 'bg-blue-500/10 text-blue-300 border-blue-500/30 hover:bg-blue-500/15'
          : 'bg-gray-900 text-gray-300 border-gray-800 hover:bg-gray-800/60',
      ].join(' ')}
      aria-pressed={checked}
    >
      {label}
    </button>
  );
}
