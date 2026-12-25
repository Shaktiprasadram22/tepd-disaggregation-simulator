import { useMemo } from 'react';

/** Hand-rolled SVG charts (no charting dependency). */

export interface BarSeries {
  label: string;
  color: string;
  values: (number | null)[];
}

export interface LineSeries {
  label: string;
  color: string;
  points: { x: number; y: number }[];
}

export interface StackedRow {
  label: string;
  color: string;
  segments: { label: string; color: string; value: number }[];
}

const W = 720;
const GRID = 'rgba(148, 163, 184, 0.16)';
const AXIS_TEXT = '#8b98a9';

function niceMax(max: number): number {
  if (!Number.isFinite(max) || max <= 0) return 1;
  const exp = Math.floor(Math.log10(max));
  const frac = max / 10 ** exp;
  const nice = frac <= 1 ? 1 : frac <= 2 ? 2 : frac <= 2.5 ? 2.5 : frac <= 5 ? 5 : 10;
  return nice * 10 ** exp;
}

function ticks(max: number, count = 4): number[] {
  return Array.from({ length: count + 1 }, (_, i) => (max / count) * i);
}

export function Legend({ items }: { items: { label: string; color: string }[] }) {
  return (
    <div className="legend">
      {items.map((it) => (
        <span key={it.label} className="legend-item">
          <span className="legend-swatch" style={{ background: it.color }} />
          {it.label}
        </span>
      ))}
    </div>
  );
}

interface GroupedBarProps {
  categories: string[];
  series: BarSeries[];
  yLabel: string;
  formatValue?: (v: number) => string;
  yMax?: number;
}

export function GroupedBarChart({
  categories,
  series,
  yLabel,
  formatValue = (v) => v.toFixed(0),
  yMax,
}: GroupedBarProps) {
  const H = 300;
  const pad = { top: 16, right: 16, bottom: 40, left: 62 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const max = useMemo(() => {
    if (yMax !== undefined) return yMax;
    let m = 0;
    for (const s of series)
      for (const v of s.values) if (v !== null && v > m) m = v;
    return niceMax(m);
  }, [series, yMax]);

  const groupW = categories.length ? plotW / categories.length : plotW;
  const barW = Math.min(44, (groupW * 0.72) / Math.max(1, series.length));
  const y = (v: number) => pad.top + plotH - (v / max) * plotH;

  return (
    <div>
      <Legend items={series} />
      <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label={yLabel}>
        <text x={14} y={pad.top + plotH / 2} fill={AXIS_TEXT} fontSize={12}
          textAnchor="middle" transform={`rotate(-90 14 ${pad.top + plotH / 2})`}>
          {yLabel}
        </text>
        {ticks(max).map((t) => (
          <g key={t}>
            <line x1={pad.left} x2={W - pad.right} y1={y(t)} y2={y(t)} stroke={GRID} />
            <text x={pad.left - 8} y={y(t) + 4} fill={AXIS_TEXT} fontSize={11} textAnchor="end">
              {formatValue(t)}
            </text>
          </g>
        ))}
        {categories.map((cat, ci) => {
          const groupX = pad.left + ci * groupW;
          const totalW = barW * series.length;
          const startX = groupX + (groupW - totalW) / 2;
          return (
            <g key={cat}>
              {series.map((s, si) => {
                const v = s.values[ci];
                if (v === null || v === undefined) return null;
                const h = Math.max(0, (v / max) * plotH);
                return (
                  <rect key={s.label} x={startX + si * barW + 1} y={y(v)}
                    width={Math.max(2, barW - 2)} height={h} rx={3} fill={s.color}>
                    <title>{`${cat} — ${s.label}: ${formatValue(v)}`}</title>
                  </rect>
                );
              })}
              <text x={groupX + groupW / 2} y={H - 16} fill={AXIS_TEXT}
                fontSize={12} textAnchor="middle">
                {cat}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

interface LineChartProps {
  series: LineSeries[];
  xLabel: string;
  yLabel: string;
  formatX?: (v: number) => string;
  formatY?: (v: number) => string;
}

export function LineChart({
  series,
  xLabel,
  yLabel,
  formatX = (v) => v.toFixed(0),
  formatY = (v) => v.toFixed(0),
}: LineChartProps) {
  const H = 300;
  const pad = { top: 16, right: 20, bottom: 48, left: 62 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  const { xMin, xMax, yMax } = useMemo(() => {
    let lo = Infinity;
    let hi = -Infinity;
    let ym = 0;
    for (const s of series)
      for (const p of s.points) {
        if (p.x < lo) lo = p.x;
        if (p.x > hi) hi = p.x;
        if (p.y > ym) ym = p.y;
      }
    if (!Number.isFinite(lo)) { lo = 0; hi = 1; }
    if (hi === lo) hi = lo + 1;
    return { xMin: lo, xMax: hi, yMax: niceMax(ym) };
  }, [series]);

  const x = (v: number) => pad.left + ((v - xMin) / (xMax - xMin)) * plotW;
  const y = (v: number) => pad.top + plotH - (v / yMax) * plotH;
  const xTicks = ticks(xMax - xMin).map((t) => xMin + t);

  return (
    <div>
      <Legend items={series} />
      <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label={yLabel}>
        <text x={14} y={pad.top + plotH / 2} fill={AXIS_TEXT} fontSize={12}
          textAnchor="middle" transform={`rotate(-90 14 ${pad.top + plotH / 2})`}>
          {yLabel}
        </text>
        {ticks(yMax).map((t) => (
          <g key={t}>
            <line x1={pad.left} x2={W - pad.right} y1={y(t)} y2={y(t)} stroke={GRID} />
            <text x={pad.left - 8} y={y(t) + 4} fill={AXIS_TEXT} fontSize={11} textAnchor="end">
              {formatY(t)}
            </text>
          </g>
        ))}
        {xTicks.map((t, i) => (
          <text key={i} x={x(t)} y={H - 28} fill={AXIS_TEXT} fontSize={11} textAnchor="middle">
            {formatX(t)}
          </text>
        ))}
        <text x={pad.left + plotW / 2} y={H - 6} fill={AXIS_TEXT} fontSize={12} textAnchor="middle">
          {xLabel}
        </text>
        {series.map((s) => {
          if (s.points.length === 0) return null;
          const d = s.points
            .map((p, i) => `${i === 0 ? 'M' : 'L'}${x(p.x).toFixed(1)},${y(p.y).toFixed(1)}`)
            .join(' ');
          return (
            <g key={s.label}>
              <path d={d} fill="none" stroke={s.color} strokeWidth={2.2}
                strokeLinejoin="round" strokeLinecap="round" />
              {s.points.length <= 40 &&
                s.points.map((p, i) => (
                  <circle key={i} cx={x(p.x)} cy={y(p.y)} r={3.2} fill={s.color}>
                    <title>{`${s.label} @ ${formatX(p.x)}: ${formatY(p.y)}`}</title>
                  </circle>
                ))}
            </g>
          );
        })}
      </svg>
    </div>
  );
}

interface StackedBarProps {
  rows: StackedRow[];
  formatValue?: (v: number) => string;
}

export function StackedHorizontalBars({
  rows,
  formatValue = (v) => v.toLocaleString(),
}: StackedBarProps) {
  const legendItems = useMemo(() => {
    const seen = new Map<string, string>();
    for (const r of rows)
      for (const s of r.segments) if (!seen.has(s.label)) seen.set(s.label, s.color);
    return [...seen.entries()].map(([label, color]) => ({ label, color }));
  }, [rows]);

  return (
    <div>
      <Legend items={legendItems} />
      <div className="stacked-rows">
        {rows.map((row) => {
          const total = row.segments.reduce((a, s) => a + s.value, 0);
          return (
            <div key={row.label} className="stacked-row">
              <div className="stacked-label" style={{ color: row.color }}>{row.label}</div>
              <div className="stacked-track">
                {total > 0 &&
                  row.segments
                    .filter((s) => s.value > 0)
                    .map((s) => (
                      <div key={s.label} className="stacked-segment"
                        style={{ width: `${(s.value / total) * 100}%`, background: s.color }}
                        title={`${row.label} — ${s.label}: ${formatValue(s.value)} (${((s.value / total) * 100).toFixed(1)}%)`} />
                    ))}
              </div>
              <div className="stacked-total">{formatValue(total)}</div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
