import React, { useMemo } from 'react';

export interface Series {
  name: string;
  color: string;
  points: [number, number][];
  dash?: string;
  width?: number;
}

function niceTicks(min: number, max: number, count = 5): number[] {
  if (min === max) return [min];
  const span = max - min;
  const step0 = span / count;
  const mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const norm = step0 / mag;
  const step = (norm >= 5 ? 10 : norm >= 2 ? 5 : norm >= 1 ? 2 : 1) * mag;
  const start = Math.ceil(min / step) * step;
  const out: number[] = [];
  for (let v = start; v <= max + step * 1e-6; v += step) out.push(Math.abs(v) < step * 1e-6 ? 0 : v);
  return out;
}

export function LineChart({
  series, height = 230, xLabel, yLabel, xDomain, yDomain, yLog = false, markers, hLines, onHover, formatX, formatY,
}: {
  series: Series[]; height?: number; xLabel?: string; yLabel?: string;
  xDomain?: [number, number]; yDomain?: [number, number]; yLog?: boolean;
  markers?: { x: number; label?: string; color?: string }[];
  hLines?: { y: number; label?: string; color?: string }[];
  onHover?: (x: number | null) => void;
  formatX?: (v: number) => string; formatY?: (v: number) => string;
}) {
  const W = 620, H = height, padL = 46, padR = 12, padT = 12, padB = 34;
  const { xMin, xMax, yMin, yMax } = useMemo(() => {
    let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
    for (const s of series) for (const [x, y] of s.points) {
      if (!isFinite(x) || !isFinite(y)) continue;
      xmin = Math.min(xmin, x); xmax = Math.max(xmax, x);
      ymin = Math.min(ymin, y); ymax = Math.max(ymax, y);
    }
    if (hLines) for (const h of hLines) { ymin = Math.min(ymin, h.y); ymax = Math.max(ymax, h.y); }
    if (!isFinite(xmin)) { xmin = 0; xmax = 1; ymin = 0; ymax = 1; }
    if (xmin === xmax) xmax = xmin + 1;
    if (ymin === ymax) { ymin -= 0.5; ymax += 0.5; }
    const yd = yDomain ?? [ymin, ymax];
    return { xMin: xDomain?.[0] ?? xmin, xMax: xDomain?.[1] ?? xmax, yMin: yd[0], yMax: yd[1] };
  }, [series, xDomain, yDomain, hLines]);

  const tx = (x: number) => padL + ((x - xMin) / (xMax - xMin || 1)) * (W - padL - padR);
  const ty = (y: number) => {
    if (yLog) {
      const a = Math.log10(Math.max(1e-12, yMin)), b = Math.log10(Math.max(1e-11, yMax));
      return padT + (1 - (Math.log10(Math.max(1e-12, y)) - a) / (b - a || 1)) * (H - padT - padB);
    }
    return padT + (1 - (y - yMin) / (yMax - yMin || 1)) * (H - padT - padB);
  };
  const yTicks = yLog
    ? Array.from({ length: 5 }, (_, i) => Math.pow(10, Math.log10(Math.max(1e-12, yMin)) + (i / 4) * (Math.log10(Math.max(1e-11, yMax)) - Math.log10(Math.max(1e-12, yMin)))))
    : niceTicks(yMin, yMax, 4);
  const xTicks = niceTicks(xMin, xMax, 5);

  return (
    <div>
      <svg className="viz" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="xMidYMid meet" role="img">
        {yTicks.map((t, i) => (
          <g key={`y${i}`}>
            <line className="gridline" x1={padL} x2={W - padR} y1={ty(t)} y2={ty(t)} />
            <text x={padL - 6} y={ty(t) + 3} textAnchor="end">{formatY ? formatY(t) : t.toPrecision(3)}</text>
          </g>
        ))}
        {xTicks.map((t, i) => (
          <g key={`x${i}`}>
            <line className="gridline" x1={tx(t)} x2={tx(t)} y1={padT} y2={H - padB} />
            <text x={tx(t)} y={H - padB + 13} textAnchor="middle">{formatX ? formatX(t) : t.toPrecision(3)}</text>
          </g>
        ))}
        <line className="axis" x1={padL} x2={W - padR} y1={H - padB} y2={H - padB} />
        <line className="axis" x1={padL} x2={padL} y1={padT} y2={H - padB} />
        {hLines?.map((h, i) => (
          <g key={`h${i}`}>
            <line x1={padL} x2={W - padR} y1={ty(h.y)} y2={ty(h.y)} stroke={h.color ?? 'var(--line-strong)'} strokeDasharray="4 4" strokeWidth={1} />
            {h.label && <text x={W - padR - 4} y={ty(h.y) - 4} textAnchor="end">{h.label}</text>}
          </g>
        ))}
        {markers?.map((m, i) => (
          <g key={`m${i}`}>
            <line x1={tx(m.x)} x2={tx(m.x)} y1={padT} y2={H - padB} stroke={m.color ?? 'var(--amber)'} strokeWidth={1.2} opacity={0.75} />
            {m.label && <text x={tx(m.x) + 3} y={padT + 10} fill={m.color ?? 'var(--amber)'}>{m.label}</text>}
          </g>
        ))}
        {series.map((s) => {
          const d = s.points
            .filter(([x, y]) => isFinite(x) && isFinite(y))
            .map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${tx(x).toFixed(2)},${ty(y).toFixed(2)}`)
            .join(' ');
          return <path key={s.name} d={d} fill="none" stroke={s.color} strokeWidth={s.width ?? 1.8} strokeDasharray={s.dash} strokeLinejoin="round" />;
        })}
        {xLabel && <text x={(W + padL) / 2} y={H - 2} textAnchor="middle" style={{ fontSize: 10 }}>{xLabel}</text>}
        {yLabel && <text x={10} y={padT + 4} style={{ fontSize: 10 }}>{yLabel}</text>}
        <rect x={padL} y={padT} width={W - padL - padR} height={H - padT - padB} fill="transparent"
          onMouseMove={(e) => {
            if (!onHover) return;
            const r = (e.target as SVGRectElement).getBoundingClientRect();
            const fx = (e.clientX - r.left) / r.width;
            onHover(xMin + fx * (xMax - xMin));
          }}
          onMouseLeave={() => onHover?.(null)} />
      </svg>
      <div className="legend">
        {series.map((s) => (
          <span key={s.name}><i style={{ background: s.color }} />{s.name}</span>
        ))}
      </div>
    </div>
  );
}

export function Histogram({ values, bins = 40, height = 200, range, color = 'var(--violet)', showCurve, curveColor = 'var(--cyan)', xLabel }: {
  values: ArrayLike<number>; bins?: number; height?: number; range?: [number, number];
  color?: string; showCurve?: (x: number) => number; curveColor?: string; xLabel?: string;
}) {
  const { counts, edges, maxCount, lo, hi, pdfMax } = useMemo(() => {
    let lo = range?.[0] ?? Infinity, hi = range?.[1] ?? -Infinity;
    if (!range) for (let i = 0; i < values.length; i++) { lo = Math.min(lo, values[i]); hi = Math.max(hi, values[i]); }
    if (!isFinite(lo) || !isFinite(hi) || lo === hi) { lo = lo - 0.5; hi = hi + 0.5; }
    const w = (hi - lo) / bins;
    const counts = new Array(bins).fill(0);
    for (let i = 0; i < values.length; i++) {
      const b = Math.floor((values[i] - lo) / w);
      if (b >= 0 && b < bins) counts[b]++;
    }
    const edges = Array.from({ length: bins + 1 }, (_, i) => lo + i * w);
    let pdfMax = 0;
    if (showCurve) for (let i = 0; i <= 200; i++) pdfMax = Math.max(pdfMax, showCurve(lo + (i / 200) * (hi - lo)));
    return { counts, edges, maxCount: Math.max(1, ...counts), lo, hi, pdfMax };
  }, [values, bins, range, showCurve]);

  const W = 620, H = height, padL = 40, padB = 26, padT = 10;
  const bw = (W - padL - 10) / bins;
  return (
    <div>
      <svg className="viz" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="xMidYMid meet" role="img">
        <line className="axis" x1={padL} x2={W - 8} y1={H - padB} y2={H - padB} />
        {counts.map((c, i) => {
          const h = (c / maxCount) * (H - padB - padT);
          return <rect key={i} x={padL + i * bw + 0.5} y={H - padB - h} width={Math.max(0.6, bw - 1)} height={h} fill={color} opacity={0.75} rx={1} />;
        })}
        {showCurve && pdfMax > 0 && (
          <path
            d={Array.from({ length: 201 }, (_, i) => {
              const x = lo + (i / 200) * (hi - lo);
              const yv = showCurve(x) / pdfMax;
              const px = padL + (i / 200) * (W - padL - 10);
              const py = H - padB - yv * (H - padB - padT);
              return `${i === 0 ? 'M' : 'L'}${px.toFixed(1)},${py.toFixed(1)}`;
            }).join(' ')}
            fill="none" stroke={curveColor} strokeWidth={1.8}
          />
        )}
        <text x={padL - 4} y={padT + 6} textAnchor="end">{maxCount}</text>
        <text x={padL - 4} y={H - padB} textAnchor="end">0</text>
        <text x={padL} y={H - 8}>{lo.toFixed(2)}</text>
        <text x={W - 10} y={H - 8} textAnchor="end">{hi.toFixed(2)}</text>
        {xLabel && <text x={(W + padL) / 2} y={H - 8} textAnchor="middle">{xLabel}</text>}
      </svg>
    </div>
  );
}

export function Bars({ items, height = 180, color = 'var(--cyan)' }: { items: { label: string; value: number; color?: string }[]; height?: number; color?: string }) {
  const max = Math.max(1e-9, ...items.map((i) => Math.abs(i.value)));
  return (
    <div className="col" style={{ gap: 7 }}>
      {items.map((it) => (
        <div key={it.label} className="row" style={{ gap: 8 }}>
          <span className="small muted" style={{ width: 120, flex: '0 0 120px', fontSize: 12 }}>{it.label}</span>
          <div style={{ flex: 1, height: 8, background: 'var(--panel-3)', borderRadius: 4, overflow: 'hidden' }}>
            <div style={{ width: `${(Math.abs(it.value) / max) * 100}%`, height: '100%', background: it.color ?? color, borderRadius: 4 }} />
          </div>
          <span className="mono small" style={{ width: 66, textAlign: 'right', fontSize: 11.5 }}>{it.value.toPrecision(3)}</span>
        </div>
      ))}
    </div>
  );
}
