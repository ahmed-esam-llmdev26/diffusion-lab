/** Image ⇄ tensor helpers. Everything runs locally in the browser on real pixel data. */
export type ColorMap = 'gray' | 'viridis' | 'coolwarm' | 'noise';

export function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

/** Draw a single-channel float tensor into a canvas (nearest-neighbour, so pixels stay inspectable). */
export function drawGray(canvas: HTMLCanvasElement, data: ArrayLike<number>, w: number, h: number, map: ColorMap = 'gray', scale = 1) {
  canvas.width = w * scale;
  canvas.height = h * scale;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const img = ctx.createImageData(w * scale, h * scale);
  for (let y = 0; y < h * scale; y++) {
    for (let x = 0; x < w * scale; x++) {
      const v = data[Math.floor(y / scale) * w + Math.floor(x / scale)] ?? 0;
      const [r, g, b] = colorOf(v, map);
      const i = (y * w * scale + x) * 4;
      img.data[i] = r;
      img.data[i + 1] = g;
      img.data[i + 2] = b;
      img.data[i + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
}

export function colorOf(v: number, map: ColorMap): [number, number, number] {
  if (map === 'gray') {
    const g = Math.round(clamp01(v) * 255);
    return [g, g, g];
  }
  if (map === 'viridis') {
    const t = clamp01(v);
    const stops = [
      [68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37],
    ];
    return interp(stops, t);
  }
  if (map === 'coolwarm') {
    // diverging map centred on 0.5
    const t = clamp01(v);
    const stops = [[59, 76, 192], [221, 221, 221], [180, 4, 38]];
    return interp(stops, t);
  }
  const g = Math.round(clamp01(v) * 255);
  return [g, Math.round(g * 0.75), Math.round(g * 0.6)];
}

function interp(stops: number[][], t: number): [number, number, number] {
  const n = stops.length - 1;
  const x = Math.min(n - 1e-9, t * n);
  const i = Math.floor(x);
  const f = x - i;
  return [0, 1, 2].map((c) => Math.round(stops[i][c] * (1 - f) + stops[i + 1][c] * f)) as [number, number, number];
}

/** Convert an image file/URL into a PATCH-sized grayscale tensor plus its native RGB pixels. */
export async function imageToRgb(src: string): Promise<{ w: number; h: number; rgb: Uint8ClampedArray }> {
  const img = new Image();
  img.crossOrigin = 'anonymous';
  await new Promise<void>((res, rej) => {
    img.onload = () => res();
    img.onerror = () => rej(new Error('image load failed'));
    img.src = src;
  });
  const c = document.createElement('canvas');
  c.width = img.naturalWidth;
  c.height = img.naturalHeight;
  const ctx = c.getContext('2d')!;
  ctx.drawImage(img, 0, 0);
  const d = ctx.getImageData(0, 0, c.width, c.height);
  return { w: c.width, h: c.height, rgb: d.data };
}

export function rgbToGray(rgb: Uint8ClampedArray, w: number, h: number): Float64Array {
  const out = new Float64Array(w * h);
  for (let i = 0; i < w * h; i++) {
    out[i] = (0.299 * rgb[i * 4] + 0.587 * rgb[i * 4 + 1] + 0.114 * rgb[i * 4 + 2]) / 255;
  }
  return out;
}

/** Bilinear resize of a single-channel tensor. */
export function resizeGray(src: Float64Array, sw: number, sh: number, dw: number, dh: number): Float64Array {
  const out = new Float64Array(dw * dh);
  for (let y = 0; y < dh; y++) {
    const fy = (y + 0.5) * (sh / dh) - 0.5;
    const y0 = Math.max(0, Math.min(sh - 1, Math.floor(fy)));
    const y1 = Math.max(0, Math.min(sh - 1, y0 + 1));
    const wy = Math.max(0, Math.min(1, fy - y0));
    for (let x = 0; x < dw; x++) {
      const fx = (x + 0.5) * (sw / dw) - 0.5;
      const x0 = Math.max(0, Math.min(sw - 1, Math.floor(fx)));
      const x1 = Math.max(0, Math.min(sw - 1, x0 + 1));
      const wx = Math.max(0, Math.min(1, fx - x0));
      const a = src[y0 * sw + x0] * (1 - wx) + src[y0 * sw + x1] * wx;
      const b = src[y1 * sw + x0] * (1 - wx) + src[y1 * sw + x1] * wx;
      out[y * dw + x] = a * (1 - wy) + b * wy;
    }
  }
  return out;
}

/** Built-in example "images" generated procedurally (real pixel values, no placeholders). */
export function exampleImage(kind: 'disk' | 'checker' | 'gradient' | 'face', n = 32): Float64Array {
  const out = new Float64Array(n * n);
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const u = x / (n - 1);
      const v = y / (n - 1);
      let val = 0;
      if (kind === 'disk') {
        const d = Math.hypot(u - 0.5, v - 0.5);
        val = d < 0.34 ? 0.92 : d < 0.4 ? 0.55 : 0.08;
      } else if (kind === 'checker') {
        val = (Math.floor(x / 4) + Math.floor(y / 4)) % 2 === 0 ? 0.9 : 0.15;
      } else if (kind === 'gradient') {
        val = 0.5 + 0.5 * Math.sin(3 * u + 2 * v);
      } else {
        const d1 = Math.hypot(u - 0.36, v - 0.42);
        const d2 = Math.hypot(u - 0.66, v - 0.42);
        const mouth = Math.hypot((u - 0.5) * 1.6, (v - 0.72) * 2.6);
        val = 0.12 + 0.8 * Math.exp(-d1 * 90) + 0.8 * Math.exp(-d2 * 90) + 0.6 * Math.exp(-mouth * 26);
      }
      out[y * n + x] = clamp01(val);
    }
  }
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < out.length; i++) { lo = Math.min(lo, out[i]); hi = Math.max(hi, out[i]); }
  if (hi - lo > 1e-6) for (let i = 0; i < out.length; i++) out[i] = (out[i] - lo) / (hi - lo);
  return out;
}

export function tensorStats(t: ArrayLike<number>) {
  let min = Infinity, max = -Infinity, sum = 0, sum2 = 0;
  for (let i = 0; i < t.length; i++) {
    min = Math.min(min, t[i]);
    max = Math.max(max, t[i]);
    sum += t[i];
    sum2 += t[i] * t[i];
  }
  const m = sum / t.length;
  return { min, max, mean: m, std: Math.sqrt(Math.max(0, sum2 / t.length - m * m)), n: t.length };
}

export function fmt(v: number, d = 3): string {
  if (!isFinite(v)) return '—';
  if (v !== 0 && (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e5)) return v.toExponential(2);
  return v.toFixed(d);
}

/** A bright, high-contrast teaching image: white field, bold dark disk and bar. */
export function brightImage(n = 32): Float64Array {
  const out = new Float64Array(n * n);
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const u = x / (n - 1), v = y / (n - 1);
      const disk = Math.hypot(u - 0.42, v - 0.5) < 0.26 ? 0.12 : 0.96;
      const bar = u > 0.62 && u < 0.78 && v > 0.2 && v < 0.8 ? 0.15 : disk;
      out[y * n + x] = bar;
    }
  }
  return out;
}
