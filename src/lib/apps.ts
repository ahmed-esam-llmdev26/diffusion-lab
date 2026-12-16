import { N } from './nn';
import { RNG } from './rng';
import { NULL_CODE, cfg, condEps, oneHot, type CondToy } from './cond';

interface Img2ImgOpts {
  cls: number;
  s: number;
  w: number;
  seed: number;
  mask?: Uint8Array | null;
}

/** The img2img loop from slide 101: noise the input to level s, then denoise from there with the class prompt. */
export function img2img(toy: CondToy, x0: Float64Array, o: Img2ImgOpts) {
  const T = toy.sched.T;
  // strength 0 = keep the image, strength 1 = start from pure noise (slide 101's slider)
  const tStart = Math.max(0, Math.min(T - 1, Math.round(o.s * (T - 1))));
  const eps0 = new RNG(o.seed).normal(N);
  const a0 = toy.sched.sqrtAlphaBar[tStart];
  const b0 = toy.sched.sqrtOneMinusAlphaBar[tStart];
  const xt = new Float64Array(N);
  for (let i = 0; i < N; i++) xt[i] = a0 * x0[i] + b0 * eps0[i];
  const start = Float64Array.from(xt);
  const codeC = oneHot(o.cls);
  const t0 = performance.now();
  let nfe = 0;
  for (let t = tStart; t >= 0; t--) {
    const epsC = condEps(toy, xt, t, codeC);
    const epsU = condEps(toy, xt, t, NULL_CODE);
    const eps = cfg(epsU, epsC, o.w);
    nfe += 2;
    const a = toy.sched.sqrtAlphaBar[t];
    const bb = toy.sched.sqrtOneMinusAlphaBar[t];
    const x0h = new Float64Array(N);
    for (let j = 0; j < N; j++) {
      const v = (xt[j] - bb * eps[j]) / Math.max(1e-6, a);
      x0h[j] = v < -1.5 ? -1.5 : v > 1.5 ? 1.5 : v;
    }
    if (t === 0) {
      xt.set(x0h);
      break;
    }
    const abPrev = toy.sched.alphaBar[t - 1];
    const dir = Math.sqrt(Math.max(0, 1 - abPrev));
    const next = new Float64Array(N);
    for (let j = 0; j < N; j++) next[j] = Math.sqrt(abPrev) * x0h[j] + dir * eps[j];
    if (o.mask) {
      const aP = toy.sched.sqrtAlphaBar[t - 1];
      const bP = toy.sched.sqrtOneMinusAlphaBar[t - 1];
      for (let j = 0; j < N; j++) if (!o.mask[j]) next[j] = aP * x0[j] + bP * eps0[j];
    }
    xt.set(next);
  }
  // the final composite: the kept region is the original image, exactly (slide 103)
  if (o.mask) for (let j = 0; j < N; j++) if (!o.mask[j]) xt[j] = x0[j];
  return { out: Float64Array.from(xt), start, tStart, nfe, ms: performance.now() - t0 };
}

export function makeMask(kind: string): Uint8Array | null {
  if (kind === 'none') return null;
  const m = new Uint8Array(N);
  for (let y = 0; y < 16; y++) {
    for (let x = 0; x < 16; x++) {
      const inBlock = y >= 4 && y <= 11 && x >= 4 && x <= 11;
      const inBar = y >= 6 && y <= 9;
      m[y * 16 + x] = kind === 'block' ? (inBlock ? 1 : 0) : inBar ? 1 : 0;
    }
  }
  return m;
}

export function sobelEdges(x: ArrayLike<number>) {
  const g = new Float64Array(N);
  const at = (yy: number, xx: number) => x[Math.min(15, Math.max(0, yy)) * 16 + Math.min(15, Math.max(0, xx))];
  let max = 1e-6;
  for (let y = 0; y < 16; y++) {
    for (let xx = 0; xx < 16; xx++) {
      const gx = at(y - 1, xx + 1) + 2 * at(y, xx + 1) + at(y + 1, xx + 1) - at(y - 1, xx - 1) - 2 * at(y, xx - 1) - at(y + 1, xx - 1);
      const gy = at(y + 1, xx - 1) + 2 * at(y + 1, xx) + at(y + 1, xx + 1) - at(y - 1, xx - 1) - 2 * at(y - 1, xx) - at(y - 1, xx + 1);
      const v = Math.hypot(gx, gy);
      g[y * 16 + xx] = v;
      if (v > max) max = v;
    }
  }
  for (let i = 0; i < N; i++) g[i] = g[i] / max;
  return g;
}

export function centroid(x: ArrayLike<number>) {
  let sx = 0;
  let sy = 0;
  let n = 0;
  for (let y = 0; y < 16; y++) {
    for (let xx = 0; xx < 16; xx++) {
      if (x[y * 16 + xx] > 0.5) {
        sx += xx;
        sy += y;
        n++;
      }
    }
  }
  return n ? { x: sx / n, y: sy / n, n } : { x: NaN, y: NaN, n: 0 };
}

