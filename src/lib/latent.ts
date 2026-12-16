/**
 * Section H — latent diffusion, computed here.
 *
 * Two models are trained in this browser on 16×16 synthetic shape patches:
 *
 *   1. a linear autoencoder 256 → 64 → 256 (a 4×4 grid of 4 channels). It has no KL term and no
 *      sampling head: it is a plain autoencoder, not a VAE, and every place it appears says so.
 *   2. a small MLP noise predictor on the 64-dimensional code, trained with the same DDPM
 *      objective the pixel-space toy uses.
 *
 * Everything the section shows is arithmetic on those weights: the reconstruction error, the
 * forward-process coefficients, the multiply-accumulate counts of a stated convolutional layer, and
 * the latents the sampler actually produces.
 */
import { RNG } from './rng';
import { makeSchedule, sinusoidalEmbedding, type Schedule } from './ddpm';
import { N, TEMB, makeDataset } from './nn';

export const LAT = 4; // latent grid
export const LATCH = 4; // latent channels
export const LDIM = LAT * LAT * LATCH; // 64 numbers

export interface AE {
  Wenc: Float64Array; // LDIM × N
  benc: Float64Array;
  Wdec: Float64Array; // N × LDIM
  bdec: Float64Array;
  curve: number[]; // training MSE per epoch
  recon: number; // final mean squared error per pixel
  params: number;
}

function adam(w: Float64Array, g: Float64Array, m: Float64Array, v: Float64Array, lr: number, t: number) {
  const b1 = 0.9;
  const b2 = 0.999;
  const eps = 1e-8;
  const c1 = 1 - Math.pow(b1, t);
  const c2 = 1 - Math.pow(b2, t);
  for (let i = 0; i < w.length; i++) {
    m[i] = b1 * m[i] + (1 - b1) * g[i];
    v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
    w[i] -= (lr * (m[i] / c1)) / (Math.sqrt(v[i] / c2) + eps);
  }
}

export function encode(ae: AE, x: ArrayLike<number>): Float64Array {
  const z = new Float64Array(LDIM);
  for (let k = 0; k < LDIM; k++) {
    let a = ae.benc[k];
    const off = k * N;
    for (let j = 0; j < N; j++) a += ae.Wenc[off + j] * x[j];
    z[k] = a;
  }
  return z;
}

export function decode(ae: AE, z: ArrayLike<number>): Float64Array {
  const x = new Float64Array(N);
  for (let j = 0; j < N; j++) {
    let a = ae.bdec[j];
    const off = j * LDIM;
    for (let k = 0; k < LDIM; k++) a += ae.Wdec[off + k] * z[k];
    x[j] = a;
  }
  return x;
}

/** Train the linear autoencoder. Yields between epochs so the page can show progress. */
export async function trainAE(
  imgs: Float64Array[],
  onProgress?: (p: number) => void,
  opts: { epochs?: number; lr?: number; seed?: number } = {},
): Promise<AE> {
  const epochs = opts.epochs ?? 140;
  const lr = opts.lr ?? 0.02;
  const r = new RNG(opts.seed ?? 5);
  const Wenc = new Float64Array(LDIM * N);
  const benc = new Float64Array(LDIM);
  const Wdec = new Float64Array(N * LDIM);
  const bdec = new Float64Array(N);
  const se = Math.sqrt(2 / N);
  const sd = Math.sqrt(2 / LDIM);
  for (let i = 0; i < Wenc.length; i++) Wenc[i] = r.gauss() * se;
  for (let i = 0; i < Wdec.length; i++) Wdec[i] = r.gauss() * sd;

  const mWenc = new Float64Array(Wenc.length);
  const vWenc = new Float64Array(Wenc.length);
  const mbenc = new Float64Array(LDIM);
  const vbenc = new Float64Array(LDIM);
  const mWdec = new Float64Array(Wdec.length);
  const vWdec = new Float64Array(Wdec.length);
  const mbdec = new Float64Array(N);
  const vbdec = new Float64Array(N);

  const curve: number[] = [];
  const z = new Float64Array(LDIM);
  const xh = new Float64Array(N);
  const err = new Float64Array(N);
  const dz = new Float64Array(LDIM);

  for (let e = 0; e < epochs; e++) {
    const gWenc = new Float64Array(Wenc.length);
    const gbenc = new Float64Array(LDIM);
    const gWdec = new Float64Array(Wdec.length);
    const gbdec = new Float64Array(N);
    let loss = 0;
    for (const x of imgs) {
      for (let k = 0; k < LDIM; k++) {
        let a = benc[k];
        const off = k * N;
        for (let j = 0; j < N; j++) a += Wenc[off + j] * x[j];
        z[k] = a;
      }
      for (let j = 0; j < N; j++) {
        let a = bdec[j];
        const off = j * LDIM;
        for (let k = 0; k < LDIM; k++) a += Wdec[off + k] * z[k];
        xh[j] = a;
      }
      for (let j = 0; j < N; j++) {
        err[j] = xh[j] - x[j];
        loss += err[j] * err[j];
      }
      const g = 2 / imgs.length / N;
      for (let j = 0; j < N; j++) {
        const gj = err[j] * g;
        gbdec[j] += gj;
        const off = j * LDIM;
        for (let k = 0; k < LDIM; k++) gWdec[off + k] += gj * z[k];
      }
      dz.fill(0);
      for (let j = 0; j < N; j++) {
        const gj = err[j] * g;
        const off = j * LDIM;
        for (let k = 0; k < LDIM; k++) dz[k] += Wdec[off + k] * gj;
      }
      for (let k = 0; k < LDIM; k++) {
        gbenc[k] += dz[k];
        const off = k * N;
        for (let j = 0; j < N; j++) gWenc[off + j] += dz[k] * x[j];
      }
    }
    adam(Wenc, gWenc, mWenc, vWenc, lr, e + 1);
    adam(benc, gbenc, mbenc, vbenc, lr, e + 1);
    adam(Wdec, gWdec, mWdec, vWdec, lr, e + 1);
    adam(bdec, gbdec, mbdec, vbdec, lr, e + 1);
    curve.push(loss / imgs.length / N);
    if (onProgress && (e % 10 === 0 || e === epochs - 1)) {
      onProgress((e + 1) / epochs);
      await new Promise((res) => setTimeout(res, 0));
    }
  }

  const ae: AE = { Wenc, benc, Wdec, bdec, curve, recon: curve[curve.length - 1] ?? 0, params: Wenc.length + benc.length + Wdec.length + bdec.length };
  return ae;
}

export interface LatModel {
  din: number;
  hid: number;
  dout: number;
  W1: Float64Array;
  b1: Float64Array;
  W2: Float64Array;
  b2: Float64Array;
  step: number;
  lossHistory: number[];
}

export function createLatModel(hid = 96, seed = 7): LatModel {
  const din = LDIM + TEMB;
  const dout = LDIM;
  const r = new RNG(seed);
  const W1 = new Float64Array(hid * din);
  const W2 = new Float64Array(dout * hid);
  const s1 = Math.sqrt(2 / din);
  const s2 = Math.sqrt(1 / hid);
  for (let i = 0; i < W1.length; i++) W1[i] = r.gauss() * s1;
  for (let i = 0; i < W2.length; i++) W2[i] = r.gauss() * s2;
  return { din, hid, dout, W1, b1: new Float64Array(hid), W2, b2: new Float64Array(dout), step: 0, lossHistory: [] };
}

export function latParamCount(m: LatModel): number {
  return m.W1.length + m.b1.length + m.W2.length + m.b2.length;
}

function latInput(z: Float64Array, t: number, T: number): Float64Array {
  const v = new Float64Array(LDIM + TEMB);
  v.set(z.subarray(0, LDIM));
  v.set(sinusoidalEmbedding(t / Math.max(1, T - 1), TEMB), LDIM);
  return v;
}

export function predictLat(m: LatModel, zt: Float64Array, t: number, T: number): Float64Array {
  const v = latInput(zt, t, T);
  const h = new Float64Array(m.hid);
  for (let i = 0; i < m.hid; i++) {
    let a = m.b1[i];
    const off = i * m.din;
    for (let j = 0; j < m.din; j++) a += m.W1[off + j] * v[j];
    h[i] = Math.tanh(a);
  }
  const out = new Float64Array(m.dout);
  for (let i = 0; i < m.dout; i++) {
    let a = m.b2[i];
    const off = i * m.hid;
    for (let j = 0; j < m.hid; j++) a += m.W2[off + j] * h[j];
    out[i] = a;
  }
  return out;
}

/** DDPM training on the latent codes: predict the noise added to z. */
export async function trainLatSteps(
  m: LatModel,
  codes: Float64Array[],
  sch: Schedule,
  opts: { steps?: number; batch?: number; lr?: number; seed?: number; onProgress?: (p: number) => void } = {},
): Promise<number> {
  const steps = opts.steps ?? 320;
  const batch = opts.batch ?? 24;
  const lr = opts.lr ?? 3e-3;
  const rng = new RNG(opts.seed ?? 3);
  const b1 = 0.9;
  const b2 = 0.999;
  const eps = 1e-8;
  const din = m.din;
  const mW1 = new Float64Array(m.W1.length);
  const vW1 = new Float64Array(m.W1.length);
  const mb1 = new Float64Array(m.b1.length);
  const vb1 = new Float64Array(m.b1.length);
  const mW2 = new Float64Array(m.W2.length);
  const vW2 = new Float64Array(m.W2.length);
  const mb2 = new Float64Array(m.b2.length);
  const vb2 = new Float64Array(m.b2.length);
  let last = 0;

  for (let s = 0; s < steps; s++) {
    const gW1 = new Float64Array(m.W1.length);
    const gb1 = new Float64Array(m.b1.length);
    const gW2 = new Float64Array(m.W2.length);
    const gb2 = new Float64Array(m.b2.length);
    let batchLoss = 0;
    for (let b = 0; b < batch; b++) {
      const z0 = codes[rng.randint(codes.length)];
      const t = rng.randint(sch.T);
      const noise = new Float64Array(LDIM);
      for (let i = 0; i < LDIM; i++) noise[i] = rng.gauss();
      const zt = new Float64Array(LDIM);
      const sa = sch.sqrtAlphaBar[t];
      const sb = sch.sqrtOneMinusAlphaBar[t];
      for (let i = 0; i < LDIM; i++) zt[i] = sa * z0[i] + sb * noise[i];

      const v = latInput(zt, t, sch.T);
      const h = new Float64Array(m.hid);
      for (let i = 0; i < m.hid; i++) {
        let a = m.b1[i];
        const off = i * din;
        for (let j = 0; j < din; j++) a += m.W1[off + j] * v[j];
        h[i] = Math.tanh(a);
      }
      const out = new Float64Array(m.dout);
      for (let i = 0; i < m.dout; i++) {
        let a = m.b2[i];
        const off = i * m.hid;
        for (let j = 0; j < m.hid; j++) a += m.W2[off + j] * h[j];
        out[i] = a;
      }
      const dOut = new Float64Array(m.dout);
      for (let i = 0; i < m.dout; i++) {
        const e = out[i] - noise[i];
        batchLoss += e * e;
        dOut[i] = (2 * e) / m.dout / batch;
      }
      for (let i = 0; i < m.dout; i++) {
        gb2[i] += dOut[i];
        const off = i * m.hid;
        for (let j = 0; j < m.hid; j++) gW2[off + j] += dOut[i] * h[j];
      }
      const dh = new Float64Array(m.hid);
      for (let i = 0; i < m.dout; i++) {
        const off = i * m.hid;
        for (let j = 0; j < m.hid; j++) dh[j] += m.W2[off + j] * dOut[i];
      }
      for (let j = 0; j < m.hid; j++) {
        dh[j] *= 1 - h[j] * h[j];
        gb1[j] += dh[j];
        const off = j * din;
        for (let i = 0; i < din; i++) gW1[off + i] += dh[j] * v[i];
      }
    }
    m.step++;
    adam(m.W1, gW1, mW1, vW1, lr, m.step);
    adam(m.b1, gb1, mb1, vb1, lr, m.step);
    adam(m.W2, gW2, mW2, vW2, lr, m.step);
    adam(m.b2, gb2, mb2, vb2, lr, m.step);
    last = batchLoss / batch / LDIM;
    m.lossHistory.push(last);
    if (opts.onProgress && (s % 20 === 0 || s === steps - 1)) {
      opts.onProgress((s + 1) / steps);
      await new Promise((res) => setTimeout(res, 0));
    }
  }
  return last;
}

export interface LatRun {
  z0: Float64Array;
  traj: { t: number; z: Float64Array }[]; // kept checkpoints, earliest first
  nfe: number;
  ms: number;
}

/** Ancestral DDPM sampling in latent space, keeping a few checkpoints on the way. */
export const CLAMP = 3;

export function sampleLatent(m: LatModel, sch: Schedule, seed: number, keep: number[] = [], post?: (z: Float64Array) => Float64Array): LatRun {
  const out = (z: Float64Array) => (post ? post(z) : z);
  const rng = new RNG(seed * 7717 + 13);
  const T = sch.T;
  let z = new Float64Array(LDIM);
  for (let i = 0; i < LDIM; i++) z[i] = rng.gauss();
  const traj: { t: number; z: Float64Array }[] = [];
  const keepSet = new Set(keep);
  if (keepSet.has(T)) traj.push({ t: T, z: out(Float64Array.from(z)) });
  const t0 = performance.now();
  let nfe = 0;
  for (let t = T - 1; t >= 0; t--) {
    const eps = predictLat(m, z, t, T);
    nfe++;
    const ab = sch.alphaBar[t];
    const abPrev = t > 0 ? sch.alphaBarPrev[t] : 1;
    const z0hat = new Float64Array(LDIM);
    for (let i = 0; i < LDIM; i++) {
      // x̂₀, clipped to ±3 in standardised units: the codes are standardised to unit variance, and an
      // unclipped estimate at high t divides by a tiny √ᾱ_t and runs away. Real samplers clip or
      // threshold x̂₀ for the same reason.
      const v = (z[i] - Math.sqrt(1 - ab) * eps[i]) / Math.sqrt(ab);
      z0hat[i] = v > CLAMP ? CLAMP : v < -CLAMP ? -CLAMP : v;
    }
    const c0 = (Math.sqrt(abPrev) * sch.beta[t]) / (1 - ab);
    const ct = (Math.sqrt(sch.alpha[t]) * (1 - abPrev)) / (1 - ab);
    const next = new Float64Array(LDIM);
    for (let i = 0; i < LDIM; i++) next[i] = c0 * z0hat[i] + ct * z[i];
    if (t > 0) {
      const s = Math.sqrt(sch.posteriorVar[t]);
      for (let i = 0; i < LDIM; i++) next[i] += s * rng.gauss();
    }
    z = next;
    if (keepSet.has(t)) traj.push({ t, z: out(Float64Array.from(z)) });
  }
  const ms = performance.now() - t0;
  return { z0: out(z), traj, nfe, ms };
}

/** The same closed-form forward step, in either space: x_t = √ᾱ x_0 + √(1−ᾱ) ε. */
export function forwardAt(x0: ArrayLike<number>, t: number, sch: Schedule, seed: number): Float64Array {
  const rng = new RNG(seed * 104729 + 7);
  const out = new Float64Array(x0.length);
  const sa = sch.sqrtAlphaBar[t];
  const sb = sch.sqrtOneMinusAlphaBar[t];
  for (let i = 0; i < x0.length; i++) out[i] = sa * x0[i] + sb * rng.gauss();
  return out;
}

/** Multiply-accumulate count of one 3×3 convolution layer at a given resolution. */
export function convMacs(h: number, w: number, cin: number, cout: number, k = 3): number {
  return h * w * cin * cout * k * k;
}

export const latentSchedule = () => makeSchedule('cosine', { T: 200 });

export interface LatToy {
  ae: AE;
  model: LatModel;
  data: Float64Array[];
  codes: Float64Array[]; // raw codes (what the decoder reads)
  schedule: Schedule;
  loss: number;
  mean: Float64Array; // per-dimension standardisation, the honest cousin of SD's latent scaling factor
  std: Float64Array;
}

/** Standardise a code the way the denoiser was trained to see it. */
export function scaleCode(t: { mean: Float64Array; std: Float64Array }, z: ArrayLike<number>): Float64Array {
  const out = new Float64Array(LDIM);
  for (let i = 0; i < LDIM; i++) out[i] = (z[i] - t.mean[i]) / t.std[i];
  return out;
}

/** Undo that standardisation, so the decoder sees codes in its own units. */
export function unscaleCode(t: { mean: Float64Array; std: Float64Array }, z: ArrayLike<number>): Float64Array {
  const out = new Float64Array(LDIM);
  for (let i = 0; i < LDIM; i++) out[i] = z[i] * t.std[i] + t.mean[i];
  return out;
}

let cache: LatToy | null = null;

export async function ensureLatToy(onProgress?: (p: number) => void): Promise<LatToy> {
  if (cache) return cache;
  const data = makeDataset(192, 3);
  const ae = await trainAE(data, (p) => onProgress?.(p * 0.7));
  const codes = data.map((x) => encode(ae, x));
  const mean = new Float64Array(LDIM);
  const std = new Float64Array(LDIM);
  for (const z of codes) for (let i = 0; i < LDIM; i++) mean[i] += z[i] / codes.length;
  for (const z of codes) for (let i = 0; i < LDIM; i++) std[i] += (z[i] - mean[i]) * (z[i] - mean[i]) / codes.length;
  for (let i = 0; i < LDIM; i++) std[i] = Math.sqrt(std[i]) || 1;
  const scaled = codes.map((z) => scaleCode({ mean, std }, z));
  const model = createLatModel();
  const schedule = latentSchedule();
  const loss = await trainLatSteps(model, scaled, schedule, { steps: 1600, batch: 32, lr: 3e-3, onProgress: (p) => onProgress?.(0.7 + p * 0.3) });
  cache = { ae, model, data, codes, schedule, loss, mean, std };
  return cache;
}

export function resetLatCache() {
  cache = null;
}
