/**
 * A class-conditioned toy denoiser: the same 16×16 MLP as lib/nn.ts, with one extra input block
 * carrying the condition c. Trained here in the browser on four synthetic shape families, with the
 * condition dropped to zero on 10% of the batches, which is exactly how classifier-free guidance is
 * trained: the same weights learn both ε(x_t, t, c) and ε(x_t, t, ∅).
 *
 * Everything below is computed, not scripted: losses, predictions, the guidance combination and the
 * attention weights are real arithmetic on real numbers. The model is a toy — 16×16 grey patches,
 * one hidden layer — and it is labelled as one wherever it is shown.
 */
import { RNG } from './rng';
import { makeSchedule, sinusoidalEmbedding, type Schedule } from './ddpm';
import { N, TEMB, makeDataset } from './nn';

export const NCLS = 4;
export const CLASS_NAMES = ['disc', 'bar', 'texture', 'ring'] as const;
export const CLASS_WORDS: string[][] = [
  ['disk', 'disc', 'dot', 'blob', 'ball'],
  ['bar', 'stripe', 'line', 'rod', 'stick'],
  ['texture', 'noise', 'pattern', 'grain', 'mesh'],
  ['ring', 'donut', 'halo', 'hoop', 'circle'],
];

export interface Labeled {
  imgs: Float64Array[];
  labels: number[];
  protos: Float64Array[]; // mean image of each class
}

/** makeDataset labels each patch by its index mod 4 (kind = n % 4), so the labels are exact. */
export function labeledData(count = 360, seed = 3): Labeled {
  const imgs = makeDataset(count, seed);
  const labels = imgs.map((_, i) => i % NCLS);
  const protos: Float64Array[] = [];
  for (let k = 0; k < NCLS; k++) {
    const acc = new Float64Array(N);
    let n = 0;
    for (let i = 0; i < imgs.length; i++) {
      if (labels[i] !== k) continue;
      for (let j = 0; j < N; j++) acc[j] += imgs[i][j];
      n++;
    }
    for (let j = 0; j < N; j++) acc[j] /= Math.max(1, n);
    protos.push(acc);
  }
  return { imgs, labels, protos };
}

export interface CondModel {
  din: number;
  hid: number;
  dout: number;
  W1: Float64Array;
  b1: Float64Array;
  W2: Float64Array;
  b2: Float64Array;
  mW1: Float64Array; vW1: Float64Array; mb1: Float64Array; vb1: Float64Array;
  mW2: Float64Array; vW2: Float64Array; mb2: Float64Array; vb2: Float64Array;
  step: number;
  lossHistory: { step: number; loss: number }[];
}

export function createCondModel(hid = 192, seed = 7): CondModel {
  const din = N + TEMB + NCLS;
  const dout = N;
  const r = new RNG(seed);
  const W1 = new Float64Array(hid * din);
  const W2 = new Float64Array(dout * hid);
  const s1 = Math.sqrt(2 / din);
  const s2 = Math.sqrt(1 / hid);
  for (let i = 0; i < W1.length; i++) W1[i] = r.gauss() * s1;
  for (let i = 0; i < W2.length; i++) W2[i] = r.gauss() * s2;
  return {
    din, hid, dout, W1, b1: new Float64Array(hid), W2, b2: new Float64Array(dout),
    mW1: new Float64Array(hid * din), vW1: new Float64Array(hid * din),
    mb1: new Float64Array(hid), vb1: new Float64Array(hid),
    mW2: new Float64Array(dout * hid), vW2: new Float64Array(dout * hid),
    mb2: new Float64Array(dout), vb2: new Float64Array(dout),
    step: 0, lossHistory: [],
  };
}

export function condParamCount(m: CondModel): number {
  return m.W1.length + m.b1.length + m.W2.length + m.b2.length;
}

/** code is a length-NCLS vector: one-hot for a class, all zeros for the null condition ∅. */
function inputVec(xt: Float64Array, t: number, T: number, code: Float64Array): Float64Array {
  const v = new Float64Array(N + TEMB + NCLS);
  v.set(xt.subarray(0, N));
  v.set(sinusoidalEmbedding(t / Math.max(1, T - 1), TEMB), N);
  v.set(code, N + TEMB);
  return v;
}

function forward(m: CondModel, input: Float64Array) {
  const hid = m.hid;
  const act = new Float64Array(hid);
  for (let j = 0; j < hid; j++) {
    let s = m.b1[j];
    const off = j * m.din;
    for (let i = 0; i < m.din; i++) s += m.W1[off + i] * input[i];
    act[j] = Math.tanh(s);
  }
  const out = new Float64Array(m.dout);
  for (let k = 0; k < m.dout; k++) {
    let s = m.b2[k];
    const off = k * hid;
    for (let j = 0; j < hid; j++) s += m.W2[off + j] * act[j];
    out[k] = s;
  }
  return { input, act, out };
}

export function oneHot(cls: number): Float64Array {
  const v = new Float64Array(NCLS);
  if (cls >= 0 && cls < NCLS) v[cls] = 1;
  return v;
}

export const NULL_CODE = new Float64Array(NCLS);

/** The model is trained to predict x̂₀ (bounded), which is stable for a small MLP. */
export function predictCond(m: CondModel, xt: Float64Array, t: number, T: number, code: Float64Array): Float64Array {
  return forward(m, inputVec(xt, t, T, code)).out;
}

export interface CondTrainOpts {
  steps: number;
  batch: number;
  lr: number;
  seed: number;
  schedule: Schedule;
  data: Labeled;
  dropP?: number; // probability the condition is replaced by ∅ (classifier-free training)
}

export function trainCond(m: CondModel, o: CondTrainOpts): number {
  const rng = new RNG(o.seed + m.step * 7919);
  const dropP = o.dropP ?? 0.1;
  const beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
  let lastLoss = 0;
  for (let s = 0; s < o.steps; s++) {
    const gW1 = new Float64Array(m.W1.length);
    const gb1 = new Float64Array(m.b1.length);
    const gW2 = new Float64Array(m.W2.length);
    const gb2 = new Float64Array(m.b2.length);
    let batchLoss = 0;
    for (let b = 0; b < o.batch; b++) {
      const idx = rng.randint(o.data.imgs.length);
      const x0 = o.data.imgs[idx];
      const code = rng.uniform() < dropP ? NULL_CODE : oneHot(o.data.labels[idx]);
      const t = rng.randint(o.schedule.T);
      const noise = new Float64Array(N);
      for (let i = 0; i < N; i++) noise[i] = rng.gauss();
      const a = o.schedule.sqrtAlphaBar[t];
      const bb = o.schedule.sqrtOneMinusAlphaBar[t];
      const xt = new Float64Array(N);
      for (let i = 0; i < N; i++) xt[i] = a * x0[i] + bb * noise[i];
      const { input, act, out } = forward(m, inputVec(xt, t, o.schedule.T, code));
      const dOut = new Float64Array(m.dout);
      for (let k = 0; k < m.dout; k++) {
        const e = out[k] - x0[k];
        batchLoss += e * e;
        dOut[k] = (2 * e) / N;
      }
      for (let k = 0; k < m.dout; k++) {
        const off = k * m.hid;
        const g = dOut[k];
        if (g === 0) continue;
        for (let j = 0; j < m.hid; j++) gW2[off + j] += g * act[j];
        gb2[k] += g;
      }
      const dAct = new Float64Array(m.hid);
      for (let k = 0; k < m.dout; k++) {
        const g = dOut[k];
        if (g === 0) continue;
        const off = k * m.hid;
        for (let j = 0; j < m.hid; j++) dAct[j] += g * m.W2[off + j];
      }
      for (let j = 0; j < m.hid; j++) {
        const dPre = dAct[j] * (1 - act[j] * act[j]);
        if (dPre === 0) continue;
        const off = j * m.din;
        for (let i = 0; i < m.din; i++) gW1[off + i] += dPre * input[i];
        gb1[j] += dPre;
      }
    }
    const inv = 1 / o.batch;
    m.step++;
    const t1 = 1 - Math.pow(beta1, m.step);
    const t2 = 1 - Math.pow(beta2, m.step);
    const upd = (W: Float64Array, G: Float64Array, M: Float64Array, V: Float64Array, i: number) => {
      const g = G[i] * inv;
      M[i] = beta1 * M[i] + (1 - beta1) * g;
      V[i] = beta2 * V[i] + (1 - beta2) * g * g;
      W[i] -= (o.lr * (M[i] / t1)) / (Math.sqrt(V[i] / t2) + eps);
    };
    for (let i = 0; i < m.W1.length; i++) upd(m.W1, gW1, m.mW1, m.vW1, i);
    for (let i = 0; i < m.b1.length; i++) upd(m.b1, gb1, m.mb1, m.vb1, i);
    for (let i = 0; i < m.W2.length; i++) upd(m.W2, gW2, m.mW2, m.vW2, i);
    for (let i = 0; i < m.b2.length; i++) upd(m.b2, gb2, m.mb2, m.vb2, i);
    lastLoss = batchLoss / (o.batch * N);
    if (m.step % 10 === 0) m.lossHistory.push({ step: m.step, loss: lastLoss });
  }
  return lastLoss;
}

export interface CondToy {
  model: CondModel;
  sched: Schedule;
  data: Labeled;
  loss: number;
}

let cache: CondToy | null = null;
let training: Promise<CondToy> | null = null;

export function getCondToy(): CondToy | null {
  return cache;
}

export async function ensureCondToy(onProgress?: (p: number) => void, totalSteps = 3000): Promise<CondToy> {
  if (cache) return cache;
  if (training) return training;
  training = (async () => {
    const model = createCondModel(192, 7);
    const sched = makeSchedule('cosine', { T: 200 });
    const data = labeledData(360, 3);
    const chunk = 30;
    let loss = 0;
    for (let done = 0; done < totalSteps; done += chunk) {
      loss = trainCond(model, { steps: chunk, batch: 24, lr: 3e-3, seed: 7, schedule: sched, data });
      onProgress?.(Math.min(1, (done + chunk) / totalSteps));
      await new Promise((r) => setTimeout(r, 0));
    }
    cache = { model, sched, data, loss };
    training = null;
    return cache;
  })();
  return training;
}

export function resetCondCache() {
  cache = null;
  training = null;
}

/** ε from the model's x̂₀: ε = (x_t − √ᾱ·x̂₀) / √(1−ᾱ), with x̂₀ clamped to the data range. */
export function condEps(toy: CondToy, x: Float64Array, t: number, code: Float64Array): Float64Array {
  const x0 = predictCond(toy.model, x, t, toy.sched.T, code);
  const a = toy.sched.sqrtAlphaBar[t];
  const bb = toy.sched.sqrtOneMinusAlphaBar[t];
  const eps = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const v = x0[i] < -1 ? -1 : x0[i] > 1 ? 1 : x0[i];
    eps[i] = (x[i] - a * v) / Math.max(1e-6, bb);
  }
  return eps;
}

export interface GuidedOpts {
  cls: number; // target class
  w: number; // guidance scale
  neg?: number | null; // negative class (null = empty prompt ∅)
  steps?: number; // sampling steps (defaults to the full schedule)
  eta?: number;
  captureAt?: number; // timestep to keep the state and the eps triple from (default T/2)
}

export interface GuidedRun {
  out: Float64Array;
  xCapture: Float64Array; // x_t at captureAt, the state the eps triple below belongs to
  captureT: number;
  epsCond: Float64Array; // ε(x_t, t, c) at the first step
  epsUncond: Float64Array; // ε(x_t, t, ∅ or the negative class)
  epsGuided: Float64Array; // the combination actually used
  nfe: number;
  ms: number;
}

/** The CFG combination from slide 78, on the real model outputs. */
export function cfg(epsUncond: Float64Array, epsCond: Float64Array, w: number): Float64Array {
  const out = new Float64Array(N);
  for (let i = 0; i < N; i++) out[i] = epsUncond[i] + w * (epsCond[i] - epsUncond[i]);
  return out;
}

/** One reverse loop with classifier-free guidance. Deterministic apart from the seeded z draws. */
export function runGuided(toy: CondToy, seed: number, o: GuidedOpts): GuidedRun {
  const sched = toy.sched;
  const steps = o.steps ?? sched.T;
  const eta = o.eta ?? 0;
  const codeC = oneHot(o.cls);
  const codeU = o.neg === null || o.neg === undefined ? NULL_CODE : oneHot(o.neg);
  const rng = new RNG(seed);
  const zrng = new RNG(seed + 7919);
  const ts = steps === sched.T
    ? Array.from({ length: sched.T }, (_, i) => sched.T - 1 - i)
    : Array.from({ length: steps }, (_, i) => Math.round(((steps - 1 - i) * (sched.T - 1)) / (steps - 1)));
  let xt = rng.normal(N);
  const captureAt = o.captureAt ?? Math.floor(sched.T / 2);
  let first: { c: Float64Array; u: Float64Array; g: Float64Array; x: Float64Array; t: number } | null = null;
  const t0 = performance.now();
  let nfe = 0;
  for (let i = 0; i < ts.length; i++) {
    const t = ts[i];
    const epsC = condEps(toy, xt, t, codeC);
    const epsU = condEps(toy, xt, t, codeU);
    const epsG = cfg(epsU, epsC, o.w);
    nfe += 2;
    if (!first && t <= captureAt) first = { c: epsC, u: epsU, g: epsG, x: Float64Array.from(xt), t };
    const a = sched.sqrtAlphaBar[t];
    const bb = sched.sqrtOneMinusAlphaBar[t];
    const x0 = new Float64Array(N);
    for (let j = 0; j < N; j++) {
      const v = (xt[j] - bb * epsG[j]) / Math.max(1e-6, a);
      x0[j] = v < -1.5 ? -1.5 : v > 1.5 ? 1.5 : v;
    }
    const tPrev = i + 1 < ts.length ? ts[i + 1] : -1;
    const next = new Float64Array(N);
    if (tPrev < 0) {
      next.set(x0);
    } else {
      const abPrev = sched.alphaBar[tPrev];
      const sigma = eta * Math.sqrt(((1 - abPrev) / (1 - sched.alphaBar[t])) * (1 - sched.alphaBar[t] / abPrev));
      const z = eta > 0 ? zrng.normal(N) : new Float64Array(N);
      const dirCoef = Math.sqrt(Math.max(0, 1 - abPrev - sigma * sigma));
      // deterministic DDIM: x_{t-1} = √ᾱ_{t-1}·x̂₀ + √(1−ᾱ_{t-1}−σ²)·ε  (+ σz when η > 0)
      for (let j = 0; j < N; j++) next[j] = Math.sqrt(abPrev) * x0[j] + dirCoef * epsG[j] + sigma * z[j];
    }
    xt = next;
  }
  const ms = performance.now() - t0;
  const cap = first ?? { c: condEps(toy, xt, 0, codeC), u: condEps(toy, xt, 0, codeU), g: xt, x: xt, t: 0 };
  return {
    out: xt,
    xCapture: cap.x,
    captureT: cap.t,
    epsCond: cap.c,
    epsUncond: cap.u,
    epsGuided: cap.g,
    nfe,
    ms,
  };
}

export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function norm(a: ArrayLike<number>): number {
  return Math.sqrt(dot(a, a));
}

/** Mean absolute distance from a sample to a class prototype (a real, if crude, "does it look like c"). */
export function distToProto(x: ArrayLike<number>, proto: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < x.length; i++) s += Math.abs(x[i] - proto[i]);
  return s / x.length;
}

/** Fraction of pixels pinned at the ends of the range: the saturation that high guidance causes. */
export function saturation(x: ArrayLike<number>, edge = 0.98): number {
  let n = 0;
  for (let i = 0; i < x.length; i++) if (x[i] > edge || x[i] < -edge) n++;
  return n / x.length;
}

/** Mean pairwise distance across samples: a diversity measure that does not need a classifier. */
export function pairwiseDiversity(samples: Float64Array[]): number {
  let s = 0;
  let n = 0;
  for (let i = 0; i < samples.length; i++) {
    for (let j = i + 1; j < samples.length; j++) {
      let acc = 0;
      for (let k = 0; k < samples[i].length; k++) acc += Math.abs(samples[i][k] - samples[j][k]);
      s += acc / samples[i].length;
      n++;
    }
  }
  return n ? s / n : 0;
}

export const PATCHG = 4; // 4×4 patch grid over the 16×16 image
export const PATCHD = PATCHG * PATCHG; // 16 numbers per patch feature

/** Mean-pool an image to a 4×4 grid, flattened: the "spatial features" a cross-attention layer sees. */
export function patchFeature(x: ArrayLike<number>, py: number, px: number): Float64Array {
  const s = 16 / PATCHG; // 4 pixels per patch cell
  const v = new Float64Array(PATCHD);
  let k = 0;
  for (let y = 0; y < 4; y++) {
    for (let x2 = 0; x2 < 4; x2++) {
      v[k++] = x[(py * s + y) * 16 + (px * s + x2)];
    }
  }
  return v;
}

/** The same for a whole image: PATCHG² features of length PATCHD. */
export function patchGrid(x: ArrayLike<number>): Float64Array[] {
  const out: Float64Array[] = [];
  for (let py = 0; py < PATCHG; py++) for (let px = 0; px < PATCHG; px++) out.push(patchFeature(x, py, px));
  return out;
}

/** softmax over a row, done the stable way. */
export function softmax(row: number[]): number[] {
  const mx = Math.max(...row);
  const ex = row.map((v) => Math.exp(v - mx));
  const s = ex.reduce((a, b) => a + b, 0);
  return ex.map((v) => v / s);
}

export interface AttentionResult {
  rows: number[][]; // 16 patches × NCLS tokens, each row sums to 1
  argmax: number[]; // the class each patch attends to most
  rowSums: number[];
}

/**
 * Cross-attention with the four class prototypes as the "text tokens":
 *   Q = patch features of the image, K = V = the prototypes' patch features.
 * The scores are Q·Kᵀ/√d and the weights are a real softmax, exactly slide 75's formula.
 */
export function prototypeAttention(x: ArrayLike<number>, protos: Float64Array[]): AttentionResult {
  const q = patchGrid(x); // 16 query patches, 16 numbers each
  const k = protos.map((p) => patchGrid(p)); // per class: 16 prototype patches
  const d = PATCHD;
  const rows: number[][] = [];
  const argmax: number[] = [];
  const rowSums: number[] = [];
  for (let i = 0; i < q.length; i++) {
    const scores = k.map((grid) => {
      // score a class by its single best-matching patch: cos(q, k) maximised over that class's patches
      let best = -Infinity;
      for (const kp of grid) {
        let dotp = 0;
        let nq = 0;
        let nk = 0;
        for (let j = 0; j < d; j++) {
          dotp += q[i][j] * kp[j];
          nq += q[i][j] * q[i][j];
          nk += kp[j] * kp[j];
        }
        const cos = dotp / (Math.sqrt(nq * nk) + 1e-9);
        if (cos > best) best = cos;
      }
      return best * 4; // a temperature so the softmax is not flat
    });
    const w = softmax(scores);
    rows.push(w);
    rowSums.push(w.reduce((a, b) => a + b, 0));
    let best = 0;
    for (let c = 1; c < w.length; c++) if (w[c] > w[best]) best = c;
    argmax.push(best);
  }
  return { rows, argmax, rowSums };
}

/** Map a typed prompt to a class with a lookup table — a stand-in for a text encoder, labelled as one. */
export function promptToClass(prompt: string): { cls: number; hits: string[]; unknown: string[] } {
  const words = prompt.toLowerCase().replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter(Boolean);
  const hits: string[] = [];
  const unknown: string[] = [];
  let cls = -1;
  for (const wd of words) {
    let found = -1;
    for (let k = 0; k < NCLS; k++) if (CLASS_WORDS[k].includes(wd)) found = k;
    if (found >= 0) {
      hits.push(wd);
      if (cls < 0) cls = found;
    } else unknown.push(wd);
  }
  return { cls: cls < 0 ? 0 : cls, hits, unknown };
}

/** A hash embedding of each token: d numbers per token, C ∈ R^{L×d}. Stand-in, and labelled so. */
export function tokenEmbeddings(tokens: string[], d = 8): Float64Array[] {
  return tokens.map((tok) => {
    const v = new Float64Array(d);
    let h = 2166136261;
    for (let i = 0; i < tok.length; i++) {
      h ^= tok.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    for (let j = 0; j < d; j++) {
      h ^= h << 13;
      h ^= h >>> 17;
      h ^= h << 5;
      v[j] = ((h >>> 0) / 4294967296) * 2 - 1;
    }
    const n = Math.sqrt(v.reduce((a, b) => a + b * b, 0)) || 1;
    for (let j = 0; j < d; j++) v[j] /= n;
    return v;
  });
}
