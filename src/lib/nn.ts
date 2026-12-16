/**
 * A genuinely trainable toy denoiser: a small MLP ε_θ(x_t, t) trained in the browser with Adam.
 * Nothing here is scripted: losses, gradients and predictions are computed from real arithmetic.
 * It is deliberately tiny (a 16×16 grayscale patch), so treat it as a teaching model, not a DDPM.
 */
import { RNG, mulberry32 } from './rng';
import { makeSchedule, sinusoidalEmbedding, type Schedule } from './ddpm';

export const PATCH = 16; // 16×16 grayscale patches
export const N = PATCH * PATCH;
export const TEMB = 8;

export interface ToyModel {
  din: number;
  hid: number;
  dout: number;
  W1: Float64Array; // hid × din
  b1: Float64Array;
  W2: Float64Array; // dout × hid
  b2: Float64Array;
  /** Adam state */
  mW1: Float64Array; vW1: Float64Array; mb1: Float64Array; vb1: Float64Array;
  mW2: Float64Array; vW2: Float64Array; mb2: Float64Array; vb2: Float64Array;
  step: number;
  trainedSteps: number;
  lossHistory: { step: number; loss: number }[];
}

export function createModel(hid = 128, seed = 7): ToyModel {
  const din = N + TEMB;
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
    step: 0, trainedSteps: 0, lossHistory: [],
  };
}

export function paramCount(m: ToyModel): number {
  return m.W1.length + m.b1.length + m.W2.length + m.b2.length;
}

function inputVec(xt: Float64Array, t: number, T: number): Float64Array {
  const v = new Float64Array(N + TEMB);
  v.set(xt.subarray(0, N));
  const emb = sinusoidalEmbedding(t / Math.max(1, T - 1), TEMB);
  v.set(emb, N);
  return v;
}

/** Forward pass with cached activations for backprop. */
function forward(m: ToyModel, input: Float64Array) {
  const hid = m.hid;
  const pre = new Float64Array(hid);
  const act = new Float64Array(hid);
  for (let j = 0; j < hid; j++) {
    let s = m.b1[j];
    const off = j * m.din;
    for (let i = 0; i < m.din; i++) s += m.W1[off + i] * input[i];
    pre[j] = s;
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

export function predict(m: ToyModel, xt: Float64Array, t: number, T: number): Float64Array {
  return forward(m, inputVec(xt, t, T)).out;
}

export interface TrainOpts {
  steps: number;
  batch: number;
  lr: number;
  seed: number;
  schedule: Schedule;
  dataset: Float64Array[];
  target?: 'eps' | 'x0' | 'v';
}

/** One Adam training step over a batch; returns the mean MSE loss of that batch. */
export function trainSteps(m: ToyModel, o: TrainOpts): number {
  const rng = new RNG(o.seed + m.step * 7919);
  const beta1 = 0.9, beta2 = 0.999, eps = 1e-8;
  let lastLoss = 0;
  for (let s = 0; s < o.steps; s++) {
    const gW1 = new Float64Array(m.W1.length);
    const gb1 = new Float64Array(m.b1.length);
    const gW2 = new Float64Array(m.W2.length);
    const gb2 = new Float64Array(m.b2.length);
    let batchLoss = 0;
    for (let b = 0; b < o.batch; b++) {
      const x0 = o.dataset[rng.randint(o.dataset.length)];
      const t = rng.randint(o.schedule.T);
      const noise = new Float64Array(N);
      for (let i = 0; i < N; i++) noise[i] = rng.gauss();
      const a = o.schedule.sqrtAlphaBar[t];
      const bb = o.schedule.sqrtOneMinusAlphaBar[t];
      const xt = new Float64Array(N);
      for (let i = 0; i < N; i++) xt[i] = a * x0[i] + bb * noise[i];
      let target: Float64Array;
      const kind = o.target ?? 'eps';
      if (kind === 'eps') target = noise;
      else if (kind === 'x0') target = x0;
      else {
        target = new Float64Array(N);
        for (let i = 0; i < N; i++) target[i] = a * noise[i] - bb * x0[i];
      }
      const { input, act, out } = forward(m, inputVec(xt, t, o.schedule.T));
      const dOut = new Float64Array(m.dout);
      for (let k = 0; k < m.dout; k++) {
        const e = out[k] - target[k];
        batchLoss += e * e;
        dOut[k] = (2 * e) / N;
      }
      // backward through layer 2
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
        const dPre = dAct[j] * (1 - act[j] * act[j]); // tanh'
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
      const mh = M[i] / t1;
      const vh = V[i] / t2;
      W[i] -= (o.lr * mh) / (Math.sqrt(vh) + eps);
    };
    for (let i = 0; i < m.W1.length; i++) upd(m.W1, gW1, m.mW1, m.vW1, i);
    for (let i = 0; i < m.b1.length; i++) upd(m.b1, gb1, m.mb1, m.vb1, i);
    for (let i = 0; i < m.W2.length; i++) upd(m.W2, gW2, m.mW2, m.vW2, i);
    for (let i = 0; i < m.b2.length; i++) upd(m.b2, gb2, m.mb2, m.vb2, i);
    lastLoss = batchLoss / (o.batch * N);
    m.trainedSteps++;
    if (m.step % 5 === 0 || s === o.steps - 1) m.lossHistory.push({ step: m.step, loss: lastLoss });
  }
  return lastLoss;
}

/** Validation loss on held-out patches (real measurement). */
export function evaluate(m: ToyModel, dataset: Float64Array[], schedule: Schedule, seed = 99, count = 32): number {
  const rng = new RNG(seed);
  let loss = 0;
  for (let b = 0; b < count; b++) {
    const x0 = dataset[rng.randint(dataset.length)];
    const t = rng.randint(schedule.T);
    const xt = new Float64Array(N);
    const noise = new Float64Array(N);
    const a = schedule.sqrtAlphaBar[t];
    const bb = schedule.sqrtOneMinusAlphaBar[t];
    for (let i = 0; i < N; i++) {
      noise[i] = rng.gauss();
      xt[i] = a * x0[i] + bb * noise[i];
    }
    const pred = predict(m, xt, t, schedule.T);
    for (let i = 0; i < N; i++) {
      const e = pred[i] - noise[i];
      loss += e * e;
    }
  }
  return loss / (count * N);
}

/** Validation MSE for an x₀-predicting model (the target the shared toy model uses). */
export function evaluateX0(m: ToyModel, dataset: Float64Array[], schedule: Schedule, seed = 99, count = 32): number {
  const rng = new RNG(seed);
  let loss = 0;
  for (let b = 0; b < count; b++) {
    const x0 = dataset[rng.randint(dataset.length)];
    const t = rng.randint(schedule.T);
    const xt = new Float64Array(N);
    const a = schedule.sqrtAlphaBar[t];
    const bb = schedule.sqrtOneMinusAlphaBar[t];
    for (let i = 0; i < N; i++) xt[i] = a * x0[i] + bb * rng.gauss();
    const pred = predict(m, xt, t, schedule.T);
    for (let i = 0; i < N; i++) {
      const e = pred[i] - x0[i];
      loss += e * e;
    }
  }
  return loss / (count * N);
}

/** A synthetic dataset of simple grayscale shapes — small, learnable, and not a stand-in for real images. */
export function makeDataset(count = 320, seed = 3): Float64Array[] {
  const rng = new RNG(seed);
  const out: Float64Array[] = [];
  for (let n = 0; n < count; n++) {
    const img = new Float64Array(N);
    const kind = n % 4;
    const cx = rng.uniformRange(4, PATCH - 4);
    const cy = rng.uniformRange(4, PATCH - 4);
    const rad = rng.uniformRange(2.6, 5.2);
    const angle = rng.uniform() * Math.PI;
    const width = rng.uniformRange(1.4, 3.2);
    for (let y = 0; y < PATCH; y++) {
      for (let x = 0; x < PATCH; x++) {
        let v = 0;
        if (kind === 0) {
          const d = Math.hypot(x - cx, y - cy);
          v = 1 / (1 + Math.exp((d - rad) * 2.2)); // soft disk
        } else if (kind === 1) {
          const u = (x - cx) * Math.cos(angle) + (y - cy) * Math.sin(angle);
          const w = -(x - cx) * Math.sin(angle) + (y - cy) * Math.cos(angle);
          v = Math.exp(-(u * u) / 2) * Math.exp(-(w * w) / (2 * width * width)); // bar
        } else if (kind === 2) {
          v = 0.5 + 0.5 * Math.sin(0.9 * x + angle * 2) * Math.cos(0.7 * y); // texture
        } else {
          const ring = Math.abs(Math.hypot(x - cx, y - cy) - rad);
          v = Math.exp(-(ring * ring) * 1.6); // ring
        }
        img[y * PATCH + x] = Math.max(0, Math.min(1, v));
      }
    }
    out.push(img);
  }
  return out;
}

export const toySchedule = () => makeSchedule('cosine', { T: 200 });

export function seededNoise(seed: number): Float64Array {
  const r = mulberry32(seed);
  const out = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    let u = 0;
    while (u === 0) u = r();
    out[i] = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
  }
  return out;
}
