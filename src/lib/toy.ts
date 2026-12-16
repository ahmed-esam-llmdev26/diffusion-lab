/** Shared, lazily-trained toy denoiser so every lab uses the same real model instance. */
import { createModel, makeDataset, trainSteps, evaluateX0, predict, N, type ToyModel } from './nn';
import { makeSchedule, type Schedule } from './ddpm';

export interface Toy {
  model: ToyModel;
  sched: Schedule;
  train: Float64Array[];
  val: Float64Array[];
  valLoss: number;
}

let cache: Toy | null = null;
let training: Promise<Toy> | null = null;

export function toyInstance(steps = 500, hid = 128, lr = 3e-3, seed = 7): Toy {
  const model = createModel(hid, seed);
  const sched = makeSchedule('cosine', { T: 200 });
  const all = makeDataset(360, 3);
  const train = all.slice(0, 320);
  const val = all.slice(320);
  trainSteps(model, { steps, batch: 16, lr, seed, schedule: sched, dataset: train, target: 'x0' });
  const valLoss = evaluateX0(model, val, sched);
  return { model, sched, train, val, valLoss };
}

export function getCachedToy(): Toy | null {
  return cache;
}

/** Train once (blocking in chunks so the UI can paint), then reuse across labs. */
export async function ensureToy(onProgress?: (p: number) => void, totalSteps = 1000): Promise<Toy> {
  if (cache) return cache;
  if (training) return training;
  training = (async () => {
    const model = createModel(128, 7);
    const sched = makeSchedule('cosine', { T: 200 });
    const all = makeDataset(360, 3);
    const train = all.slice(0, 320);
    const val = all.slice(320);
    const chunk = 40;
    for (let done = 0; done < totalSteps; done += chunk) {
      trainSteps(model, { steps: chunk, batch: 16, lr: 4e-3, seed: 7, schedule: sched, dataset: train, target: 'x0' });
      onProgress?.(Math.min(1, (done + chunk) / totalSteps));
      await new Promise((r) => setTimeout(r, 0));
    }
    const valLoss = evaluateX0(model, val, sched);
    cache = { model, sched, train, val, valLoss };
    training = null;
    return cache;
  })();
  return training;
}

/**
 * The shared toy model predicts x̂₀ (bounded, stable for a small MLP). Samplers need ε, so convert:
 * ε = (x_t − √ᾱ_t·x̂₀) / √(1−ᾱ_t), with x̂₀ clamped to [−1, 1].
 */
export function toyEps(toy: Toy, x: Float64Array, tFloat: number): Float64Array {
  const T = toy.sched.T;
  const out = predict(toy.model, x, tFloat, T);
  const i = Math.max(0, Math.min(T - 1, Math.floor(tFloat)));
  const j = Math.max(0, Math.min(T - 1, i + 1));
  const f = Math.max(0, Math.min(1, tFloat - i));
  const ab = Math.exp((1 - f) * Math.log(toy.sched.alphaBar[i]) + f * Math.log(toy.sched.alphaBar[j]));
  const a = Math.sqrt(ab);
  const b = Math.sqrt(Math.max(1e-8, 1 - ab));
  const eps = new Float64Array(N);
  for (let k = 0; k < N; k++) {
    const x0 = Math.max(-1, Math.min(1, out[k]));
    eps[k] = (x[k] - a * x0) / b;
  }
  return eps;
}

export function resetToyCache() {
  cache = null;
  training = null;
}
