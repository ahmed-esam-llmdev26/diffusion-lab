/**
 * Reverse sampling runs, shared by the section F stepper and its step-count experiment.
 * Both samplers use the same trained toy denoiser (see lib/toy.ts) so any difference between
 * their outputs comes from the sampler, not from the model.
 */
import { ddimStep, ddpmStep, reverseMean, timestepGrid, type Schedule } from './ddpm';
import { toyEps, type Toy } from './toy';
import { N } from './nn';
import { RNG } from './rng';

export interface Frame {
  t: number;
  xt: Float64Array;
  eps: Float64Array;
  mu: Float64Array;
  sigma: number;
  z: Float64Array;
  next: Float64Array;
}

export interface Run {
  frames: Frame[];
  out: Float64Array;
  nfe: number;
}

/** The DDPM ancestral sampler: visit every timestep, draw a fresh z at each one. */
export function runDDPM(toy: Toy, seed: number): Run {
  const sched: Schedule = toy.sched;
  const rng = new RNG(seed);
  let xt = rng.normal(N);
  const frames: Frame[] = [];
  for (let t = sched.T - 1; t >= 0; t--) {
    const eps = toyEps(toy, xt, t);
    const mu = reverseMean(xt, eps, t, sched);
    const sigma = Math.sqrt(sched.posteriorVar[t]);
    const z = t > 0 ? rng.normal(N) : new Float64Array(N);
    const next = ddpmStep(xt, eps, t, sched, z);
    frames.push({ t, xt, eps, mu, sigma, z, next });
    xt = next;
  }
  return { frames, out: xt, nfe: sched.T };
}

/**
 * DDIM: visit `steps` of the training timesteps instead of all of them.
 * At η = 0 it reads no random numbers at all; at η > 0 it draws one z per step (Song et al. 2020).
 */
export function runDDIM(toy: Toy, seed: number, steps: number, opts: { eta?: number; zSeed?: number } = {}): Run {
  const sched: Schedule = toy.sched;
  const eta = opts.eta ?? 0;
  const rng = new RNG(seed);
  const zrng = new RNG(opts.zSeed ?? 1);
  let xt = rng.normal(N);
  const ts = timestepGrid(steps, sched.T);
  const frames: Frame[] = [];
  for (let i = 0; i < ts.length; i++) {
    const t = ts[i];
    const tPrev = i + 1 < ts.length ? ts[i + 1] : -1;
    const eps = toyEps(toy, xt, t);
    const z = eta > 0 ? zrng.normal(N) : null;
    const mu = new Float64Array(N);
    const next = ddimStep(xt, eps, t, tPrev, sched, eta, z);
    frames.push({ t, xt, eps, mu, sigma: 0, z: z ?? new Float64Array(N), next });
    xt = next;
  }
  return { frames, out: xt, nfe: ts.length };
}

export function meanAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
  return s / a.length;
}

export function stats(a: ArrayLike<number>) {
  let m = 0;
  for (let i = 0; i < a.length; i++) m += a[i];
  m /= a.length;
  let v = 0;
  for (let i = 0; i < a.length; i++) v += (a[i] - m) ** 2;
  return { mean: m, sd: Math.sqrt(v / a.length) };
}

/** Clamp to [0,1] for display. */
export function view(a: ArrayLike<number>) {
  return Array.from(a, (v) => Math.min(1, Math.max(0, v)));
}

/** Signed values (noise, means) centred on mid grey. */
export function signed(a: ArrayLike<number>, scale = 6) {
  return Array.from(a, (v) => Math.min(1, Math.max(0, 0.5 + v / scale)));
}
