/**
 * DDPM / DDIM mathematics, implemented from the original papers.
 * References: Ho et al. 2020 (arXiv:2006.11239), Nichol & Dhariwal 2021 (arXiv:2102.09672),
 * Song et al. 2020 DDIM (arXiv:2010.02502), Lu et al. 2022 DPM-Solver (arXiv:2206.00927).
 */
export type ScheduleName = 'linear' | 'cosine' | 'scaled_linear' | 'quadratic';

export interface Schedule {
  name: ScheduleName;
  T: number;
  beta: Float64Array; // β_t, index 0..T-1
  alpha: Float64Array; // α_t = 1 − β_t
  alphaBar: Float64Array; // ᾱ_t = ∏_{s≤t} α_s
  alphaBarPrev: Float64Array; // ᾱ_{t−1} (ᾱ_{−1} = 1)
  sqrtAlphaBar: Float64Array;
  sqrtOneMinusAlphaBar: Float64Array;
  posteriorVar: Float64Array; // β̃_t
  logSnr: Float64Array; // log(ᾱ_t / (1 − ᾱ_t))
}

export interface ScheduleOptions {
  T?: number;
  betaStart?: number;
  betaEnd?: number;
  cosineS?: number;
}

/** Build a noise schedule. β values are variances in (0,1); the code never treats them as standard deviations. */
export function makeSchedule(name: ScheduleName, opts: ScheduleOptions = {}): Schedule {
  const T = opts.T ?? 1000;
  const beta = new Float64Array(T);
  if (name === 'linear') {
    const b0 = opts.betaStart ?? 1e-4;
    const b1 = opts.betaEnd ?? 0.02;
    for (let t = 0; t < T; t++) beta[t] = b0 + ((b1 - b0) * t) / (T - 1);
  } else if (name === 'quadratic') {
    const b0 = opts.betaStart ?? 1e-4;
    const b1 = opts.betaEnd ?? 0.02;
    for (let t = 0; t < T; t++) {
      const f = t / (T - 1);
      beta[t] = b0 + (b1 - b0) * f * f;
    }
  } else if (name === 'scaled_linear') {
    // The schedule used by Stable Diffusion 1.x/2.x latents (β_t = (√β0 + t(√β1−√β0))²).
    const b0 = opts.betaStart ?? 0.00085;
    const b1 = opts.betaEnd ?? 0.012;
    for (let t = 0; t < T; t++) {
      const s0 = Math.sqrt(b0);
      const s1 = Math.sqrt(b1);
      const v = s0 + ((s1 - s0) * t) / (T - 1);
      beta[t] = v * v;
    }
  } else {
    // Cosine schedule (Nichol & Dhariwal 2021), ᾱ_t = cos²((t/T + s)/(1 + s) · π/2) / cos²(s/(1+s) · π/2)
    const s = opts.cosineS ?? 0.008;
    const f = (t: number) => Math.cos((((t / T + s) / (1 + s)) * Math.PI) / 2) ** 2;
    const norm = f(0);
    let prev = 1;
    for (let t = 0; t < T; t++) {
      const ab = f(t + 1) / norm;
      const b = Math.min(0.999, 1 - ab / prev);
      beta[t] = Math.max(1e-8, b);
      prev = ab;
    }
  }
  const alpha = new Float64Array(T);
  const alphaBar = new Float64Array(T);
  const alphaBarPrev = new Float64Array(T);
  const sqrtAlphaBar = new Float64Array(T);
  const sqrtOneMinusAlphaBar = new Float64Array(T);
  const posteriorVar = new Float64Array(T);
  const logSnr = new Float64Array(T);
  let acc = 1;
  for (let t = 0; t < T; t++) {
    alpha[t] = 1 - beta[t];
    alphaBarPrev[t] = acc;
    acc *= alpha[t];
    alphaBar[t] = acc;
    sqrtAlphaBar[t] = Math.sqrt(acc);
    sqrtOneMinusAlphaBar[t] = Math.sqrt(1 - acc);
    posteriorVar[t] = (beta[t] * (1 - alphaBarPrev[t])) / (1 - acc);
    logSnr[t] = Math.log(acc / (1 - acc));
  }
  return { name, T, beta, alpha, alphaBar, alphaBarPrev, sqrtAlphaBar, sqrtOneMinusAlphaBar, posteriorVar, logSnr };
}

/** x_t = √ᾱ_t · x₀ + √(1 − ᾱ_t) · ε  (the closed form of the forward process). */
export function forwardSample(x0: ArrayLike<number>, eps: ArrayLike<number>, t: number, s: Schedule): Float64Array {
  const a = s.sqrtAlphaBar[t];
  const b = s.sqrtOneMinusAlphaBar[t];
  const out = new Float64Array(x0.length);
  for (let i = 0; i < x0.length; i++) out[i] = a * x0[i] + b * eps[i];
  return out;
}

/** One forward Markov step: q(x_t | x_{t−1}) = N(√α_t x_{t−1}, (1−α_t) I). */
export function forwardStep(prev: ArrayLike<number>, eps: ArrayLike<number>, t: number, s: Schedule): Float64Array {
  const a = Math.sqrt(s.alpha[t]);
  const b = Math.sqrt(1 - s.alpha[t]);
  const out = new Float64Array(prev.length);
  for (let i = 0; i < prev.length; i++) out[i] = a * prev[i] + b * eps[i];
  return out;
}

/** x̂₀ = (x_t − √(1 − ᾱ_t) ε_θ) / √ᾱ_t */
export function predictX0(xt: ArrayLike<number>, eps: ArrayLike<number>, t: number, s: Schedule): Float64Array {
  const a = s.sqrtAlphaBar[t];
  const b = s.sqrtOneMinusAlphaBar[t];
  const out = new Float64Array(xt.length);
  for (let i = 0; i < xt.length; i++) out[i] = (xt[i] - b * eps[i]) / a;
  return out;
}

/**
 * x̂₀ clamping: recompute ε from a clipped clean-sample estimate. Real samplers (Imagen's dynamic
 * thresholding, k-diffusion's `denoised` clamp) do this to stay on the data manifold; without it a
 * mediocre high-t prediction is amplified by 1/√ᾱ_t and the trajectory explodes.
 */
export function clippedEps(xt: ArrayLike<number>, eps: ArrayLike<number>, t: number, s: Schedule, c = 1): Float64Array {
  const a = s.sqrtAlphaBar[t];
  const b = s.sqrtOneMinusAlphaBar[t];
  const out = new Float64Array(xt.length);
  if (b < 1e-6) { out.set(eps as any); return out; }
  for (let i = 0; i < xt.length; i++) {
    let x0 = (xt[i] - b * eps[i]) / a;
    if (x0 > c) x0 = c; else if (x0 < -c) x0 = -c;
    out[i] = (xt[i] - a * x0) / b;
  }
  return out;
}

/** μ_θ(x_t,t) = 1/√α_t (x_t − β_t/√(1−ᾱ_t) · ε_θ(x_t,t)) */
export function reverseMean(xt: ArrayLike<number>, eps: ArrayLike<number>, t: number, s: Schedule): Float64Array {
  const out = new Float64Array(xt.length);
  const a = Math.sqrt(s.alpha[t]);
  const coef = s.beta[t] / s.sqrtOneMinusAlphaBar[t];
  for (let i = 0; i < xt.length; i++) out[i] = (xt[i] - coef * eps[i]) / a;
  return out;
}

/** DDPM ancestral step: x_{t−1} = μ_θ + √β̃_t · z, with z = 0 at t = 0. */
export function ddpmStep(
  xt: ArrayLike<number>,
  eps: ArrayLike<number>,
  t: number,
  s: Schedule,
  z: ArrayLike<number> | null,
): Float64Array {
  const mu = reverseMean(xt, eps, t, s);
  const sigma = Math.sqrt(s.posteriorVar[t]);
  const out = new Float64Array(xt.length);
  for (let i = 0; i < xt.length; i++) out[i] = mu[i] + (t > 0 && z ? sigma * z[i] : 0);
  return out;
}

/**
 * DDIM update (Song et al. 2020), eq. 12: x_{t−1} = √ᾱ_{t−1}·x̂₀ + √(1−ᾱ_{t−1}−σ_t²)·ε_θ + σ_t·z
 * with σ_t = η·√((1−ᾱ_{t−1})/(1−ᾱ_t))·√(1−ᾱ_t/ᾱ_{t−1}).
 */
export function ddimStep(
  xt: ArrayLike<number>,
  eps: ArrayLike<number>,
  t: number,
  tPrev: number,
  s: Schedule,
  eta: number,
  z: ArrayLike<number> | null,
): Float64Array {
  const abT = s.alphaBar[t];
  const abPrev = tPrev < 0 ? 1 : s.alphaBar[tPrev];
  const sigma = eta * Math.sqrt((1 - abPrev) / (1 - abT)) * Math.sqrt(1 - abT / abPrev);
  const x0 = predictX0(xt, eps, t, s);
  const dir = Math.sqrt(Math.max(0, 1 - abPrev - sigma * sigma));
  const out = new Float64Array(xt.length);
  for (let i = 0; i < xt.length; i++) {
    out[i] = Math.sqrt(abPrev) * x0[i] + dir * eps[i] + (z ? sigma * z[i] : 0);
  }
  return out;
}

/** VP σ_t = √((1−ᾱ_t)/ᾱ_t): the "sigma" of the equivalent VE-style parameterisation x_σ = x₀ + σ ε. */
export function sigmaOf(t: number, s: Schedule): number {
  return Math.sqrt((1 - s.alphaBar[t]) / s.alphaBar[t]);
}
export function lambdaOf(t: number, s: Schedule): number {
  return Math.log(s.sqrtAlphaBar[t] / Math.sqrt(1 - s.alphaBar[t]));
}

/** First-order Euler ODE step in σ-space (probability-flow ODE, deterministic). */
export function eulerStep(
  xt: ArrayLike<number>,
  eps: ArrayLike<number>,
  sigma: number,
  sigmaNext: number,
): Float64Array {
  const out = new Float64Array(xt.length);
  for (let i = 0; i < xt.length; i++) {
    const xSigma = xt[i] / Math.sqrt(1); // x_σ carries the same scale as x_t / √ᾱ under D(x)=x−σ ε
    const d = eps[i]; // d x / d σ = ε  in the (x_σ = x₀ + σ ε) parameterisation
    out[i] = xSigma + d * (sigmaNext - sigma);
  }
  return out;
}

/**
 * DPM-Solver-2 (Lu et al. 2022, Algorithm 2) with noise prediction, 2 model evaluations per step.
 * λ_t = log(α_t/σ_t); intermediate λ_{s1} = (λ_t + λ_s)/2.
 */
export function dpmSolver2Step(
  xt: ArrayLike<number>,
  epsAt: (x: Float64Array, lambda: number) => Float64Array,
  t: number,
  tPrev: number,
  s: Schedule,
): Float64Array {
  const lamT = lambdaOf(t, s);
  const lamS = tPrev < 0 ? lambdaOf(0, s) - 12 : lambdaOf(tPrev, s);
  const lamMid = (lamT + lamS) / 2;
  const alphaT = s.sqrtAlphaBar[t];
  const sigmaT = Math.sqrt(1 - s.alphaBar[t]);
  const toSigma = (lam: number) => Math.sqrt(1 / (1 + Math.exp(2 * lam)));
  const toAlpha = (lam: number) => Math.sqrt(1 / (1 + Math.exp(-2 * lam)));
  const sigmaMid = toSigma(lamMid);
  const alphaMid = toAlpha(lamMid);
  const sigmaS = toSigma(lamS);
  const alphaS = toAlpha(lamS);
  const h1 = lamMid - lamT;
  const e1 = epsAt(Float64Array.from(xt), lamT);
  const n = xt.length;
  const xMid = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    xMid[i] = (sigmaMid / sigmaT) * xt[i] - alphaMid * (Math.exp(-h1) - 1) * e1[i];
  }
  const h2 = lamS - lamMid;
  const e2 = epsAt(xMid, lamMid);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = (sigmaS / sigmaMid) * xMid[i] - alphaS * (Math.exp(-h2) - 1) * e2[i];
  }
  return out;
}

/** Classifier-free guidance: ε̂ = ε_∅ + w·(ε_c − ε_∅). */
export function cfgCombine(epsUncond: ArrayLike<number>, epsCond: ArrayLike<number>, w: number): Float64Array {
  const out = new Float64Array(epsUncond.length);
  for (let i = 0; i < epsUncond.length; i++) out[i] = epsUncond[i] + w * (epsCond[i] - epsUncond[i]);
  return out;
}

/** Timestep indices for a sampler that uses `steps` of the `T` training steps. */
export function timestepGrid(steps: number, T: number): number[] {
  const ts: number[] = [];
  for (let i = 0; i < steps; i++) {
    ts.push(Math.round(((T - 1) * (steps - 1 - i)) / (steps - 1)));
  }
  return ts;
}

export function sinusoidalEmbedding(t: number, dim: number, maxPeriod = 10000): Float64Array {
  const out = new Float64Array(dim);
  const half = Math.floor(dim / 2);
  for (let i = 0; i < half; i++) {
    const freq = Math.exp((-Math.log(maxPeriod) * i) / Math.max(1, half - 1));
    out[2 * i] = Math.sin(t * freq);
    out[2 * i + 1] = Math.cos(t * freq);
  }
  return out;
}
