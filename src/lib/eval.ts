import { N } from './nn';

export const FDIM = 16; // 4×4 mean-pooled features of a 16×16 patch

/** Mean-pool a 16×16 patch to a 4×4 grid: the feature space this page measures in. */
export function features(x: ArrayLike<number>): Float64Array {
  const out = new Float64Array(FDIM);
  for (let py = 0; py < 4; py++) {
    for (let px = 0; px < 4; px++) {
      let acc = 0;
      for (let y = 0; y < 4; y++) for (let xx = 0; xx < 4; xx++) acc += x[(py * 4 + y) * 16 + px * 4 + xx];
      out[py * 4 + px] = acc / 16;
    }
  }
  return out;
}

export interface Gaussian {
  mu: Float64Array;
  cov: Float64Array; // row-major d×d
  n: number;
}

export function fitGaussian(samples: ArrayLike<number>[], d: number): Gaussian {
  const mu = new Float64Array(d);
  for (const s of samples) for (let i = 0; i < d; i++) mu[i] += s[i];
  for (let i = 0; i < d; i++) mu[i] /= Math.max(1, samples.length);
  const cov = new Float64Array(d * d);
  for (const s of samples) {
    for (let i = 0; i < d; i++) {
      const di = s[i] - mu[i];
      for (let j = 0; j < d; j++) cov[i * d + j] += di * (s[j] - mu[j]);
    }
  }
  const denom = Math.max(1, samples.length - 1);
  for (let i = 0; i < d * d; i++) cov[i] /= denom;
  return { mu, cov, n: samples.length };
}

/** Cyclic Jacobi eigen-decomposition of a symmetric matrix (row-major). */
export function jacobiEigen(Ain: ArrayLike<number>, n: number, sweeps = 60) {
  const a = Float64Array.from(Ain as ArrayLike<number>);
  const v = new Float64Array(n * n);
  for (let i = 0; i < n; i++) v[i * n + i] = 1;
  for (let sweep = 0; sweep < sweeps; sweep++) {
    let off = 0;
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) off += a[i * n + j] * a[i * n + j];
    if (off < 1e-18) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = a[p * n + q];
        if (Math.abs(apq) < 1e-15) continue;
        const theta = (a[q * n + q] - a[p * n + p]) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = a[k * n + p];
          const akq = a[k * n + q];
          a[k * n + p] = c * akp - s * akq;
          a[k * n + q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = a[p * n + k];
          const aqk = a[q * n + k];
          a[p * n + k] = c * apk - s * aqk;
          a[q * n + k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = v[k * n + p];
          const vkq = v[k * n + q];
          v[k * n + p] = c * vkp - s * vkq;
          v[k * n + q] = s * vkp + c * vkq;
        }
      }
    }
  }
  const values = new Float64Array(n);
  for (let i = 0; i < n; i++) values[i] = a[i * n + i];
  return { values, vectors: v };
}

function matMul(A: ArrayLike<number>, B: ArrayLike<number>, n: number) {
  const C = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < n; k++) {
      const aik = A[i * n + k];
      if (!aik) continue;
      for (let j = 0; j < n; j++) C[i * n + j] += aik * B[k * n + j];
    }
  }
  return C;
}

/** Symmetric square root of a symmetric positive semi-definite matrix. */
export function sqrtSym(A: ArrayLike<number>, n: number) {
  const { values, vectors } = jacobiEigen(A, n);
  const D = new Float64Array(n * n);
  for (let i = 0; i < n; i++) D[i * n + i] = Math.sqrt(Math.max(0, values[i]));
  return matMul(matMul(vectors, D, n), transpose(vectors, n), n);
}

export function transpose(A: ArrayLike<number>, n: number) {
  const T = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) T[j * n + i] = A[i * n + j];
  return T;
}

function trace(A: ArrayLike<number>, n: number) {
  let t = 0;
  for (let i = 0; i < n; i++) t += A[i * n + i];
  return t;
}

/**
 * Fréchet distance between two Gaussians: ‖μ₁−μ₂‖² + tr(Σ₁) + tr(Σ₂) − 2·tr(√(Σ₁Σ₂)).
 * This is the formula FID uses; the feature space here is 4×4 mean-pooled patches, not Inception.
 */
export function frechet(a: Gaussian, b: Gaussian, d: number) {
  const A = sqrtSym(a.cov, d);
  const M = matMul(matMul(A, b.cov, d), A, d);
  const ev = jacobiEigen(M, d).values;
  let cross = 0;
  for (let i = 0; i < d; i++) cross += Math.sqrt(Math.max(0, ev[i]));
  let dmu = 0;
  for (let i = 0; i < d; i++) dmu += (a.mu[i] - b.mu[i]) ** 2;
  return Math.max(0, dmu + trace(a.cov, d) + trace(b.cov, d) - 2 * cross);
}

/** Cosine similarity between two equal-length vectors. */
export function cosine(a: ArrayLike<number>, b: ArrayLike<number>) {
  let ab = 0;
  let aa = 0;
  let bb = 0;
  for (let i = 0; i < a.length; i++) {
    ab += a[i] * b[i];
    aa += a[i] * a[i];
    bb += b[i] * b[i];
  }
  return ab / Math.max(1e-9, Math.sqrt(aa) * Math.sqrt(bb));
}

/** Self-attention multiply-accumulates for n tokens of width d (QKᵀ and AV), one head set. */
export function attnMacs(n: number, d: number) {
  return 2 * n * n * d;
}

export function patchTokens(side: number, patch: number) {
  const g = side / patch;
  return g * g;
}

export const NPATCH = N;
