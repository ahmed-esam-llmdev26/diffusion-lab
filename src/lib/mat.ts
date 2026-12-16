/** Small dense-matrix helpers used by the attention and LoRA labs (real arithmetic, small sizes). */
export type Mat = number[][];

export function zeros(r: number, c: number): Mat {
  return Array.from({ length: r }, () => new Array(c).fill(0));
}

export function matmul(a: Mat, b: Mat): Mat {
  const r = a.length;
  const n = b[0].length;
  const k = b.length;
  const out = zeros(r, n);
  for (let i = 0; i < r; i++) {
    for (let j = 0; j < n; j++) {
      let s = 0;
      for (let p = 0; p < k; p++) s += a[i][p] * b[p][j];
      out[i][j] = s;
    }
  }
  return out;
}

export function transpose(a: Mat): Mat {
  const r = a.length;
  const c = a[0].length;
  const out = zeros(c, r);
  for (let i = 0; i < r; i++) for (let j = 0; j < c; j++) out[j][i] = a[i][j];
  return out;
}

export function scale(a: Mat, s: number): Mat {
  return a.map((row) => row.map((v) => v * s));
}

export function softmaxRows(a: Mat): Mat {
  return a.map((row) => {
    const m = Math.max(...row);
    const ex = row.map((v) => Math.exp(v - m));
    const sum = ex.reduce((x, y) => x + y, 0);
    return ex.map((v) => v / sum);
  });
}

export function softmaxVec(v: number[]): number[] {
  const m = Math.max(...v);
  const ex = v.map((x) => Math.exp(x - m));
  const s = ex.reduce((a, b) => a + b, 0);
  return ex.map((x) => x / s);
}

/** Deterministic pseudo-embedding for educational token vectors (hash → stable values). */
export function hashEmbed(text: string, dim: number, salt = 0): number[] {
  const out: number[] = [];
  let h = 2166136261 ^ salt;
  for (let i = 0; i < dim; i++) {
    h ^= text.charCodeAt(i % Math.max(1, text.length)) + i * 131;
    h = Math.imul(h, 16777619);
    out.push((((h >>> 0) % 2000) / 1000 - 1) * 0.9);
  }
  return out;
}

export function dot(a: number[], b: number[]): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

export function cosineSim(a: number[], b: number[]): number {
  const na = Math.sqrt(dot(a, a));
  const nb = Math.sqrt(dot(b, b));
  return na && nb ? dot(a, b) / (na * nb) : 0;
}
