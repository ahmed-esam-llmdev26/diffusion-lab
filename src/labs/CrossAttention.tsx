import React, { useMemo, useState } from 'react';
import { Arabic, CodeBlock, Lab, Note, Panel, Pager, Section, Slider } from '../components/ui';
import { TensorCanvas, ImagePicker, useImage } from '../components/ImagePicker';
import { Equation } from '../components/Eq';
import { hashEmbed, matmul, softmaxRows, transpose, scale, type Mat } from '../lib/mat';
import { fmt } from '../lib/img';

const D = 4;

function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\s'-]/g, ' ')
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 4);
}

function fixedMatrix(seed: number, r: number, c: number): Mat {
  let s = seed;
  const rnd = () => { s = (s * 1664525 + 1013904223) & 0x7fffffff; return s / 0x7fffffff - 0.5; };
  return Array.from({ length: r }, () => Array.from({ length: c }, () => rnd() * 1.2));
}

export default function CrossAttention() {
  const [prompt, setPrompt] = useState('a red cube on sand');
  const [temp, setTemp] = useState(1);
  const [editQ, setEditQ] = useState<Mat | null>(null);
  const { img, loadExample, loadFile, error } = useImage('disk', 32);

  const tokens = useMemo(() => tokenize(prompt), [prompt]);
  const emb = useMemo(() => tokens.map((t, i) => hashEmbed(t, D, i * 17)), [tokens]);
  const W = useMemo(() => ({ q: fixedMatrix(11, D, D), k: fixedMatrix(29, D, D), v: fixedMatrix(53, D, D) }), []);
  const Q = useMemo(() => editQ ?? matmul(emb, W.q), [emb, W.q, editQ]);
  const K = useMemo(() => matmul(emb, W.k), [emb, W.k]);
  const V = useMemo(() => matmul(emb, W.v), [emb, W.v]);
  const scores = useMemo(() => scale(matmul(Q, transpose(K)), 1 / (Math.sqrt(D) * temp)), [Q, K, temp]);
  const attn = useMemo(() => softmaxRows(scores), [scores]);
  const out = useMemo(() => matmul(attn, V), [attn, V]);

  const positions = useMemo(() => {
    const grid = 8;
    const cell = img.w / grid;
    const feats: Mat = [];
    for (let y = 0; y < grid; y++) {
      for (let x = 0; x < grid; x++) {
        let m = 0, gx = 0, gy = 0, m2 = 0;
        for (let dy = 0; dy < cell; dy++) {
          for (let dx = 0; dx < cell; dx++) {
            const v = img.gray[(y * cell + dy) * img.w + (x * cell + dx)] ?? 0;
            m += v; m2 += v * v;
            if (dx < cell - 1) gx += Math.abs(v - (img.gray[(y * cell + dy) * img.w + (x * cell + dx + 1)] ?? 0));
            if (dy < cell - 1) gy += Math.abs(v - (img.gray[((y * cell + dy + 1) * img.w) + (x * cell + dx)] ?? 0));
          }
        }
        const n = cell * cell;
        feats.push([m / n, Math.sqrt(Math.max(0, m2 / n - (m / n) ** 2)), gx / n, gy / n]);
      }
    }
    return feats;
  }, [img]);

  const WqImg = useMemo(() => fixedMatrix(71, D, D), []);
  const Qimg = useMemo(() => matmul(positions, WqImg), [positions, WqImg]);
  const imgScores = useMemo(() => scale(matmul(Qimg, transpose(K)), 1 / Math.sqrt(D)), [Qimg, K]);
  const imgAttn = useMemo(() => softmaxRows(imgScores), [imgScores]);

  const tokenHeat = (ti: number) => {
    const vals = imgAttn.map((row) => row[ti] ?? 0);
    const max = Math.max(...vals, 1e-6);
    return vals.map((v) => v / max);
  };

  return (
    <Lab num="13" kicker="Architecture · conditioning" title="Text Encoder & Cross-Attention"
      lede="A prompt becomes a set of vectors, and cross-attention lets every image position look at every token. Build the matrices yourself and watch the softmax move.">

      <div className="grid g2">
        <Panel title="Prompt" tag="4 tokens for the matrix view">
          <textarea value={prompt} onChange={(e) => setPrompt(e.target.value)} rows={2} />
          <div className="row" style={{ marginTop: 8, gap: 6 }}>
            {tokens.map((t, i) => <span key={i} className="tag v">{t}</span>)}
            {tokens.length === 0 && <span className="small muted">Type a prompt.</span>}
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            Pipeline: prompt → tokens → token IDs → embeddings → cross-attention → conditioned denoising.
            This page uses a simplified whitespace tokeniser and hash-derived embeddings so every number is reproducible;
            a real pipeline uses CLIP's BPE vocabulary (49,408 tokens) and learned embeddings. The attention arithmetic below is the real thing.
          </div>
          <div style={{ marginTop: 10 }}>
            <CodeBlock lang="python" code={`# cross-attention inside a U-Net block
q = self.to_q(latent_tokens)      # (B, H*W, C)
k = self.to_k(text_emb)           # (B, L, C)
v = self.to_v(text_emb)           # (B, L, C)

scores  = q @ k.transpose(-1, -2) / sqrt(d_k)   # (B, H*W, L)
weights = scores.softmax(-1)
out     = weights @ v                            # (B, H*W, C)`} />
          </div>
        </Panel>
        <Panel title="Attention weights (token → token)" tag="softmax rows sum to 1">
          <div className="scroll-x">
            <table>
              <thead><tr><th>query / key</th>{tokens.map((t) => <th key={t} className="num">{t}</th>)}</tr></thead>
              <tbody>
                {attn.map((row, i) => (
                  <tr key={i}>
                    <th>{tokens[i]}</th>
                    {row.map((v, j) => (
                      <td key={j} className="num" style={{ background: `rgba(124,92,255,${v * 0.6})` }}>{fmt(v, 3)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="row" style={{ marginTop: 8 }}>
            <span className="small muted">row sums:</span>
            {attn.map((row, i) => <span key={i} className="mono small" style={{ color: 'var(--green)' }}>{fmt(row.reduce((a, b) => a + b, 0), 3)}</span>)}
          </div>
          <Slider label="temperature (scales 1/√d_k)" min={0.25} max={4} step={0.25} value={temp} onChange={setTemp} format={(v) => v.toFixed(2)} />
        </Panel>
      </div>

      <Section title="Q, K, V — and edit them" tag="real matrix arithmetic">
        <div className="grid g3">
          <Panel title="Q = E·W_Q" tag="editable">
            <div className="scroll-x">
              <table>
                <tbody>
                  {Q.map((row, i) => (
                    <tr key={i}>
                      <th>{tokens[i]}</th>
                      {row.map((v, j) => (
                        <td key={j}>
                          <input type="number" step={0.1} value={Number(v.toFixed(3))} style={{ width: 64, padding: '2px 4px', fontSize: 11 }}
                            onChange={(e) => {
                              const next = Q.map((r) => [...r]);
                              next[i][j] = parseFloat(e.target.value) || 0;
                              setEditQ(next);
                            }} />
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <button className="btn sm" style={{ marginTop: 8 }} onClick={() => setEditQ(null)}>Reset Q</button>
          </Panel>
          <Panel title="K = E·W_K" tag="keys">
            <div className="scroll-x">
              <table>
                <tbody>
                  {K.map((row, i) => (
                    <tr key={i}><th>{tokens[i]}</th>{row.map((v, j) => <td key={j} className="num">{fmt(v, 2)}</td>)}</tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>
          <Panel title="V = E·W_V" tag="values">
            <div className="scroll-x">
              <table>
                <tbody>
                  {V.map((row, i) => (
                    <tr key={i}><th>{tokens[i]}</th>{row.map((v, j) => <td key={j} className="num">{fmt(v, 2)}</td>)}</tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Panel>
        </div>
        <Panel title="Scaled scores QKᵀ/√d and the attention output" tag="before softmax">
          <div className="grid g2">
            <div className="scroll-x">
              <table>
                <thead><tr><th>scores</th>{tokens.map((t) => <th key={t} className="num">{t}</th>)}</tr></thead>
                <tbody>
                  {scores.map((row, i) => (
                    <tr key={i}><th>{tokens[i]}</th>{row.map((v, j) => <td key={j} className="num">{fmt(v, 2)}</td>)}</tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="scroll-x">
              <table>
                <thead><tr><th>A·V</th>{[0, 1, 2, 3].map((d) => <th key={d} className="num">d{d}</th>)}</tr></thead>
                <tbody>
                  {out.map((row, i) => (
                    <tr key={i}><th>{tokens[i]}</th>{row.map((v, j) => <td key={j} className="num" style={{ color: 'var(--cyan)' }}>{fmt(v, 2)}</td>)}</tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </Panel>
      </Section>

      <Section title="Image positions attending to tokens" tag="8×8 latent grid, real pixels">
        <Panel>
          <ImagePicker onExample={loadExample} onFile={loadFile} current={img.label} error={error} size={img.w} />
          <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit,minmax(110px,1fr))', marginTop: 12 }}>
            <div>
              <div className="tag">image</div>
              <TensorCanvas data={img.gray} w={img.w} h={img.h} scale={4} />
            </div>
            {tokens.map((t, ti) => (
              <div key={t}>
                <div className="tag">“{t}”</div>
                <TensorCanvas data={tokenHeat(ti)} w={8} h={8} scale={13} grid />
              </div>
            ))}
          </div>
          <div className="small muted" style={{ marginTop: 10 }}>
            Queries come from real image statistics (mean, standard deviation, horizontal and vertical gradient per 8×8 cell); keys come from the token embeddings.
            Softmax over tokens gives one weight per position per token, normalised to [0,1] here for display.
          </div>
          <Note kind="honest">
            These maps are computed with <b>random projection matrices</b>, not a trained text encoder. In a trained Stable Diffusion model the projections are learned,
            so the maps line up with semantics ("cube" lights up the cube). The mechanics — the shapes, the scaling, the normalisation — are identical.
          </Note>
        </Panel>
      </Section>

      <Section title="Why √d_k?" tag="variance control">
        <Panel>
          <Equation tex="\text{Var}\left(\sum_{i=1}^{d_k} q_i k_i\right) = d_k \sigma^4 \;\Rightarrow\; \text{divide by } \sqrt{d_k}" />
          <div className="small muted">
            Dot products of independent zero-mean components grow with dimension. Without the scaling, softmax saturates: one weight becomes 1 and the rest 0,
            and gradients vanish. The slider above shows exactly that — push the temperature down and the rows collapse onto a single token.
          </div>
        </Panel>
      </Section>

      <Arabic>
        <b>الـcross-attention:</b> كل موضع في الصورة بيبعت سؤال (Q)، وكل توكن في البرومبت بيقدّم مفتاح (K) وقيمة (V).
        بنضرب Q في Kᵀ ونقسم على √d_k، وبعدين softmax عشان الأوزان في كل صف تجمع ١. جرّب تغيّر Q بنفسك أو تقلل الـtemperature
        وشوف الأوزان بتتجمع على توكن واحد. المصفوفات هنا عشوائية لكن الحساب حقيقي — الموديل المدرّب بيتعلم الإسقاطات دي.
      </Arabic>

      <Pager prev={{ to: '/labs/samplers', label: '12 · Samplers' }} next={{ to: '/labs/latent-space', label: '14 · Latent Space' }} />
    </Lab>
  );
}
