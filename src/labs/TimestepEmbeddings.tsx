import React, { useMemo, useState } from 'react';
import { Arabic, CodeBlock, Lab, Note, Panel, Pager, Section, Slider, Stat } from '../components/ui';
import { Equation } from '../components/Eq';
import { LineChart } from '../components/Plot';
import { sinusoidalEmbedding } from '../lib/ddpm';
import { cosineSim } from '../lib/mat';
import { fmt } from '../lib/img';

export default function TimestepEmbeddings() {
  const [t, setT] = useState(300);
  const [dim, setDim] = useState(32);
  const [maxPeriod, setMaxPeriod] = useState(10000);
  const [T, setTotal] = useState(1000);
  const [compare, setCompare] = useState(700);

  const emb = useMemo(() => sinusoidalEmbedding(t / (T - 1), dim, maxPeriod), [t, dim, maxPeriod, T]);
  const embB = useMemo(() => sinusoidalEmbedding(compare / (T - 1), dim, maxPeriod), [compare, dim, maxPeriod, T]);

  const waves = useMemo(() => {
    const half = Math.floor(dim / 2);
    const picks = [0, Math.floor(half / 4), Math.floor(half / 2), Math.max(0, half - 1)];
    return picks.map((i, k) => {
      const freq = Math.exp((-Math.log(maxPeriod) * i) / Math.max(1, half - 1));
      return {
        name: `sin, freq ${freq.toFixed(4)}`,
        color: ['var(--violet)', 'var(--cyan)', 'var(--green)', 'var(--amber)'][k],
        points: Array.from({ length: 200 }, (_, j) => {
          const tt = j / 199;
          return [tt, Math.sin(tt * freq)] as [number, number];
        }),
      };
    });
  }, [dim, maxPeriod]);

  const matrix = useMemo(() => {
    const rows = 24;
    return Array.from({ length: rows }, (_, r) => {
      const tt = r / (rows - 1);
      return Array.from(sinusoidalEmbedding(tt, Math.min(dim, 48), maxPeriod));
    });
  }, [dim, maxPeriod]);

  const sims = useMemo(() => {
    const pts = [0, 100, 250, 400, 550, 700, 850, 999];
    return pts.map((a) => ({ t: a, sims: pts.map((b) => cosineSim(sinusoidalEmbedding(a / (T - 1), dim, maxPeriod), sinusoidalEmbedding(b / (T - 1), dim, maxPeriod))) }));
  }, [dim, maxPeriod, T]);

  const proj = useMemo(() => {
    // a fixed random projection standing in for the MLP, to show the dimension change honestly
    let seed = 12345;
    const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff - 0.5; };
    const out = Array.from({ length: 16 }, () => 0);
    for (let o = 0; o < 16; o++) {
      let s = 0;
      for (let i = 0; i < emb.length; i++) s += emb[i] * rnd() * 0.5;
      out[o] = Math.tanh(s);
    }
    return out;
  }, [emb]);

  return (
    <Lab num="11" kicker="Architecture · conditioning" title="Timestep Embedding Explorer"
      lede="A single scalar t has to steer a network with hundreds of millions of weights. It does that by becoming a vector of sines and cosines at many frequencies, then passing through a small MLP.">

      <div className="grid g2">
        <Panel title="The embedding" tag="sinusoidal">
          <Equation tex="\text{emb}(t)_{2i} = \sin\!\left(\frac{t}{T}\cdot\omega_i\right),\quad \text{emb}(t)_{2i+1} = \cos\!\left(\frac{t}{T}\cdot\omega_i\right),\quad \omega_i = e^{-\frac{i}{d/2}\ln(10000)}" vars={[
            { sym: 't', name: 'timestep', desc: 'The noise level index. It enters only through this embedding.', value: String(t), control: <Slider label="t" min={0} max={T - 1} value={t} onChange={setT} /> },
            { sym: 'd', name: 'embedding dim', desc: 'Number of sine/cosine values. Real models use 128–512; here you can shrink it to see the structure.', value: String(dim), control: <Slider label="dim" min={8} max={64} step={8} value={dim} onChange={setDim} /> },
            { sym: 'ω_i', name: 'frequencies', desc: 'Geometrically spaced, from 1 down to 1/10000. Low frequencies change slowly with t; high frequencies change fast.', value: `max period ${maxPeriod}`, control: <Slider label="max period" min={100} max={10000} step={100} value={maxPeriod} onChange={setMaxPeriod} /> },
          ]} />
          <div className="row" style={{ marginTop: 8 }}>
            <Slider label="T" min={100} max={2000} step={100} value={T} onChange={setTotal} />
          </div>
        </Panel>
        <Panel title="Embedding vector" tag={`dim = ${dim}`}>
          <div className="heat" style={{ gridTemplateColumns: `repeat(${Math.min(dim, 16)}, 1fr)` }}>
            {Array.from(emb).map((v, i) => (
              <span key={i} style={{ background: v >= 0 ? `rgba(124,92,255,${0.15 + 0.85 * Math.abs(v)})` : `rgba(34,211,238,${0.15 + 0.85 * Math.abs(v)})` }} />
            ))}
          </div>
          <div className="mono small" style={{ marginTop: 8, lineHeight: 1.6 }}>
            [{Array.from(emb.slice(0, 8), (v) => fmt(v, 3)).join(', ')}, …]
          </div>
          <div className="grid g3" style={{ marginTop: 10 }}>
            <Stat label="‖emb‖" value={fmt(Math.sqrt(Array.from(emb).reduce((s, v) => s + v * v, 0)), 3)} />
            <Stat label={"cos sim to t=" + compare} value={fmt(cosineSim(Array.from(emb), Array.from(embB)), 3)} tone="c" />
            <Stat label="dim" value={dim} tone="g" />
          </div>
          <Slider label="compare against timestep" min={0} max={T - 1} value={compare} onChange={setCompare} />
        </Panel>
      </div>

      <Section title="Waves at four frequencies" tag="why many frequencies">
        <Panel>
          <LineChart series={waves} xLabel="normalised timestep t/T" yLabel="sin(ω t)" height={220} />
          <div className="small muted">
            High frequencies give the network fine resolution near a specific t; low frequencies let it tell "early" from "late" across the whole schedule.
            Together they make every timestep distinguishable — a plain scalar t would make the network's job much harder.
          </div>
        </Panel>
      </Section>

      <Section title="Embedding matrix" tag="t × dim">
        <Panel>
          <div className="heat" style={{ gridTemplateColumns: `repeat(${Math.min(dim, 48)}, 1fr)` }}>
            {matrix.flatMap((row, r) => row.map((v, c) => (
              <span key={`${r}-${c}`} style={{ background: v >= 0 ? `rgba(124,92,255,${0.1 + 0.9 * Math.abs(v)})` : `rgba(34,211,238,${0.1 + 0.9 * Math.abs(v)})` }} />
            )))}
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>Rows are timesteps from t=0 (top) to t=T−1 (bottom); columns are embedding dimensions. The vertical bands are the high-frequency dimensions.</div>
        </Panel>
      </Section>

      <Section title="Similarity between timesteps" tag="cosine">
        <Panel>
          <div className="scroll-x">
            <table>
              <thead><tr><th>t</th>{sims.map((s) => <th key={s.t} className="num">{s.t}</th>)}</tr></thead>
              <tbody>
                {sims.map((row) => (
                  <tr key={row.t}>
                    <th>{row.t}</th>
                    {row.sims.map((v, i) => (
                      <td key={i} className="num" style={{ background: `rgba(124,92,255,${Math.max(0, v) * 0.35})` }}>{fmt(v, 2)}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>Neighbouring timesteps are similar; distant ones are nearly orthogonal. That smoothness is what lets a network generalise across noise levels.</div>
        </Panel>
      </Section>

      <Section title="Projection and injection" tag="MLP → ResBlock">
        <div className="grid g2">
          <Panel title="Projection" tag="emb → 4·C">
            <Equation tex="e = W_2\,\sigma(W_1\,\text{emb}(t))" />
            <div className="heat" style={{ gridTemplateColumns: 'repeat(16,1fr)', marginTop: 8 }}>
              {proj.map((v, i) => (
                <span key={i} style={{ background: v >= 0 ? `rgba(45,212,167,${0.15 + 0.85 * Math.abs(v)})` : `rgba(245,165,36,${0.15 + 0.85 * Math.abs(v)})` }} />
              ))}
            </div>
            <div className="small muted" style={{ marginTop: 8 }}>
              Here the projection is a fixed pseudo-random linear map with tanh, shown so the dimension change is visible.
              In a real U-Net it is two learned linear layers (dim → 4·C → 4·C) with SiLU.
            </div>
          </Panel>
          <Panel title="Injection" tag="inside every ResBlock">
            <CodeBlock lang="python" code={`# per ResBlock
h = conv1(x)
h = h + self.emb_proj(temb)[:, :, None, None]   # broadcast over H, W
h = silu(group_norm(h))
h = conv2(x + conv2(silu(h)))                   # residual

# temb: (B, 4*C)  ->  emb_proj: Linear(4*C, C)`} />
            <div className="small muted" style={{ marginTop: 8 }}>
              The embedding is a per-sample vector broadcast across every spatial position. It shifts and scales the activations,
              so the same convolution becomes a different function at each noise level.
            </div>
          </Panel>
        </div>
        <Note kind="honest">
          This page computes real sines, cosines and similarities. It does not run a trained projection: the MLP weights above are a fixed stand-in, and the page says so.
        </Note>
      </Section>

      <Arabic>
        <b>إزاي رقم واحد (t) يتحول لشرط للشبكة؟</b> بنعمله embedding بموجات جيبية بترددات مختلفة — كل تردد بيحس بتغيّر t بمقياس مختلف.
        بعد كده بيدخل MLP صغير بيطلع متجه بأبعاد أكبر، وبيتضاف جوه كل ResBlock على كل البكسلات.
        كل ما الأبعاد تزيد، الشبكة تقدر تفرّق بين مستويات ضوضاء أكتر.
      </Arabic>

      <Pager prev={{ to: '/labs/unet', label: '10 · Architecture' }} next={{ to: '/labs/samplers', label: '12 · Samplers' }} />
    </Lab>
  );
}
