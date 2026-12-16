import React, { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { Arabic, CodeBlock, Lab, Note, Panel, Pager, Section, Seg, Slider, Stat } from '../components/ui';
import { Equation } from '../components/Eq';
import { TensorCanvas } from '../components/ImagePicker';
import { Quiz, type Question } from '../components/Quiz';
import { LineChart, Bars } from '../components/Plot';
import { makeSchedule, predictX0, forwardSample } from '../lib/ddpm';
import { predict, N, PATCH } from '../lib/nn';
import { ensureToy, type Toy } from '../lib/toy';
import { brightImage, fmt } from '../lib/img';
import { RNG } from '../lib/rng';

const S = makeSchedule('linear', { T: 1000 });

const CHECK: Question[] = [
  { q: 'The reverse step p(x_{t−1}|x_t) is intractable as written. What makes it tractable?', options: ['Assuming the data is Gaussian', 'Conditioning on x₀, which makes the posterior Gaussian with known variance', 'Removing the noise term', 'Using a bigger network'], answer: 1, explain: 'q(x_{t−1}|x_t,x₀) is Gaussian in closed form. The network learns its mean; DDPM fixes the variance to β̃_t.' },
  { q: 'Which prediction target does the standard DDPM objective regress against?', options: ['x₀', 'The noise ε that was added', 'The reverse mean', 'The timestep'], answer: 1, explain: 'L_simple is the squared error between the true noise and the network output. x₀ and v are equivalent reparameterisations.' },
  { q: 'Where do the training labels come from?', options: ['Human annotation', 'The noise we sampled ourselves when building x_t', 'A pretrained classifier', 'The loss function'], answer: 1, explain: 'This is the trick: the target is generated automatically by the forward process, so no labelling is needed.' },
  { q: 'Why does L_simple drop the per-timestep weights of the exact bound?', options: ['Because they are all equal', 'Because the unweighted version emphasises the hard, high-noise steps and trains better in practice', 'Because weights cannot be computed', 'Because it makes the loss smaller'], answer: 1, explain: 'The bound weights small-t terms enormously. Dropping the weights focuses capacity on the high-noise regime, and the DDPM paper reports better sample quality as a result.' },
];

export default function TrainingSection() {
  const [t, setT] = useState(400);
  const [target, setTarget] = useState<'eps' | 'x0' | 'v'>('eps');
  const [toy, setToy] = useState<Toy | null>(null);
  const [exampleSeed, setExampleSeed] = useState(3);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let alive = true;
    ensureToy().then((x) => { if (alive) { setToy(x); setLoading(false); } });
    return () => { alive = false; };
  }, []);

  const i = Math.max(1, Math.min(999, t));
  const ab = S.alphaBar[i];
  const c0 = (Math.sqrt(S.alphaBarPrev[i]) * S.beta[i]) / (1 - ab);
  const ct = (Math.sqrt(S.alpha[i]) * (1 - S.alphaBarPrev[i])) / (1 - ab);

  const betaCurve = useMemo(() => [{
    name: 'β̃_t', color: 'var(--cyan)',
    points: Array.from({ length: 200 }, (_, k) => { const idx = Math.max(1, Math.round((k / 199) * 999)); return [idx, Math.max(1e-12, S.posteriorVar[idx])] as [number, number]; }),
  }], []);

  const worstShortfall = useMemo(() => {
    let w = 0, at = 1;
    for (let k = 1; k < S.T; k++) {
      const a = S.alphaBar[k];
      const k0 = (Math.sqrt(S.alphaBarPrev[k]) * S.beta[k]) / (1 - a);
      const kt = (Math.sqrt(S.alpha[k]) * (1 - S.alphaBarPrev[k])) / (1 - a);
      const sh = 1 - k0 - kt;
      if (sh > w) { w = sh; at = k; }
    }
    return { w, at };
  }, []);

  const shortfallCurve = useMemo(() => [{
    name: '1 − (c₀ + c_t)', color: 'var(--amber)',
    points: Array.from({ length: 200 }, (_, k) => {
      const idx = Math.max(1, Math.round((k / 199) * 999));
      const a = S.alphaBar[idx];
      const cc0 = (Math.sqrt(S.alphaBarPrev[idx]) * S.beta[idx]) / (1 - a);
      const cct = (Math.sqrt(S.alpha[idx]) * (1 - S.alphaBarPrev[idx])) / (1 - a);
      return [idx, Math.max(0, 1 - cc0 - cct)] as [number, number];
    }),
  }], []);

  const x0 = useMemo(() => brightImage(32), []);
  const xtDemo = useMemo(() => forwardSample(x0, new RNG(9).normal(32 * 32), i, S), [x0, i]);
  const epsDemo = useMemo(() => new RNG(9).normal(32 * 32), []);
  const x0hat = useMemo(() => predictX0(xtDemo, epsDemo, i, S), [xtDemo, epsDemo, i]);

  // one real training example, using the shared toy denoiser
  const ex = useMemo(() => {
    if (!toy) return null;
    const rng = new RNG(exampleSeed);
    const patch = toy.train[rng.randint(toy.train.length)];
    const tt = rng.randint(toy.sched.T);
    const noise = new Float64Array(N);
    for (let k = 0; k < N; k++) noise[k] = rng.gauss();
    const xt = forwardSample(patch, noise, tt, toy.sched);
    const predX0 = predict(toy.model, xt, tt, toy.sched.T);
    const a = toy.sched.sqrtAlphaBar[tt], b = toy.sched.sqrtOneMinusAlphaBar[tt];
    const predEps = new Float64Array(N);
    for (let k = 0; k < N; k++) predEps[k] = (xt[k] - a * Math.max(-1, Math.min(1, predX0[k]))) / b;
    let mse = 0;
    for (let k = 0; k < N; k++) mse += (predEps[k] - noise[k]) ** 2;
    mse /= N;
    return { patch, noise, xt, predX0, predEps, tt, mse };
  }, [toy, exampleSeed]);

  const view = (a: ArrayLike<number>) => Array.from(a, (v) => Math.min(1, Math.max(0, v)));
  const signed = (a: ArrayLike<number>) => Array.from(a, (v) => Math.min(1, Math.max(0, 0.5 + v / 6)));

  return (
    <Lab num="D" kicker="Course section D · slides 37–50" title="Posterior and training"
      lede="How the reverse step becomes computable, what the network is asked to predict, and where the training labels come from — one real training example included.">

      <Section title="1 · The true previous-step distribution" tag="slides 37–38">
        <div className="grid g2">
          <Panel>
            <Equation tex="q(x_{t-1}\mid x_t,x_0) = \mathcal{N}\!\left(\tilde\mu_t(x_t,x_0),\ \tilde\beta_t I\right)" />
            <Equation tex="\tilde\mu_t = \frac{\sqrt{\bar\alpha_{t-1}}\,\beta_t}{1-\bar\alpha_t}x_0 + \frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t" />
            <Equation tex="\tilde\beta_t = \frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\,\beta_t" />
          </Panel>
          <Panel title={`At t = ${i}`} tag="computed">
            <Slider label={`t = ${i}`} min={1} max={999} value={i} onChange={setT} />
            <div className="grid g2" style={{ marginTop: 8 }}>
              <Stat label="weight on x₀ (c₀)" value={fmt(c0, 4)} />
              <Stat label="weight on x_t (c_t)" value={fmt(ct, 4)} tone="c" />
              <Stat label="β̃_t (variance)" value={fmt(S.posteriorVar[i], 6)} tone="g" />
              <Stat label="√β̃_t" value={fmt(Math.sqrt(S.posteriorVar[i]), 5)} tone="a" />
            </div>
            <div className="small" style={{ color: 'var(--text-2)', marginTop: 8 }}>
              c₀ + c_t = <span className="mono">{fmt(c0 + ct, 6)}</span>, so the shortfall from 1 is{' '}
              <span className="mono" style={{ color: 'var(--amber)' }}>{fmt(1 - c0 - ct, 6)}</span> at this t.
              The weights sum to exactly one only in the small-β limit: the true identity is c₀ + c_t = 1 − O(β_t).
              Call it a convex blend <b>up to that term</b>. On this schedule β_t runs from 1e-4 to 2e-2, the shortfall
              grows with β_t, and its maximum is{' '}
              <span className="mono">{fmt(worstShortfall.w, 4)}</span> at t = {worstShortfall.at} — small, but not zero,
              and worth saying out loud in class.
            </div>
          </Panel>
        </div>
        <div className="grid g2">
          <Panel title="β̃_t across the schedule" tag="log scale">
            <LineChart series={betaCurve} xLabel="t" height={180} yLog markers={[{ x: i, label: `t=${i}` }]} />
          </Panel>
          <Panel title="How far c₀ + c_t is from 1" tag="the honest correction">
            <LineChart series={shortfallCurve} xLabel="t" height={180} markers={[{ x: i, label: `t=${i}` }]} />
            <div className="small muted" style={{ marginTop: 6 }}>
              Measured, not assumed: the deficit is O(β_t), so it tracks the schedule and is largest where β_t is largest. The posterior mean is a convex blend only in the limit β_t → 0.
            </div>
          </Panel>
        </div>
      </Section>

      <Section title="2 · From predicted noise to a clean-image estimate" tag="slide 39">
        <Panel>
          <Equation tex="\hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\,\varepsilon_\theta(x_t,t)}{\sqrt{\bar\alpha_t}}" />
          <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit,minmax(130px,1fr))', marginTop: 10 }}>
            <div style={{ minWidth: 0 }}><TensorCanvas data={x0} w={32} h={32} scale={4} /><div className="small mono muted" style={{ marginTop: 4 }}>x₀</div></div>
            <div style={{ minWidth: 0 }}><TensorCanvas data={view(xtDemo)} w={32} h={32} scale={4} /><div className="small mono muted" style={{ marginTop: 4 }}>x_t at t = {i}</div></div>
            <div style={{ minWidth: 0 }}><TensorCanvas data={view(x0hat)} w={32} h={32} scale={4} /><div className="small mono muted" style={{ marginTop: 4 }}>x̂₀ from the true ε</div></div>
          </div>
          <div className="small" style={{ color: 'var(--text-2)', marginTop: 8 }}>
            With the exact noise the estimate is exact — that is the point: everything the reverse process needs is already contained in ε.
            With a predicted ε the same formula returns a noisy estimate, which is what the network is trained to improve.
          </div>
        </Panel>
      </Section>

      <Section title="3 · One real training example" tag="slides 44–46">
        <Panel>
          {loading && <div className="small muted">Preparing the toy denoiser…</div>}
          {ex && (
            <>
              <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit,minmax(120px,1fr))' }}>
                <div style={{ minWidth: 0 }}><TensorCanvas data={view(ex.patch)} w={PATCH} h={PATCH} scale={4} /><div className="small mono muted" style={{ marginTop: 4 }}>x₀ (sampled)</div></div>
                <div style={{ minWidth: 0 }}><TensorCanvas data={signed(ex.noise)} w={PATCH} h={PATCH} scale={4} /><div className="small mono muted" style={{ marginTop: 4 }}>ε (sampled)</div></div>
                <div style={{ minWidth: 0 }}><TensorCanvas data={view(ex.xt)} w={PATCH} h={PATCH} scale={4} /><div className="small mono muted" style={{ marginTop: 4 }}>x_t at t = {ex.tt}</div></div>
                <div style={{ minWidth: 0 }}><TensorCanvas data={signed(ex.predEps)} w={PATCH} h={PATCH} scale={4} /><div className="small mono muted" style={{ marginTop: 4 }}>ε̂ (predicted)</div></div>
                <div style={{ minWidth: 0 }}><TensorCanvas data={view(ex.predX0)} w={PATCH} h={PATCH} scale={4} /><div className="small mono muted" style={{ marginTop: 4 }}>x̂₀ (implied)</div></div>
              </div>
              <div className="row" style={{ marginTop: 10 }}>
                <Stat label="MSE on this example" value={fmt(ex.mse, 4)} tone="c" />
                <button className="btn sm" onClick={() => setExampleSeed(exampleSeed + 1)}>Draw another example</button>
                <Link className="btn sm" to="/labs/training">Train this network yourself →</Link>
              </div>
              <Note kind="honest">
                Real forward pass of the toy 16×16 denoiser on a real sampled patch. The labels were produced by the noise sampler above — no human annotation,
                which is exactly his slide 46.
              </Note>
            </>
          )}
        </Panel>
      </Section>

      <Section title="4 · What the network predicts" tag="slide 43">
        <Panel>
          <Seg value={target} onChange={setTarget} options={[{ v: 'eps', l: 'ε (noise)' }, { v: 'x0', l: 'x₀ (image)' }, { v: 'v', l: 'v (velocity)' }]} />
          <div style={{ marginTop: 10 }}>
            {target === 'eps' && <Equation tex="\varepsilon_\theta(x_t,t) \approx \varepsilon,\qquad \hat x_0 = \frac{x_t-\sqrt{1-\bar\alpha_t}\,\varepsilon_\theta}{\sqrt{\bar\alpha_t}}" />}
            {target === 'x0' && <Equation tex="\hat x_0 = f_\theta(x_t,t),\qquad \varepsilon_\theta = \frac{x_t-\sqrt{\bar\alpha_t}\,\hat x_0}{\sqrt{1-\bar\alpha_t}}" />}
            {target === 'v' && <Equation tex="v_\theta \approx \sqrt{\bar\alpha_t}\,\varepsilon-\sqrt{1-\bar\alpha_t}\,x_0,\qquad \varepsilon = \sqrt{\bar\alpha_t}\,v_\theta+\sqrt{1-\bar\alpha_t}\,x_0" />}
          </div>
          <div className="grid g3" style={{ marginTop: 8 }}>
            <Stat label="√ᾱ_t" value={fmt(Math.sqrt(ab), 4)} />
            <Stat label="√(1−ᾱ_t)" value={fmt(Math.sqrt(1 - ab), 4)} tone="a" />
            <Stat label="x₀ error amplification 1/√ᾱ" value={fmt(1 / Math.sqrt(ab), 2)} tone="c" />
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>All three are the same regression in different coordinates; only the loss scaling and numerical conditioning differ.</div>
        </Panel>
      </Section>

      <Section title="5 · The objective, and why it is so simple" tag="slides 47–48">
        <div className="grid g2">
          <Panel title="L_simple" tag="what everyone trains">
            <Equation tex="\mathcal{L}_{\text{simple}} = \mathbb{E}_{t,x_0,\varepsilon}\left\|\varepsilon-\varepsilon_\theta(x_t,t)\right\|^2" />
            <CodeBlock lang="python" code={`t = torch.randint(0, T, (B,))
eps = torch.randn_like(x0)
xt = abar[t].sqrt() * x0 + (1 - abar[t]).sqrt() * eps
loss = F.mse_loss(model(xt, t), eps)`} />
          </Panel>
          <Panel title="Why the weights were dropped" tag="slide 48">
            <Bars items={[1, 100, 300, 600, 900].map((tt) => ({
              label: `VLB weight at t=${tt}`,
              value: S.beta[tt] ** 2 / (2 * (1 - S.beta[tt]) * S.alpha[tt] * (1 - S.alphaBar[tt])),
              color: 'var(--violet)',
            }))} />
            <div className="small muted" style={{ marginTop: 8 }}>
              The exact bound weights small-t terms enormously. Setting every weight to one shifts capacity to the high-noise steps, and the DDPM paper reports better samples as a result.
            </div>
          </Panel>
        </div>
      </Section>

      <Section title="6 · Training is not generation" tag="slides 49–50">
        <div className="grid g2">
          <Panel title="Training" tag="one image per step">
            <div className="small" style={{ color: 'var(--text-2)' }}>
              Each step sees one clean patch, one timestep, one noise draw. The loss asks a single question: can you name the noise that was added to this
              particular image at this particular level? It never asks the network to produce a picture from nothing.
            </div>
          </Panel>
          <Panel title="Did it memorise one image?" tag="no">
            <div className="small" style={{ color: 'var(--text-2)' }}>
              The same weights answer that question for every image in the dataset and every t. What is learned is the local geometry of the data — how to
              move a noisy point towards the manifold — not a stored picture. Generation then chains those local moves from pure noise.
            </div>
          </Panel>
        </div>
      </Section>

      <Section title="7 · Checkpoint" tag="slide 40 format">
        <Quiz id="section-d" title="Section D checkpoint" questions={CHECK} />
      </Section>

      <Arabic>
        <b>القسم الرابع:</b> التوزيع العكسي الحقيقي (μ̃ وβ̃)، وإزاي من توقع الضوضاء نطلع تقدير للصورة النظيفة،
        ومثال تدريب حقيقي واحد بالشبكة الصغيرة، وصيغ التوقع الثلاثة (ε / x₀ / v)، والخسارة البسيطة وليه الأوزان اتشالت.
      </Arabic>

      <Pager prev={{ to: '/learn/forward', label: 'C · Forward process' }} next={{ to: '/learn/architecture', label: 'E · Architecture' }} />
    </Lab>
  );
}
