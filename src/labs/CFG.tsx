import React, { useEffect, useMemo, useState } from 'react';
import { Arabic, CodeBlock, Lab, Note, Panel, Pager, Section, Slider, Stat } from '../components/ui';
import { Equation } from '../components/Eq';
import { TensorCanvas } from '../components/ImagePicker';
import { cfgCombine, makeSchedule } from '../lib/ddpm';
import { N } from '../lib/nn';
import { ensureToy, toyEps, type Toy } from '../lib/toy';
import { RNG } from '../lib/rng';
import { fmt } from '../lib/img';

export default function CFG() {
  const [toy, setToy] = useState<Toy | null>(null);
  const [progress, setProgress] = useState(0);
  const [w, setW] = useState(3);
  const [t, setT] = useState(90);
  const [seed, setSeed] = useState(5);

  useEffect(() => {
    let alive = true;
    ensureToy((p) => alive && setProgress(p)).then((x) => alive && setToy(x));
    return () => { alive = false; };
  }, []);

  const data = useMemo(() => {
    if (!toy) return null;
    const rng = new RNG(seed);
    const x = rng.normal(N);
    // The toy model has no text conditioning, so the conditional prediction is made by adding a
    // fixed, documented bias to the input: it is a stand-in, and the guidance arithmetic is real.
    const bias = new Float64Array(N);
    const r2 = new RNG(seed + 99);
    for (let i = 0; i < N; i++) bias[i] = 0.55 * Math.sin((i % 16) / 2.2) + 0.25 * r2.gauss();
    const condIn = new Float64Array(N);
    for (let i = 0; i < N; i++) condIn[i] = x[i] + bias[i];
    const eu = toyEps(toy, x, t);
    const ec = toyEps(toy, condIn, t);
    const guided = cfgCombine(eu, ec, w);
    const ws = [0, 1, 3, 7.5, 12];
    const variants = ws.map((ww) => ({ w: ww, eps: cfgCombine(eu, ec, ww) }));
    const vec = (v: Float64Array) => [v[0], v[1]] as [number, number];
    return { x, eu, ec, guided, variants, ws, vu: vec(eu), vc: vec(ec), vg: vec(guided) };
  }, [toy, seed, t, w]);

  if (!toy || !data) {
    return (
      <Lab num="14" kicker="Conditioning" title="Classifier-Free Guidance Explorer" lede="Preparing the denoiser…">
        <Panel><div className="small muted">Training the shared toy denoiser ({Math.round(progress * 100)}%).</div></Panel>
      </Lab>
    );
  }

  const scale = 60;
  const toSvg = (v: number[]) => [330 + v[0] * scale, 170 - v[1] * scale];
  const arrow = (v: number[], color: string, label: string) => {
    const [x1, y1] = toSvg([0, 0]);
    const [x2, y2] = toSvg(v);
    return (
      <g key={label}>
        <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={color} strokeWidth={2} markerEnd="url(#ah)" />
        <text x={x2 + 4} y={y2 - 4} style={{ fill: color, fontSize: 10 }}>{label}</text>
      </g>
    );
  };

  const view = (a: ArrayLike<number>) => Array.from(a, (v) => Math.min(1, Math.max(0, 0.5 + v / 6)));

  return (
    <Lab num="14" kicker="Conditioning" title="Classifier-Free Guidance Explorer"
      lede="One scale w turns a conditional model into a steerable one. This page computes both predictions, the difference between them, and the extrapolation — on real numbers from the toy denoiser.">

      <Note kind="honest">
        The toy denoiser has no text encoder, so the conditional prediction here is made by adding a fixed documented bias to its input.
        The guidance arithmetic below — the subtraction, the scaling, the extrapolation — is exactly what a real pipeline runs.
      </Note>

      <div className="grid g2">
        <Panel title="The guidance formula" tag="CFG">
          <Equation tex="\hat\varepsilon = \varepsilon_\theta(x_t,\varnothing) + w\left(\varepsilon_\theta(x_t,c) - \varepsilon_\theta(x_t,\varnothing)\right)" vars={[
            { sym: 'w', name: 'guidance scale', desc: 'How far past the conditional prediction to extrapolate. 0 = unconditional, 1 = exactly conditional, >1 = extrapolation.', value: w.toFixed(2), control: <Slider label="w" min={0} max={12} step={0.25} value={w} onChange={setW} /> },
            { sym: 'ε_∅', name: 'unconditional prediction', desc: 'The model with the condition removed. It exists only because training dropped the condition at random.', value: fmt(data.vu[0], 3) + ', ' + fmt(data.vu[1], 3) },
            { sym: 'ε_c', name: 'conditional prediction', desc: 'The model with the prompt (or, here, the documented input bias).', value: fmt(data.vc[0], 3) + ', ' + fmt(data.vc[1], 3) },
            { sym: 'ε̂', name: 'guided prediction', desc: 'What the sampler actually consumes.', value: fmt(data.vg[0], 3) + ', ' + fmt(data.vg[1], 3) },
          ]} />
          <div className="row" style={{ marginTop: 6 }}>
            <Slider label="timestep t" min={5} max={199} value={t} onChange={setT} />
            <button className="btn sm" onClick={() => setSeed(seed + 1)}>New sample</button>
          </div>
          <div className="grid g3" style={{ marginTop: 8 }}>
            <Stat label="w" value={w.toFixed(2)} />
            <Stat label="‖ε_c − ε_∅‖" value={fmt(Math.hypot(data.vc[0] - data.vu[0], data.vc[1] - data.vu[1]), 3)} tone="c" />
            <Stat label="‖ε̂ − ε_∅‖ / ‖Δ‖" value={w === 0 ? '—' : fmt(w, 2)} tone="a" />
          </div>
        </Panel>

        <Panel title="Vector geometry" tag="two components of the real prediction">
          <svg className="viz" viewBox="0 0 660 340" style={{ background: 'var(--panel-2)', borderRadius: 10 }}>
            <defs>
              <marker id="ah" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
                <path d="M0,0 L8,4 L0,8 z" fill="currentColor" />
              </marker>
            </defs>
            <line x1={40} y1={170} x2={640} y2={170} stroke="var(--line-strong)" strokeWidth={1} />
            <line x1={330} y1={20} x2={330} y2={320} stroke="var(--line-strong)" strokeWidth={1} />
            {arrow(data.vu, 'var(--cyan)', 'ε_∅')}
            {arrow(data.vc, 'var(--violet)', 'ε_c')}
            {arrow(data.vg, 'var(--amber)', 'ε̂')}
          </svg>
          <div className="small muted">
            The guided vector sits on the line through ε_∅ and ε_c, at distance w·‖ε_c − ε_∅‖ from the unconditional end.
            Push w above about 12 and it leaves the region the model ever saw during training — which is what produces saturated, oversharpened outputs.
          </div>
        </Panel>
      </div>

      <Section title="Numerical substitution" tag="first six components">
        <Panel>
          <div className="scroll-x">
            <table>
              <thead><tr><th>i</th><th className="num">ε_∅</th><th className="num">ε_c</th><th className="num">Δ = ε_c − ε_∅</th><th className="num">w·Δ</th><th className="num">ε̂ = ε_∅ + w·Δ</th></tr></thead>
              <tbody>
                {Array.from({ length: 6 }, (_, i) => (
                  <tr key={i}>
                    <td className="mono">{i}</td>
                    <td className="num">{fmt(data.eu[i], 3)}</td>
                    <td className="num">{fmt(data.ec[i], 3)}</td>
                    <td className="num">{fmt(data.ec[i] - data.eu[i], 3)}</td>
                    <td className="num">{fmt(w * (data.ec[i] - data.eu[i]), 3)}</td>
                    <td className="num" style={{ color: 'var(--amber)' }}>{fmt(data.guided[i], 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            Each row is one tensor element. The last column is computed by the same `cfgCombine` function the samplers use.
          </div>
        </Panel>
      </Section>

      <Section title="w = 0, 1, 3, 7.5, 12" tag="side by side">
        <Panel>
          <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit,minmax(120px,1fr))' }}>
            {data.variants.map((v) => (
              <div key={v.w}>
                <div className="tag">w = {v.w}</div>
                <TensorCanvas data={view(v.eps)} w={16} h={16} scale={5} />
                <div className="small mono muted" style={{ textAlign: 'center', marginTop: 4 }}>
                  mean |ε̂| = {fmt(Array.from(v.eps).reduce((s, x) => s + Math.abs(x), 0) / N, 2)}
                </div>
              </div>
            ))}
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            w = 0 reproduces the unconditional prediction exactly; w = 1 reproduces the conditional one. The mean magnitude grows roughly linearly with w,
            which is why guidance also changes the effective step size of the sampler.
          </div>
        </Panel>
      </Section>

      <Section title="Where ε_∅ comes from: condition dropout" tag="training">
        <div className="grid g2">
          <Panel title="Training" tag="one line of the loop">
            <CodeBlock lang="python" code={`# during training, drop the condition with probability p (typically 0.05-0.2)
drop = torch.rand(batch) < 0.1
context = torch.where(drop[:, None, None], empty_context, text_emb)
eps_pred = unet(xt, t, context=context)
loss = F.mse_loss(eps_pred, eps)`} />
            <div className="small muted" style={{ marginTop: 8 }}>
              The same weights learn both behaviours. That is why one network can give you ε_c and ε_∅ — there is no second model.
            </div>
          </Panel>
          <Panel title="Inference" tag="two forward passes per step">
            <CodeBlock lang="python" code={`eps_u = unet(xt, t, context=empty_context)
eps_c = unet(xt, t, context=text_emb)
eps   = eps_u + w * (eps_c - eps_u)
xt    = scheduler.step(eps, t, xt).prev_sample`} />
            <div className="small muted" style={{ marginTop: 8 }}>
              Cost doubles: two U-Net passes per step. Some pipelines batch the two into one pass; the arithmetic is unchanged.
            </div>
          </Panel>
        </div>
        <Note kind="warn">
          At w = 0 the prompt has no effect at all — you are sampling the unconditional model. If a generation ignores the prompt completely, check the
          guidance scale before blaming the text encoder.
        </Note>
      </Section>

      <Section title="The score view (why extrapolation works)" tag="short version">
        <Panel>
          <Equation tex="\nabla_{x}\log p(x\mid c) = \nabla_x\log p(x) + \nabla_x\log p(c\mid x)" />
          <div className="small">
            Bayes' rule splits the conditional score into the unconditional score plus the gradient of the classifier term.
            CFG approximates that second term by the difference between the two predictions, scaled by w. Large w sharpens the
            conditional term at the expense of the unconditional prior — more prompt adherence, less diversity, and eventually artefacts.
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            The interactive Langevin demonstration of the same idea lives in the CFG section of the Advanced Mathematics module's score entry.
          </div>
        </Panel>
      </Section>

      <Arabic>
        <b>CFG:</b> بنحسب توقعين — واحد بشرط وواحد من غيره — وبعدين نطلع بره التوقع الشرطي بمعامل w.
        w = 0 يعني مفيش تأثير للبرومبت، w = 1 هو الشرطي بالظبط، وأكبر من ١ بيزوّد الالتزام ويقلل التنوع.
        وده ممكن لأن التدريب بيسقط الشرط عشوائيًا (condition dropout)، فالشبكة الواحدة بتعرف تعمل الحالتين.
      </Arabic>

      <Pager prev={{ to: '/labs/cross-attention', label: '13 · Attention' }} next={{ to: '/labs/latent-space', label: '15 · Latent Space' }} />
    </Lab>
  );
}
