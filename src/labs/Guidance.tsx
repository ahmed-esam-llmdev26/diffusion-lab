import React, { useMemo, useState } from 'react';
import { Arabic, Lab, Note, Panel, Pager, PlayControls, Section, Slider, Stat, useAnimationLoop } from '../components/ui';
import { Equation } from '../components/Eq';
import { LineChart } from '../components/Plot';
import { RNG } from '../lib/rng';
import { fmt } from '../lib/img';

const MIX = [
  { x: -1.1, y: -0.6, w: 0.45, s: 0.42 },
  { x: 0.9, y: 0.5, w: 0.35, s: 0.5 },
  { x: 0.4, y: -1.0, w: 0.2, s: 0.36 },
];

function score(x: number, y: number): [number, number] {
  let p = 0, sx = 0, sy = 0;
  for (const m of MIX) {
    const d2 = (x - m.x) ** 2 + (y - m.y) ** 2;
    const g = m.w * Math.exp(-d2 / (2 * m.s * m.s)) / (2 * Math.PI * m.s * m.s);
    p += g;
    sx += g * (-(x - m.x) / (m.s * m.s));
    sy += g * (-(y - m.y) / (m.s * m.s));
  }
  return [sx / (p + 1e-12), sy / (p + 1e-12)];
}

function scoreCond(x: number, y: number): [number, number] {
  const m = MIX[0];
  return [-(x - m.x) / (m.s * m.s), -(y - m.y) / (m.s * m.s)];
}

export default function Guidance() {
  const [w, setW] = useState(3);
  const [playing, setPlaying] = useState(true);
  const [particles, setParticles] = useState<{ x: number; y: number }[]>(() => {
    const r = new RNG(9);
    return Array.from({ length: 90 }, () => ({ x: r.gauss() * 2.2, y: r.gauss() * 2.2 }));
  });
  const [steps, setSteps] = useState(0);

  const reset = () => {
    const r = new RNG(Math.floor(Math.random() * 999));
    setParticles(Array.from({ length: 90 }, () => ({ x: r.gauss() * 2.2, y: r.gauss() * 2.2 })));
    setSteps(0);
  };

  const advance = (n: number) => {
    setParticles((ps) => {
      let cur = ps;
      for (let k = 0; k < n; k++) {
        cur = cur.map((p) => {
          const [ux, uy] = score(p.x, p.y);
          const [cx, cy] = scoreCond(p.x, p.y);
          const gx = ux + w * (cx - ux);
          const gy = uy + w * (cy - uy);
          const eta = 0.06;
          const nx = p.x + eta * gx + Math.sqrt(2 * eta) * (Math.random() - 0.5) * 0.9;
          const ny = p.y + eta * gy + Math.sqrt(2 * eta) * (Math.random() - 0.5) * 0.9;
          return { x: Math.max(-3.2, Math.min(3.2, nx)), y: Math.max(-3.2, Math.min(3.2, ny)) };
        });
      }
      return cur;
    });
    setSteps((s) => s + n);
  };

  useAnimationLoop(playing, () => { advance(1); }, 30);

  const toSvg = (x: number, y: number) => [310 + x * 78, 150 - y * 78];

  const wCurve = useMemo(() => {
    const xs: [number, number][] = [];
    for (let i = 0; i <= 40; i++) {
      const ww = i / 4;
      xs.push([ww, 1 + ww]);
    }
    return xs;
  }, []);

  const spread = useMemo(() => {
    const mx = particles.reduce((s, p) => s + p.x, 0) / particles.length;
    const my = particles.reduce((s, p) => s + p.y, 0) / particles.length;
    const v = particles.reduce((s, p) => s + (p.x - mx) ** 2 + (p.y - my) ** 2, 0) / particles.length;
    return { mx, my, std: Math.sqrt(v) };
  }, [particles]);

  return (
    <Lab num="09" kicker="Sampling · conditioning" title="Guidance & the Score View"
      lede="Diffusion models can be read as score estimators: the network points up the gradient of log density. That view makes guidance obvious — and makes its failure modes visible.">

      <Section title="Score, then Langevin" tag="analytic densities, real dynamics">
        <div className="grid g2">
          <Panel title="Particles following a guided score" tag="live simulation">
            <svg className="viz" viewBox="0 0 620 300" style={{ background: 'var(--panel-2)', borderRadius: 10 }}>
              {MIX.map((m, i) => {
                const [cx, cy] = toSvg(m.x, m.y);
                return <circle key={i} cx={cx} cy={cy} r={m.s * 78} fill={i === 0 ? 'var(--violet)' : 'var(--muted)'} opacity={i === 0 ? 0.16 : 0.08} />;
              })}
              {particles.map((p, i) => {
                const [px, py] = toSvg(p.x, p.y);
                return <circle key={i} cx={px} cy={py} r={2.6} fill="var(--cyan)" opacity={0.8} />;
              })}
            </svg>
            <div className="row" style={{ marginTop: 8 }}>
              <PlayControls playing={playing} onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)}
                onStep={() => { setPlaying(false); advance(1); }} onReset={reset} />
              <span className="small mono muted">steps {steps}</span>
            </div>
            <Slider label="guidance weight w" min={0} max={10} step={0.25} value={w} onChange={setW} format={(v) => v.toFixed(2)} />
            <div className="grid g3" style={{ marginTop: 8 }}>
              <Stat label="mean x" value={fmt(spread.mx, 2)} />
              <Stat label="mean y" value={fmt(spread.my, 2)} tone="c" />
              <Stat label="spread" value={fmt(spread.std, 2)} tone="a" />
            </div>
          </Panel>
          <div className="col" style={{ gap: 14 }}>
            <Panel title="The score of a density" tag="definition">
              <Equation tex="s(x) = \nabla_x \log p(x)" />
              <p className="small">
                A denoiser gives you the score for free. For a Gaussian corruption x = x₀ + σ ε, Tweedie's formula says
                ∇log p(x) ≈ −ε_θ(x)/σ. The network that predicts noise is therefore pointing towards higher density.
              </p>
              <Equation tex="\varepsilon_\theta(x_t,t) \;\approx\; -\sqrt{1-\bar\alpha_t}\;\nabla_{x_t}\log q(x_t)" />
            </Panel>
            <Panel title="Langevin sampling" tag="what the particles do">
              <Equation tex="x \leftarrow x + \eta\,\nabla\log p(x) + \sqrt{2\eta}\,z" />
              <div className="small muted">
                Step along the score, add noise, repeat. The particles above start in a broad cloud and concentrate on the modes.
                Nothing here is a neural network: the density is the three-component mixture drawn in grey, so its score is exact.
              </div>
            </Panel>
          </div>
        </div>
      </Section>

      <Section title="Classifier-free guidance" tag="one formula, three behaviours">
        <div className="grid g2">
          <Panel>
            <Equation tex="\hat\varepsilon = \varepsilon_\theta(x_t,\varnothing) + w\left(\varepsilon_\theta(x_t,c) - \varepsilon_\theta(x_t,\varnothing)\right)" vars={[
              { sym: 'w', name: 'guidance scale', desc: 'How far past the conditional prediction to extrapolate. w=0 ignores the condition entirely; w=1 is plain conditional sampling.', value: w.toFixed(2), control: <Slider label="w" min={0} max={10} step={0.25} value={w} onChange={setW} /> },
              { sym: 'ε_∅', name: 'unconditional', desc: 'Prediction with an empty prompt — where the model would go without your text.', value: 'analytic here' },
              { sym: 'ε_c', name: 'conditional', desc: 'Prediction with the prompt. The difference is the direction the text is pushing.', value: 'analytic here' },
            ]} />
            <div className="small muted">
              w = 0 → the condition has no effect. w = 1 → exactly the conditional prediction. w &gt; 1 → extrapolation past the conditional mean,
              which sharpens adherence but shrinks diversity, and past roughly w ≈ 12 usually produces saturated, broken images.
            </div>
          </Panel>
          <Panel title="Effective step size" tag="1 + w">
            <LineChart series={[{ name: 'distance from unconditional to guided', color: 'var(--violet)', points: wCurve }]}
              xLabel="guidance weight w" yLabel="ratio of corrections" height={200} markers={[{ x: w, label: `w=${w}`, color: 'var(--amber)' }]} />
            <div className="small muted">The guided prediction is a straight line in prediction space: increasing w scales the correction linearly.</div>
          </Panel>
        </div>
        <Note kind="warn">
          CFG doubles the number of forward passes (one conditional, one unconditional). That is why guidance scale and step count dominate inference cost in real pipelines.
          It is also why some schedulers expose "CFG rescale", which re-normalises the guided prediction to keep its variance near the conditional one.
        </Note>
      </Section>

      <Arabic>
        <b>قراءة النموذج كـ score:</b> الشبكة اللي بتتوقع الضوضاء هي نفسها بتدينا اتجاه الزيادة في كثافة الاحتمال (∇log p).
        لما نحرك نقاط في اتجاه الـscore ونضيف شوية ضوضاء (Langevin) النقاط بتتجمع على المودات.
        وCFG معناها: خد الفرق بين التوقع الشرطي وغير الشرطي وكبّره بمعامل w. w=0 معناها إن الكونديشن مالوش تأثير،
        وw=1 هو الشرطي العادي، وأكبر من كده بيزوّد الالتزام بالبرومبت ويقلل التنوع.
      </Arabic>

      <Pager prev={{ to: '/labs/reverse-diffusion', label: '08 · Reverse' }} next={{ to: '/labs/unet', label: '10 · Architecture' }} />
    </Lab>
  );
}
