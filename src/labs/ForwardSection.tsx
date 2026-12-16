import React, { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { Arabic, Lab, Note, Panel, Pager, Section, Seg, Slider, Stat } from '../components/ui';
import { Equation } from '../components/Eq';
import { TensorCanvas } from '../components/ImagePicker';
import { Quiz, type Question } from '../components/Quiz';
import { LineChart } from '../components/Plot';
import { forwardSample, forwardStep, makeSchedule, type ScheduleName } from '../lib/ddpm';
import { brightImage, fmt } from '../lib/img';
import { RNG } from '../lib/rng';

const T = 1000;
const CHECK: Question[] = [
  { q: 'What does ᾱ_t mean?', options: ['The noise added at step t', 'The product of all α up to t: the surviving signal variance', 'The learning rate at step t', 'The number of steps remaining'], answer: 1, explain: 'ᾱ_t = ∏ α_s. It is a variance, and it falls monotonically as t grows.' },
  { q: 'Which coefficient multiplies the noise tensor?', options: ['1 − ᾱ_t', '√(1 − ᾱ_t)', 'ᾱ_t', 'β_t²'], answer: 1, explain: 'The amplitude is the square root of the noise variance. 1 − ᾱ_t is the variance.' },
  { q: 'Why is the closed form useful if the chain is the definition?', options: ['It gives a different distribution', 'It lets training sample any t in one operation instead of simulating the chain', 'It removes the need for a network', 'It makes the reverse process deterministic'], answer: 1, explain: 'The marginal at t is identical; the closed form just skips the intermediate steps, which is what makes random-t training cheap.' },
  { q: 'Where is denoising hardest?', options: ['At t = 0', 'At very large t, where almost no signal remains', 'It is equally hard everywhere', 'Only at t = T/2'], answer: 1, explain: 'Near T the network must invent structure from almost nothing; near 0 it only has to clean up. That is why the loss is dominated by the high-noise end.' },
];

export default function ForwardSection() {
  const [schedName, setSchedName] = useState<ScheduleName>('linear');
  const [t, setT] = useState(300);
  const [seed, setSeed] = useState(7);
  const [steps, setSteps] = useState(3);
  const sched = useMemo(() => makeSchedule(schedName, { T }), [schedName]);
  const x0 = useMemo(() => brightImage(32), []);
  const eps = useMemo(() => new RNG(seed).normal(32 * 32), [seed]);
  const closed = useMemo(() => forwardSample(x0, eps, t, sched), [x0, eps, t, sched]);
  const chained = useMemo(() => {
    const r = new RNG(seed + 1);
    let x = Float64Array.from(x0);
    const per = Math.max(1, Math.round(t / Math.max(1, steps)));
    for (let i = 0; i < steps; i++) x = forwardStep(x, r.normal(x.length), Math.min(T - 1, per * (i + 1)), sched);
    return x;
  }, [x0, seed, t, steps, sched]);
  const ab = sched.alphaBar[t];
  const view = (a: ArrayLike<number>) => Array.from(a, (v) => Math.min(1, Math.max(0, v)));
  const curve = (pick: (i: number) => number) => [{ name: 'value', color: 'var(--violet)', points: Array.from({ length: 200 }, (_, i) => { const idx = Math.round((i / 199) * (T - 1)); return [idx, pick(idx)] as [number, number]; }) }];

  return (
    <Lab num="C" kicker="Course section C · slides 21–36" title="The forward process and its schedule"
      lede="How the image dissolves: one Gaussian step, the closed-form shortcut, what β and ᾱ do, and where denoising gets hard.">

      <Section title="1 · One forward step" tag="slides 21–22">
        <div className="grid g2">
          <Panel>
            <Equation tex="q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(\sqrt{1-\beta_t}\,x_{t-1},\ \beta_t I\right)" />
            <Equation tex="x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{1-\alpha_t}\,\varepsilon,\qquad \alpha_t = 1-\beta_t" />
            <div className="grid g2" style={{ marginTop: 8 }}>
              <Stat label="β_t (variance added)" value={fmt(sched.beta[Math.max(0, t - 1)], 5)} tone="a" />
              <Stat label="√α_t (signal kept)" value={fmt(Math.sqrt(sched.alpha[Math.max(0, t - 1)]), 4)} tone="c" />
            </div>
            <div className="small muted" style={{ marginTop: 8 }}>Every step is the same operation with a different β. Nothing here is learned.</div>
          </Panel>
          <Panel title="Watch it dissolve" tag="slider">
            <Slider label={`t = ${t}`} min={0} max={T - 1} value={t} onChange={setT} />
            <div className="grid g2" style={{ marginTop: 8, gap: 12 }}>
              <div style={{ minWidth: 0 }}>
                <TensorCanvas data={x0} w={32} h={32} scale={5} />
                <div className="small mono muted" style={{ marginTop: 4 }}>x₀ · original</div>
              </div>
              <div style={{ minWidth: 0 }}>
                <TensorCanvas data={view(closed)} w={32} h={32} scale={5} />
                <div className="small mono muted" style={{ marginTop: 4 }}>x_t · t = {t}</div>
              </div>
            </div>
          </Panel>
        </div>
      </Section>

      <Section title="2 · Chain or shortcut?" tag="slides 27–29">
        <Panel>
          <div className="grid g2">
            <div>
              <Slider label="sequential steps" min={1} max={10} value={steps} onChange={setSteps} />
              <div className="row" style={{ marginTop: 8 }}>
                <div><div className="tag">chained ({steps} steps)</div><TensorCanvas data={view(chained)} w={32} h={32} scale={4} /></div>
                <div><div className="tag">closed form (1 jump)</div><TensorCanvas data={view(closed)} w={32} h={32} scale={4} /></div>
              </div>
            </div>
            <div>
              <Equation tex="x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon" />
              <div className="small" style={{ color: 'var(--text-2)' }}>
                Both reach the same <b>distribution</b> at t, from different random draws. The closed form is what training uses, because it
                costs one draw instead of t steps.
              </div>
              <Link className="btn sm" to="/labs/markov-chain" style={{ marginTop: 8 }}>Full Markov vs closed-form lab →</Link>
            </div>
          </div>
        </Panel>
      </Section>

      <Section title="3 · β and ᾱ over time" tag="slides 23–26, 31–32">
        <Panel>
          <Seg label="schedule" value={schedName} onChange={setSchedName} options={[{ v: 'linear', l: 'Linear' }, { v: 'cosine', l: 'Cosine' }, { v: 'quadratic', l: 'Quadratic' }, { v: 'scaled_linear', l: 'SD linear' }]} />
          <div className="grid g2" style={{ marginTop: 10 }}>
            <div>
              <div className="tag">ᾱ_t — surviving signal variance</div>
              <LineChart series={curve((i) => sched.alphaBar[i])} xLabel="t" height={180} />
            </div>
            <div>
              <div className="tag">SNR = ᾱ_t / (1 − ᾱ_t)</div>
              <LineChart series={curve((i) => sched.alphaBar[i] / (1 - sched.alphaBar[i]))} xLabel="t" height={180} yLog />
            </div>
          </div>
          <div className="grid g4" style={{ marginTop: 10 }}>
            <Stat label="ᾱ at t" value={fmt(ab, 4)} />
            <Stat label="√ᾱ at t" value={fmt(sched.sqrtAlphaBar[t], 4)} tone="c" />
            <Stat label="1−ᾱ at t" value={fmt(1 - ab, 4)} tone="a" />
            <Stat label="SNR at t" value={fmt(ab / (1 - ab), 3)} tone="g" />
          </div>
          <Note>β_t is a variance, not a share of noisy pixels. The schedule decides how fast the signal dies, and the cosine one keeps it alive much longer at the start.</Note>
        </Panel>
      </Section>

      <Section title="4 · The denoising difficulty spectrum" tag="slides 33–36">
        <Panel>
          <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit,minmax(96px,1fr))' }}>
            {[0, 100, 300, 500, 700, 900, 999].map((tt) => (
              <div key={tt}>
                <TensorCanvas data={view(forwardSample(x0, eps, tt, sched))} w={32} h={32} scale={3} />
                <div className="small mono muted" style={{ textAlign: 'center', marginTop: 4 }}>t={tt}</div>
              </div>
            ))}
          </div>
          <div className="small" style={{ color: 'var(--text-2)', marginTop: 10 }}>
            Early timesteps: the structure is intact, the task is light denoising. Late timesteps: almost nothing remains, the model has to
            produce structure. One network covers the whole spectrum — that is why it needs t (section B, slide 19) and why the simple loss,
            which weights the hard end more, trains better than the exact bound.
          </div>
        </Panel>
      </Section>

      <Section title="5 · Checkpoint" tag="slides 20, 40 format">
        <Quiz id="section-c" title="Section C checkpoint" questions={CHECK} />
      </Section>

      <Arabic>
        <b>القسم التالت:</b> خطوة أمامية واحدة، وبعدين الفرق بين السلسلة والصيغة المقفولة، وبعدين β وᾱ عبر الزمن،
        وأخيرًا طيف صعوبة التنقية: صعب جدًا عند t كبيرة وسهل عند t صغيرة.
      </Arabic>

      <Pager prev={{ to: '/learn/noise', label: 'B · Noise' }} next={{ to: '/labs/forward-diffusion', label: 'Forward lab (deep dive)' }} />
    </Lab>
  );
}
