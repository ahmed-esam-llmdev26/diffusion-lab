import React, { useEffect, useMemo, useState } from 'react';
import { Arabic, Lab, Note, Panel, Pager, PlayControls, Section, Slider, Stat, useAnimationLoop } from '../components/ui';
import { TensorCanvas } from '../components/ImagePicker';
import { Equation } from '../components/Eq';
import { forwardSample, forwardStep, makeSchedule } from '../lib/ddpm';
import { RNG, mean, variance } from '../lib/rng';
import { exampleImage, fmt } from '../lib/img';

const N = 32;
const T = 200;

export default function MarkovChain() {
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [seed, setSeed] = useState(5);
  const sched = useMemo(() => makeSchedule('cosine', { T }), []);
  const x0 = useMemo(() => exampleImage('face', N), []);
  const steps = useMemo(() => {
    const rng = new RNG(seed);
    const arr: Float64Array[] = [x0];
    for (let i = 0; i < T; i++) arr.push(forwardStep(arr[i], rng.normal(N * N), i, sched));
    return arr;
  }, [seed, sched, x0]);

  const closed = useMemo(() => {
    const rng = new RNG(seed + 1000);
    return forwardSample(x0, rng.normal(N * N), Math.max(0, t - 1), sched);
  }, [seed, t, sched, x0]);

  useAnimationLoop(playing, () => {
    setT((old) => {
      if (old >= T) { setPlaying(false); return old; }
      return old + 1;
    });
  }, 12);

  // marginal comparison on a single pixel across many runs
  const marg = useMemo(() => {
    const idx = 8 * N + 12;
    const chainVals: number[] = [];
    const closedVals: number[] = [];
    const rng = new RNG(seed + 77);
    for (let k = 0; k < 400; k++) {
      let v = x0[idx];
      for (let i = 0; i < Math.max(1, t); i++) v = Math.sqrt(sched.alpha[i]) * v + Math.sqrt(1 - sched.alpha[i]) * rng.gauss();
      chainVals.push(v);
      const ab = sched.alphaBar[Math.max(0, t - 1)];
      closedVals.push(Math.sqrt(ab) * x0[idx] + Math.sqrt(1 - ab) * rng.gauss());
    }
    return {
      chain: { m: mean(chainVals), v: variance(chainVals) },
      closed: { m: mean(closedVals), v: variance(closedVals) },
      target: { m: Math.sqrt(sched.alphaBar[Math.max(0, t - 1)]) * x0[idx], v: 1 - sched.alphaBar[Math.max(0, t - 1)] },
    };
  }, [t, seed, sched, x0]);

  const cur = steps[Math.min(t, T)];
  const view = (a: ArrayLike<number>) => Array.from(a, (v) => Math.min(1, Math.max(0, v)));

  return (
    <Lab num="06" kicker="Foundations · process" title="Markov Chain & Closed Form"
      lede="Forward diffusion is defined one small step at a time, yet we always sample it in one jump. Both are correct — for the marginal distribution. This lab runs both and shows where they agree and where they do not.">

      <div className="grid g2">
        <Panel title="Sequential transition" tag="q(x_t | x_{t−1})">
          <Equation tex="x_t = \sqrt{\alpha_t}\,x_{t-1} + \sqrt{1-\alpha_t}\,z_t,\qquad z_t \sim \mathcal{N}(0,I)" />
          <div className="grid g4">
            <Stat label="step t" value={t} />
            <Stat label="α_t" value={fmt(sched.alpha[Math.max(0, t - 1)], 4)} tone="c" />
            <Stat label="√α_t" value={fmt(Math.sqrt(sched.alpha[Math.max(0, t - 1)]), 4)} tone="g" />
            <Stat label="√(1−α_t)" value={fmt(Math.sqrt(1 - sched.alpha[Math.max(0, t - 1)]), 4)} tone="a" />
          </div>
          <div className="row" style={{ marginTop: 12 }}>
            <PlayControls playing={playing} onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)}
              onStep={() => setT((v) => Math.min(T, v + 1))} onReset={() => { setPlaying(false); setT(0); }} />
          </div>
          <div style={{ marginTop: 12 }}>
            <Slider label="timestep" min={0} max={T} value={t} onChange={(v) => { setPlaying(false); setT(v); }} />
            <Slider label="seed" min={1} max={99} value={seed} onChange={(v) => { setSeed(v); setT(0); }} />
          </div>
          <div className="small muted">Cumulative ᾱ at this point: {fmt(sched.alphaBar[Math.max(0, t - 1)], 5)} — the product of every α applied so far.</div>
        </Panel>
        <Panel title="Closed form" tag="q(x_t | x_0)">
          <Equation tex="x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon,\qquad \varepsilon \sim \mathcal{N}(0,I)" />
          <div className="grid g3">
            <Stat label="ᾱ_t" value={fmt(sched.alphaBar[Math.max(0, t - 1)], 5)} />
            <Stat label="√ᾱ_t" value={fmt(Math.sqrt(sched.alphaBar[Math.max(0, t - 1)]), 4)} tone="c" />
            <Stat label="√(1−ᾱ_t)" value={fmt(Math.sqrt(1 - sched.alphaBar[Math.max(0, t - 1)]), 4)} tone="a" />
          </div>
          <div className="small muted" style={{ marginTop: 10 }}>
            One draw from a standard normal and two multiplications — no loop. This is why training can sample any t instantly.
          </div>
          <Note kind="honest">
            The two pictures below use <b>different</b> random draws on purpose. Same distribution, different sample.
          </Note>
        </Panel>
      </div>

      <Section title="Two paths to the same distribution" tag="visual">
        <div className="grid g3">
          <Panel title="x₀"><TensorCanvas data={x0} w={N} h={N} scale={6} /></Panel>
          <Panel title={`sequential chain at t=${t}`} tag="200 steps"><TensorCanvas data={view(cur)} w={N} h={N} scale={6} /></Panel>
          <Panel title={`closed form at t=${t}`} tag="1 draw"><TensorCanvas data={view(closed)} w={N} h={N} scale={6} /></Panel>
        </div>
      </Section>

      <Section title="Marginals match, samples do not" tag="400 runs">
        <Panel>
          <div className="scroll-x">
            <table>
              <thead><tr><th>method</th><th className="num">mean</th><th className="num">variance</th><th>notes</th></tr></thead>
              <tbody>
                <tr><td>sequential chain</td><td className="num">{fmt(marg.chain.m, 4)}</td><td className="num">{fmt(marg.chain.v, 4)}</td><td className="small muted">sum of {t} transitions</td></tr>
                <tr><td>closed form</td><td className="num">{fmt(marg.closed.m, 4)}</td><td className="num">{fmt(marg.closed.v, 4)}</td><td className="small muted">single jump</td></tr>
                <tr><td>theory</td><td className="num">{fmt(marg.target.m, 4)}</td><td className="num">{fmt(marg.target.v, 4)}</td><td className="small muted">√ᾱ·x₀ and 1−ᾱ</td></tr>
              </tbody>
            </table>
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            A single pixel at index (8, 12), simulated 400 times for each method with independent noise. Means and variances agree within sampling error;
            any individual trajectory differs, because the chain and the closed form consume different random numbers.
          </div>
        </Panel>
      </Section>

      <Arabic>
        <b>الفرق بين الاتنين:</b> العملية الأمامية معرّفة كسلسلة ماركوف خطوة بخطوة، لكن رياضياً نقدر نقفز لأي t مرة واحدة
        بالصيغة المقفولة. التوزيع النهائي عند t واحد في الحالتين، لكن العينة نفسها مختلفة لأن أرقام العشوائية مختلفة.
        وده مهم: التدريب بيستخدم الصيغة المقفولة، والتوليد العكسي بيمشي خطوة بخطوة.
      </Arabic>

      <Pager prev={{ to: '/labs/noise-schedules', label: '05 · Schedules' }} next={{ to: '/labs/training', label: '07 · Training' }} />
    </Lab>
  );
}
