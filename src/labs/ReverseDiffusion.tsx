import React, { useEffect, useMemo, useState } from 'react';
import { Arabic, Lab, Note, Panel, Pager, PlayControls, Section, Slider, Stat, useAnimationLoop } from '../components/ui';
import { TensorCanvas } from '../components/ImagePicker';
import { Equation } from '../components/Eq';
import { ddpmStep, predictX0, reverseMean } from '../lib/ddpm';
import { N, PATCH } from '../lib/nn';
import { ensureToy, toyEps, type Toy } from '../lib/toy';
import { RNG } from '../lib/rng';
import { fmt } from '../lib/img';

const STEPS = 40;

export default function ReverseDiffusion() {
  const [toy, setToy] = useState<Toy | null>(null);
  const [progress, setProgress] = useState(0);
  const [seed, setSeed] = useState(4);
  const [idx, setIdx] = useState(0);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    let alive = true;
    ensureToy((p) => alive && setProgress(p)).then((t) => alive && setToy(t));
    return () => { alive = false; };
  }, []);

  const traj = useMemo(() => {
    if (!toy) return null;
    const sched = toy.sched;
    const T = sched.T;
    const rng = new RNG(seed);
    const ts: number[] = [];
    for (let i = 0; i < STEPS; i++) ts.push(Math.round(((T - 1) * (STEPS - 1 - i)) / (STEPS - 1)));
    let xt = rng.normal(N);
    const frames = [{ t: T - 1, xt: Float64Array.from(xt), eps: new Float64Array(N), x0: new Float64Array(N), mu: new Float64Array(N), z: new Float64Array(N), next: Float64Array.from(xt), sigma: 0 }];
    for (let i = 0; i < ts.length; i++) {
      const t = ts[i];
      const eps = toyEps(toy, xt, t);
      const x0 = predictX0(xt, eps, t, sched);
      const mu = reverseMean(xt, eps, t, sched);
      const z = t > 0 ? rng.normal(N) : new Float64Array(N);
      const next = ddpmStep(xt, eps, t, sched, z);
      frames.push({ t, xt, eps, x0, mu, z, next, sigma: Math.sqrt(sched.posteriorVar[t]) });
      xt = next;
    }
    return frames;
  }, [toy, seed]);

  useAnimationLoop(playing, () => {
    setIdx((i) => {
      if (!traj || i >= traj.length - 1) { setPlaying(false); return i; }
      return i + 1;
    });
  }, 6);

  if (!toy || !traj) {
    return (
      <Lab num="08" kicker="Sampling" title="Reverse Diffusion Microscope" lede="Loading the toy denoiser…">
        <Panel>
          <div className="small muted">Training the shared toy denoiser for this session (16×16 MLP, 500 real gradient steps).</div>
          <div style={{ height: 8, background: 'var(--panel-3)', borderRadius: 4, marginTop: 10 }}>
            <div style={{ width: `${Math.round(progress * 100)}%`, height: '100%', background: 'var(--violet)', borderRadius: 4, transition: 'width .2s' }} />
          </div>
        </Panel>
      </Lab>
    );
  }

  const f = traj[Math.min(idx, traj.length - 1)];
  const view = (a: ArrayLike<number>) => Array.from(a, (v) => Math.min(1, Math.max(0, v)));
  const signed = (a: ArrayLike<number>, scale = 6) => Array.from(a, (v) => Math.min(1, Math.max(0, 0.5 + v / scale)));

  return (
    <Lab num="08" kicker="Sampling" title="Reverse Diffusion Microscope"
      lede="Sampling runs the forward process backwards. Here is every term of that step, computed by the trained toy denoiser you can retrain in module 07 — one timestep at a time, on real numbers.">

      <Note kind="honest">
        The denoiser is the same 16×16 MLP from the training lab ({PATCH}×{PATCH} grayscale, {toy.model.trainedSteps} gradient steps, x̂₀ validation MSE {fmt(toy.valLoss, 3)}).
        It predicts x̂₀ and is converted to ε for each step; it has learned the synthetic shapes it was trained on, nothing else. What is being demonstrated is the sampling <b>algorithm</b>, exactly as DDPM defines it.
      </Note>

      <div className="grid g2">
        <Panel title="The reverse step" tag="t → t−1">
          <Equation tex="\mu_\theta(x_t,t) = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\varepsilon_\theta(x_t,t)\right)" />
          <Equation tex="x_{t-1} = \mu_\theta(x_t,t) + \sqrt{\tilde\beta_t}\;z,\qquad z\sim\mathcal{N}(0,I)" />
          <div className="grid g4">
            <Stat label="t" value={f.t} />
            <Stat label="α_t" value={fmt(toy.sched.alpha[f.t], 4)} tone="c" />
            <Stat label="β_t" value={fmt(toy.sched.beta[f.t], 5)} tone="a" />
            <Stat label="β̃_t (variance)" value={fmt(toy.sched.posteriorVar[f.t], 5)} tone="g" />
          </div>
          <div className="row" style={{ marginTop: 12 }}>
            <PlayControls playing={playing} onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)}
              onStep={() => setIdx((i) => Math.min(traj.length - 1, i + 1))} onReset={() => { setPlaying(false); setIdx(0); }} />
            <button className="btn sm" onClick={() => { setIdx(0); setSeed(seed + 1); }}>New sample</button>
          </div>
          <div style={{ marginTop: 12 }}>
            <Slider label={`reverse step ${idx} / ${traj.length - 1}`} min={0} max={traj.length - 1} value={idx} onChange={(v) => { setPlaying(false); setIdx(v); }} />
          </div>
          <div className="small muted">40 denoiser calls from t = {toy.sched.T - 1} down to 0. Real DDPM needs {toy.sched.T}; the intermediate steps are skipped here by jumping on the same schedule.</div>
        </Panel>

        <Panel title="Current state" tag="16×16 tensor">
          <div className="grid g2">
            <div>
              <div className="tag">x_t</div>
              <TensorCanvas data={view(f.xt)} w={PATCH} h={PATCH} scale={6} />
            </div>
            <div>
              <div className="tag">x_(t−1) after the step</div>
              <TensorCanvas data={view(f.next)} w={PATCH} h={PATCH} scale={6} />
            </div>
          </div>
          <div className="grid g2" style={{ marginTop: 10 }}>
            <div>
              <div className="tag">ε̂ predicted</div>
              <TensorCanvas data={signed(f.eps)} w={PATCH} h={PATCH} scale={4} />
            </div>
            <div>
              <div className="tag">x̂₀ estimate</div>
              <TensorCanvas data={view(f.x0)} w={PATCH} h={PATCH} scale={4} />
            </div>
          </div>
        </Panel>
      </div>

      <Section title="Term by term" tag="same pixel, every quantity">
        <Panel>
          <Equation tex="\hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\,\varepsilon_\theta(x_t,t)}{\sqrt{\bar\alpha_t}}" />
          <div className="scroll-x">
            <table>
              <thead><tr><th>#</th><th className="num">x_t</th><th className="num">ε̂</th><th className="num">x̂₀</th><th className="num">μ_θ</th><th className="num">√β̃·z</th><th className="num">x_(t−1)</th></tr></thead>
              <tbody>
                {Array.from({ length: 8 }, (_, i) => (
                  <tr key={i}>
                    <td className="mono">{i}</td>
                    <td className="num">{fmt(f.xt[i], 3)}</td>
                    <td className="num">{fmt(f.eps[i], 3)}</td>
                    <td className="num" style={{ color: 'var(--cyan)' }}>{fmt(f.x0[i], 3)}</td>
                    <td className="num">{fmt(f.mu[i], 3)}</td>
                    <td className="num">{fmt(f.sigma * f.z[i], 3)}</td>
                    <td className="num" style={{ color: 'var(--green)' }}>{fmt(f.next[i], 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            Each row is one pixel: the network's noise estimate, the x̂₀ it implies, the reverse mean, the injected noise scaled by √β̃_t, and the resulting next state.
            Rows add up exactly as the equations say.
          </div>
        </Panel>
      </Section>

      <Section title="What the network is doing at each noise level" tag="same model, different t">
        <Panel>
          <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit,minmax(104px,1fr))' }}>
            {[0, 6, 12, 20, 28, 34, 39].map((i) => {
              const fr = traj[Math.min(i, traj.length - 1)];
              return (
                <div key={i}>
                  <TensorCanvas data={view(fr.xt)} w={PATCH} h={PATCH} scale={4} />
                  <div className="small mono muted" style={{ textAlign: 'center', marginTop: 4 }}>t={fr.t}</div>
                </div>
              );
            })}
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            Early steps (large t) mostly remove noise; late steps (small t) refine structure. A real model needs one network that is good at both, which is what the timestep embedding buys (module 11).
          </div>
        </Panel>
      </Section>

      <Arabic>
        <b>التوليد العكسي:</b> بنبدأ من ضوضاء جاوسية عند t = T−1، وفي كل خطوة الشبكة بتتوقع الضوضاء ε̂،
        ومنها بنحسب تقدير الصورة النظيفة x̂₀ والمتوسط μ، وبعدين نضيف ضوضاء جديدة بمقدار √β̃_t.
        آخر خطوة عند t=0 من غير ضوضاء إضافية. الجدول فوق بيوريك كل حد في المعادلة بالعينة نفسها.
      </Arabic>

      <Pager prev={{ to: '/labs/training', label: '07 · Training' }} next={{ to: '/labs/advanced-math', label: '09 · Mathematics' }} />
    </Lab>
  );
}
