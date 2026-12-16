import React, { useEffect, useMemo, useState } from 'react';
import { Arabic, Lab, Note, Panel, Pager, Section, Slider, Stat } from '../components/ui';
import { TensorCanvas } from '../components/ImagePicker';
import { Equation } from '../components/Eq';
import { ddpmStep, ddimStep, dpmSolver2Step } from '../lib/ddpm';
import { N, PATCH } from '../lib/nn';
import { ensureToy, toyEps, type Toy } from '../lib/toy';
import { RNG } from '../lib/rng';
import { fmt } from '../lib/img';

type SamplerName = 'ddpm' | 'ddim' | 'euler' | 'dpm2';

interface Result {
  name: SamplerName;
  frames: Float64Array[];
  final: Float64Array;
  nfe: number;
  ms: number;
}

const LABELS: Record<SamplerName, string> = { ddpm: 'DDPM', ddim: 'DDIM', euler: 'Euler', dpm2: 'DPM-Solver-2' };

function alphaBarAt(tf: number, sched: any): number {
  const i = Math.max(0, Math.min(sched.T - 1, Math.floor(tf)));
  const j = Math.max(0, Math.min(sched.T - 1, i + 1));
  const f = Math.max(0, Math.min(1, tf - i));
  return Math.exp((1 - f) * Math.log(sched.alphaBar[i]) + f * Math.log(sched.alphaBar[j]));
}
function lambdaAt(tf: number, sched: any): number {
  const ab = alphaBarAt(tf, sched);
  return 0.5 * Math.log(ab / (1 - ab));
}
function tFromLambda(lam: number, sched: any): number {
  let lo = 0, hi = sched.T - 1;
  for (let k = 0; k < 40; k++) {
    const mid = (lo + hi) / 2;
    if (lambdaAt(mid, sched) > lam) lo = mid; else hi = mid;
  }
  return (lo + hi) / 2;
}

function runSampler(toy: Toy, name: SamplerName, steps: number, seed: number, eta: number): Result {
  const { model, sched } = toy;
  const T = sched.T;
  const rng = new RNG(seed);
  const ts: number[] = [];
  for (let i = 0; i < steps; i++) ts.push(Math.round(((T - 1) * (steps - 1 - i)) / (steps - 1)));
  let x = rng.normal(N);
  const frames: Float64Array[] = [Float64Array.from(x)];
  let nfe = 0;
  const t0 = performance.now();
  for (let i = 0; i < ts.length; i++) {
    const t = ts[i];
    const tPrev = i + 1 < ts.length ? ts[i + 1] : -1;
    if (name === 'ddpm') {
      const eps = toyEps(toy, x, t); nfe++;
      x = ddpmStep(x, eps, t, sched, rng.normal(N));
    } else if (name === 'ddim') {
      const eps = toyEps(toy, x, t); nfe++;
      x = ddimStep(x, eps, t, tPrev, sched, eta, eta > 0 ? rng.normal(N) : null);
    } else if (name === 'euler') {
      const eps = toyEps(toy, x, t); nfe++;
      const aT = sched.sqrtAlphaBar[t];
      const sT = sched.sqrtOneMinusAlphaBar[t];
      const tp = tPrev < 0 ? 0 : tPrev;
      const aP = tPrev < 0 ? 1 : sched.sqrtAlphaBar[tp];
      const sP = tPrev < 0 ? 0 : sched.sqrtOneMinusAlphaBar[tp];
      const ratio = sP / Math.max(1e-9, aP) - sT / aT;
      const nx = new Float64Array(N);
      for (let k = 0; k < N; k++) nx[k] = aP * (x[k] / aT + eps[k] * ratio);
      x = nx;
    } else {
      const epsAt = (xx: Float64Array, lam: number) => { nfe++; return toyEps(toy, xx, tFromLambda(lam, sched)); };
      x = dpmSolver2Step(x, epsAt, t, tPrev, sched);
    }
    frames.push(Float64Array.from(x));
  }
  return { name, frames, final: x, nfe, ms: performance.now() - t0 };
}

export default function Samplers() {
  const [toy, setToy] = useState<Toy | null>(null);
  const [progress, setProgress] = useState(0);
  const [steps, setSteps] = useState(20);
  const [seed, setSeed] = useState(3);
  const [eta, setEta] = useState(0);
  const [enabled, setEnabled] = useState<SamplerName[]>(['ddpm', 'ddim', 'euler', 'dpm2']);

  useEffect(() => {
    let alive = true;
    ensureToy((p) => alive && setProgress(p)).then((t) => alive && setToy(t));
    return () => { alive = false; };
  }, []);

  const results = useMemo(() => {
    if (!toy) return [];
    return enabled.map((n) => runSampler(toy, n, steps, seed, eta));
  }, [toy, steps, seed, eta, enabled]);

  const determinism = useMemo(() => {
    if (!toy) return null;
    const a = runSampler(toy, 'ddim', steps, seed, 0).final;
    const b = runSampler(toy, 'ddim', steps, seed, 0).final;
    let max = 0;
    for (let i = 0; i < a.length; i++) max = Math.max(max, Math.abs(a[i] - b[i]));
    const c = runSampler(toy, 'ddpm', steps, seed, 0).final;
    const d = runSampler(toy, 'ddpm', steps, seed, 0).final;
    let maxS = 0;
    for (let i = 0; i < c.length; i++) maxS = Math.max(maxS, Math.abs(c[i] - d[i]));
    return { ddim: max, ddpm: maxS };
  }, [toy, steps, seed]);

  if (!toy) {
    return (
      <Lab num="12" kicker="Sampling" title="Sampling & Scheduler Battle" lede="Preparing the toy denoiser…">
        <Panel><div className="small muted">Training the shared toy denoiser ({Math.round(progress * 100)}%).</div></Panel>
      </Lab>
    );
  }

  const view = (a: ArrayLike<number>) => Array.from(a, (v) => Math.min(1, Math.max(0, v)));

  return (
    <Lab num="12" kicker="Sampling" title="Sampling & Scheduler Battle"
      lede="Four samplers, one denoiser, one starting noise. Same model weights, different discretisations of the reverse process. Everything below is executed when you move a control.">

      <Note kind="honest">
        The model is the toy 16×16 MLP. Judge the samplers on <b>cost, determinism and trajectory shape</b>, not on image quality:
        a small MLP trained on synthetic shapes cannot produce a photograph, and no sampler can fix that.
      </Note>

      <div className="grid g2">
        <Panel title="Controls">
          <Slider label="inference steps" min={4} max={40} value={steps} onChange={setSteps} />
          <Slider label="seed" min={1} max={99} value={seed} onChange={setSeed} />
          <Slider label="DDIM η" min={0} max={1} step={0.05} value={eta} onChange={setEta} format={(v) => v.toFixed(2)} />
          <div className="row" style={{ marginTop: 8 }}>
            {(Object.keys(LABELS) as SamplerName[]).map((n) => (
              <button key={n} className={`btn sm${enabled.includes(n) ? ' on' : ''}`}
                onClick={() => setEnabled(enabled.includes(n) ? enabled.filter((x) => x !== n) : [...enabled, n])}>
                {LABELS[n]}
              </button>
            ))}
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            η = 0 makes DDIM deterministic; η = 1 recovers a DDPM-like stochastic update. The DDPM sampler ignores η entirely.
          </div>
        </Panel>
        <Panel title="Cost and determinism" tag="measured">
          <div className="scroll-x">
            <table>
              <thead><tr><th>sampler</th><th className="num">NFE</th><th className="num">runtime (ms)</th><th>stochastic</th></tr></thead>
              <tbody>
                {results.map((r) => (
                  <tr key={r.name}>
                    <td>{LABELS[r.name]}</td>
                    <td className="num">{r.nfe}</td>
                    <td className="num">{r.ms.toFixed(1)}</td>
                    <td className="small muted">{r.name === 'ddpm' ? 'yes' : r.name === 'ddim' ? (eta > 0 ? 'yes (η>0)' : 'no') : 'no'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {determinism && (
            <div className="small muted" style={{ marginTop: 8 }}>
              Running the same configuration twice: DDIM (η=0) max |Δ| = <span className="mono">{determinism.ddim.toExponential(2)}</span>,
              DDPM max |Δ| = <span className="mono">{determinism.ddpm.toFixed(3)}</span>.
              The first is numerical noise; the second is the injected randomness.
            </div>
          )}
        </Panel>
      </div>

      <Section title="Side by side" tag="same starting noise">
        <div className="grid g2">
          {results.map((r) => (
            <Panel key={r.name} title={LABELS[r.name]} tag={`${steps} steps · ${r.nfe} NFE`}>
              <div className="grid" style={{ gridTemplateColumns: 'repeat(5,1fr)' }}>
                {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                  const i = Math.min(r.frames.length - 1, Math.round(f * (r.frames.length - 1)));
                  return <TensorCanvas key={f} data={view(r.frames[i])} w={PATCH} h={PATCH} scale={3} />;
                })}
              </div>
              <div className="row" style={{ marginTop: 8, justifyContent: 'space-between' }}>
                <span className="small muted">start → end</span>
                <span className="small mono">range [{fmt(Math.min(...Array.from(r.final)), 2)}, {fmt(Math.max(...Array.from(r.final)), 2)}]</span>
              </div>
            </Panel>
          ))}
        </div>
      </Section>

      <Section title="What each sampler actually does" tag="formulas">
        <div className="grid g2">
          <Panel title="DDPM (ancestral)" tag="stochastic">
            <Equation tex="x_{t-1} = \mu_\theta(x_t,t) + \sqrt{\tilde\beta_t}\,z" />
            <div className="small muted">One network call per step, plus fresh noise. The original sampler: 1000 steps in the paper.</div>
          </Panel>
          <Panel title="DDIM" tag="η controls randomness">
            <Equation tex="x_{t-1} = \sqrt{\bar\alpha_{t-1}}\hat x_0 + \sqrt{1-\bar\alpha_{t-1}-\sigma_t^2}\,\varepsilon_\theta + \sigma_t z" />
            <div className="small muted">With η = 0 the noise term vanishes and the map from x_T to x_0 is deterministic: same input noise, same image, every time.</div>
          </Panel>
          <Panel title="Euler on the probability-flow ODE" tag="deterministic">
            <Equation tex="\frac{dz}{d\sigma} = \varepsilon_\theta,\qquad z = x/\alpha" />
            <div className="small muted">A first-order ODE solver. Cheap, and its error shows up as blur or lost structure at low step counts.</div>
          </Panel>
          <Panel title="DPM-Solver-2" tag="2nd order, 2 NFE/step">
            <Equation tex="x_s = \frac{\sigma_s}{\sigma_{s_1}}x_{s_1} - \alpha_s\left(e^{-h_2}-1\right)\varepsilon_\theta(x_{s_1})" />
            <div className="small muted">Solves the ODE in the half-log-SNR variable λ = log(α/σ), which makes step sizes far more uniform than in t.</div>
          </Panel>
        </div>
        <Note kind="warn">
          A model, a training noise schedule, and an inference scheduler are three different things. The model learned ε at the β<sub>t</sub> of its training
          schedule; the scheduler chooses how to step through the reverse process and how many network calls to spend. Changing the scheduler does not
          retrain the model — but a scheduler that assumes a different σ(t) than the model was trained with will produce artefacts.
        </Note>
      </Section>

      <Section title="Why more steps is not always better" tag="discretisation error">
        <Panel>
          <div className="grid g2">
            <div>
              <div className="small" style={{ color: 'var(--text-2)' }}>
                The reverse process is an ODE (DDIM/Euler/DPM) or an SDE (DDPM). Every sampler is a discretisation, so error is a function of step size
                and of how curved the trajectory is. Below ~10 steps, first-order Euler visibly lags; second-order DPM-Solver-2 degrades more gracefully.
              </div>
              <div className="small muted" style={{ marginTop: 8 }}>
                Drag the step slider to 4 and watch the trajectories diverge. That divergence is discretisation error on a real model — not randomness,
                unless you are running DDPM or DDIM with η &gt; 0.
              </div>
            </div>
            <div className="grid g2">
              <Stat label="steps" value={steps} />
              <Stat label="η" value={eta.toFixed(2)} tone="c" />
              <Stat label="DDIM NFE" value={results.find((r) => r.name === 'ddim')?.nfe ?? '—'} tone="g" />
              <Stat label="DPM-2 NFE" value={results.find((r) => r.name === 'dpm2')?.nfe ?? '—'} tone="a" />
            </div>
          </div>
        </Panel>
      </Section>

      <Arabic>
        <b>أربع طرق توليد على نفس الشبكة:</b> DDPM عشوائي وبيستهلك استدعاء واحد لكل خطوة. DDIM بـη=0 حتمي (نفس الضوضاء = نفس النتيجة).
        Euler بيحل معادلة تفاضلية من الدرجة الأولى، وDPM-Solver-2 من الدرجة التانية باستهلاك استدعاءين لكل خطوة.
        لاحظ إن الموديل واحد — اللي بيتغير هو طريقة التقطيع (discretisation) بتاعة العملية العكسية.
      </Arabic>

      <Pager prev={{ to: '/labs/timestep-embeddings', label: '11 · Embeddings' }} next={{ to: '/labs/cross-attention', label: '13 · Cross-Attention' }} />
    </Lab>
  );
}
