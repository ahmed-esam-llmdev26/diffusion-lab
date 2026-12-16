import React, { useEffect, useMemo, useState } from 'react';
import { Note, Seg, Stat } from './ui';
import { Equation } from './Eq';
import { TensorCanvas } from './ImagePicker';
import { N } from '../lib/nn';
import { ensureToy, type Toy } from '../lib/toy';
import { RNG } from '../lib/rng';
import { meanAbsDiff, runDDIM, runDDPM, signed, stats, view } from '../lib/sampling';
import { fmt } from '../lib/img';

const BEATS = [
  { id: 'start', title: 'Generation starts from pure noise' },
  { id: 'model', title: 'The model says what to remove' },
  { id: 'sched', title: 'The scheduler says how to step' },
  { id: 'rand', title: 'The random part: same state, two next samples' },
  { id: 'loop', title: 'Run the whole loop' },
  { id: 'fewer', title: 'Fewer steps: DDIM against DDPM' },
];

type Fewer = 'ddpm' | 'd10' | 'd20' | 'd50' | 'd100';

export default function SamplingStepper() {
  const [toy, setToy] = useState<Toy | null>(null);
  const [progress, setProgress] = useState(0);
  const [beat, setBeat] = useState(0);
  const [seed, setSeed] = useState(42);
  const [draw, setDraw] = useState(0);
  const [fewer, setFewer] = useState<Fewer>('d20');
  const [open, setOpen] = useState(false);

  useEffect(() => {
    let alive = true;
    ensureToy((p) => alive && setProgress(p)).then((t) => alive && setToy(t));
    return () => {
      alive = false;
    };
  }, []);

  const ddpm = useMemo(() => {
    if (!toy) return null;
    const t0 = performance.now();
    const r = runDDPM(toy, seed);
    return { ...r, ms: performance.now() - t0 };
  }, [toy, seed]);

  const ddimRuns = useMemo(() => {
    if (!toy) return null;
    const out: Record<string, { out: Float64Array; nfe: number; ms: number }> = {};
    for (const s of [10, 20, 50, 100]) {
      const t0 = performance.now();
      const r = runDDIM(toy, seed, s);
      out['d' + s] = { out: r.out, nfe: r.nfe, ms: performance.now() - t0 };
    }
    return out;
  }, [toy, seed]);

  const etaChecks = useMemo(() => {
    if (!toy) return null;
    const a0 = runDDIM(toy, seed, 20, { eta: 0, zSeed: 11 }).out;
    const a1 = runDDIM(toy, seed, 20, { eta: 0, zSeed: 999 }).out;
    const b0 = runDDIM(toy, seed, 20, { eta: 1, zSeed: 11 }).out;
    const b1 = runDDIM(toy, seed, 20, { eta: 1, zSeed: 999 }).out;
    return {
      eta0: meanAbsDiff(a0, a1),
      eta1: meanAbsDiff(b0, b1),
    };
  }, [toy, seed]);

  if (!toy || !ddpm || !ddimRuns || !etaChecks) {
    return (
      <div className="stepper">
        <div className="small muted">Training the shared toy denoiser for this session (16×16 MLP, real gradient steps).</div>
        <div style={{ height: 8, background: 'var(--panel-3)', borderRadius: 4, marginTop: 10 }}>
          <div style={{ width: `${Math.round(progress * 100)}%`, height: '100%', background: 'var(--violet)', borderRadius: 4, transition: 'width .2s' }} />
        </div>
      </div>
    );
  }

  const sched = toy.sched;
  const T = sched.T;
  const first = ddpm.frames[0];
  const t0 = first.t;
  const step = first;
  const mid = ddpm.frames[Math.min(ddpm.frames.length - 1, Math.round((ddpm.frames.length - 1) / 2))];
  const coef = sched.beta[mid.t] / sched.sqrtOneMinusAlphaBar[mid.t];
  const zB = new RNG(seed + 1000 + draw).normal(N);
  const nextB = Float64Array.from(mid.mu, (v, i) => v + mid.sigma * zB[i]);
  const randStatsA = stats(mid.next);
  const randStatsB = stats(nextB);

  const chosen: Fewer = fewer;
  const sel =
    chosen === 'ddpm'
      ? { out: ddpm.out, nfe: ddpm.nfe, ms: ddpm.ms, label: 'DDPM, every timestep' }
      : { ...ddimRuns[chosen], label: `DDIM, ${chosen.slice(1)} steps` };
  const dist = meanAbsDiff(sel.out, ddpm.out);
  const trend = (['d10', 'd20', 'd50', 'd100'] as const).map((k) => ({
    steps: Number(k.slice(1)),
    d: meanAbsDiff(ddimRuns[k].out, ddpm.out),
  }));

  const prev = () => setBeat((b) => Math.max(0, b - 1));
  const next = () => setBeat((b) => Math.min(BEATS.length - 1, b + 1));

  const body = () => {
    switch (BEATS[beat].id) {
      case 'start':
        return (
          <>
            <div className="stp-row">
              {img(view(first.xt), `x_T from seed ${seed} — 256 numbers, drawn, not read from any image`)}
              <div className="stp-ask">
                <div className="stp-ask-q">What is chosen by hand here, and what is learned?</div>
                <div className="stp-ask-grid">
                  <div>
                    <span className="stp-k">chosen by hand</span>
                    the seed (so x_T), the number of steps, the sampler, the noise schedule
                  </div>
                  <div>
                    <span className="stp-k">learned, and frozen here</span>
                    the denoiser weights θ. Generation does not change them by a single number
                  </div>
                </div>
                <div className="small" style={{ color: 'var(--text-2)', marginTop: 10 }}>
                  The dataset image never appears in this run. Nothing is retrieved: the picture is made from this tensor.
                </div>
              </div>
            </div>
            <div className="stp-nums" style={{ marginTop: 12 }}>
              <Stat label="seed" value={String(seed)} tone="c" hint="the only handle on the starting point" />
              <Stat label="mean of x_T" value={fmt(stats(first.xt).mean, 3)} hint="should be ≈ 0" />
              <Stat label="sd of x_T" value={fmt(stats(first.xt).sd, 3)} hint="should be ≈ 1" />
              <Stat label="timesteps to visit" value={String(T)} tone="a" hint="one model call each" />
            </div>
            <p className="stp-say">
              Training went the other way: a real image, noise added step by step, and the network taught what that noise was. Generation starts
              at the end of that process and walks back, one learned step at a time.
            </p>
          </>
        );

      case 'model':
        return (
          <>
            <div className="stp-row">
              {img(signed(first.xt), `x_t at t = ${t0}, the current sample`)}
              {img(signed(first.eps, 3), `ε̂ = ε_θ(x_t, t), the noise the model says is in it`)}
              <div className="stp-ask">
                <div className="stp-ask-q">What does one pass of the network produce?</div>
                <div className="small" style={{ color: 'var(--text-2)' }}>
                  One tensor: its estimate of the noise inside x_t at this timestep. It does not produce an image, and it does not move the
                  sample. That is the whole of step 2 of the loop, and it costs one network evaluation (1 NFE).
                </div>
                <div className="stp-two">
                  <div><span className="stp-k">sd of the predicted noise</span><span className="mono">{fmt(stats(first.eps).sd, 3)}</span></div>
                  <div><span className="stp-k">network calls so far</span><span className="mono">1</span></div>
                </div>
              </div>
            </div>
            <p className="stp-say">
              This is the only learned step in the loop. Everything after it is arithmetic the sampler does with the schedule numbers — which is
              exactly the split on slide 63: the model says <b>what</b> to remove, the scheduler says <b>how</b> to step.
            </p>
            <Note kind="honest">
              The denoiser here is this site's shared toy model: a {N}-input MLP trained on 16×16 synthetic patches ({toy.model.trainedSteps} gradient
              steps, x̂₀ validation MSE {fmt(toy.valLoss, 3)}). It predicts x̂₀ and is converted to ε for each step. It has learned those shapes and
              nothing else, so the images below are soft blobs. The sampling algorithm is the real one.
            </Note>
          </>
        );

      case 'sched':
        return (
          <>
            <div className="stp-nums">
              <Stat label="α_t = 1 − β_t" value={fmt(sched.alpha[mid.t], 5)} tone="c" hint={`at t = ${mid.t}`} />
              <Stat label="β_t" value={fmt(sched.beta[mid.t], 5)} tone="a" hint="a variance" />
              <Stat label="ᾱ_t" value={fmt(sched.alphaBar[mid.t], 4)} hint="surviving signal" />
              <Stat label="β_t / √(1 − ᾱ_t)" value={fmt(coef, 3)} tone="a" hint="how hard the noise is subtracted" />
            </div>
            <div style={{ marginTop: 12 }}>
              <Equation tex="\mu_\theta(x_t,t)=\frac{1}{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\varepsilon_\theta(x_t,t)\right),\qquad x_{t-1}=\mu_\theta+\sigma_t z" />
            </div>
            <div className="stp-row" style={{ marginTop: 10 }}>
              {img(signed(mid.xt), `x_t at t = ${mid.t} — mid-run`)}
              {img(signed(mid.mu), 'μ_θ — where the scheduler moves it')}
              <div className="stp-ask">
                <div className="stp-ask-q">Two numbers decide this step, and both are read from the schedule.</div>
                <div className="stp-two">
                  <div><span className="stp-k">mean of μ_θ</span><span className="mono">{fmt(stats(mid.mu).mean, 4)}</span></div>
                  <div><span className="stp-k">sd of μ_θ</span><span className="mono">{fmt(stats(mid.mu).sd, 4)}</span></div>
                  <div><span className="stp-k">σ_t = √β̃_t (the added spread)</span><span className="mono">{fmt(mid.sigma, 4)}</span></div>
                  <div><span className="stp-k">same formula at every step?</span><span className="mono">yes — only t changes</span></div>
                </div>
              </div>
            </div>
            <p className="stp-say">
              μ_θ is not the next image. It is the mean of a Gaussian, and the step is a draw from around it: x at t−1 equals μ_θ plus σ_t z. Swap
              DDPM for DDIM and this one line changes; the network above it does not.
            </p>
            <Note kind="honest">
              These numbers are at t = {mid.t}, the middle of the run. At the very first step, t = {t0}, ᾱ is {fmt(sched.alphaBar[t0], 1)}: the mean is
              essentially zero and the step is almost entirely the random draw. Same formula, at the other end of the schedule.
            </Note>
          </>
        );

      case 'rand':
        return (
          <>
            <div className="stp-row three">
              {img(signed(mid.next), 'draw A: μ_θ + σ_t zᴬ')}
              {img(signed(nextB), 'draw B: μ_θ + σ_t zᴮ, same state')}
              <div className="stp-ask">
                <div className="stp-ask-q">Same x_t, same model, two possible next samples.</div>
                <div className="small" style={{ color: 'var(--text-2)' }}>
                  Nothing about the model changed between the two pictures. The only difference is the random draw z, and that is what makes DDPM
                  stochastic.
                </div>
                <button className="btn sm" onClick={() => setDraw((d) => d + 1)} style={{ marginTop: 10 }}>Draw another pair</button>
                <div className="stp-two">
                  <div><span className="stp-k">largest pixel difference</span><span className="mono" style={{ color: 'var(--amber)' }}>{fmt(maxDiff(mid.next, nextB), 3)}</span></div>
                  <div><span className="stp-k">mean, A then B</span><span className="mono">{fmt(randStatsA.mean, 3)} / {fmt(randStatsB.mean, 3)}</span></div>
                  <div><span className="stp-k">sd, A then B</span><span className="mono">{fmt(randStatsA.sd, 3)} / {fmt(randStatsB.sd, 3)}</span></div>
                  <div><span className="stp-k">σ_t z contribution</span><span className="mono">{fmt(mid.sigma, 4)} · z</span></div>
                </div>
              </div>
            </div>
            <p className="stp-say">
              The spread between the two draws is set by σ_t, which the schedule hands you: {fmt(mid.sigma, 3)} here. Both pictures are the same
              state nudged in a slightly different direction, {fmt(meanAbsDiff(mid.next, nextB), 3)} per pixel apart on average. Both draws share
              μ_θ, so the means stay close ({fmt(randStatsA.mean, 3)} and {fmt(randStatsB.mean, 3)} here) while single pixels can differ by up to{' '}
              {fmt(maxDiff(mid.next, nextB), 3)}. Draw another pair and the numbers move; the shared mean does not.
            </p>
          </>
        );

      case 'loop':
        return (
          <>
            <div className="ssp-film">
              {[0, 0.25, 0.5, 0.75, 1].map((f) => {
                const i = Math.min(ddpm.frames.length - 1, Math.round(f * (ddpm.frames.length - 1)));
                const fr = ddpm.frames[i];
                return (
                  <div key={f}>
                    {img(view(fr.next), `t = ${fr.t}`)}
                  </div>
                );
              })}
              <div>
                {img(view(ddpm.out), 'x₀ — the sample')}
              </div>
            </div>
            <div className="stp-nums" style={{ marginTop: 12 }}>
              <Stat label="steps actually run" value={String(ddpm.nfe)} tone="c" hint="one network call each" />
              <Stat label="NFE" value={String(ddpm.nfe)} hint="function evaluations of ε_θ" />
              <Stat label="measured time" value={`${Math.round(ddpm.ms)} ms`} tone="a" hint="this browser, this run" />
              <Stat label="per step" value={`${fmt(ddpm.ms / ddpm.nfe, 2)} ms`} hint="256 inputs, 128 hidden" />
            </div>
            <p className="stp-say">
              The loop is the same five moves, {ddpm.nfe} times: read the sample, call the model, subtract its noise estimate, add a scaled random
              draw, feed the result back. The weights never change — that is why slide 62 insists the model is fixed and only t moves.
            </p>
            <Note>
              {ddpm.nfe} network calls is the cost of one image here. A GAN-style generator would need one pass; that is the whole reason diffusion
              generation is called expensive, and why the next beat asks whether every timestep has to be visited.
            </Note>
          </>
        );

      case 'fewer':
        return (
          <>
            <Seg
              label="sampler"
              value={fewer}
              onChange={(v) => setFewer(v as Fewer)}
              options={[
                { v: 'ddpm', l: `DDPM ${T} steps` },
                { v: 'd10', l: 'DDIM 10' },
                { v: 'd20', l: 'DDIM 20' },
                { v: 'd50', l: 'DDIM 50' },
                { v: 'd100', l: 'DDIM 100' },
              ]}
            />
            <div className="stp-row" style={{ marginTop: 10 }}>
              {img(view(sel.out), `${sel.label} — x₀ from seed ${seed}`)}
              {img(view(ddpm.out), `DDPM, every timestep — the reference`)}
              <div className="stp-ask">
                <div className="stp-ask-q">Same trained denoiser, different sampling strategy.</div>
                <div className="stp-two">
                  <div><span className="stp-k">NFE</span><span className="mono">{sel.nfe}</span></div>
                  <div><span className="stp-k">measured time</span><span className="mono">{Math.round(sel.ms)} ms</span></div>
                  <div><span className="stp-k">mean distance from the {T}-step run</span><span className="mono" style={{ color: 'var(--amber)' }}>{fmt(dist, 4)}</span></div>
                  <div><span className="stp-k">network retrained?</span><span className="mono">no</span></div>
                </div>
              </div>
            </div>
            <div className="stp-two" style={{ marginTop: 10 }}>
              <div>
                <span className="stp-k">DDIM η = 0, two different random streams</span>
                <span className="mono">{fmt(etaChecks.eta0, 4)} apart</span>
              </div>
              <div>
                <span className="stp-k">DDIM η = 1, the same two streams</span>
                <span className="mono" style={{ color: 'var(--amber)' }}>{fmt(etaChecks.eta1, 4)} apart</span>
              </div>
            </div>
            <div className="stp-two" style={{ marginTop: 10 }}>
              <div>
                <span className="stp-k">distance by step count: 10 / 20 / 50 / 100</span>
                <span className="mono">{trend.map((r) => fmt(r.d, 3)).join('  /  ')}</span>
              </div>
              <div>
                <span className="stp-k">what it costs</span>
                <span className="mono">NFE 10 → 100, not {T}</span>
              </div>
            </div>
            <p className="stp-say">
              At η = 0 DDIM never reads a random number, so changing the stream changes nothing: the two runs are identical to the last digit. At
              η = 1 the same two streams give two different images. That is what "can be deterministic" means on slide 67, and it is measurable
              rather than asserted. The distance to the {T}-step run is a distance, not a quality score: it says the outputs differ, not that one is
              better.
            </p>
            <Note kind="honest">
              Read the pictures as a measurement of this toy denoiser, not a verdict on DDIM. It was trained on a handful of 16×16 shapes and has
              little capacity to absorb a big jump, so at 10–20 steps it lands on a blurrier version of the sample. The distances above shrink as
              you add steps; on a full-size model the same trade is far gentler, but the shape of it, fewer steps for a slightly different image, is
              exactly this.
            </Note>
          </>
        );
    }
  };

  const summary = BEATS[beat].id === 'fewer' ? `${sel.nfe} steps · seed ${seed}` : `seed ${seed} · ${T} timesteps`;

  return (
    <div className="stepper">
      <div className="stp-bar-top">
        <div className="stp-nav">
          <button className="btn ghost sm" onClick={prev} disabled={beat === 0}>← Back</button>
          <div className="stp-where">
            <span className="mono">step {beat + 1} of {BEATS.length}</span>
            <span className="stp-title">{BEATS[beat].title}</span>
          </div>
          <button className="btn sm" onClick={next} disabled={beat === BEATS.length - 1}>Next →</button>
        </div>
        <div className="stp-dots">
          {BEATS.map((s, i) => (
            <button key={s.id} className={i === beat ? 'on' : ''} onClick={() => setBeat(i)} title={s.title}>{i + 1}</button>
          ))}
        </div>
        <button className="stp-summary" onClick={() => setOpen((o) => !o)}>
          <span className="stp-sum-line mono">{summary}</span>
          <span className="stp-sum-toggle">{open ? 'hide' : 'controls'}</span>
        </button>
      </div>

      <div className="stp-controls" data-open={open ? '1' : '0'}>
        <div className="stp-ctl">
          <span className="stp-lbl">seed</span>
          <input className="stp-seed" type="number" value={seed} onChange={(e) => setSeed(Math.max(0, Math.floor(Number(e.target.value) || 0)))} />
          <button className="btn ghost sm" onClick={() => setSeed((s) => s + 1)}>New seed</button>
        </div>
        <div className="stp-ctl">
          <span className="stp-lbl">schedule</span>
          <span className="mono" style={{ fontSize: 12 }}>{sched.name} · T = {T}</span>
        </div>
      </div>

      <div className="stp-body">{body()}</div>

      <div className="stp-bottom">
        <button className="btn ghost sm" onClick={prev} disabled={beat === 0}>← Back</button>
        <span className="stp-bottom-count">step {beat + 1} / {BEATS.length}</span>
        <button className="btn sm" onClick={next} disabled={beat === BEATS.length - 1}>Next →</button>
      </div>
    </div>
  );

  function img(data: number[], caption: string, scale = 5) {
    return (
      <div className="stp-img">
        <TensorCanvas data={data} w={16} h={16} scale={scale} />
        <div className="stp-cap">{caption}</div>
      </div>
    );
  }
}

function maxDiff(a: ArrayLike<number>, b: ArrayLike<number>) {
  let d = 0;
  for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
  return d;
}
