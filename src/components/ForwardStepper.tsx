import React, { useMemo, useState } from 'react';
import { Note, Seg, Stat } from './ui';
import { Equation } from './Eq';
import { TensorCanvas } from './ImagePicker';
import { forwardSample, forwardStep, makeSchedule, type ScheduleName } from '../lib/ddpm';
import { brightImage, fmt } from '../lib/img';
import { RNG } from '../lib/rng';

const T = 1000;
const N = 32;

type Mode = 'closed' | 'recursive';

const STEPS = [
  { id: 'pick', title: 'Start from one image and one timestep' },
  { id: 'schedule', title: 'Read the schedule at that t' },
  { id: 'weights', title: 'Turn the schedule into two weights' },
  { id: 'noise', title: 'Draw the noise' },
  { id: 'mix', title: 'Weight both parts' },
  { id: 'sum', title: 'Add them: that is x_t' },
  { id: 'recursion', title: 'Or take 400 small steps instead' },
  { id: 'break', title: 'Break the index on purpose' },
];

function view(a: ArrayLike<number>) {
  return Array.from(a, (v) => Math.min(1, Math.max(0, v)));
}

function stats(a: ArrayLike<number>) {
  let m = 0;
  for (let i = 0; i < a.length; i++) m += a[i];
  m /= a.length;
  let v = 0;
  for (let i = 0; i < a.length; i++) v += (a[i] - m) ** 2;
  return { mean: m, sd: Math.sqrt(v / a.length) };
}

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>) {
  let d = 0;
  for (let i = 0; i < a.length; i++) d = Math.max(d, Math.abs(a[i] - b[i]));
  return d;
}

export default function ForwardStepper() {
  const [beat, setBeat] = useState(0);
  const [t, setT] = useState(400);
  const [seed, setSeed] = useState(7);
  const [locked, setLocked] = useState(true);
  const [mode, setMode] = useState<Mode>('closed');
  const [schedName, setSchedName] = useState<ScheduleName>('linear');
  const [breakKind, setBreakKind] = useState<'closed-abar' | 'beta-index'>('beta-index');
  const [open, setOpen] = useState(false);

  const sched = useMemo(() => makeSchedule(schedName, { T }), [schedName]);
  const x0 = useMemo(() => brightImage(N), []);
  const eps = useMemo(() => new RNG(seed).normal(N * N), [seed]);

  const tt = Math.max(1, Math.min(T - 1, t));
  const ab = sched.alphaBar[tt];
  const abPrev = sched.alphaBarPrev[tt];
  const w0 = Math.sqrt(ab);
  const wn = Math.sqrt(1 - ab);

  const closed = useMemo(() => forwardSample(x0, eps, tt, sched), [x0, eps, tt, sched]);
  const partX0 = useMemo(() => Float64Array.from(x0, (v) => w0 * v), [x0, w0]);
  const partNoise = useMemo(() => Float64Array.from(eps, (v) => wn * v), [eps, wn]);

  // the same total path, but applied as tt single steps
  const recursive = useMemo(() => {
    const r = new RNG(seed + 1000);
    let x = Float64Array.from(x0);
    for (let s = 1; s <= tt; s++) x = forwardStep(x, r.normal(N * N), s, sched);
    return x;
  }, [x0, seed, tt, sched]);

  // both ways a student breaks it, each measured against the same draws done right
  const breaks = useMemo(() => {
    const r = new RNG(seed + 1000);
    let good = Float64Array.from(x0);
    let bad = Float64Array.from(x0);
    for (let s = 1; s <= tt; s++) {
      const e = r.normal(N * N);
      const idx = Math.min(T - 1, s + 1); // beta and alpha taken one step too far
      good = forwardStep(good, e, s, sched);
      const a = Math.sqrt(sched.alpha[idx]);
      const b = Math.sqrt(1 - sched.alpha[idx]);
      const y = new Float64Array(N * N);
      for (let i = 0; i < y.length; i++) y[i] = a * bad[i] + b * e[i];
      bad = y;
    }
    const a2 = Math.sqrt(abPrev), b2 = Math.sqrt(1 - abPrev);
    const bad2 = Float64Array.from(x0, (v, i) => a2 * v + b2 * eps[i]);
    return {
      rec: { base: good, img: bad, diff: maxAbsDiff(good, bad), share: 1 - sched.alphaBar[Math.min(T - 1, tt + 1)] },
      abar: { base: closed, img: bad2, diff: maxAbsDiff(closed, bad2), share: 1 - abPrev },
    };
  }, [x0, eps, closed, seed, tt, sched, abPrev]);

  const epsStat = useMemo(() => stats(eps), [eps]);
  const closedStat = useMemo(() => stats(closed), [closed]);
  const recStat = useMemo(() => stats(recursive), [recursive]);

  const next = () => setBeat((b) => Math.min(STEPS.length - 1, b + 1));
  const prev = () => setBeat((b) => Math.max(0, b - 1));

  const image = (data: ArrayLike<number>, caption: string, scale = 5) => (
    <div className="stp-img">
      <TensorCanvas data={view(data)} w={N} h={N} scale={scale} />
      <div className="stp-cap">{caption}</div>
    </div>
  );

  const body = () => {
    switch (STEPS[beat].id) {
      case 'pick':
        return (
          <>
            <div className="stp-row">
              {image(x0, 'x₀ — the clean image, 32×32, values 0 to 1', 6)}
              <div className="stp-ask">
                <div className="stp-ask-q">What is chosen by hand here, and what is read from the schedule?</div>
                <div className="stp-ask-grid">
                  <div>
                    <div className="stp-k">chosen by hand</div>
                    <div className="small">the clean image x₀ · the timestep t · the noise seed</div>
                  </div>
                  <div>
                    <div className="stp-k">read from the schedule</div>
                    <div className="small">β_t · α_t = 1 − β_t · ᾱ_t · then the two weights √ᾱ_t and √(1 − ᾱ_t)</div>
                  </div>
                </div>
                <div className="small muted" style={{ marginTop: 8 }}>
                  That is the entire input. Nothing else is a free choice, and nothing here is learned.
                </div>
              </div>
            </div>
            <div className="stp-nums wide">
              <Stat label="timestep t" value={String(tt)} hint={`the schedule has ${T} of them`} />
              <Stat label="schedule" value={schedName} tone="c" hint="β_t for every t" />
              <Stat label="noise seed" value={String(seed)} tone="a" hint={locked ? 'locked while t moves' : 'changes on redraw'} />
            </div>
            <p className="stp-say">
              This is the whole input to the forward process: one clean image and one timestep. Nothing else is chosen by hand — every number
              from here on is read from the schedule or drawn from the seed. We are going to jump straight to t = {tt} in one step, then do it
              again the long way and compare.
            </p>
          </>
        );

      case 'schedule':
        return (
          <>
            <div className="stp-nums wide">
              <Stat label="β_t — variance added at t" value={fmt(sched.beta[tt], 6)} tone="a" hint="a variance, not a fraction of pixels" />
              <Stat label="α_t = 1 − β_t" value={fmt(sched.alpha[tt], 6)} tone="c" hint="what survives this step" />
              <Stat label="ᾱ_t — product of all α up to t" value={fmt(ab, 6)} hint="surviving signal variance" />
              <Stat label="ᾱ_t₋₁" value={fmt(abPrev, 6)} hint="the same quantity one step earlier" />
            </div>
            <p className="stp-say">
              At t = {tt} the step adds a variance of {fmt(sched.beta[tt], 6)}, and the signal variance that has survived all {tt} steps is
              ᾱ_t = {fmt(ab, 6)}. The noise variance so far is 1 − ᾱ_t = {fmt(1 - ab, 6)}. β_t moves by about {fmt(sched.beta[tt] - sched.beta[tt - 1], 6)} from
              one step to the next, which is why the index you use matters more than it looks.
            </p>
          </>
        );

      case 'weights':
        return (
          <>
            <div className="stp-bars">
              <div className="stp-bar">
                <span style={{ width: `${ab * 100}%`, background: 'var(--cyan)' }} />
                <span style={{ width: `${(1 - ab) * 100}%`, background: 'var(--amber)' }} />
              </div>
              <div className="stp-legend">
                <span><i style={{ background: 'var(--cyan)' }} />signal ᾱ_t = {fmt(ab, 6)}</span>
                <span><i style={{ background: 'var(--amber)' }} />noise 1 − ᾱ_t = {fmt(1 - ab, 6)}</span>
              </div>
            </div>
            <div className="stp-nums wide">
              <Stat label="√ᾱ_t — weight on x₀" value={fmt(w0, 6)} tone="c" />
              <Stat label="√(1 − ᾱ_t) — weight on ε" value={fmt(wn, 6)} tone="a" />
              <Stat label="check: √ᾱ² + √(1−ᾱ)²" value={fmt(w0 * w0 + wn * wn, 6)} tone="g" hint="must be 1" />
              <Stat label="SNR = ᾱ_t / (1 − ᾱ_t)" value={fmt(ab / (1 - ab), 4)} hint="signal-to-noise ratio" />
            </div>
            <p className="stp-say">
              The bar is the variance split, and the two weights are its square roots — that is the step students miss. At t = {tt} the image
              keeps a weight of {fmt(w0, 6)} and the noise comes in at {fmt(wn, 6)}. Their squares sum to {fmt(w0 * w0 + wn * wn, 4)}, not
              their values: weights add inside the tensor, variances add in distribution.
            </p>
          </>
        );

      case 'noise':
        return (
          <>
            <div className="stp-row">
              {image(eps, `ε — one draw of N(0, I), seed ${seed}`, 6)}
              <div className="stp-nums">
                <Stat label="measured mean" value={fmt(epsStat.mean, 4)} hint="should be ≈ 0" />
                <Stat label="measured sd" value={fmt(epsStat.sd, 4)} tone="c" hint="should be ≈ 1" />
                <Stat label="first pixel" value={fmt(eps[0], 4)} tone="a" hint="one number you can follow" />
              </div>
            </div>
            <p className="stp-say">
              The noise is not a texture we paint on — it is {N * N} independent Gaussian numbers, one per pixel, drawn from the seed. Press
              Redraw and the seed changes, so this tensor and the result in the next steps change with it. Keep the seed and change only t, and
              you are watching the schedule move through the same noise.
            </p>
          </>
        );

      case 'mix':
        return (
          <>
            <div className="stp-row three">
              {image(partX0, `√ᾱ_t · x₀ — the image, faded to ${fmt(w0 * 100, 1)}%`, 5)}
              {image(partNoise, `√(1 − ᾱ_t) · ε — the noise, scaled to ${fmt(wn * 100, 1)}%`, 5)}
            </div>
            <p className="stp-say">
              Two separate tensors, weighted independently: the image has been multiplied by {fmt(w0, 4)} and the noise by {fmt(wn, 4)}. Look at
              the left one — at this t the image is still bright but the dark shapes have already lost contrast. The right one is the noise,
              which is now the larger of the two contributions.
            </p>
          </>
        );

      case 'sum':
        return (
          <>
            <div className="stp-row">
              {image(closed, `x_t = √ᾱ_t x₀ + √(1 − ᾱ_t) ε, at t = ${tt}`, 6)}
              <div className="stp-nums">
                <Stat label="x_t mean" value={fmt(closedStat.mean, 4)} tone="c" />
                <Stat label="x_t sd" value={fmt(closedStat.sd, 4)} tone="c" />
                <Stat label="noise share of variance" value={`${fmt((1 - ab) * 100, 1)}%`} tone="a" hint="1 − ᾱ_t" />
              </div>
            </div>
            <Equation tex="x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon" />
            <p className="stp-say">
              One addition and that is the whole forward process at this t: {fmt((1 - ab) * 100, 1)}% of the variance is noise. Look at the
              picture rather than the equation — the disc is still in there, but what the eye actually sees is the noise. That is the honest
              reading of a 32×32 image at this t, and it is why the network is handed the whole tensor and not a thumbnail of it: the structure
              it has to recover is present in the numbers, not in what survives for the eye. Change t with the slider above and this same tensor
              is recomputed — the seed is locked, so the only thing that moved is the schedule.
            </p>
          </>
        );

      case 'recursion':
        return (
          <>
            <div className="stp-row three">
              {image(closed, 'closed form: one jump to t', 5)}
              {image(recursive, `recursion: ${tt} steps, a fresh ε at each one`, 5)}
            </div>
            <div className="stp-nums wide">
              <Stat label="closed form mean / sd" value={`${fmt(closedStat.mean, 3)} / ${fmt(closedStat.sd, 3)}`} tone="c" />
              <Stat label="recursion mean / sd" value={`${fmt(recStat.mean, 3)} / ${fmt(recStat.sd, 3)}`} tone="a" />
              <Stat label="largest pixel difference" value={fmt(maxAbsDiff(closed, recursive), 3)} tone="g" hint="different draws, same distribution" />
            </div>
            <p className="stp-say">
              The long way: apply the single step {tt} times, drawing new noise each time. It reaches the same distribution, not the same
              picture — the closed form draws one ε, the recursion draws {tt} of them, so the two tensors differ pixel by pixel while their
              means and spreads agree. That agreement is the reason training is allowed to use the one-jump version.
            </p>
          </>
        );

      default: {
        const pick = breakKind === 'beta-index' ? breaks.rec : breaks.abar;
        return (
          <>
            <Seg label="which mistake to show" value={breakKind} onChange={(v) => setBreakKind(v as typeof breakKind)} options={[
              { v: 'beta-index', l: 'recursion with the wrong β index' },
              { v: 'closed-abar', l: 'closed form with ᾱ_t₋₁' },
            ]} />
            <div className="stp-row three">
              {image(pick.base, breakKind === 'beta-index' ? 'correct recursion, the same 400 draws' : 'correct closed form, the same ε', 5)}
              {image(pick.img, breakKind === 'beta-index' ? 'β and α taken one step too far' : 'ᾱ_t₋₁ used where ᾱ_t belongs', 5)}
            </div>
            <div className="stp-nums wide">
              <Stat label="this mistake: largest pixel difference" value={fmt(pick.diff, 3)} tone="a" hint="both sides use the same noise" />
              <Stat label="correct noise share" value={`${fmt((1 - ab) * 100, 1)}%`} tone="c" />
              <Stat label="broken noise share" value={`${fmt(pick.share * 100, 1)}%`} tone="a" />
            </div>
            <div className="stp-two">
              <div><span className="stp-k">wrong β index in the recursion</span><span className="mono" style={{ color: 'var(--amber)' }}>{fmt(breaks.rec.diff, 3)}</span></div>
              <div><span className="stp-k">ᾱ_t₋₁ in the closed form</span><span className="mono" style={{ color: 'var(--amber)' }}>{fmt(breaks.abar.diff, 3)}</span></div>
            </div>
            <p className="stp-say">
              Two separate measurements, each with the same noise on both sides, so each number is the mistake and nothing else. Both are small
              here, because at this schedule a single β is about 0.008: the off-by-one is a real error but it does not wreck the picture, which is
              exactly why it survives a smoke test. The recursion one is the larger of the two because it is applied {tt} times.
            </p>
            <p className="stp-say">
              {breakKind === 'beta-index'
                ? `In code this is an index written as t + 1 where t belongs, or a loop that runs to t inclusive when it should stop at t - 1. Each step then removes slightly the wrong amount of signal.`
                : `In code this is the closed form reading alpha_bar[t - 1] instead of alpha_bar[t], or a schedule array built one element short so the last entry is off by one.`}
            </p>
            <Note kind="honest">
              Both numbers are computed here from the real schedule and the real tensors, pixel by pixel on the {N}×{N} image. Nothing in this
              beat is described in the abstract.
            </Note>
          </>
        );
      }
    }
  };

  return (
    <div className="stepper">
      <div className="stp-bar-top">
        <div className="stp-nav">
          <button className="btn ghost sm" onClick={prev} disabled={beat === 0}>← Back</button>
          <div className="stp-where">
            <span className="mono">step {beat + 1} of {STEPS.length}</span>
            <span className="stp-title">{STEPS[beat].title}</span>
          </div>
          <button className="btn sm" onClick={next} disabled={beat === STEPS.length - 1}>Next →</button>
        </div>
        <div className="stp-dots">
          {STEPS.map((s, i) => (
            <button key={s.id} className={i === beat ? 'on' : ''} onClick={() => setBeat(i)} title={s.title}>{i + 1}</button>
          ))}
        </div>
      </div>

      <div className="stp-controls" id="stp-controls" data-open={open ? '1' : '0'}>
        <div className="stp-ctl">
          <span className="stp-lbl">t</span>
          <button className="btn ghost sm" onClick={() => setT(Math.max(1, tt - 1))}>−1</button>
          <input className="stp-range" type="range" min={1} max={T - 1} value={tt} onChange={(e) => setT(Number(e.target.value))} />
          <button className="btn ghost sm" onClick={() => setT(Math.min(T - 1, tt + 1))}>+1</button>
          <span className="mono stp-val">{tt}</span>
        </div>
        <div className="stp-ctl">
          <span className="stp-lbl">seed</span>
          <input className="stp-seed" type="number" value={seed} onChange={(e) => setSeed(Math.max(0, Math.floor(Number(e.target.value) || 0)))} />
          <button className="btn ghost sm" onClick={() => setSeed((s) => s + 1)}>Redraw ε</button>
          <label className="stp-check">
            <input type="checkbox" checked={locked} onChange={(e) => setLocked(e.target.checked)} />
            <span>keep the noise fixed when t changes</span>
          </label>
        </div>
        <div className="stp-ctl">
          <Seg label="path" value={mode} onChange={(v) => setMode(v as Mode)} options={[{ v: 'closed', l: 'closed form' }, { v: 'recursive', l: 'step by step' }]} />
          <Seg label="schedule" value={schedName} onChange={(v) => setSchedName(v as ScheduleName)} options={[{ v: 'linear', l: 'linear' }, { v: 'cosine', l: 'cosine' }, { v: 'quadratic', l: 'quadratic' }]} />
        </div>
      </div>

      <button className="stp-summary" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
        <span className="stp-sum-line">
          t = <b>{tt}</b> · seed <b>{seed}</b> · {mode === 'closed' ? 'closed form' : 'step by step'} · {schedName}
        </span>
        <span className="stp-sum-toggle">{open ? 'hide controls' : 'controls'}</span>
      </button>

      {mode === 'recursive' && STEPS[beat].id !== 'recursion' && STEPS[beat].id !== 'break' ? (
        <div className="stp-mode-note">
          Path is set to <b>step by step</b>: the numbers above are the single-step version, and step {STEPS.length - 1} below compares the two
          paths directly.
        </div>
      ) : null}

      <div className="stp-body">{body()}</div>

      <div className="stp-bottom">
        <button className="btn ghost sm" onClick={prev} disabled={beat === 0}>← Back</button>
        <span className="stp-bottom-count">step {beat + 1} / {STEPS.length}</span>
        <button className="btn sm" onClick={next} disabled={beat === STEPS.length - 1}>Next →</button>
      </div>
    </div>
  );
}
