import React, { useMemo, useState } from 'react';
import { Arabic, Lab, Note, Panel, Pager, Section, Seg, Slider, Stat } from '../components/ui';
import { ImagePicker, TensorCanvas, useImage } from '../components/ImagePicker';
import { Equation } from '../components/Eq';
import { forwardSample, makeSchedule, type ScheduleName } from '../lib/ddpm';
import { RNG } from '../lib/rng';
import { fmt } from '../lib/img';

const SNAPS = [0, 50, 150, 300, 500, 750, 999];

export default function ForwardDiffusion() {
  const { img, loadExample, loadFile, error } = useImage('face', 32);
  const [schedName, setSchedName] = useState<ScheduleName>('linear');
  const [T, setT] = useState(1000);
  const [t, setTStep] = useState(300);
  const [seed, setSeed] = useState(7);
  const [showEps, setShowEps] = useState(false);

  const sched = useMemo(() => makeSchedule(schedName, { T }), [schedName, T]);
  const eps = useMemo(() => new RNG(seed).normal(img.w * img.h), [seed, img.w, img.h]);
  const tt = Math.min(t, T - 1);
  const xt = useMemo(() => forwardSample(img.gray, eps, tt, sched), [img.gray, eps, tt, sched]);

  const ab = sched.alphaBar[tt];
  const sigCoef = sched.sqrtAlphaBar[tt];
  const noiseCoef = sched.sqrtOneMinusAlphaBar[tt];
  const snr = ab / (1 - ab);

  const epsView = useMemo(() => Array.from(eps, (e) => Math.min(1, Math.max(0, 0.5 + e / 6))), [eps]);
  const xtView = useMemo(() => Array.from(xt, (v) => Math.min(1, Math.max(0, v))), [xt]);

  const patch = (arr: ArrayLike<number>) => {
    const rows: number[] = [];
    for (let y = 8; y < 11; y++) for (let x = 8; x < 11; x++) rows.push(arr[y * img.w + x]);
    return rows;
  };

  return (
    <Lab num="04" kicker="Foundations · forward process" title="Forward Diffusion Playground"
      lede="The forward process is one line of algebra: x_t = √ᾱ_t·x₀ + √(1−ᾱ_t)·ε. Everything else in diffusion is an attempt to invert it. Move t and watch the two coefficients trade places.">

      <div className="grid g2">
        <Panel title="Coefficients at this timestep" tag="computed">
          <Equation
            tex={`x_t = \\underbrace{\\sqrt{\\bar\\alpha_t}}_{${fmt(sigCoef)}}\\,x_0 + \\underbrace{\\sqrt{1-\\bar\\alpha_t}}_{${fmt(noiseCoef)}}\\,\\varepsilon`}
            vars={[
              { sym: 'ᾱ_t', name: 'cumulative alpha', desc: 'Product of all α_s up to t: the fraction of the original signal variance that survives.', value: fmt(ab, 4) },
              { sym: '√ᾱ_t', name: 'signal amplitude', desc: 'Amplitude (not variance) of the original image. Squaring it gives the surviving signal variance ᾱ_t.', value: fmt(sigCoef, 4) },
              { sym: '1−ᾱ_t', name: 'noise variance', desc: 'Fraction of total variance now carried by noise. The amplitude is its square root.', value: fmt(1 - ab, 4) },
              { sym: 'ε', name: 'noise sample', desc: 'Independent standard normal noise, same shape as x₀, fixed by the seed.', value: `seed ${seed}` },
              { sym: 't', name: 'timestep', desc: 'Index into the schedule, 0 … T−1. At t=0 the image is untouched.', value: String(tt), control: <Slider label="t" min={0} max={T - 1} value={tt} onChange={setTStep} /> },
            ]}
          />
          <div className="grid g4" style={{ marginTop: 8 }}>
            <Stat label="ᾱ_t (signal var)" value={fmt(ab, 4)} />
            <Stat label="1−ᾱ_t (noise var)" value={fmt(1 - ab, 4)} tone="a" />
            <Stat label="SNR" value={fmt(snr, 3)} tone="c" />
            <Stat label="√(1−ᾱ)/√ᾱ" value={fmt(noiseCoef / Math.max(1e-9, sigCoef), 3)} tone="g" />
          </div>
          <Note>
            ᾱ and 1−ᾱ are <b>variances</b>; √ᾱ and √(1−ᾱ) are <b>amplitudes</b>. It is the amplitudes that multiply the image and the noise,
            so at t where √ᾱ ≈ 0.5 the image is still contributing half its amplitude — not "50% of the pixels are noise".
          </Note>
        </Panel>

        <Panel title="Controls">
          <Seg label="Schedule" value={schedName} onChange={setSchedName}
            options={[{ v: 'linear', l: 'Linear' }, { v: 'cosine', l: 'Cosine' }, { v: 'quadratic', l: 'Quadratic' }, { v: 'scaled_linear', l: 'SD linear' }]} />
          <div style={{ height: 10 }} />
          <Slider label="T (training steps)" min={100} max={1000} step={100} value={T} onChange={(v) => { setT(v); setTStep(Math.min(t, v - 1)); }} />
          <Slider label="t" min={0} max={T - 1} value={tt} onChange={setTStep} />
          <Slider label="noise seed" min={1} max={999} value={seed} onChange={setSeed} />
          <div style={{ height: 8 }} />
          <ImagePicker onExample={loadExample} onFile={loadFile} current={img.label} error={error} size={img.w} />
          <div className="row" style={{ marginTop: 8 }}>
            <button className={`btn sm${showEps ? ' on' : ''}`} onClick={() => setShowEps(!showEps)}>{showEps ? 'Hide ε' : 'Show ε'}</button>
          </div>
        </Panel>
      </div>

      <Section title="x₀ → ε → x_t" tag="real tensors">
        <div className="grid" style={{ gridTemplateColumns: showEps ? 'repeat(3,minmax(0,1fr))' : 'repeat(2,minmax(0,1fr))' }}>
          <Panel title="x₀ (clean)" tag="input"><TensorCanvas data={img.gray} w={img.w} h={img.h} scale={7} /></Panel>
          {showEps && <Panel title="ε (sampled noise)" tag={`N(0,I), seed ${seed}`}><TensorCanvas data={epsView} w={img.w} h={img.h} scale={7} /></Panel>}
          <Panel title={`x_t at t=${tt}`} tag="√ᾱ·x₀ + √(1−ᾱ)·ε"><TensorCanvas data={xtView} w={img.w} h={img.h} scale={7} /></Panel>
        </div>
      </Section>

      <Section title="The trajectory" tag="same noise, every timestep">
        <Panel>
          <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit,minmax(96px,1fr))' }}>
            {SNAPS.filter((s) => s < T).map((s) => {
              const snap = forwardSample(img.gray, eps, s, sched);
              return (
                <div key={s}>
                  <TensorCanvas data={Array.from(snap, (v) => Math.min(1, Math.max(0, v)))} w={img.w} h={img.h} scale={3} />
                  <div className="small mono muted" style={{ marginTop: 4, textAlign: 'center' }}>t={s} · √ᾱ={fmt(sched.sqrtAlphaBar[s], 2)}</div>
                </div>
              );
            })}
          </div>
          <Note kind="honest">
            This is the closed form evaluated at each t with the same ε. Real forward diffusion is a Markov chain, and
            sampling it step by step gives a different trajectory (module 06) — the marginal at each t is identical.
          </Note>
        </Panel>
      </Section>

      <Section title="Verify the equation numerically" tag="3×3 patch">
        <Panel>
          <div className="scroll-x">
            <table>
              <thead><tr><th>#</th><th className="num">x₀</th><th className="num">ε</th><th className="num">√ᾱ·x₀</th><th className="num">√(1−ᾱ)·ε</th><th className="num">sum = x_t</th><th className="num">x_t (computed)</th></tr></thead>
              <tbody>
                {patch(img.gray).slice(0, 6).map((x0, i) => {
                  const e = patch(eps)[i];
                  const xtv = patch(xt)[i];
                  return (
                    <tr key={i}>
                      <td className="mono">{i}</td>
                      <td className="num">{fmt(x0, 3)}</td>
                      <td className="num">{fmt(e, 3)}</td>
                      <td className="num">{fmt(sigCoef * x0, 3)}</td>
                      <td className="num">{fmt(noiseCoef * e, 3)}</td>
                      <td className="num" style={{ color: 'var(--cyan)' }}>{fmt(sigCoef * x0 + noiseCoef * e, 3)}</td>
                      <td className="num" style={{ color: 'var(--green)' }}>{fmt(xtv, 3)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            The last two columns agree to floating-point precision: the picture is that equation, evaluated pixel by pixel.
          </div>
        </Panel>
      </Section>

      <Arabic>
        <b>العملية الأمامية في سطر واحد:</b> x_t = √ᾱ_t·x₀ + √(1−ᾱ_t)·ε.
        مع زيادة t، معامل الصورة √ᾱ بيصغر ومعامل الضوضاء √(1−ᾱ) بيكبر. خد بالك: ᾱ و(1−ᾱ) تباينات،
        لكن اللي بيضرب الصورة والضوضاء هو الجذور (amplitudes). عند t=999 الصورة بتبقى ضوضاء جاوسية تقريبًا.
      </Arabic>

      <Pager prev={{ to: '/labs/gaussian-noise', label: '03 · Gaussian Noise' }} next={{ to: '/labs/noise-schedules', label: '05 · Noise Schedules' }} />
    </Lab>
  );
}
