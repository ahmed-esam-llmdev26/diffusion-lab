import React, { useMemo, useState } from 'react';
import { Arabic, Lab, Note, Panel, Pager, Section, Seg, Slider, Stat, useAnimationLoop } from '../components/ui';
import { ImagePicker, TensorCanvas, useImage } from '../components/ImagePicker';
import { Equation } from '../components/Eq';
import { forwardSample, makeSchedule, type ScheduleName } from '../lib/ddpm';
import { RNG } from '../lib/rng';
import { fmt } from '../lib/img';

/** 21 stops from clean to pure noise: one press of Step moves exactly one stop. */
const GRID = [0, 25, 50, 75, 100, 125, 150, 175, 200, 250, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800, 850, 900, 950, 999];

export default function ForwardDiffusion() {
  const { img, loadExample, loadFile, error } = useImage('face', 32);
  const [schedName, setSchedName] = useState<ScheduleName>('linear');
  const [T, setT] = useState(1000);
  const [stop, setStop] = useState(4);
  const [seed, setSeed] = useState(7);
  const [playing, setPlaying] = useState(false);
  const [showExtras, setShowExtras] = useState(false);

  const sched = useMemo(() => makeSchedule(schedName, { T }), [schedName, T]);
  const eps = useMemo(() => new RNG(seed).normal(img.w * img.h), [seed, img.w, img.h]);
  const t = Math.min(T - 1, GRID[Math.min(stop, GRID.length - 1)]);
  const xt = useMemo(() => forwardSample(img.gray, eps, t, sched), [img.gray, eps, t, sched]);

  const ab = sched.alphaBar[t];
  const sigCoef = sched.sqrtAlphaBar[t];
  const noiseCoef = sched.sqrtOneMinusAlphaBar[t];
  const signalShare = Math.round(ab * 100);

  useAnimationLoop(playing, () => {
    setStop((s) => {
      if (s >= GRID.length - 1) { setPlaying(false); return s; }
      return s + 1;
    });
  }, 1.4);

  const view = (a: ArrayLike<number>) => Array.from(a, (v) => Math.min(1, Math.max(0, v)));
  const bigScale = 9;

  return (
    <Lab num="04" kicker="Foundations · forward process" title="Forward Diffusion Playground"
      lede="Run the corruption yourself, one stop at a time. The original stays on the left, what the image has become is on the right, and every press of Step tells you exactly what changed.">

      <Panel title="Demonstration" tag={`stop ${stop + 1} of ${GRID.length}`}>
        <div className="row" style={{ gap: 8, marginBottom: 10 }}>
          <button className="btn primary" onClick={() => { if (stop >= GRID.length - 1) setStop(0); setPlaying(!playing); }}>
            {playing ? '❚❚ Pause' : '▶ Play'}
          </button>
          <button className="btn" onClick={() => { setPlaying(false); setStop(Math.max(0, stop - 1)); }}>⏮ Back</button>
          <button className="btn" onClick={() => { setPlaying(false); setStop(Math.min(GRID.length - 1, stop + 1)); }}>⏭ Step</button>
          <button className="btn" onClick={() => { setPlaying(false); setStop(0); }}>↺ Reset</button>
          <span className="spacer" />
          <button className="btn ghost" onClick={() => setShowExtras(!showExtras)}>{showExtras ? 'Hide details' : 'Details & controls'}</button>
        </div>

        <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit,minmax(260px,1fr))', gap: 14, alignItems: 'start' }}>
          <div>
            <div className="tag">original · x₀</div>
            <TensorCanvas data={img.gray} w={img.w} h={img.h} scale={bigScale} />
            <div className="small muted" style={{ marginTop: 4 }}>t = 0 · untouched image</div>
          </div>
          <div>
            <div className="tag">now · x_t at t = {t}</div>
            <TensorCanvas data={view(xt)} w={img.w} h={img.h} scale={bigScale} />
            <div className="small muted" style={{ marginTop: 4 }}>{t === 0 ? 'identical to the original' : t >= 950 ? 'almost pure noise' : 'part image, part noise'}</div>
          </div>
        </div>

        <div style={{ marginTop: 14 }}>
          <Slider label={`timestep t = ${t}`} min={0} max={GRID.length - 1} value={stop} onChange={(v) => { setPlaying(false); setStop(Math.round(v)); }} format={() => `stop ${stop + 1}`} />
        </div>

        <div className="note" style={{ marginTop: 12, fontSize: 14.5 }}>
          <b>What changed:</b> at t = {t}, the image is multiplied by <span className="mono">{fmt(sigCoef, 3)}</span> and fresh noise of amplitude{' '}
          <span className="mono">{fmt(noiseCoef, 3)}</span> is added. About <span className="mono">{signalShare}%</span> of the original variance survives,
          so the picture is {signalShare > 60 ? 'still clearly visible' : signalShare > 20 ? 'getting hard to recognise' : signalShare > 5 ? 'barely visible' : 'gone'}.
        </div>

        <div className="row" style={{ marginTop: 10, gap: 6 }}>
          <span className="small muted">jump to:</span>
          {[0, 250, 500, 750, 999].map((target) => {
            const idx = GRID.reduce((best, v, i) => (Math.abs(v - target) < Math.abs(GRID[best] - target) ? i : best), 0);
            return <button key={target} className="btn sm" onClick={() => { setPlaying(false); setStop(idx); }}>t = {GRID[idx]}</button>;
          })}
        </div>
      </Panel>

      {showExtras && (
        <Section title="Details and controls" tag="optional">
          <div className="grid g2">
            <Panel title="Schedule and noise">
              <Seg label="noise schedule" value={schedName} onChange={setSchedName}
                options={[{ v: 'linear', l: 'Linear' }, { v: 'cosine', l: 'Cosine' }, { v: 'quadratic', l: 'Quadratic' }, { v: 'scaled_linear', l: 'SD linear' }]} />
              <div style={{ height: 10 }} />
              <Slider label="T (training steps)" min={100} max={1000} step={100} value={T} onChange={(v) => { setT(v); setStop(0); }} />
              <Slider label="noise seed" min={1} max={999} value={seed} onChange={setSeed} />
              <div style={{ height: 8 }} />
              <ImagePicker onExample={loadExample} onFile={loadFile} current={img.label} error={error} size={img.w} />
            </Panel>
            <Panel title="The numbers at this stop" tag="computed">
              <div className="grid g2">
                <Stat label="ᾱ_t (signal variance)" value={fmt(ab, 4)} />
                <Stat label="1−ᾱ_t (noise variance)" value={fmt(1 - ab, 4)} tone="a" />
                <Stat label="signal amplitude √ᾱ_t" value={fmt(sigCoef, 4)} tone="c" />
                <Stat label="noise amplitude √(1−ᾱ_t)" value={fmt(noiseCoef, 4)} tone="g" />
              </div>
              <Note>
                ᾱ and 1−ᾱ are variances; √ᾱ and √(1−ᾱ) are amplitudes. The amplitudes are what multiply the tensors, so a signal amplitude of 0.5 does
                not mean “half the pixels are noise”.
              </Note>
            </Panel>
          </div>
        </Section>
      )}

      <Section title="The equation being applied" tag="click a symbol">
        <Panel>
          <Equation
            tex={`x_t = \\sqrt{\\bar\\alpha_t}\\,x_0 + \\sqrt{1-\\bar\\alpha_t}\\,\\varepsilon`}
            vars={[
              { sym: 'x_t', name: 'current image', desc: 'What you see on the right. At t = 0 it equals x₀ exactly.', value: `t = ${t}` },
              { sym: 'ᾱ_t', name: 'cumulative alpha', desc: 'Product of all α_s up to t: the fraction of signal variance that survives.', value: fmt(ab, 4) },
              { sym: 'ε', name: 'noise sample', desc: 'Independent standard normal noise, fixed by the seed. The same seed reproduces the same picture.', value: `seed ${seed}` },
              { sym: 't', name: 'timestep', desc: 'Index into the schedule. Step moves it one stop; the slider jumps anywhere.', value: String(t) },
            ]}
          />
        </Panel>
      </Section>

      <Section title="The whole trajectory" tag="same noise at every stop">
        <Panel>
          <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit,minmax(96px,1fr))' }}>
            {GRID.filter((_, i) => i % 3 === 0 || i === GRID.length - 1).map((s) => {
              const snap = forwardSample(img.gray, eps, Math.min(T - 1, s), sched);
              return (
                <div key={s}>
                  <TensorCanvas data={Array.from(snap, (v) => Math.min(1, Math.max(0, v)))} w={img.w} h={img.h} scale={3} />
                  <div className="small mono muted" style={{ marginTop: 4, textAlign: 'center' }}>t={s}</div>
                </div>
              );
            })}
          </div>
        </Panel>
      </Section>

      <Section title="Verify the equation on real pixels" tag="3×3 patch">
        <Panel>
          <div className="scroll-x">
            <table>
              <thead><tr><th>#</th><th className="num">x₀</th><th className="num">ε</th><th className="num">√ᾱ·x₀</th><th className="num">√(1−ᾱ)·ε</th><th className="num">sum</th><th className="num">x_t (computed)</th></tr></thead>
              <tbody>
                {Array.from({ length: 6 }, (_, i) => {
                  const y = 8 + Math.floor(i / 3), x = 8 + (i % 3);
                  const idx = y * img.w + x;
                  return (
                    <tr key={i}>
                      <td className="mono">{i}</td>
                      <td className="num">{fmt(img.gray[idx], 3)}</td>
                      <td className="num">{fmt(eps[idx], 3)}</td>
                      <td className="num">{fmt(sigCoef * img.gray[idx], 3)}</td>
                      <td className="num">{fmt(noiseCoef * eps[idx], 3)}</td>
                      <td className="num" style={{ color: 'var(--cyan)' }}>{fmt(sigCoef * img.gray[idx] + noiseCoef * eps[idx], 3)}</td>
                      <td className="num" style={{ color: 'var(--green)' }}>{fmt(xt[idx], 3)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>The last two columns agree to floating-point precision: the picture is that equation, applied pixel by pixel.</div>
        </Panel>
      </Section>

      <Arabic>
        <b>العملية الأمامية خطوة بخطوة:</b> اضغط ▶ Play أو ⏭ Step، وشوف الصورة الأصلية على الشمال والنسخة الحالية على اليمين.
        كل خطوة بتقولك بالضبط إيه اللي اتغير: معامل الصورة √ᾱ ومعامل الضوضاء √(1−ᾱ)، ونسبة الإشارة الباقية.
        جرّب تقف عند t = 500 وتشوف الصورة لسه باينة ولا لأ.
      </Arabic>

      <Pager prev={{ to: '/labs/gaussian-noise', label: '03 · Gaussian Noise' }} next={{ to: '/labs/noise-schedules', label: '05 · Schedules' }} />
    </Lab>
  );
}
