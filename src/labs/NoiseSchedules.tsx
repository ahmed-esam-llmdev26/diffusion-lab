import React, { useMemo, useState } from 'react';
import { Arabic, Lab, Note, Panel, Pager, Section, Slider, Stat } from '../components/ui';
import { LineChart } from '../components/Plot';
import { makeSchedule, type ScheduleName } from '../lib/ddpm';
import { fmt } from '../lib/img';

const COLORS: Record<ScheduleName, string> = {
  linear: 'var(--violet)', cosine: 'var(--cyan)', quadratic: 'var(--amber)', scaled_linear: 'var(--green)',
};
const NAMES: Record<ScheduleName, string> = {
  linear: 'Linear (DDPM)', cosine: 'Cosine (iDDPM)', quadratic: 'Quadratic', scaled_linear: 'Scaled-linear (SD)',
};

export default function NoiseSchedules() {
  const [T, setT] = useState(1000);
  const [show, setShow] = useState<Record<ScheduleName, boolean>>({ linear: true, cosine: true, quadratic: true, scaled_linear: true });

  const scheds = useMemo(() => (Object.keys(COLORS) as ScheduleName[]).map((k) => ({ key: k, s: makeSchedule(k, { T }) })), [T]);
  const active = scheds.filter((x) => show[x.key]);

  const betaSeries = active.map(({ key, s }) => ({
    name: NAMES[key], color: COLORS[key],
    points: Array.from({ length: 120 }, (_, i) => {
      const t = Math.round((i / 119) * (T - 1));
      return [t, s.beta[t] * 1e4] as [number, number];
    }),
  }));

  const marks = [0, Math.round(T * 0.25), Math.round(T * 0.5), Math.round(T * 0.75), T - 1];

  return (
    <Lab num="05" kicker="Foundations · schedule" title="Noise Schedule Explorer"
      lede="The schedule is a choice of β_t for t = 0 … T−1. It decides how fast the image dissolves. Four common choices, plotted from the same code that drives every other lab.">

      <div className="grid g2">
        <Panel title="β_t · per-step noise variance" tag="×10⁻⁴">
          <LineChart series={betaSeries} xLabel="timestep t" yLabel="β_t ×10⁻⁴" height={210} />
          <div className="small muted">Each step adds noise with variance β_t. Linear and cosine schedules differ by an order of magnitude at the ends.</div>
        </Panel>
        <Panel title="ᾱ_t · surviving signal variance" tag="monotone ↓">
          <LineChart series={active.map(({ key, s }) => ({
            name: NAMES[key], color: COLORS[key],
            points: Array.from({ length: 200 }, (_, i) => {
              const t = Math.round((i / 199) * (T - 1));
              return [t, s.alphaBar[t]] as [number, number];
            }),
          }))} xLabel="timestep t" yLabel="ᾱ_t" height={190} />
          <div className="small muted">ᾱ_t is a product of α_s = 1 − β_s, so it is non-increasing by construction. Every schedule here ends near zero but not exactly at zero.</div>
        </Panel>
      </div>

      <Section title="Amplitudes, not variances" tag="the usual confusion">
        <div className="grid g2">
          <Panel title="√ᾱ_t and √(1−ᾱ_t)" tag="what multiplies the tensors">
            <LineChart series={active.flatMap(({ key, s }) => [
              {
                name: `${NAMES[key]} √ᾱ`, color: COLORS[key],
                points: Array.from({ length: 150 }, (_, i) => { const t = Math.round((i / 149) * (T - 1)); return [t, s.sqrtAlphaBar[t]] as [number, number]; }),
              },
              {
                name: `${NAMES[key]} √(1−ᾱ)`, color: COLORS[key], dash: '5 4',
                points: Array.from({ length: 150 }, (_, i) => { const t = Math.round((i / 149) * (T - 1)); return [t, s.sqrtOneMinusAlphaBar[t]] as [number, number]; }),
              },
            ])} xLabel="timestep t" height={230} />
            <div className="small muted">Solid: signal amplitude. Dashed: noise amplitude. They cross where the SNR is 0 dB.</div>
          </Panel>
          <Panel title="Signal-to-noise ratio" tag="log scale">
            <LineChart series={active.map(({ key, s }) => ({
              name: NAMES[key], color: COLORS[key],
              points: Array.from({ length: 200 }, (_, i) => {
                const t = Math.round((i / 199) * (T - 1));
                return [t, s.logSnr[t] / Math.LN10] as [number, number];
              }),
            }))} xLabel="timestep t" yLabel="log₁₀ SNR" height={230} />
            <div className="small muted">SNR = ᾱ_t / (1 − ᾱ_t). Cosine crosses 0 dB around t ≈ {Math.round(T * 0.5)}; linear crosses earlier.</div>
          </Panel>
        </div>
        <Note kind="warn">
          A common mistake is to describe √(1−ᾱ_t) as "the percentage of noisy pixels". It is an amplitude coefficient applied to every pixel at once.
          At t = T−1 a linear schedule leaves √ᾱ ≈ 0.006, so a faint trace of the image survives — which is exactly why
          some implementations add a zero-terminal-SNR schedule or predict v instead of ε.
        </Note>
      </Section>

      <Section title="Numbers at a glance" tag="T = 1000">
        <Panel>
          <div className="scroll-x">
            <table>
              <thead>
                <tr><th>schedule</th><th className="num">β₀</th><th className="num">β₉₉₉</th><th className="num">ᾱ₂₅₀</th><th className="num">ᾱ₅₀₀</th><th className="num">ᾱ₇₅₀</th><th className="num">ᾱ₉₉₉</th><th className="num">β̃₅₀₀</th></tr>
              </thead>
              <tbody>
                {scheds.map(({ key, s }) => (
                  <tr key={key}>
                    <td><span style={{ color: COLORS[key] }}>■</span> {NAMES[key]}</td>
                    <td className="num">{s.beta[0].toExponential(2)}</td>
                    <td className="num">{s.beta[T - 1].toExponential(2)}</td>
                    <td className="num">{fmt(s.alphaBar[Math.floor(T * 0.25)], 3)}</td>
                    <td className="num">{fmt(s.alphaBar[Math.floor(T * 0.5)], 3)}</td>
                    <td className="num">{fmt(s.alphaBar[Math.floor(T * 0.75)], 3)}</td>
                    <td className="num">{fmt(s.alphaBar[T - 1], 5)}</td>
                    <td className="num">{s.posteriorVar[Math.floor(T * 0.5)].toExponential(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      </Section>

      <Section title="Controls" tag="recompute everything">
        <Panel>
          <Slider label="T" min={100} max={2000} step={100} value={T} onChange={setT} />
          <div className="row" style={{ marginTop: 10 }}>
            {(Object.keys(COLORS) as ScheduleName[]).map((k) => (
              <button key={k} className={`btn sm${show[k] ? ' on' : ''}`} onClick={() => setShow({ ...show, [k]: !show[k] })}>
                <span style={{ color: COLORS[k] }}>■</span> {NAMES[k]}
              </button>
            ))}
          </div>
          <div className="grid g4" style={{ marginTop: 12 }}>
            {marks.slice(0, 4).map((t) => (
              <Stat key={t} label={`cosine √ᾱ at t=${t}`} value={fmt(makeSchedule('cosine', { T }).sqrtAlphaBar[t], 3)} tone="c" />
            ))}
          </div>
        </Panel>
      </Section>

      <Arabic>
        <b>جدول الضوضاء (schedule)</b> هو اختيار β_t لكل خطوة. الـlinear بيوصل لضوضاء كاملة بسرعة،
        والـcosine بيحافظ على الإشارة أطول في البداية ويدمّرها أسرع في الآخر. الـscaled_linear هو اللي Stable Diffusion بتستخدمه.
        المهم: ᾱ تباين، والجذر بتاعه هو المعامل اللي بيضرب الصورة. ومفيش schedule بيوصل لصفر تباين إشارة بالظبط،
        وده سبب مشاكل في آخر خطوات التوليد.
      </Arabic>

      <Pager prev={{ to: '/labs/forward-diffusion', label: '04 · Forward Diffusion' }} next={{ to: '/labs/markov-chain', label: '06 · Markov Chain' }} />
    </Lab>
  );
}
