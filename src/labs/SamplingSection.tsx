import React, { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { Arabic, Lab, Note, Panel, Pager, Section, Stat } from '../components/ui';
import { TensorCanvas } from '../components/ImagePicker';
import { Quiz, type Question } from '../components/Quiz';
import SamplingStepper from '../components/SamplingStepper';
import { ensureToy, type Toy } from '../lib/toy';
import { meanAbsDiff, runDDIM, runDDPM, view } from '../lib/sampling';
import { fmt } from '../lib/img';

const CHECK: Question[] = [
  {
    q: 'Where does a generation run start?',
    options: ['From a dataset image plus noise', 'From a tensor of pure Gaussian noise', 'From a compressed latent of the prompt', 'From the mean image of the dataset'],
    answer: 1,
    explain: 'x_T ~ N(0, I). No dataset image is used; the seed fixes that tensor and nothing else does.',
  },
  {
    q: 'In one reverse step, what does the network hand back?',
    options: ['The next image x_{t−1}', 'Its estimate of the noise inside x_t', 'A new noise schedule', 'The final image x₀'],
    answer: 1,
    explain: 'The model predicts ε (or x̂₀, or v, depending on parameterisation). Moving the sample is the sampler\'s job.',
  },
  {
    q: 'Which part decides how to move the sample from t to t−1?',
    options: ['The U-Net weights', 'The sampler, using the schedule numbers', 'The text encoder', 'The VAE decoder'],
    answer: 1,
    explain: 'The model says what to remove; the sampler says how to step. Libraries often call the sampler a "scheduler", which is where the confusion starts.',
  },
  {
    q: 'DDIM at η = 0, same starting noise: you change the random stream used for z. What happens to the output?',
    options: ['It changes completely', 'It changes slightly', 'Nothing: at η = 0 no z is ever drawn', 'It becomes an image from a different model'],
    answer: 2,
    explain: 'At η = 0 the update is deterministic. The measured difference in the beat above is 0.0000.',
  },
  {
    q: 'Why is diffusion generation called expensive compared with a GAN-style generator?',
    options: ['The network is bigger', 'It needs one network evaluation per sampling step, so NFE scales with the number of steps', 'It runs on the CPU', 'It stores every intermediate image'],
    answer: 1,
    explain: 'One pass versus many passes. That is why cutting steps (DDIM, DPM-Solver) is the practical lever.',
  },
];

function StepsExperiment() {
  const [toy, setToy] = useState<Toy | null>(null);
  useEffect(() => {
    let alive = true;
    ensureToy().then((t) => alive && setToy(t));
    return () => {
      alive = false;
    };
  }, []);

  const rows = useMemo(() => {
    if (!toy) return null;
    const seed = 42;
    const ref = runDDPM(toy, seed).out;
    return [10, 20, 30, 50].map((s) => {
      const t0 = performance.now();
      const r = runDDIM(toy, seed, s);
      const ms = performance.now() - t0;
      return { steps: s, nfe: r.nfe, ms, dist: meanAbsDiff(r.out, ref), out: r.out };
    });
  }, [toy]);

  if (!rows) return <div className="small muted">Training the shared toy denoiser…</div>;

  const ref = rows[rows.length - 1];
  return (
    <div>
      <div className="ssp-film">
        {rows.map((r) => (
          <div key={r.steps}>
            <TensorCanvas data={view(r.out)} w={16} h={16} scale={5} />
            <div className="stp-cap">{r.steps} steps · {r.nfe} NFE · {Math.round(r.ms)} ms</div>
          </div>
        ))}
      </div>
      <table className="ssp-tbl" style={{ marginTop: 12 }}>
        <thead>
          <tr><th>Steps</th><th>NFE</th><th>Measured time</th><th>Distance from the 200-step run</th><th>What changes</th></tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.steps}>
              <td>{r.steps}</td>
              <td className="num">{r.nfe}</td>
              <td className="num">{Math.round(r.ms)} ms</td>
              <td className="num">{fmt(r.dist, 4)}</td>
              <td className="small muted">{r.steps === 50 ? 'closest to the reference' : r.steps === 10 ? 'cheapest, furthest from it' : 'the middle of the trade'}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="small" style={{ color: 'var(--text-2)', marginTop: 10 }}>
        Every row is the same denoiser, the same seed and the same starting noise; only the number of timesteps visited changes. Time is measured
        in this browser, in this run, so treat it as a ratio rather than a benchmark. The distance column is how far that output sits from the
        200-step DDPM run, averaged per pixel — it measures difference, not quality. Doubling the steps does not halve the distance: the last row
        costs {fmt(ref.ms / rows[0].ms, 1)}× the time of the first and moves the distance by {fmt(rows[0].dist - ref.dist, 4)}.
      </div>
    </div>
  );
}

export default function SamplingSection() {
  return (
    <Lab num="F" kicker="Course section F · slides 61–70" title="Sampling: turning noise into an image"
      lede="The reverse loop one beat at a time: what the model hands back, what the sampler does with it, why the result is random, and how few steps you can get away with.">

      <Section title="1 · Step through the sampling loop" tag="slides 61–67 — click Next">
        <SamplingStepper />
        <div className="small muted" style={{ marginTop: 8 }}>
          Six beats in his order: where generation starts, the model's one output, the scheduler's update rule, the random draw, the whole loop
          with its cost, then DDIM against DDPM at the same seed.
        </div>
      </Section>

      <Section title="2 · DDPM against DDIM" tag="slide 68">
        <Panel>
          <table className="ssp-tbl">
            <thead>
              <tr><th></th><th>DDPM (Ho et al., 2020)</th><th>DDIM (Song et al., 2021)</th></tr>
            </thead>
            <tbody>
              <tr><td>Reverse process</td><td>Stochastic, Markovian, learned with a variational bound</td><td>Non-Markovian formulation; deterministic at η = 0, stochastic at η &gt; 0</td></tr>
              <tr><td>Sampling steps</td><td>Every timestep, hundreds to thousands</td><td>A subset of the training timesteps</td></tr>
              <tr><td>Randomness</td><td>One draw per step, always</td><td>None at η = 0; one per step at η &gt; 0</td></tr>
              <tr><td>Retraining</td><td>None needed</td><td>None needed — the same ε_θ works</td></tr>
              <tr><td>Why it matters</td><td>The formulation everything is trained under</td><td>Far fewer network evaluations, so faster generation</td></tr>
            </tbody>
          </table>
          <Note>
            Same trained model, different sampling strategy. The beat above measured both halves of that row: DDIM at η = 0 gives the same output
            whatever the random stream, and at η = 1 the stream decides the image.
          </Note>
          <Link className="btn sm" to="/labs/samplers" style={{ marginTop: 10 }}>Sampler battle lab: DDPM, DDIM, Euler, DPM-Solver-2 →</Link>
        </Panel>
      </Section>

      <Section title="3 · Model, schedule, sampler — who does what" tag="slide 69">
        <Panel>
          <div className="grid g3">
            <div>
              <div className="tag">model (U-Net)</div>
              <div className="small" style={{ color: 'var(--text-2)' }}>
                Takes x_t, t and the condition. Returns ε_θ(x_t, t) or another denoising parameterisation. <b>Learned prediction.</b>
              </div>
            </div>
            <div>
              <div className="tag">noise schedule</div>
              <div className="small" style={{ color: 'var(--text-2)' }}>
                β_t, α_t, ᾱ_t: how much noise each step adds in training and how it is removed at inference. <b>Describes noise levels through time.</b>
              </div>
            </div>
            <div>
              <div className="tag">sampler</div>
              <div className="small" style={{ color: 'var(--text-2)' }}>
                Uses the model output plus the schedule to update x_t → x_{'{t−1}'}, or to jump between selected timesteps (DDPM, DDIM, Euler,
                DPM-Solver). <b>Moves through the reverse process.</b>
              </div>
            </div>
          </div>
          <Note kind="honest">
            Do not say the scheduler is the neural network. In Diffusers the word "scheduler" usually means the sampler, which is exactly where this
            confusion comes from: always ask which role a component plays.
          </Note>
        </Panel>
      </Section>

      <Section title="4 · How many sampling steps do you need?" tag="slide 70 — change one variable">
        <Panel>
          <StepsExperiment />
        </Panel>
      </Section>

      <Section title="5 · Checkpoint" tag="slides 20, 40 format">
        <Quiz id="section-f" title="Section F checkpoint" questions={CHECK} />
      </Section>

      <Arabic>
        <b>القسم السادس:</b> التوليد يبدأ من ضوضاء خالصة مش من صورة. الشبكة بتقول هنشيل إيه (تقدير الضوضاء)، والـsampler بيقول هنخطو إزاي
        بأرقام الجدول. عشان كده DDPM عشوائي خطوة بخطوة، وDDIM بيقدر يقفز على خطوات أقل ويكون حتمي عند η = 0 — قِسنا الفرق بنفسنا فوق.
      </Arabic>

      <Pager prev={{ to: '/learn/architecture', label: 'E · Architecture' }} next={{ to: '/labs/reverse-diffusion', label: 'Reverse diffusion lab (deep dive)' }} />
    </Lab>
  );
}
