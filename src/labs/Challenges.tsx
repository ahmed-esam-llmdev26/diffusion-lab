import React, { useMemo, useState } from 'react';
import { Arabic, Lab, Note, Panel, Pager, Section, Slider, Stat, useApp } from '../components/ui';
import { Quiz, type Question } from '../components/Quiz';
import { Equation } from '../components/Eq';
import { makeSchedule } from '../lib/ddpm';
import { RNG, mean, stdev } from '../lib/rng';
import { fmt } from '../lib/img';

const FUNDAMENTALS: Question[] = [
  {
    q: 'With a linear schedule at T = 1000, which quantity is 0.02?',
    options: ['β₉₉₉, a variance', '√β₉₉₉, an amplitude', 'ᾱ₉₉₉, a cumulative variance', 'the SNR at t = 999'],
    answer: 0,
    explain: 'The linear schedule runs β from 1e-4 to 0.02, so 0.02 is the final per-step noise variance. Amplitudes are square roots of variances, and ᾱ is a product of (1−β), far below 0.02.',
  },
  {
    q: 'x_t = √ᾱ_t x₀ + √(1−ᾱ_t) ε. At a timestep where √ᾱ_t = 0.5, what is true?',
    options: ['Half the pixels are noise', 'The signal amplitude is 0.5 and the noise amplitude is √0.75', 'The SNR is 0.5', 'The image has been destroyed'],
    answer: 1,
    explain: '√ᾱ_t is the amplitude multiplying x₀. Since ᾱ_t = 0.25, the noise variance is 0.75 and its amplitude is √0.75 ≈ 0.866. The image still contributes half its amplitude everywhere.',
  },
  {
    q: 'Why is a closed form for q(x_t | x₀) possible?',
    options: ['Because the noise is uniform', 'Because a sum of independent Gaussians is Gaussian', 'Because α_t is constant', 'Because the reverse process is Markov'],
    answer: 1,
    explain: 'Each forward step adds an independent Gaussian. Their sum is Gaussian with variance 1−ᾱ_t, which gives the closed form and lets training sample any t in one line.',
  },
  {
    q: 'Which statement about the reverse process is correct?',
    options: ['p(x_{t−1}|x_t) is exactly Gaussian for any data distribution', 'q(x_{t−1}|x_t, x₀) is Gaussian, and the network approximates it', 'The reverse process is deterministic for DDPM', 'The reverse variance is learned in the original DDPM'],
    answer: 1,
    explain: 'The true reverse of the forward chain is intractable in general. Conditioning on x₀ makes the posterior Gaussian with a closed-form mean and variance; the network learns the mean (equivalently ε), and DDPM fixes the variance to β̃_t.',
  },
];

const TRAINING: Question[] = [
  {
    q: 'L_simple regresses the network output against…',
    options: ['x₀', 'the noise ε that was added', 'the score of the data', 'the reverse mean'],
    answer: 1,
    explain: 'DDPM trains ε_θ(x_t,t) to predict the exact ε used to build x_t. x₀ and v prediction are equivalent reparameterisations with different loss weighting.',
  },
  {
    q: 'You switch the prediction target from ε to v without changing anything else. What happens to the loss value?',
    options: ['It stays identical because the targets are equivalent', 'It changes scale, so the two losses are not comparable', 'It always decreases', 'It becomes negative'],
    answer: 1,
    explain: 'The targets are related by a linear map that depends on t, so the regression problem and the loss scale change. Compare losses only within the same target.',
  },
  {
    q: 'A model trained with a cosine schedule is sampled with a DDIM grid over the same β_t. Is that valid?',
    options: ['No, DDIM requires retraining', 'Yes, as long as the σ(t) the sampler assumes matches the training schedule', 'Only with η = 1', 'Only if T is unchanged'],
    answer: 1,
    explain: 'The sampler must step through the same noise levels the model was trained on. Changing the schedule changes the meaning of each t for the model.',
  },
  {
    q: 'Which of these is a real failure mode of a too-high learning rate here?',
    options: ['The loss curve oscillates or explodes', 'The seed stops working', 'The softmax stops summing to one', 'β_t becomes negative'],
    answer: 0,
    explain: 'With lr = 0.01 this toy network usually diverges: the batch loss jumps upward instead of falling. That is optimisation, not a rendering bug.',
  },
];

const SAMPLING: Question[] = [
  {
    q: 'DDIM with η = 0, same seed and same steps, run twice. What do you expect?',
    options: ['Two different images', 'Identical results up to floating-point noise', 'Identical only if T is a multiple of the step count', 'Different unless the model is deterministic'],
    answer: 1,
    explain: 'With η = 0 the σ_t term vanishes and the update is a deterministic function of the input noise. The samplers page measures the max |Δ| for you.',
  },
  {
    q: 'DPM-Solver-2 with S steps uses how many network evaluations?',
    options: ['S', '2S', 'S²', 'S + 1'],
    answer: 1,
    explain: 'Each second-order step evaluates the model at the current point and at a midpoint: 2 evaluations per step, so 2S total.',
  },
  {
    q: 'Raising the CFG scale from 1 to 7 typically…',
    options: ['Reduces inference cost', 'Increases prompt adherence and reduces diversity', 'Makes the sampler deterministic', 'Changes the training schedule'],
    answer: 1,
    explain: 'CFG extrapolates away from the unconditional prediction. Adherence rises, sample diversity falls, and cost doubles because two forward passes are needed.',
  },
  {
    q: 'A DDPM sampler with 20 steps versus 1000 steps: what is the main difference?',
    options: ['Nothing, the marginal is identical', 'Discretisation error: the 20-step chain skips transitions', 'The 20-step version is deterministic', 'The variance is different in the forward process'],
    answer: 1,
    explain: 'DDPM defines a chain of T transitions. Running 20 means jumping over transitions, which is a discretisation choice with real error — that is exactly what DDIM and ODE solvers formalise.',
  },
];

const CONDITIONING: Question[] = [
  {
    q: 'In cross-attention, why divide the scores by √d_k?',
    options: ['To keep the softmax from saturating as dimension grows', 'To normalise the values to unit norm', 'Because the queries are not normalised', 'To make the attention matrix symmetric'],
    answer: 0,
    explain: 'Dot products of independent zero-mean components grow with d_k. Without the scaling, softmax saturates and gradients vanish.',
  },
  {
    q: 'Does pure text-to-image generation need the VAE encoder?',
    options: ['Yes, to encode the prompt', 'Yes, to initialise the latent', 'No — it starts from Gaussian noise in latent space; only the decoder is used', 'Only when CFG is enabled'],
    answer: 2,
    explain: 'Text goes through the text encoder, not the VAE. The initial latent is sampled from N(0, I). The VAE encoder matters for image-to-image and inpainting.',
  },
  {
    q: 'LoRA trains matrices A and B of rank r. What is the point?',
    options: ['To replace W entirely', 'To represent the weight update as a low-rank product with far fewer parameters', 'To quantise the weights', 'To freeze the text encoder'],
    answer: 1,
    explain: 'W stays frozen and ΔW = BA is low rank, so a rank-4 adapter can be a fraction of a percent of the original parameter count while still steering the model.',
  },
  {
    q: 'A ControlNet is trained with zero-initialised output convolutions. Why?',
    options: ['To make it deterministic', 'So training starts from the base model behaviour and then learns the control', 'To avoid needing a text prompt', 'To reduce the latent resolution'],
    answer: 1,
    explain: 'Zero init means the injected features are zero at step 0, so the model reproduces the pretrained base exactly before it learns to obey the conditioning.',
  },
];

function TuningChallenge() {
  const [sigma, setSigma] = useState(0.4);
  const [checked, setChecked] = useState<null | boolean>(null);
  const [seed, setSeed] = useState(7);
  const samples = useMemo(() => {
    const r = new RNG(seed);
    return Float64Array.from({ length: 4000 }, () => r.gauss() * sigma);
  }, [sigma, seed]);
  const sd = stdev(samples);
  const target = 1.0;

  return (
    <Panel title="Parameter-tuning challenge" tag="interactive">
      <div className="small" style={{ color: 'var(--text-2)', marginBottom: 8 }}>
        The forward process assumes ε ~ N(0, 1). Tune σ until the measured standard deviation of 4,000 samples is within 0.05 of 1.0.
        Then try a different seed — the answer should still hold.
      </div>
      <Slider label="σ" min={0.1} max={2} step={0.01} value={sigma} onChange={(v) => { setSigma(v); setChecked(null); }} format={(v) => v.toFixed(2)} />
      <div className="row" style={{ marginTop: 8 }}>
        <Stat label="measured std" value={fmt(sd, 3)} tone="c" />
        <Stat label="|std − 1|" value={fmt(Math.abs(sd - target), 3)} tone="a" />
        <button className="btn sm" onClick={() => setSeed(seed + 1)}>New seed</button>
        <button className="btn sm primary" onClick={() => setChecked(Math.abs(sd - target) <= 0.05)}>Check</button>
      </div>
      {checked === true && <div className="badge-done" style={{ marginTop: 8 }}>✓ Within tolerance with σ = {sigma.toFixed(2)}</div>}
      {checked === false && <div className="small" style={{ color: 'var(--red)', marginTop: 8 }}>Not yet — the measured std is {fmt(sd, 3)}.</div>}
    </Panel>
  );
}

function FindMistake() {
  const snippets = [
    {
      title: 'Forward process',
      code: `xt = sqrt_alpha_bar[t] * x0 + (1 - alpha_bar[t]) * eps`,
      bug: 'The noise coefficient must be √(1−ᾱ_t), not (1−ᾱ_t).',
    },
    {
      title: 'Reverse mean',
      code: `mu = (xt - beta[t] / sqrt(1 - alpha_bar[t]) * eps) / alpha[t]`,
      bug: 'The denominator is √α_t, not α_t.',
    },
    {
      title: 'CFG',
      code: `eps = eps_cond + w * (eps_cond - eps_uncond)`,
      bug: 'The base term must be the unconditional prediction: eps_uncond + w·(eps_cond − eps_uncond).',
    },
    {
      title: 'Attention',
      code: `weights = softmax(q @ k.T)          # no scaling
out = weights @ v`,
      bug: 'Missing the 1/√d_k scaling on the scores.',
    },
  ];
  const [idx, setIdx] = useState(0);
  const [revealed, setRevealed] = useState(false);
  const s = snippets[idx];
  return (
    <Panel title="Find the mistake" tag="code review">
      <div className="row" style={{ marginBottom: 8 }}>
        {snippets.map((sn, i) => (
          <button key={i} className={`btn sm${i === idx ? ' on' : ''}`} onClick={() => { setIdx(i); setRevealed(false); }}>{sn.title}</button>
        ))}
      </div>
      <div className="code"><pre><code>{s.code}</code></pre></div>
      <div className="row" style={{ marginTop: 8 }}>
        <button className="btn sm" onClick={() => setRevealed(true)}>Show the bug</button>
      </div>
      {revealed && <div className="explain">{s.bug}</div>}
    </Panel>
  );
}

function FillEquation() {
  const items = [
    { tex: 'x_t = \\sqrt{\\bar\\alpha_t}\\,x_0 + \\;?\\;\\varepsilon', options: ['\\sqrt{1-\\bar\\alpha_t}', '1-\\bar\\alpha_t', '\\sqrt{\\beta_t}', '\\bar\\alpha_t'], answer: 0, why: 'The noise term carries variance 1−ᾱ_t, so its amplitude is the square root.' },
    { tex: '\\hat x_0 = \\frac{x_t - \\sqrt{1-\\bar\\alpha_t}\\,\\varepsilon}{\\;?\\;}', options: ['\\sqrt{\\bar\\alpha_t}', '\\bar\\alpha_t', '\\sqrt{\\alpha_t}', '1-\\bar\\alpha_t'], answer: 0, why: 'Invert x_t = √ᾱ x₀ + √(1−ᾱ) ε for x₀: divide by √ᾱ.' },
    { tex: 'L_{\\text{simple}} = \\mathbb{E}\\left[\\;?\\;\\right]', options: ['\\|\\varepsilon-\\varepsilon_\\theta(x_t,t)\\|^2', '\\|x_0-\\hat x_0\\|^2', '\\text{KL}(q\\,\\|\\,p)', '\\|\\varepsilon\\|^2'], answer: 0, why: 'DDPM regresses the predicted noise against the true noise.' },
  ];
  const [picks, setPicks] = useState<Record<number, number>>({});
  return (
    <Panel title="Fill in the equation" tag="pick the missing term">
      {items.map((it, i) => (
        <div key={i} style={{ marginBottom: 12 }}>
          <Equation tex={it.tex} block />
          <div className="pillrow">
            {it.options.map((o, oi) => (
              <button key={oi} className={`btn sm${picks[i] === oi ? ' on' : ''}`} onClick={() => setPicks({ ...picks, [i]: oi })}>
                <span dangerouslySetInnerHTML={{ __html: o.replace(/\\\\/g, '\\') }} />
              </button>
            ))}
          </div>
          {picks[i] !== undefined && (
            <div className="small" style={{ marginTop: 6, color: picks[i] === it.answer ? 'var(--green)' : 'var(--red)' }}>
              {picks[i] === it.answer ? '✓ correct — ' : '✗ not quite — '}{it.why}
            </div>
          )}
        </div>
      ))}
    </Panel>
  );
}

export default function Challenges() {
  const { prefs } = useApp();
  const done = Object.keys(prefs.quizzes).length;
  const total = 4;
  const sched = makeSchedule('linear', { T: 1000 });

  return (
    <Lab num="19" kicker="Practice" title="Challenges & Quizzes"
      lede="Answers stay hidden until you attempt them. Progress is saved in this browser only.">

      <div className="grid g3">
        <Stat label="quiz sets submitted" value={`${done} / ${total}`} />
        <Stat label="modules visited" value={`${prefs.visited.filter((v) => v !== '/').length} / 19`} tone="c" />
        <Stat label="saved modules" value={prefs.bookmarks.length} tone="g" />
      </div>

      <Section title="Interactive challenges" tag="do, then check">
        <div className="grid g2">
          <TuningChallenge />
          <FindMistake />
        </div>
        <div style={{ marginTop: 14 }}><FillEquation /></div>
      </Section>

      <Section title="Concept checks" tag="four sets">
        <div className="col" style={{ gap: 14 }}>
          <Quiz id="fundamentals" title="Set 1 · Forward process and schedules" questions={FUNDAMENTALS} />
          <Quiz id="training" title="Set 2 · Training objective" questions={TRAINING} />
          <Quiz id="sampling" title="Set 3 · Sampling and guidance" questions={SAMPLING} />
          <Quiz id="conditioning" title="Set 4 · Conditioning and applications" questions={CONDITIONING} />
        </div>
      </Section>

      <Section title="Predict the number" tag="no calculator needed">
        <Panel>
          <div className="small" style={{ color: 'var(--text-2)' }}>
            With the linear schedule (T = 1000), ᾱ at t = 500 is <span className="mono" style={{ color: 'var(--cyan)' }}>{sched.alphaBar[500].toExponential(3)}</span>.
            Without running code: is the signal amplitude √ᾱ there above or below 0.5? And is the SNR above or below 1?
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            √ᾱ = {fmt(sched.sqrtAlphaBar[500], 4)} (below 0.5), SNR = {fmt(sched.alphaBar[500] / (1 - sched.alphaBar[500]), 4)} (far below 1).
            The halfway point in t is nowhere near halfway in information.
          </div>
        </Panel>
      </Section>

      <Section title="Interview-style questions" tag="say it out loud">
        <div className="col" style={{ gap: 10 }}>
          {[
            { q: 'Why does diffusion need a schedule at all — why not add all the noise at once?', a: 'Because the reverse process is learned step by step and each step must be a small, learnable denoising move. A single jump would require modelling a highly multi-modal conditional in one shot. The schedule also controls where the model spends capacity, and the closed form exists precisely because the steps compose.' },
            { q: 'What is the difference between the model and the sampler?', a: 'The model is a function ε_θ(x,t) trained at specific noise levels. The sampler is the numerical procedure that composes those predictions into a trajectory. You can swap samplers without retraining, as long as the noise levels match the training schedule.' },
            { q: 'When would you choose v-prediction over ε-prediction?', a: 'When the schedule reaches very low or very high SNR, where the ε and x₀ parameterisations have badly conditioned error amplification. v-prediction balances both ends, which is why it is common in video and distilled models.' },
            { q: 'Why can CFG hurt at high scales?', a: 'It extrapolates beyond the conditional mean, so the guided prediction leaves the data manifold. Saturation, oversharpened colours and reduced diversity follow. Some pipelines rescale the guided prediction to keep its variance in range.' },
          ].map((it, i) => <InterviewItem key={i} {...it} />)}
        </div>
      </Section>

      <Note kind="honest">Quiz results and challenge answers are stored in localStorage on this device. There is no account and no server-side record.</Note>

      <Arabic>
        <b>اختبر نفسك:</b> أربع مجموعات أسئلة + تحديات تفاعلية (اضبط σ، اكتشف الخطأ في الكود، اكمل المعادلة).
        الإجابات مش بتظهر غير لما تحاول، ونتايجك بتتحفظ في المتصفح بس.
      </Arabic>

      <Pager prev={{ to: '/labs/modern-models', label: '18 · Modern Models' }} next={{ to: '/references', label: '20 · References' }} />
    </Lab>
  );
}

function InterviewItem({ q, a }: { q: string; a: string }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="q">
      <div style={{ fontWeight: 550, fontSize: 14 }}>{q}</div>
      <button className="btn sm" style={{ marginTop: 8 }} onClick={() => setOpen(!open)}>{open ? 'Hide answer' : 'Show answer'}</button>
      {open && <div className="explain">{a}</div>}
    </div>
  );
}
