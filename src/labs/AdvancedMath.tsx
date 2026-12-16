import React, { useMemo, useState } from 'react';
import { Arabic, CodeBlock, Lab, Note, Panel, Pager, Section, Slider, Stat } from '../components/ui';
import { Equation } from '../components/Eq';
import { LineChart, Bars } from '../components/Plot';
import { makeSchedule } from '../lib/ddpm';
import { fmt } from '../lib/img';

const S = makeSchedule('linear', { T: 1000 });

interface Topic {
  id: string;
  name: string;
  tex: string;
  symbols: [string, string][];
  steps: string[];
  assumptions: string;
  connection: string;
  example: (t: number) => [string, string][];
  plot?: 'alphaBar' | 'betaTilde' | 'snr' | 'score';
  code?: string;
}

const TOPICS: Topic[] = [
  {
    id: 'gauss-transition',
    name: '1 · Gaussian transitions',
    tex: 'q(x_t\\mid x_{t-1}) = \\mathcal{N}\\!\\left(\\sqrt{\\alpha_t}x_{t-1},\\ (1-\\alpha_t)I\\right)',
    symbols: [['α_t', '1 − β_t, the signal retention factor'], ['β_t', 'variance added at this step'], ['I', 'identity: independent noise per dimension']],
    steps: [
      'The forward process is defined as a sequence of small Gaussian corruptions.',
      'Each step shrinks the previous state by √α_t so the variance of the signal stays below one.',
      'Noise of variance 1 − α_t = β_t is added, independent of the state.',
      'The whole chain is Markov: the next state depends only on the current one.',
    ],
    assumptions: 'β_t ∈ (0,1) for every t. No learned parameters — the forward process is fixed before training.',
    connection: 'This is the process the model has to invert. Every later equation is derived from it.',
    example: (t) => { const i = Math.min(999, t); return [['β_t', fmt(S.beta[i], 5)], ['√α_t', fmt(Math.sqrt(S.alpha[i]), 4)], ['√(1−α_t)', fmt(Math.sqrt(1 - S.alpha[i]), 4)]]; },
    plot: 'alphaBar',
  },
  {
    id: 'markov',
    name: '2 · Markov chain and the closed form',
    tex: 'q(x_{1:T}\\mid x_0) = \\prod_{t=1}^{T} q(x_t\\mid x_{t-1}),\\qquad q(x_t\\mid x_0) = \\mathcal{N}\\!\\left(\\sqrt{\\bar\\alpha_t}x_0,\\ (1-\\bar\\alpha_t)I\\right)',
    symbols: [['∏', 'product over the chain'], ['ᾱ_t', 'cumulative product of α_s']],
    steps: [
      'Because the chain is Markov, the joint conditional factorises into a product of single steps.',
      'Composing two Gaussian steps gives another Gaussian; the means multiply and the variances add.',
      'Repeating that gives the closed form: √ᾱ_t x₀ plus noise of variance 1 − ᾱ_t.',
      'The closed form lets training pick any t in one step instead of simulating the chain.',
    ],
    assumptions: 'Independent increments, same as above. The closed form describes the marginal, not an individual trajectory.',
    connection: 'Training samples x_t with the closed form; sampling runs the chain in reverse.',
    example: (t) => { const i = Math.min(999, t); return [['ᾱ_t', fmt(S.alphaBar[i], 5)], ['√ᾱ_t', fmt(S.sqrtAlphaBar[i], 4)], ['1−ᾱ_t', fmt(1 - S.alphaBar[i], 4)]]; },
    plot: 'alphaBar',
  },
  {
    id: 'posterior',
    name: '3 · Conditional distributions and the posterior',
    tex: 'q(x_{t-1}\\mid x_t,x_0) = \\mathcal{N}\\!\\left(\\tilde\\mu_t(x_t,x_0),\\ \\tilde\\beta_t I\\right)',
    symbols: [['μ̃_t', 'posterior mean, a known function of x_t and x₀'], ['β̃_t', 'posterior variance']],
    steps: [
      'Bayes: q(x_{t−1}|x_t,x₀) ∝ q(x_t|x_{t−1}) q(x_{t−1}|x₀).',
      'Both factors are Gaussian in x_{t−1}; multiply them and complete the square.',
      'The result is Gaussian with the mean and variance below.',
    ],
    assumptions: 'Conditioning on x₀ as well as x_t. Without x₀ the reverse of the chain is intractable.',
    connection: 'The reverse step the network learns is a Gaussian of exactly this form; only the mean is unknown.',
    example: (t) => { const i = Math.max(1, Math.min(999, t)); const c0 = Math.sqrt(S.alphaBarPrev[i]) * S.beta[i] / (1 - S.alphaBar[i]); const ct = Math.sqrt(S.alpha[i]) * (1 - S.alphaBarPrev[i]) / (1 - S.alphaBar[i]); return [['c₀ (weight on x₀)', fmt(c0, 4)], ['c_t (weight on x_t)', fmt(ct, 4)], ['β̃_t', fmt(S.posteriorVar[i], 6)]]; },
    plot: 'betaTilde',
  },
  {
    id: 'bayes',
    name: '4 · Bayes rule in the reverse direction',
    tex: 'p(x_0\\mid x_t) \\propto p(x_t\\mid x_0)\\,p(x_0)',
    symbols: [['p(x_t|x_0)', 'the forward likelihood — known analytically'], ['p(x₀)', 'the data distribution — unknown, this is what we want']],
    steps: [
      'The reverse of the forward process needs p(x₀|x_t).',
      'Bayes rewrites it as a likelihood times a prior over the data.',
      'The likelihood is Gaussian and known; the prior is the data distribution itself.',
      'A neural network is trained to approximate the resulting conditional mean.',
    ],
    assumptions: 'The prior is unknown; everything here is an approximation, not an exact inversion.',
    connection: 'This is why diffusion is a generative model rather than a denoiser: the prior is what generates new samples.',
    example: () => [['likelihood', 'known analytically'], ['prior', 'approximated by the network'], ['posterior', 'Gaussian, mean learned']],
  },
  {
    id: 'mle',
    name: '5 · Maximum likelihood',
    tex: '\\max_\\theta\\ \\mathbb{E}_{x_0\\sim p_{\\text{data}}}\\left[\\log p_\\theta(x_0)\\right]',
    symbols: [['θ', 'network parameters'], ['p_data', 'the empirical data distribution']],
    steps: [
      'We want the model to assign high probability to real data.',
      'Maximising log-likelihood is equivalent to minimising the KL divergence to the data distribution.',
      'For diffusion the likelihood is an intractable integral over the whole chain, so the bound below is used instead.',
    ],
    assumptions: 'i.i.d. samples from the data distribution.',
    connection: 'The variational bound is the tractable surrogate for this objective.',
    example: () => [['exact log-likelihood', 'intractable'], ['variational bound', 'tractable, used in practice'], ['L_simple', 'a reweighted version of the bound']],
  },
  {
    id: 'elbo',
    name: '6 · Variational inference and the ELBO',
    tex: '\\log p(x_0) \\ge \\mathbb{E}_q\\left[\\log\\frac{p_\\theta(x_{0:T})}{q(x_{1:T}\\mid x_0)}\\right]',
    symbols: [['q', 'the fixed forward process'], ['p_θ', 'the learned joint distribution']],
    steps: [
      'Introduce the forward process as a variational distribution and apply Jensen.',
      'Factor both joints along the chain and cancel matching terms.',
      'What remains is a reconstruction term, a prior term, and T−1 KL terms.',
      'Each KL term is between two Gaussians, so it has a closed form.',
    ],
    assumptions: 'The bound is tight only if p_θ matches q exactly; in practice it is a training signal.',
    connection: 'Minimising the KL terms is exactly what the noise-prediction loss does, up to a reweighting.',
    example: (t) => { const i = Math.max(1, Math.min(999, t)); return [['KL term for mean error 0.1', fmt(0.01 / (2 * S.posteriorVar[i]), 3)], ['VLB weight on the MSE', fmt(S.beta[i] ** 2 / (2 * (1 - S.beta[i]) * S.alpha[i] * (1 - S.alphaBar[i])), 4)], ['β̃_t', fmt(S.posteriorVar[i], 6)]]; },
    plot: 'betaTilde',
    code: `# one KL term, closed form for fixed variance
kl_t = ((mu_q - mu_p) ** 2).sum() / (2 * var_q)
# the bound, summed over t
vlb = recon_term + prior_term + kl_t.sum()`,
  },
  {
    id: 'kl',
    name: '7 · KL divergence',
    tex: 'D_{KL}(p\\,\\|\\,q) = \\mathbb{E}_{p}\\left[\\log\\frac{p(x)}{q(x)}\\right] \\ge 0',
    symbols: [['D_KL', 'asymmetric divergence between distributions']],
    steps: [
      'It measures the extra cost of encoding samples from p using a code designed for q.',
      'It is non-negative by Jensen, and zero only when p = q almost everywhere.',
      'For two Gaussians with diagonal covariance it has a closed form, which is why the diffusion bound is computable.',
    ],
    assumptions: 'Absolute continuity: q must be positive wherever p is.',
    connection: 'Every term of the diffusion bound is a KL between Gaussians.',
    example: () => [['identical distributions', '0'], ['mean shift 1, σ = 1', '0.500'], ['σ₁ = 2 vs σ₂ = 1', fmt(Math.log(0.5) + 2 - 0.5, 3)]],
  },
  {
    id: 'score',
    name: '8 · Score matching',
    tex: 's_\\theta(x_t,t)\\approx\\nabla_{x_t}\\log q(x_t),\\qquad s_\\theta = -\\frac{\\varepsilon_\\theta(x_t,t)}{\\sqrt{1-\\bar\\alpha_t}}',
    symbols: [['s_θ', 'score: the gradient of log density'], ['ε_θ', 'the same object, scaled']],
    steps: [
      'Denoising score matching learns the gradient of the log density without knowing the density.',
      'For Gaussian corruption, Tweedie’s formula links that gradient to the expected noise.',
      'Predicting ε is therefore predicting the score, up to the factor √(1−ᾱ_t).',
      'Sampling by following the score is Langevin dynamics; following it deterministically gives the probability-flow ODE.',
    ],
    assumptions: 'The score is defined wherever the density is differentiable and positive.',
    connection: 'This equivalence is why DDPM, score-based SDEs and flow models describe the same objects.',
    example: (t) => { const i = Math.min(999, t); return [['−1/√(1−ᾱ_t)', fmt(-1 / S.sqrtOneMinusAlphaBar[i], 3)], ['score for ε̂ = 0.5', fmt(-0.5 / S.sqrtOneMinusAlphaBar[i], 3)], ['t', String(i)]]; },
    plot: 'score',
  },
  {
    id: 'parameterizations',
    name: '9 · Noise-prediction parameterisations',
    tex: '\\varepsilon = \\frac{x_t-\\sqrt{\\bar\\alpha_t}x_0}{\\sqrt{1-\\bar\\alpha_t}},\\quad v=\\sqrt{\\bar\\alpha_t}\\,\\varepsilon-\\sqrt{1-\\bar\\alpha_t}\\,x_0',
    symbols: [['ε', 'noise parameterisation'], ['v', 'velocity parameterisation']],
    steps: [
      'Given x_t and x₀, the noise is determined: solve the closed form for ε.',
      'Any two of {x₀, ε, v} determine the third, so the targets are equivalent reparameterisations.',
      'Their loss scales differ, because the map between them depends on t.',
      'v-prediction keeps the target well-conditioned at both ends of the schedule.',
    ],
    assumptions: 'Same forward process; only the regression target changes.',
    connection: 'This is why a model trained on ε can be sampled by a scheduler written for x₀ or v, after conversion.',
    example: (t) => { const i = Math.min(999, t); return [['√ᾱ_t', fmt(S.sqrtAlphaBar[i], 4)], ['√(1−ᾱ_t)', fmt(S.sqrtOneMinusAlphaBar[i], 4)], ['ε→x₀ amplification', fmt(1 / S.sqrtAlphaBar[i], 3)]]; },
  },
  {
    id: 'ddpm-ddim',
    name: '10 · DDPM and DDIM formulations',
    tex: '\\text{DDPM: } x_{t-1}=\\mu_\\theta+\\sqrt{\\tilde\\beta_t}z\\qquad\\text{DDIM: } x_{t-1}=\\sqrt{\\bar\\alpha_{t-1}}\\hat x_0+\\sqrt{1-\\bar\\alpha_{t-1}-\\sigma_t^2}\\,\\varepsilon+\\sigma_t z',
    symbols: [['σ_t', 'DDIM stochasticity parameter, 0 at η = 0'], ['z', 'fresh Gaussian noise']],
    steps: [
      'DDPM reverses the Markov chain one transition at a time, injecting noise with variance β̃_t.',
      'DDIM constructs a non-Markovian process with the same marginals but a free parameter σ_t.',
      'Setting η = 0 in σ_t removes the noise term: the map becomes deterministic and step sizes can be large.',
      'Both consume the same network; only the update rule differs.',
    ],
    assumptions: 'Both require the model to have been trained at the same noise levels.',
    connection: 'The samplers lab runs all of these on the same weights and measures the difference.',
    example: (t) => { const i = Math.max(1, Math.min(999, t)); return [['β̃_t (DDPM noise variance)', fmt(S.posteriorVar[i], 6)], ['√β̃_t', fmt(Math.sqrt(S.posteriorVar[i]), 5)], ['DDIM σ_t at η = 0', '0']]; },
    plot: 'betaTilde',
  },
];

export default function AdvancedMath() {
  const [t, setT] = useState(400);
  const [open, setOpen] = useState<string>('gauss-transition');

  const plots = useMemo(() => {
    const idx = Array.from({ length: 200 }, (_, i) => Math.round((i / 199) * 999));
    return {
      alphaBar: [{ name: 'ᾱ_t', color: 'var(--violet)', points: idx.map((i) => [i, S.alphaBar[i]] as [number, number]) }],
      betaTilde: [{ name: 'β̃_t', color: 'var(--cyan)', points: idx.map((i) => [i, Math.max(1e-12, S.posteriorVar[i])] as [number, number]) }],
      snr: [{ name: 'SNR', color: 'var(--green)', points: idx.map((i) => [i, S.alphaBar[i] / (1 - S.alphaBar[i])] as [number, number]) }],
      score: [{ name: '−1/√(1−ᾱ_t)', color: 'var(--amber)', points: idx.map((i) => [i, -1 / S.sqrtOneMinusAlphaBar[i]] as [number, number]) }],
    };
  }, []);

  return (
    <Lab num="09" kicker="Foundations · mathematics" title="Advanced Mathematics Explorer"
      lede="The whole derivation in one place: transitions, the chain, the posterior, Bayes, maximum likelihood, the ELBO, KL, score matching, parameterisations, and the DDPM/DDIM split. Each entry has its glossary, a derivation, a numerical example and its place in the full process.">

      <Panel>
        <div className="row">
          <Slider label="numerical example timestep t (linear schedule, T = 1000)" min={1} max={999} value={t} onChange={setT} />
        </div>
        <div className="grid g4" style={{ marginTop: 10 }}>
          <Stat label="ᾱ_t" value={fmt(S.alphaBar[t - 1], 5)} />
          <Stat label="√ᾱ_t" value={fmt(S.sqrtAlphaBar[t - 1], 4)} tone="c" />
          <Stat label="β̃_t" value={fmt(S.posteriorVar[t - 1], 6)} tone="g" />
          <Stat label="SNR" value={fmt(S.alphaBar[t - 1] / (1 - S.alphaBar[t - 1]), 3)} tone="a" />
        </div>
      </Panel>

      <div className="col" style={{ gap: 14, marginTop: 14 }}>
        {TOPICS.map((topic) => {
          const isOpen = open === topic.id;
          return (
            <Panel key={topic.id} title={topic.name} tag={isOpen ? 'open' : ''} right={
              <button className="btn sm" onClick={() => setOpen(isOpen ? '' : topic.id)}>{isOpen ? 'Collapse' : 'Expand'}</button>
            }>
              <Equation tex={topic.tex} />
              {isOpen && (
                <>
                  <div className="grid g2" style={{ marginTop: 4 }}>
                    <div>
                      <div className="tag">symbol glossary</div>
                      <div className="kv" style={{ marginTop: 6 }}>
                        {topic.symbols.map(([s, d]) => (
                          <React.Fragment key={s}><dt className="mono">{s}</dt><dd style={{ textAlign: 'left', fontFamily: 'inherit' }}>{d}</dd></React.Fragment>
                        ))}
                      </div>
                      <div className="tag" style={{ marginTop: 12, display: 'inline-block' }}>assumptions</div>
                      <div className="small" style={{ color: 'var(--text-2)', marginTop: 4 }}>{topic.assumptions}</div>
                      <div className="tag" style={{ marginTop: 12, display: 'inline-block' }}>connection to the process</div>
                      <div className="small" style={{ color: 'var(--text-2)', marginTop: 4 }}>{topic.connection}</div>
                    </div>
                    <div>
                      <div className="tag">step-by-step derivation</div>
                      <div style={{ marginTop: 6 }}>
                        {topic.steps.map((s, i) => (<div className="step" key={i}><span className="n">{i + 1}</span><span>{s}</span></div>))}
                      </div>
                    </div>
                  </div>
                  <div className="grid g2" style={{ marginTop: 12 }}>
                    <div>
                      <div className="tag">numerical example at t = {t}</div>
                      <table style={{ marginTop: 6 }}>
                        <tbody>{topic.example(t).map(([k, v]) => (<tr key={k}><th style={{ width: 220 }}>{k}</th><td className="num">{v}</td></tr>))}</tbody>
                      </table>
                    </div>
                    <div>
                      {topic.plot && (
                        <>
                          <div className="tag">visualisation across the schedule</div>
                          <LineChart series={plots[topic.plot]} xLabel="t" height={170} yLog={topic.plot === 'betaTilde'} />
                        </>
                      )}
                    </div>
                  </div>
                  {topic.code && <div style={{ marginTop: 10 }}><CodeBlock lang="python" code={topic.code} /></div>}
                </>
              )}
            </Panel>
          );
        })}
      </div>

      <Section title="Why the simple loss works anyway" tag="the reweighting">
        <Panel>
          <Bars items={[1, 100, 250, 500, 750, 999].map((tt) => ({
            label: `VLB weight at t=${tt}`,
            value: S.beta[tt] ** 2 / (2 * (1 - S.beta[tt]) * S.alpha[tt] * (1 - S.alphaBar[tt])),
            color: 'var(--violet)',
          }))} />
          <div className="small muted" style={{ marginTop: 8 }}>
            The exact bound weights small-t terms enormously; L_simple sets every weight to one. The paper reports better sample quality from the simpler objective,
            which is a rare case of a worse bound being a better training signal.
          </div>
        </Panel>
      </Section>

      <Note kind="honest">
        Every number on this page is computed from the linear schedule in your browser. The derivations are summaries of the papers listed on the references page —
        DDPM (Ho et al. 2020), DDIM (Song et al. 2020), score-based generative modelling (Song et al. 2021) and the unified view in Luo (2022).
      </Note>

      <Arabic>
        <b>الرياضيات كاملة في صفحة واحدة:</b> الانتقال الجاوسي، سلسلة ماركوف والصيغة المقفولة، التوزيع الشرطي العكسي، قاعدة بايز،
        تقدير الاحتمال الأقصى، الحد الأدنى للتكلفة (ELBO)، تباعد KL، مطابقة الـscore، صيغ توقع الضوضاء، والفرق بين DDPM وDDIM.
        كل بند فيه شرح الرموز، الاشتقاق، مثال رقمي بيتغير مع t، وافتراضاته.
      </Arabic>

      <Pager prev={{ to: '/labs/reverse-diffusion', label: '08 · Reverse' }} next={{ to: '/labs/unet', label: '10 · Architecture' }} />
    </Lab>
  );
}
