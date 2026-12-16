import React, { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { Arabic, Lab, Note, Panel, Pager, Section, Slider, useApp } from '../components/ui';
import { Equation } from '../components/Eq';
import { makeSchedule } from '../lib/ddpm';
import { fmt } from '../lib/img';

const S = makeSchedule('linear', { T: 1000 });

interface Entry {
  id: string; name: string; group: string; tex: string;
  symbols: [string, string][]; assumptions: string; derivation: string[];
  demo: (t: number) => [string, string][]; python: string;
  lab: { to: string; label: string }; tags: string;
}

const LIB: Entry[] = [
  {
    id: 'gaussian', name: 'Gaussian density', group: 'Probability', tags: 'normal distribution pdf',
    tex: '\\mathcal{N}(x;\\mu,\\sigma^2) = \\frac{1}{\\sqrt{2\\pi\\sigma^2}}\\exp\\!\\left(-\\frac{(x-\\mu)^2}{2\\sigma^2}\\right)',
    symbols: [['μ', 'mean'], ['σ²', 'variance (not σ)'], ['x', 'the value being scored']],
    assumptions: 'σ² > 0. The density integrates to one over the reals.',
    derivation: ['Start from the standard normal.', 'Shift by μ, scale by σ.', 'The normaliser √(2πσ²) makes the integral one.'],
    demo: () => [['N(0,1) at x=0', fmt(1 / Math.sqrt(2 * Math.PI), 4)], ['N(0,1) at x=1', fmt(Math.exp(-0.5) / Math.sqrt(2 * Math.PI), 4)], ['total probability', '1']],
    python: 'torch.distributions.Normal(0., 1.).log_prob(x)',
    lab: { to: '/labs/gaussian-noise', label: 'Gaussian Noise Lab' },
  },
  {
    id: 'forward-step', name: 'Forward transition', group: 'Forward process', tags: 'q(x_t|x_{t-1}) beta',
    tex: 'q(x_t \\mid x_{t-1}) = \\mathcal{N}\\!\\left(\\sqrt{\\alpha_t}\\,x_{t-1},\\ (1-\\alpha_t)I\\right)',
    symbols: [['α_t', '1 − β_t'], ['β_t', 'noise variance at step t'], ['I', 'independent noise per pixel']],
    assumptions: 'β_t in (0,1); noise independent across dimensions and steps.',
    derivation: ['Shrink the previous sample by √α_t.', 'Add Gaussian noise of variance β_t.', 'Iterate to get the closed form below.'],
    demo: (t) => { const i = Math.min(999, t); return [['β_t', fmt(S.beta[i], 5)], ['√α_t', fmt(Math.sqrt(S.alpha[i]), 4)], ['√(1−α_t)', fmt(Math.sqrt(1 - S.alpha[i]), 4)]]; },
    python: 'xt = (1-beta[t]).sqrt() * x_prev + beta[t].sqrt() * eps',
    lab: { to: '/labs/markov-chain', label: 'Markov Chain lab' },
  },
  {
    id: 'closed-form', name: 'Closed-form forward sample', group: 'Forward process', tags: 'alpha bar cumulative closed form',
    tex: 'q(x_t \\mid x_0) = \\mathcal{N}\\!\\left(\\sqrt{\\bar\\alpha_t}\\,x_0,\\ (1-\\bar\\alpha_t)I\\right)',
    symbols: [['ᾱ_t', 'product of α_s, surviving signal variance'], ['√ᾱ_t', 'signal amplitude'], ['√(1−ᾱ_t)', 'noise amplitude']],
    assumptions: 'Gaussian increments: a sum of Gaussians is Gaussian.',
    derivation: ['Compose two transitions and collect the x₀ coefficient: √(α₁α₂) = √ᾱ₂.', 'Independent noise terms combine into one Gaussian.', 'Induction gives the form for any t.'],
    demo: (t) => { const i = Math.min(999, t); return [['ᾱ_t', fmt(S.alphaBar[i], 5)], ['√ᾱ_t', fmt(S.sqrtAlphaBar[i], 4)], ['√(1−ᾱ_t)', fmt(S.sqrtOneMinusAlphaBar[i], 4)]]; },
    python: 'xt = abar[t].sqrt() * x0 + (1-abar[t]).sqrt() * eps',
    lab: { to: '/labs/forward-diffusion', label: 'Forward Diffusion lab' },
  },
  {
    id: 'cumulative', name: 'Cumulative alpha', group: 'Forward process', tags: 'product schedule monotone',
    tex: '\\bar\\alpha_t = \\prod_{s=1}^{t}\\alpha_s = \\exp\\!\\left(\\sum_{s=1}^{t}\\log\\alpha_s\\right)',
    symbols: [['α_s', '1 − β_s'], ['∏', 'product over steps']],
    assumptions: 'Each α_s in (0,1), so ᾱ_t decreases strictly with t.',
    derivation: ['Multiply α over all steps up to t.', 'Each factor is below one, so the product falls.', 'Compute in log space to avoid underflow.'],
    demo: (t) => { const i = Math.min(999, t); return [['ᾱ_t', fmt(S.alphaBar[i], 6)], ['log ᾱ_t', fmt(Math.log(S.alphaBar[i]), 3)], ['non-increasing', String(i === 0 || S.alphaBar[i] <= S.alphaBar[i - 1])]]; },
    python: 'abar = torch.cumprod(1 - betas, dim=0)',
    lab: { to: '/labs/noise-schedules', label: 'Noise Schedule lab' },
  },
  {
    id: 'snr', name: 'Signal-to-noise ratio', group: 'Forward process', tags: 'snr db log',
    tex: '\\mathrm{SNR}(t) = \\frac{\\bar\\alpha_t}{1-\\bar\\alpha_t}',
    symbols: [['ᾱ_t', 'signal variance'], ['1−ᾱ_t', 'noise variance']],
    assumptions: 'Variances, not amplitudes. SNR = 1 at the crossing point.',
    derivation: ['Signal variance over noise variance.', 'In decibels: 10 log₁₀ SNR.'],
    demo: (t) => { const i = Math.min(999, t); const s = S.alphaBar[i] / (1 - S.alphaBar[i]); return [['SNR', fmt(s, 4)], ['SNR (dB)', fmt(10 * Math.log10(s), 2)], ['log₁₀ SNR', fmt(Math.log10(s), 2)]]; },
    python: 'snr = abar / (1 - abar)',
    lab: { to: '/labs/noise-schedules', label: 'Noise Schedule lab' },
  },
  {
    id: 'loss', name: 'Training objective (L_simple)', group: 'Training', tags: 'mse eps loss objective',
    tex: 'L_{\\text{simple}} = \\mathbb{E}_{t,x_0,\\varepsilon}\\left[\\left\\|\\varepsilon - \\varepsilon_\\theta(x_t,t)\\right\\|_2^2\\right]',
    symbols: [['ε', 'noise actually added'], ['ε_θ', 'network prediction'], ['t', 'uniform over 1…T']],
    assumptions: 'Fixed reverse variance; ε independent of x₀ given t.',
    derivation: ['Fix p_θ variance to β̃_t in the VLB.', 'Each KL becomes a scaled squared error in the mean.', 'The mean error is proportional to the noise error; drop the weights.'],
    demo: (t) => [['predicting zero (baseline MSE)', '1.000'], ['t', String(Math.min(999, t))], ['batch loss', 'measured live in the lab']],
    python: 'loss = F.mse_loss(model(xt, t), eps)',
    lab: { to: '/labs/training', label: 'Training lab' },
  },
  {
    id: 'posterior-mean', name: 'Posterior mean', group: 'Reverse process', tags: 'mu posterior reverse bayes',
    tex: '\\tilde\\mu_t = \\frac{\\sqrt{\\bar\\alpha_{t-1}}\\,\\beta_t}{1-\\bar\\alpha_t}x_0 + \\frac{\\sqrt{\\alpha_t}(1-\\bar\\alpha_{t-1})}{1-\\bar\\alpha_t}x_t',
    symbols: [['β_t', 'step variance'], ['ᾱ_t', 'cumulative alpha'], ['x₀', 'clean sample']],
    assumptions: 'Gaussian forward process, conditioning on x₀ and x_t.',
    derivation: ['q(x_{t−1}|x_t,x₀) ∝ q(x_t|x_{t−1}) q(x_{t−1}|x₀).', 'Both factors are Gaussian in x_{t−1}.', 'Multiply and complete the square.'],
    demo: (t) => { const i = Math.max(1, Math.min(999, t)); const c0 = Math.sqrt(S.alphaBarPrev[i]) * S.beta[i] / (1 - S.alphaBar[i]); const ct = Math.sqrt(S.alpha[i]) * (1 - S.alphaBarPrev[i]) / (1 - S.alphaBar[i]); return [['coefficient on x₀', fmt(c0, 4)], ['coefficient on x_t', fmt(ct, 4)], ['c₀ + c_t', fmt(c0 + ct, 4)]]; },
    python: 'mu = (xt - beta[t]/(1-abar[t]).sqrt()*eps) / (1-beta[t]).sqrt()',
    lab: { to: '/labs/reverse-diffusion', label: 'Reverse Diffusion lab' },
  },
  {
    id: 'posterior-var', name: 'Posterior variance', group: 'Reverse process', tags: 'beta tilde variance reverse',
    tex: '\\tilde\\beta_t = \\frac{1-\\bar\\alpha_{t-1}}{1-\\bar\\alpha_t}\\,\\beta_t',
    symbols: [['β̃_t', 'variance of the reverse step'], ['β_t', 'forward step variance']],
    assumptions: 'Fixed-variance DDPM: the network does not predict this.',
    derivation: ['The remaining quadratic coefficient in the completed square.', 'Invert the precision to get the variance.'],
    demo: (t) => { const i = Math.max(1, Math.min(999, t)); return [['β̃_t', fmt(S.posteriorVar[i], 6)], ['√β̃_t', fmt(Math.sqrt(S.posteriorVar[i]), 5)], ['β_t', fmt(S.beta[i], 6)]]; },
    python: 'post_var = betas * (1 - abar_prev) / (1 - abar)',
    lab: { to: '/labs/reverse-diffusion', label: 'Reverse Diffusion lab' },
  },
  {
    id: 'x0', name: 'Clean-sample estimate', group: 'Reverse process', tags: 'x0 hat predict clean',
    tex: '\\hat x_0 = \\frac{x_t - \\sqrt{1-\\bar\\alpha_t}\\,\\varepsilon_\\theta(x_t,t)}{\\sqrt{\\bar\\alpha_t}}',
    symbols: [['x̂₀', 'estimate of the clean sample'], ['ε_θ', 'predicted noise']],
    assumptions: 'Ill-conditioned when ᾱ_t is near zero: the error is amplified by 1/√ᾱ_t.',
    derivation: ['Start from the closed form.', 'Substitute the predicted noise.', 'Solve for x₀.'],
    demo: (t) => { const i = Math.min(999, t); return [['amplification 1/√ᾱ_t', fmt(1 / S.sqrtAlphaBar[i], 3)], ['√(1−ᾱ_t)/√ᾱ_t', fmt(S.sqrtOneMinusAlphaBar[i] / S.sqrtAlphaBar[i], 3)], ['x̂₀ for x_t = 0, ε̂ = 1', fmt(-S.sqrtOneMinusAlphaBar[i] / S.sqrtAlphaBar[i], 3)]]; },
    python: 'x0_hat = (xt - (1-abar[t]).sqrt()*eps) / abar[t].sqrt()',
    lab: { to: '/labs/reverse-diffusion', label: 'Reverse Diffusion lab' },
  },
  {
    id: 'elbo', name: 'Variational lower bound', group: 'Theory', tags: 'elbo vlb kl variational inference',
    tex: '\\log p(x_0) \\ge \\mathbb{E}_q[\\log p(x_0\\mid x_1)] - D_{KL}(q(x_T\\mid x_0)\\,\\|\\,p(x_T)) - \\sum_{t=2}^{T} D_{KL}(q(x_{t-1}\\mid x_t,x_0)\\,\\|\\,p_\\theta(x_{t-1}\\mid x_t))',
    symbols: [['D_KL', 'Kullback-Leibler divergence'], ['q', 'fixed forward process'], ['p_θ', 'learned reverse process']],
    assumptions: 'Forward process fixed and Markov; the bound is tight only if p_θ equals q exactly.',
    derivation: ['Write log p(x₀) as an expectation over q(x_{1:T}|x₀).', 'Apply Jensen to move the log inside.', 'Factor both chains and collect the terms.'],
    demo: (t) => { const i = Math.max(1, Math.min(999, t)); return [['β̃_t', fmt(S.posteriorVar[i], 6)], ['KL for mean error 0.1', fmt(0.01 / (2 * S.posteriorVar[i]), 3)], ['VLB weight', fmt(S.beta[i] ** 2 / (2 * (1 - S.beta[i]) * S.alpha[i] * (1 - S.alphaBar[i])), 4)]]; },
    python: 'kl = ((mu_q - mu_p) ** 2).sum() / (2 * var_q)',
    lab: { to: '/labs/advanced-math', label: 'Advanced Mathematics' },
  },
  {
    id: 'kl', name: 'KL divergence (Gaussians)', group: 'Theory', tags: 'kl divergence gaussian',
    tex: 'D_{KL}(\\mathcal{N}(\\mu_1,\\sigma_1^2)\\,\\|\\,\\mathcal{N}(\\mu_2,\\sigma_2^2)) = \\log\\frac{\\sigma_2}{\\sigma_1} + \\frac{\\sigma_1^2+(\\mu_1-\\mu_2)^2}{2\\sigma_2^2} - \\frac{1}{2}',
    symbols: [['μ', 'means'], ['σ²', 'variances']],
    assumptions: 'Both Gaussian; the divergence is asymmetric and non-negative.',
    derivation: ['Take E_p[log p − log q].', 'Substitute both Gaussian log-densities.', 'Constants cancel to −1/2.'],
    demo: () => [['identical Gaussians', '0'], ['mean shift 1, σ = 1', '0.500'], ['σ₁ = 2, σ₂ = 1', fmt(Math.log(0.5) + 2 - 0.5, 3)]],
    python: 'torch.distributions.kl_divergence(q, p)',
    lab: { to: '/labs/advanced-math', label: 'Advanced Mathematics' },
  },
  {
    id: 'score', name: 'Score function', group: 'Score view', tags: 'score gradient log density tweedie',
    tex: 's_\\theta(x_t,t) = \\nabla_{x_t}\\log q(x_t) \\approx -\\frac{\\varepsilon_\\theta(x_t,t)}{\\sqrt{1-\\bar\\alpha_t}}',
    symbols: [['s_θ', 'score estimate'], ['ε_θ', 'noise prediction']],
    assumptions: 'Tweedie’s formula for Gaussian corruption.',
    derivation: ['q(x_t) is the data density convolved with a Gaussian.', 'Differentiate log q with respect to x_t.', 'The result is the negative expected noise over the variance.'],
    demo: (t) => { const i = Math.min(999, t); return [['−1/√(1−ᾱ_t)', fmt(-1 / S.sqrtOneMinusAlphaBar[i], 3)], ['score for ε̂ = 0.5', fmt(-0.5 / S.sqrtOneMinusAlphaBar[i], 3)], ['t', String(i)]]; },
    python: 'score = -eps / (1 - abar[t]).sqrt()',
    lab: { to: '/labs/cfg', label: 'CFG lab' },
  },
  {
    id: 'attention', name: 'Scaled dot-product attention', group: 'Architecture', tags: 'attention softmax qkv cross attention',
    tex: '\\mathrm{Attention}(Q,K,V) = \\mathrm{softmax}\\!\\left(\\frac{QK^\\top}{\\sqrt{d_k}}\\right)V',
    symbols: [['Q', 'queries (positions × d_k)'], ['K', 'keys (tokens × d_k)'], ['V', 'values (tokens × d_v)']],
    assumptions: 'The 1/√d_k scaling keeps the softmax from saturating as d_k grows.',
    derivation: ['Dot product each query with each key.', 'Scale by 1/√d_k.', 'Softmax each row so weights sum to one.', 'Mix the values.'],
    demo: () => [['√d_k for d_k = 64', '8'], ['row sum after softmax', '1.000'], ['uniform weights over 4 tokens', '0.250']],
    python: 'attn = (q @ k.transpose(-1,-2) / d_k**0.5).softmax(-1) @ v',
    lab: { to: '/labs/cross-attention', label: 'Cross-Attention lab' },
  },
  {
    id: 'cfg', name: 'Classifier-free guidance', group: 'Conditioning', tags: 'cfg guidance scale conditional',
    tex: '\\hat\\varepsilon = \\varepsilon_\\theta(x_t,\\varnothing) + w\\left(\\varepsilon_\\theta(x_t,c) - \\varepsilon_\\theta(x_t,\\varnothing)\\right)',
    symbols: [['w', 'guidance scale'], ['c', 'the condition'], ['∅', 'empty condition']],
    assumptions: 'The model was trained with condition dropout so ε_∅ exists.',
    derivation: ['Train with the condition dropped at random.', 'At inference compute both predictions.', 'Extrapolate from unconditional towards conditional by w.'],
    demo: () => [['w = 0', 'unconditional'], ['w = 1', 'conditional'], ['w = 7.5 (SD default)', 'extrapolated']],
    python: 'eps = eps_u + w * (eps_c - eps_u)',
    lab: { to: '/labs/cfg', label: 'CFG lab' },
  },
  {
    id: 'ddim', name: 'DDIM update', group: 'Sampling', tags: 'ddim eta deterministic sampler',
    tex: 'x_{t-1} = \\sqrt{\\bar\\alpha_{t-1}}\\,\\hat x_0 + \\sqrt{1-\\bar\\alpha_{t-1}-\\sigma_t^2}\\,\\varepsilon_\\theta + \\sigma_t z',
    symbols: [['η', 'stochasticity; 0 = deterministic'], ['σ_t', 'η·√((1−ᾱ_{t−1})/(1−ᾱ_t))·√(1−ᾱ_t/ᾱ_{t−1})']],
    assumptions: 'Same marginals as DDPM; the trajectory is a different process.',
    derivation: ['Start from the non-Markovian forward process.', 'Match the marginal at t−1 given x̂₀ and ε.', 'σ_t is the free parameter; η = 0 removes the noise term.'],
    demo: (t) => { const i = Math.max(1, Math.min(999, t)); return [['σ_t at η = 0', '0'], ['√ᾱ_{t−1}', fmt(Math.sqrt(S.alphaBarPrev[i]), 4)], ['√(1−ᾱ_{t−1})', fmt(Math.sqrt(1 - S.alphaBarPrev[i]), 4)]]; },
    python: 'x_prev = abp.sqrt()*x0_hat + (1-abp-sigma**2).sqrt()*eps + sigma*z',
    lab: { to: '/labs/samplers', label: 'Samplers lab' },
  },
  {
    id: 'latent', name: 'Latent diffusion objective', group: 'Latent', tags: 'latent vae ldm stable diffusion',
    tex: 'L = \\mathbb{E}_{\\mathcal{E}(x),\\varepsilon,t}\\left[\\left\\|\\varepsilon-\\varepsilon_\\theta(z_t,t,\\tau_\\theta(y))\\right\\|_2^2\\right],\\quad z=\\mathcal{E}(x)\\cdot 0.18215',
    symbols: [['E', 'VAE encoder'], ['z', 'latent, 4×64×64 for 512²'], ['τ_θ(y)', 'text conditioning']],
    assumptions: 'VAE trained first and frozen; scaling keeps z near unit variance.',
    derivation: ['Encode once with the frozen VAE.', 'Run the diffusion objective in latent space.', 'Decode once at the end.'],
    demo: () => [['pixels 512×512×3', '786,432'], ['latent 4×64×64', '16,384'], ['ratio', '48×']],
    python: 'z = vae.encode(x).latent_dist.sample() * 0.18215',
    lab: { to: '/labs/latent-space', label: 'Latent Space lab' },
  },
  {
    id: 'lora', name: 'LoRA update', group: 'Adaptation', tags: 'lora low rank adapter',
    tex: 'W\' = W + \\frac{\\alpha}{r}\\,BA,\\qquad B\\in\\mathbb{R}^{d\\times r},\\ A\\in\\mathbb{R}^{r\\times d}',
    symbols: [['W', 'frozen base weight'], ['r', 'rank'], ['α', 'scaling']],
    assumptions: 'The update is low rank; W receives no gradient.',
    derivation: ['Freeze W.', 'Learn A and B with r ≪ d.', 'Scale by α/r so the step size does not depend on r.'],
    demo: () => [['d = 768, r = 4 params', String(2 * 768 * 4)], ['full matrix params', String(768 * 768)], ['fraction', fmt((2 * 768 * 4) / (768 * 768) * 100, 3) + '%']],
    python: 'h = F.linear(x, W) + (alpha/r) * (x @ A.T @ B.T)',
    lab: { to: '/labs/applications', label: 'Applications lab' },
  },
  {
    id: 'flow', name: 'Flow-matching velocity', group: 'Modern', tags: 'flow matching rectified flow velocity',
    tex: 'x_t = (1-t)\\,x_0 + t\\,x_1,\\qquad v_\\theta(x_t,t)\\approx x_1-x_0',
    symbols: [['x₀', 'noise sample'], ['x₁', 'data sample'], ['t', '0 → 1']],
    assumptions: 'A coupling between noise and data is chosen; conditional paths are straight lines.',
    derivation: ['Interpolate linearly between noise and data.', 'Differentiate with respect to t: the velocity is constant.', 'Regress the network on that velocity.'],
    demo: () => [['velocity for x₀ = −1, x₁ = 1', '2'], ['path length', '2'], ['Euler steps for 1% error', '≈100']],
    python: 'xt = (1-t)*x0 + t*x1; loss = F.mse_loss(v(xt, t), x1-x0)',
    lab: { to: '/labs/modern-models', label: 'Modern Models lab' },
  },
];

export default function Equations() {
  const [q, setQ] = useState('');
  const [t, setT] = useState(400);
  const [open, setOpen] = useState<string | null>('closed-form');
  const { prefs, set } = useApp();

  const list = useMemo(() => {
    const s = q.trim().toLowerCase();
    if (!s) return LIB;
    return LIB.filter((e) => (e.name + ' ' + e.group + ' ' + e.tags + ' ' + e.symbols.map((x) => x[0]).join(' ')).toLowerCase().includes(s));
  }, [q]);

  return (
    <Lab num="19" kicker="Practice · reference" title="Equation Library"
      lede="Every major equation in the lab in one searchable place: symbol meanings, assumptions, an expandable derivation, a numerical example you can move, the Python implementation, and a link to the lab where it runs.">
      <Panel>
        <div className="row">
          <input type="text" placeholder="Search: posterior, CFG, SNR, LoRA, DDIM, flow…" value={q} onChange={(e) => setQ(e.target.value)} />
          <span className="tag">{list.length} / {LIB.length}</span>
        </div>
        <div style={{ marginTop: 10, maxWidth: 420 }}>
          <Slider label="numerical example timestep t" min={1} max={999} value={t} onChange={setT} />
        </div>
      </Panel>

      <div className="col" style={{ gap: 14, marginTop: 14 }}>
        {list.map((e) => {
          const isOpen = open === e.id;
          const saved = prefs.bookmarks.includes('eq:' + e.id);
          return (
            <Panel key={e.id} title={e.name} tag={e.group} right={
              <div className="row" style={{ gap: 6 }}>
                <button className={`btn sm${saved ? ' on' : ''}`} onClick={() => set({ bookmarks: saved ? prefs.bookmarks.filter((b) => b !== 'eq:' + e.id) : [...prefs.bookmarks, 'eq:' + e.id] })}>
                  {saved ? '★ Saved' : '☆ Save'}
                </button>
                <button className="btn sm" onClick={() => setOpen(isOpen ? null : e.id)}>{isOpen ? 'Collapse' : 'Expand'}</button>
              </div>
            }>
              <Equation tex={e.tex} />
              {isOpen && (
                <div className="grid g2" style={{ marginTop: 6 }}>
                  <div>
                    <div className="tag">symbols</div>
                    <div className="kv" style={{ marginTop: 6 }}>
                      {e.symbols.map(([s, d]) => (<React.Fragment key={s}><dt className="mono">{s}</dt><dd style={{ textAlign: 'left', fontFamily: 'inherit' }}>{d}</dd></React.Fragment>))}
                    </div>
                    <div className="tag" style={{ marginTop: 12, display: 'inline-block' }}>assumptions</div>
                    <div className="small" style={{ color: 'var(--text-2)', marginTop: 4 }}>{e.assumptions}</div>
                  </div>
                  <div>
                    <div className="tag">derivation</div>
                    <div style={{ marginTop: 6 }}>
                      {e.derivation.map((d, i) => (<div className="step" key={i}><span className="n">{i + 1}</span><span>{d}</span></div>))}
                    </div>
                  </div>
                </div>
              )}
              {isOpen && (
                <div style={{ marginTop: 10 }}>
                  <div className="tag">numerical example at t = {t}</div>
                  <div className="scroll-x">
                    <table>
                      <tbody>{e.demo(t).map(([k, v]) => (<tr key={k}><th style={{ width: 280 }}>{k}</th><td className="num">{v}</td></tr>))}</tbody>
                    </table>
                  </div>
                </div>
              )}
              {isOpen && (
                <div className="grid g2" style={{ marginTop: 10 }}>
                  <div className="code"><pre><code>{e.python}</code></pre></div>
                  <div>
                    <Link className="btn sm" to={e.lab.to}>Open {e.lab.label} →</Link>
                    <div className="small muted" style={{ marginTop: 8 }}>The interactive version of this equation runs in that module.</div>
                  </div>
                </div>
              )}
            </Panel>
          );
        })}
        {list.length === 0 && <Panel><div className="small muted">No equation matches “{q}”.</div></Panel>}
      </div>

      <Note kind="honest">Numerical examples use the linear schedule with T = 1000 unless the entry says otherwise, and are recomputed when you move the slider.</Note>

      <Arabic>
        <b>مكتبة المعادلات:</b> كل معادلة رئيسية في المعمل في مكان واحد — اسمها، رموزها، افتراضاتها، اشتقاقها، مثال رقمي متغيّر،
        كود بايثون، ولينك للاب اللي بتشتغل فيه. ابحث بالاسم أو الرمز، واحفظ اللي يهمك.
      </Arabic>

      <Pager prev={{ to: '/labs/modern-models', label: '18 · Modern Models' }} next={{ to: '/labs/challenges', label: '20 · Challenges' }} />
    </Lab>
  );
}
