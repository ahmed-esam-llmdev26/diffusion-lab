import React from 'react';
import { Arabic, Lab, Note, Panel, Pager, Section, useApp } from '../components/ui';

const PAPERS = [
  { t: 'Denoising Diffusion Probabilistic Models', a: 'Ho, Jain, Abbeel (2020)', u: 'https://arxiv.org/abs/2006.11239', w: 'Forward/reverse processes, L_simple, ε-prediction, the reweighting argument.' },
  { t: 'Improved Denoising Diffusion Probabilistic Models', a: 'Nichol, Dhariwal (2021)', u: 'https://arxiv.org/abs/2102.09672', w: 'Cosine schedule, learned variances, v-prediction.' },
  { t: 'Denoising Diffusion Implicit Models', a: 'Song, Meng, Ermon (2020)', u: 'https://arxiv.org/abs/2010.02502', w: 'DDIM updates, the η parameter, deterministic sampling.' },
  { t: 'High-Resolution Image Synthesis with Latent Diffusion Models', a: 'Rombach et al. (2021)', u: 'https://arxiv.org/abs/2112.10752', w: 'Latent diffusion, VAE compression, cross-attention conditioning.' },
  { t: 'Classifier-Free Diffusion Guidance', a: 'Ho, Salimans (2022)', u: 'https://arxiv.org/abs/2207.12598', w: 'The guidance formula used in module 09 and 16.' },
  { t: 'Scalable Diffusion Models with Transformers', a: 'Peebles, Xie (2022)', u: 'https://arxiv.org/abs/2212.09748', w: 'DiT, patchify, adaLN-Zero.' },
  { t: 'Flow Matching for Generative Modeling', a: 'Lipman et al. (2022)', u: 'https://arxiv.org/abs/2210.02747', w: 'Velocity objective, conditional flow matching.' },
  { t: 'Flow Straight and Fast: Rectified Flow', a: 'Liu, Gong, Liu (2022)', u: 'https://arxiv.org/abs/2209.03003', w: 'Reflow, straight paths, few-step sampling.' },
  { t: 'DPM-Solver: A Fast ODE Solver for Diffusion Models', a: 'Lu et al. (2022)', u: 'https://arxiv.org/abs/2206.00927', w: 'The half-log-SNR parameterisation used in module 12.' },
  { t: 'Understanding Diffusion Models: A Unified Perspective', a: 'Luo (2022)', u: 'https://arxiv.org/abs/2208.11970', w: 'The ELBO derivation in module 15, written out step by step.' },
  { t: 'Scaling Rectified Flow Transformers for High-Resolution Image Synthesis', a: 'Esser et al. (2024)', u: 'https://arxiv.org/abs/2403.03206', w: 'MMDiT and rectified flow at scale (mentioned in module 18).' },
];

const DOCS = [
  { t: 'Hugging Face Diffusers documentation', u: 'https://huggingface.co/docs/diffusers/index', w: 'Scheduler implementations, pipeline structure, model cards.' },
  { t: 'CompVis/stable-diffusion', u: 'https://github.com/CompVis/stable-diffusion', w: 'The reference implementation of the SD pipeline and its defaults.' },
];

const GLOSSARY = [
  ['β_t', 'Per-step noise variance of the forward process.'],
  ['α_t', '1 − β_t.'],
  ['ᾱ_t', 'Cumulative product of α_s for s ≤ t: the surviving signal variance.'],
  ['√ᾱ_t, √(1−ᾱ_t)', 'Signal and noise amplitudes. These, not the variances, multiply the tensors.'],
  ['ε', 'The noise sample added during training; the regression target of L_simple.'],
  ['x̂₀', 'The model\'s estimate of the clean sample implied by its noise prediction.'],
  ['β̃_t', 'Posterior variance of q(x_{t−1} | x_t, x₀), used as the DDPM reverse variance.'],
  ['NFE', 'Number of function evaluations — how many times the network is called during sampling.'],
  ['CFG', 'Classifier-free guidance: ε̂ = ε_∅ + w(ε_c − ε_∅).'],
  ['DDIM', 'A non-Markovian sampler with a deterministic η = 0 limit.'],
  ['DiT', 'Diffusion Transformer: patch tokens plus adaLN-Zero conditioning.'],
  ['VAE', 'Variational autoencoder; in latent diffusion it maps images to a 4-channel latent and back.'],
  ['LoRA', 'Low-rank adaptation: ΔW = BA with W frozen.'],
];

export default function References() {
  const { prefs } = useApp();
  return (
    <Lab num="20" kicker="Practice" title="References & Glossary"
      lede="Every equation on this site follows one of these sources. Links were checked when this build was published.">

      <Section title="Papers" tag="primary sources">
        <Panel>
          <div className="col" style={{ gap: 10 }}>
            {PAPERS.map((p) => (
              <div key={p.u}>
                <a href={p.u} target="_blank" rel="noreferrer" style={{ fontWeight: 600, color: 'var(--violet)' }}>{p.t}</a>
                <div className="small muted">{p.a} · <span className="mono">{p.u}</span></div>
                <div className="small" style={{ color: 'var(--text-2)' }}>{p.w}</div>
              </div>
            ))}
          </div>
        </Panel>
      </Section>

      <Section title="Documentation and code" tag="implementation references">
        <Panel>
          <div className="col" style={{ gap: 10 }}>
            {DOCS.map((p) => (
              <div key={p.u}>
                <a href={p.u} target="_blank" rel="noreferrer" style={{ fontWeight: 600, color: 'var(--cyan)' }}>{p.t}</a>
                <div className="small muted"><span className="mono">{p.u}</span></div>
                <div className="small" style={{ color: 'var(--text-2)' }}>{p.w}</div>
              </div>
            ))}
          </div>
        </Panel>
      </Section>

      <Section title="Glossary" tag="symbols used here">
        <Panel>
          <div className="scroll-x">
            <table>
              <tbody>
                {GLOSSARY.map(([k, v]) => (
                  <tr key={k}><th style={{ width: 160 }}>{k}</th><td>{v}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      </Section>

      <Section title="What is real on this site, and what is a stand-in" tag="read this">
        <Panel>
          <div className="col" style={{ gap: 8 }}>
            <div className="small"><b>Real computation (Mode A):</b> every schedule, coefficient, noise sample, histogram, tensor value, attention matrix, LoRA product, edge map and the toy denoiser's training run are computed in your browser from the code in this bundle.</div>
            <div className="small"><b>Real model weights:</b> only the toy 16×16 MLP, trained live in the training lab (about 100k parameters, synthetic shapes).</div>
            <div className="small"><b>Stand-ins, labelled where they appear:</b> the CLIP text encoder (hash projection), the U-Net (toy MLP), the VAE encoder/decoder (block average/upsample), the LoRA matrices (random), the attention projections (random).</div>
            <div className="small"><b>Not available in this deployment:</b> a GPU model backend, so there are no generated photographs, no model-download-based comparisons, and no claimed benchmark numbers.</div>
            <div className="small"><b>Never fabricated:</b> loss curves, sample counts, runtimes, NFE counts and validation losses are measured at the moment you press the button.</div>
          </div>
          <Note kind="honest">
            Where the honest thing was to show a mechanism rather than a result, the page shows the mechanism and says so — for example the ControlNet tab
            shows the conditioning signal and the injection equation instead of inventing a conditioned image.
          </Note>
        </Panel>
      </Section>

      <Section title="Your data" tag="local only">
        <Panel>
          <div className="small" style={{ color: 'var(--text-2)' }}>
            Progress, quiz results, theme, language and experiment settings live in this browser's localStorage under <span className="mono">diffusion-lab/v1</span>.
            Uploaded images are read locally with the File API and never leave the page. There is no analytics and no backend.
          </div>
          <div className="grid g3" style={{ marginTop: 10 }}>
            <div className="panel tight"><div className="small muted">Modules visited</div><div className="mono">{prefs.visited.filter((v) => v !== '/').length}</div></div>
            <div className="panel tight"><div className="small muted">Quiz sets submitted</div><div className="mono">{Object.keys(prefs.quizzes).length}</div></div>
            <div className="panel tight"><div className="small muted">Bookmarks</div><div className="mono">{prefs.bookmarks.length}</div></div>
          </div>
        </Panel>
      </Section>

      <Arabic>
        <b>المصادر:</b> كل معادلة هنا مبنية على ورقة من الأوراق المذكورة فوق (DDPM، iDDPM، DDIM، LDM، CFG، DiT، flow matching، rectified flow، DPM-Solver).
        وفي قسم «إيه الحقيقي وإيه البديل» مكتوب بالتفصيل: الحسابات كلها حقيقية، لكن الشبكات الكبيرة (CLIP، U-Net، VAE) مستبدلة بنماذج تعليمية صغيرة،
        ومفيش أي نتايج أو أرقام مختلقة.
      </Arabic>

      <Pager prev={{ to: '/labs/challenges', label: '20 · Challenges' }} next={{ to: '/', label: 'Back to the roadmap' }} />
    </Lab>
  );
}
