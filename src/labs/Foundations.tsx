import React, { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { Arabic, CodeBlock, Lab, Note, Panel, Pager, Section, Seg, Slider, Stat } from '../components/ui';
import { Equation } from '../components/Eq';
import { TensorCanvas } from '../components/ImagePicker';
import { Quiz, type Question } from '../components/Quiz';
import { LineChart } from '../components/Plot';
import { makeSchedule, forwardSample } from '../lib/ddpm';
import { exampleImage, fmt } from '../lib/img';
import { RNG, mean } from '../lib/rng';

const S = makeSchedule('cosine', { T: 1000 });

const CHECK: Question[] = [
  {
    q: 'A discriminative model learns p(y|x). What does a generative model learn?',
    options: ['Also p(y|x), but with more parameters', 'p(x) — the distribution of the data itself', 'Only the mean of x', 'A fixed lookup table of the training set'],
    answer: 1,
    explain: 'Generative modelling is about the data distribution. Once you can sample from p(x), classification can be done by comparing likelihoods, but the object of interest is the distribution itself.',
  },
  {
    q: 'Why does diffusion add noise in many small steps instead of one large one?',
    options: ['Because one step is numerically impossible', 'Because each small step is a simple Gaussian that a network can learn to reverse', 'Because it makes training data larger', 'Because the GPU cannot add noise all at once'],
    answer: 1,
    explain: 'One big jump would require modelling a wildly multi-modal conditional in a single shot. Many small Gaussian steps keep each reverse move close to Gaussian, which is what makes the learned reverse tractable.',
  },
  {
    q: 'What does a VAE add to a plain autoencoder that diffusion later reuses?',
    options: ['A discriminator', 'A probability distribution over the latent space', 'Skip connections', 'A text encoder'],
    answer: 1,
    explain: 'The VAE encodes to a distribution, so the latent space is continuous and samplable. Stable Diffusion reuses exactly that idea: a VAE latent, then a diffusion model inside it.',
  },
  {
    q: 'What is the single question that diffusion answers?',
    options: ['How do we make a GAN train stably?', 'If adding noise is easy, can we learn to remove it?', 'How do we compress an image?', 'How do we label training data?'],
    answer: 1,
    explain: 'Adding noise is a known, parameter-free operation. The whole method is learning its inverse, step by step, and then starting from pure noise.',
  },
];

export default function Foundations() {
  const [model, setModel] = useState<'ae' | 'vae' | 'gan' | 'diff'>('diff');
  const [steps, setSteps] = useState(1);
  const x0 = useMemo(() => exampleImage('face', 32), []);
  const eps = useMemo(() => new RNG(11).normal(32 * 32), []);

  const chain = useMemo(() => {
    const n = Math.max(1, steps);
    const out: Float64Array[] = [];
    let x = Float64Array.from(x0);
    const r = new RNG(5);
    for (let i = 0; i < n; i++) {
      const beta = 1 / n;
      const a = Math.sqrt(1 - beta);
      const b = Math.sqrt(beta);
      const next = new Float64Array(x.length);
      const e = r.normal(x.length);
      for (let k = 0; k < x.length; k++) next[k] = a * x[k] + b * e[k];
      x = next;
      out.push(Float64Array.from(x));
    }
    return out;
  }, [steps, x0]);

  const jump = useMemo(() => forwardSample(x0, eps, 999, S), [x0, eps]);

  // a tiny "generator" that can only produce one Gaussian: shows mode collapse for real
  const collapse = useMemo(() => {
    const r = new RNG(3);
    const data: [number, number][] = [];
    for (let i = 0; i < 400; i++) {
      const c = i % 2 === 0 ? -1.6 : 1.6;
      data.push([c + r.gauss() * 0.3, r.gauss() * 0.3]);
    }
    const m = mean(data.map((d) => d[0]));
    const v = Math.sqrt(mean(data.map((d) => (d[0] - m) ** 2)));
    const gen: [number, number][] = Array.from({ length: 200 }, () => [m + r.gauss() * v * 0.35, r.gauss() * v * 0.35]);
    return { data, gen, m, v };
  }, []);

  const view = (a: ArrayLike<number>) => Array.from(a, (v) => Math.min(1, Math.max(0, v)));
  const toSvg = (p: [number, number]) => [300 + p[0] * 70, 130 - p[1] * 70];

  return (
    <Lab num="A" kicker="Course section A · slides 1–10" title="Foundations: what came before diffusion"
      lede="Before the maths, the map. What generative modelling is, the four families that led here, why one big jump does not work, and the single question diffusion answers.">

      <Section title="1 · Discriminative vs generative" tag="slide 3">
        <div className="grid g2">
          <Panel title="Discriminative" tag="p(y | x)">
            <div className="small" style={{ color: 'var(--text-2)' }}>
              Learns a boundary between classes. It can tell a cat from a dog and nothing else: given an image it answers a question,
              it cannot make one.
            </div>
            <Equation tex="f_\theta: x \mapsto y" />
          </Panel>
          <Panel title="Generative" tag="p(x)">
            <div className="small" style={{ color: 'var(--text-2)' }}>
              Learns the distribution of the data itself. From it you can sample new images, score existing ones, and — as a side effect — classify by
              asking which class makes an image more likely.
            </div>
            <Equation tex="x \sim p_\theta(x)" />
          </Panel>
        </div>
        <Note>Everything on this site is about the second object. The classification question is not the point.</Note>
      </Section>

      <Section title="2 · The lineage: four families" tag="slides 4–6">
        <Panel>
          <Seg value={model} onChange={setModel} options={[{ v: 'ae', l: 'Autoencoder' }, { v: 'vae', l: 'VAE' }, { v: 'gan', l: 'GAN' }, { v: 'diff', l: 'Diffusion' }]} />
          <div className="grid g2" style={{ marginTop: 12 }}>
            <div className="small" style={{ color: 'var(--text-2)' }}>
              {model === 'ae' && 'Encoder compresses to a latent, decoder reconstructs. It is a compression network: there is no distribution over the latent, so you cannot sample from it by picking a random point.'}
              {model === 'vae' && 'Same shape, but the encoder outputs a distribution (mean and variance). The latent space becomes continuous and samplable, and the decoder turns any point in it into an image. Stable Diffusion reuses exactly this idea.'}
              {model === 'gan' && 'A generator turns noise into images while a discriminator tries to spot fakes. Sharp results, unstable training: if the generator finds one convincing mode it can stop exploring — mode collapse, shown live below.'}
              {model === 'diff' && 'No adversary, no single jump. A fixed process destroys the image in small Gaussian steps, and a network learns to undo one step at a time. Training is a regression, so it is stable by construction.'}
            </div>
            <div className="scroll-x">
              <table>
                <thead><tr><th></th><th>latent</th><th>training</th><th>sampling</th><th>stability</th></tr></thead>
                <tbody>
                  <tr><td>Autoencoder</td><td>point</td><td>reconstruction</td><td>none</td><td>stable</td></tr>
                  <tr><td>VAE</td><td>distribution</td><td>ELBO</td><td>one pass</td><td>stable, blurry</td></tr>
                  <tr><td>GAN</td><td>noise vector</td><td>adversarial</td><td>one pass</td><td>unstable</td></tr>
                  <tr><td>Diffusion</td><td>noise → image</td><td>regression</td><td>many steps</td><td>stable, slow</td></tr>
                </tbody>
              </table>
            </div>
          </div>
        </Panel>

        <div className="grid g2" style={{ marginTop: 14 }}>
          <Panel title="Mode collapse, computed" tag="GAN failure">
            <svg className="viz" viewBox="0 0 600 260" style={{ background: 'var(--panel-2)', borderRadius: 10 }}>
              {collapse.data.map((p, i) => { const [x, y] = toSvg(p); return <circle key={i} cx={x} cy={y} r={1.6} fill="var(--muted)" opacity={0.55} />; })}
              {collapse.gen.map((p, i) => { const [x, y] = toSvg(p); return <circle key={`g${i}`} cx={x} cy={y} r={2.2} fill="var(--red)" opacity={0.8} />; })}
            </svg>
            <div className="legend"><span><i style={{ background: 'var(--muted)' }} />real data (two modes)</span><span><i style={{ background: 'var(--red)' }} />generator output</span></div>
            <div className="small muted">A generator that can only emit one Gaussian sits between the two modes and misses both. The numbers are computed, the failure is real.</div>
          </Panel>
          <Panel title="What a VAE gives diffusion" tag="slides 6 and 82–85">
            <div className="step"><span className="n">1</span><span>Encode an image to a latent of 4×64×64 instead of 3×512×512.</span></div>
            <div className="step"><span className="n">2</span><span>Run the diffusion process inside that latent — 48× fewer values per step.</span></div>
            <div className="step"><span className="n">3</span><span>Decode once at the end. The encoder is only needed for image-to-image.</span></div>
            <Link className="btn sm" to="/labs/latent-space" style={{ marginTop: 8 }}>Open the Latent Space lab →</Link>
          </Panel>
        </div>
      </Section>

      <Section title="3 · One big jump, or many small steps?" tag="slides 9, 27, 35">
        <Panel>
          <Slider label="number of steps to destroy the image" min={1} max={20} value={steps} onChange={setSteps} />
          <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit,minmax(86px,1fr))', marginTop: 10 }}>
            <div>
              <div className="tag">x₀</div>
              <TensorCanvas data={x0} w={32} h={32} scale={3} />
            </div>
            {chain.slice(0, 8).map((f, i) => (
              <div key={i}>
                <div className="tag">step {i + 1}</div>
                <TensorCanvas data={view(f)} w={32} h={32} scale={3} />
              </div>
            ))}
            {steps === 1 && (
              <div>
                <div className="tag">one jump</div>
                <TensorCanvas data={view(jump)} w={32} h={32} scale={3} />
              </div>
            )}
          </div>
          <div className="small" style={{ color: 'var(--text-2)', marginTop: 10 }}>
            With one step the image is destroyed instantly and the reverse problem is “produce a face from noise in one shot”.
            With twenty steps each transition is a small Gaussian nudge — easy to model, and the reverse of a small nudge is also small.
            That is the whole argument for a chain.
          </div>
        </Panel>
      </Section>

      <Section title="4 · The question that created diffusion" tag="slide 8">
        <Panel>
          <Equation tex="\underbrace{\text{add noise}}_{\text{known, parameter-free}}\;\Longrightarrow\;\underbrace{\text{remove noise}}_{\text{learn it}}" />
          <div className="small" style={{ color: 'var(--text-2)' }}>
            No adversary, no likelihood of the whole image at once. One regression: given a noisy image and the timestep, predict the noise that was added.
            Everything in sections B to K is a consequence of that single move.
          </div>
        </Panel>
      </Section>

      <Section title="5 · The code each family needs" tag="slides 4–6">
        <div className="grid g2">
          <Panel title="Autoencoder / VAE" tag="reconstruction objective">
            <CodeBlock lang="python" code={`# autoencoder
z = encoder(x); x_hat = decoder(z)
loss = F.mse_loss(x_hat, x)

# VAE: encode a distribution, sample, decode
mu, logvar = encoder(x).chunk(2, dim=1)
z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
loss = F.mse_loss(decoder(z), x) + kl(mu, logvar)`} />
          </Panel>
          <Panel title="GAN / diffusion" tag="adversarial vs regression">
            <CodeBlock lang="python" code={`# GAN
fake = G(torch.randn(b, 100))
loss_G = -D(fake).mean()
loss_D = -(D(real).log().mean() + (1 - D(fake)).log().mean())

# diffusion (one training step)
eps = torch.randn_like(x0); t = randint(0, T)
xt = abar[t].sqrt() * x0 + (1 - abar[t]).sqrt() * eps
loss = F.mse_loss(model(xt, t), eps)`} />
          </Panel>
        </div>
      </Section>

      <Section title="6 · Checkpoint" tag="slide 20 format">
        <Quiz id="section-a" title="Section A checkpoint" questions={CHECK} />
      </Section>

      <Arabic>
        <b>القسم الأول:</b> قبل الرياضيات، الخريطة. الفرق بين التمييز والتوليد، والأربع عائلات اللي وصلتنا للـdiffusion
        (Autoencoder → VAE → GAN → Diffusion)، وليه خطوة واحدة كبيرة مش بتنفع، والسؤال اللي بدأ كل حاجة:
        «لو إضافة الضوضاء سهلة، نقدر نتعلّم إزالتها؟»
      </Arabic>

      <Pager next={{ to: '/learn/noise', label: 'B · Noise & representation' }} />
    </Lab>
  );
}
