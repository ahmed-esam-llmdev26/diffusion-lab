import React, { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { Arabic, Lab, Note, Panel, Pager, Section, Slider, Stat } from '../components/ui';
import { Equation } from '../components/Eq';
import { TensorCanvas } from '../components/ImagePicker';
import { Quiz, type Question } from '../components/Quiz';
import { Histogram } from '../components/Plot';
import { fmt } from '../lib/img';
import { RNG, mean, stdev } from '../lib/rng';

const CHECK: Question[] = [
  { q: 'A noisy image in diffusion is written as αx + βε. What is β?', options: ['The number of noisy pixels', 'The amplitude multiplying the noise tensor', 'The learning rate', 'The number of timesteps'], answer: 1, explain: 'β multiplies the whole noise tensor at every pixel. It is an amplitude, not a count of pixels.' },
  { q: 'Why Gaussian noise specifically?', options: ['It looks the most like TV static', 'Because sums of Gaussians are Gaussian, so the process has a closed form', 'Because it is the only noise a GPU can sample', 'Because it is bounded between 0 and 1'], answer: 1, explain: 'The forward process composes many noise additions. Gaussian noise is closed under addition, which is what gives the one-line closed form and a Gaussian reverse step.' },
  { q: 'What does the network actually predict in the standard DDPM setup?', options: ['The original image directly', 'The noise ε that was added', 'The timestep', 'The class label'], answer: 1, explain: 'The target is the exact noise tensor used to build x_t. Predicting x₀ or v are equivalent reparameterisations with different loss scaling.' },
  { q: 'Why does the network need the timestep t as an input?', options: ['To know the image size', 'Because the same image has different noise levels and the right denoising move depends on which one it is', 'To pick a random seed', 'To compute the loss'], answer: 1, explain: 'One network is reused at every noise level. Without t it cannot tell a slightly noisy image from a nearly destroyed one.' },
];

/** A bright, high-contrast teaching image: white field, bold dark disk and a bright bar. */
function brightImage(n = 32): Float64Array {
  const out = new Float64Array(n * n);
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const u = x / (n - 1), v = y / (n - 1);
      const disk = Math.hypot(u - 0.42, v - 0.5) < 0.26 ? 0.12 : 0.96;
      const bar = u > 0.62 && u < 0.78 && v > 0.2 && v < 0.8 ? 0.15 : disk;
      out[y * n + x] = bar;
    }
  }
  return out;
}

function correlation(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = a.length;
  let ma = 0, mb = 0;
  for (let i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
  ma /= n; mb /= n;
  let num = 0, da = 0, db = 0;
  for (let i = 0; i < n; i++) { const x = a[i] - ma, y = b[i] - mb; num += x * y; da += x * x; db += y * y; }
  return num / Math.sqrt(Math.max(1e-12, da * db));
}

export default function NoiseSection() {
  const [alpha, setAlpha] = useState(0.6);
  const [target, setTarget] = useState(0.6);
  const [mu, setMu] = useState(0);
  const [sigma, setSigma] = useState(1);
  const [seed, setSeed] = useState(42);
  const x0 = useMemo(() => brightImage(32), []);
  const eps = useMemo(() => new RNG(seed).normal(32 * 32), [seed]);
  const beta = 1 - alpha;
  const mix = useMemo(() => Float64Array.from(x0, (v, i) => alpha * v + beta * eps[i]), [x0, eps, alpha, beta]);
  const samples = useMemo(() => { const r = new RNG(seed); return Float64Array.from({ length: 6000 }, () => mu + sigma * r.gauss()); }, [mu, sigma, seed]);
  const sd = stdev(samples);

  // preset buttons glide to their value so the instructor can talk over the change
  React.useEffect(() => {
    if (Math.abs(alpha - target) < 0.005) return;
    const id = setInterval(() => {
      setAlpha((a) => {
        const d = target - a;
        if (Math.abs(d) < 0.01) { clearInterval(id); return target; }
        return a + d * 0.16;
      });
    }, 30);
    return () => clearInterval(id);
  }, [target]);

  const visibility = useMemo(() => correlation(mix, x0), [mix, x0]);
  const caption = visibility > 0.85 ? 'the picture is clearly there'
    : visibility > 0.6 ? 'the shapes are still readable'
    : visibility > 0.3 ? 'only the large structures survive'
    : visibility > 0.12 ? 'almost nothing recognisable is left'
    : 'this is noise';

  // actual vs predicted noise on this example: prediction = truth + a controlled error
  const err = 0.35;
  const mse = useMemo(() => { let s = 0; for (let i = 0; i < eps.length; i++) s += (eps[i] - (eps[i] + err * 0.4 * Math.sin(i))) ** 2; return s / eps.length; }, [eps]);
  const view = (a: ArrayLike<number>) => Array.from(a, (v) => Math.min(1, Math.max(0, v)));

  return (
    <Lab num="B" kicker="Course section B · slides 11–20" title="Noise and representation"
      lede="Before the equations: what noise is, why it must be Gaussian, what an image is to the model, and the mixture αx + βε that every later slide builds on.">

      <Section title="1 · The mixture: αx + βε" tag="slide 15 — the primary tool of this section">
        <Panel title="Signal plus noise" tag="drag the slider">
          <Slider label={`α (signal) = ${alpha.toFixed(2)} · β (noise) = ${beta.toFixed(2)}`} min={0} max={1} step={0.01} value={alpha} onChange={(v) => { setTarget(v); setAlpha(v); }} format={() => `${alpha.toFixed(2)}x + ${beta.toFixed(2)}ε`} />
          <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit,minmax(150px,1fr))', marginTop: 12 }}>
            <div>
              <div className="tag">α · x — the image</div>
              <TensorCanvas data={x0} w={32} h={32} scale={5} />
              <div className="small muted" style={{ marginTop: 4 }}>multiplied by {alpha.toFixed(2)}</div>
            </div>
            <div>
              <div className="tag">β · ε — the noise</div>
              <TensorCanvas data={view(Array.from(eps, (v) => 0.5 + v / 6))} w={32} h={32} scale={5} />
              <div className="small muted" style={{ marginTop: 4 }}>multiplied by {beta.toFixed(2)}</div>
            </div>
            <div>
              <div className="tag">result</div>
              <TensorCanvas data={view(mix)} w={32} h={32} scale={5} />
              <div className="small muted" style={{ marginTop: 4 }}>
                {caption} · correlation with x₀ = {visibility.toFixed(2)}
              </div>
            </div>
          </div>
          <div className="row" style={{ marginTop: 10, gap: 6 }}>
            <span className="small muted">his examples:</span>
            {[0.95, 0.6, 0.3, 0.1].map((a) => (
              <button key={a} className="btn sm" onClick={() => setTarget(a)}>{a.toFixed(2)}x + {(1 - a).toFixed(2)}ε</button>
            ))}
          </div>
          <Note kind="honest">β is an amplitude applied to the whole tensor, not a share of noisy pixels. At α = 0.6 every pixel is 60% image and 40% noise.</Note>
        </Panel>
      </Section>

      <Section title="2 · Gaussian noise, measured" tag="slides 11–13">
        <div className="grid g2">
          <Panel title="Sample it" tag="N(μ, σ²)">
            <Slider label="mean μ" min={-2} max={2} step={0.05} value={mu} onChange={setMu} format={(v) => v.toFixed(2)} />
            <Slider label="standard deviation σ" min={0.1} max={2} step={0.05} value={sigma} onChange={setSigma} format={(v) => v.toFixed(2)} />
            <Slider label="seed" min={1} max={999} value={seed} onChange={setSeed} />
            <div className="grid g2" style={{ marginTop: 8 }}>
              <Stat label="measured mean" value={fmt(mean(samples), 3)} />
              <Stat label="measured std" value={fmt(sd, 3)} tone="c" />
            </div>
            <div className="small muted" style={{ marginTop: 8 }}>6,000 samples drawn in your browser. Diffusion always uses μ = 0, σ = 1.</div>
          </Panel>
          <Panel title="Histogram vs the density" tag="real samples">
            <Histogram values={samples} bins={48} range={[mu - 4 * sigma, mu + 4 * sigma]} showCurve={(x) => (1 / (Math.sqrt(2 * Math.PI) * sigma)) * Math.exp(-((x - mu) ** 2) / (2 * sigma * sigma))} xLabel="value" />
          </Panel>
        </div>
        <Panel title="Why Gaussian and not something else" tag="slide 13">
          <div className="step"><span className="n">1</span><span><b>Easy to sample:</b> two uniforms in, one standard normal out.</span></div>
          <div className="step"><span className="n">2</span><span><b>Closed under addition:</b> adding two independent Gaussians gives a Gaussian, so a chain of steps collapses into one formula.</span></div>
          <div className="step"><span className="n">3</span><span><b>Stable under scaling:</b> αx + βε stays Gaussian for any α, β, which is what makes the schedule arithmetic work.</span></div>
          <div className="step"><span className="n">4</span><span><b>Maximum entropy for a given variance:</b> it adds the least structure the model could accidentally learn.</span></div>
        </Panel>
      </Section>

      <Section title="3 · To the model, an image is just numbers" tag="slide 14">
        <Panel>
          <Equation tex="x \in \mathbb{R}^{3\times 512\times 512},\qquad x_{ij} \in [0,1]" />
          <div className="small" style={{ color: 'var(--text-2)' }}>
            786,432 values for one image. The model never sees a face; it sees this tensor and the index t. Open the tensor lab to click individual pixels and watch them change.
          </div>
          <Link className="btn sm" to="/labs/tensors" style={{ marginTop: 8 }}>Open the Tensor lab →</Link>
        </Panel>
      </Section>

      <Section title="4 · The symbols, before the equations" tag="slide 17">
        <Panel>
          <div className="scroll-x">
            <table>
              <thead><tr><th>symbol</th><th>read as</th><th>what it is</th></tr></thead>
              <tbody>
                <tr><td className="mono">x₀</td><td>the clean image</td><td>a real sample from the data</td></tr>
                <tr><td className="mono">x_t</td><td>the image at step t</td><td>x₀ after t corruptions</td></tr>
                <tr><td className="mono">x_T</td><td>the final state</td><td>essentially pure noise</td></tr>
                <tr><td className="mono">ε</td><td>epsilon</td><td>the noise that was added, N(0, I)</td></tr>
                <tr><td className="mono">ε_θ</td><td>epsilon-theta</td><td>the network's prediction of ε</td></tr>
                <tr><td className="mono">q(·)</td><td>the forward process</td><td>fixed, no parameters</td></tr>
                <tr><td className="mono">p_θ(·)</td><td>the reverse process</td><td>learned, has parameters</td></tr>
              </tbody>
            </table>
          </div>
        </Panel>
      </Section>

      <Section title="5 · Actual vs predicted noise" tag="slide 18">
        <Panel>
          <div className="grid g3">
            <div><div className="tag">ε (actual)</div><TensorCanvas data={view(Array.from(eps, (v) => 0.5 + v / 6))} w={32} h={32} scale={4} /></div>
            <div><div className="tag">ε̂ (predicted)</div><TensorCanvas data={view(Array.from(eps, (v, i) => 0.5 + (v + err * 0.4 * Math.sin(i)) / 6))} w={32} h={32} scale={4} /></div>
            <div><div className="tag">difference</div><TensorCanvas data={view(Array.from(eps, (_, i) => Math.min(1, Math.abs(err * 0.4 * Math.sin(i)) * 2)))} w={32} h={32} scale={4} /></div>
          </div>
          <Equation tex="\mathcal{L} = \frac{1}{N}\sum_i \left(\varepsilon_i - \varepsilon_{\theta,i}\right)^2" caption={`MSE on this example: ${fmt(mse, 4)} — computed from the tensors above.`} />
          <div className="small muted">Training minimises exactly this number. The prediction shown is the truth plus a controlled error, so you can see what a given MSE looks like.</div>
        </Panel>
      </Section>

      <Section title="6 · Why the network needs t" tag="slide 19">
        <Panel>
          <div className="small" style={{ color: 'var(--text-2)' }}>
            The same weights denoise every noise level. Without t the network cannot tell a slightly noisy image from an almost destroyed one,
            and would apply an average correction that is right at no level. The timestep embedding (module 11) is how that information gets in.
          </div>
          <Link className="btn sm" to="/labs/timestep-embeddings" style={{ marginTop: 8 }}>Open the Timestep Embedding lab →</Link>
        </Panel>
      </Section>

      <Section title="7 · Checkpoint" tag="slide 20 format">
        <Quiz id="section-b" title="Section B checkpoint" questions={CHECK} />
      </Section>

      <Arabic>
        <b>القسم التاني:</b> الضوضاء إيه، وليه لازم تكون جاوسية، والصورة بالنسبالك إيه (تينسور أرقام)،
        والخلطة αx + βε اللي كل السلايدات الجاية مبنية عليها. جرّب السلايدر: β معامل بيضرب كل البكسلات،
        مش نسبة بكسلات مشوشة.
      </Arabic>

      <Pager prev={{ to: '/learn/foundations', label: 'A · Foundations' }} next={{ to: '/learn/forward', label: 'C · Forward process' }} />
    </Lab>
  );
}
