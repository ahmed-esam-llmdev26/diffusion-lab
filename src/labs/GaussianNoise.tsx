import React, { useMemo, useState } from 'react';
import { Arabic, Lab, Note, Panel, Pager, Section, Seg, Slider, Stat } from '../components/ui';
import { TensorCanvas } from '../components/ImagePicker';
import { Histogram } from '../components/Plot';
import { Equation } from '../components/Eq';
import { RNG, mean, variance } from '../lib/rng';
import { fmt } from '../lib/img';

type Dist = 'gaussian' | 'uniform' | 'saltpepper';

export default function GaussianNoise() {
  const [dist, setDist] = useState<Dist>('gaussian');
  const [mu, setMu] = useState(0);
  const [sigma, setSigma] = useState(1);
  const [seed, setSeed] = useState(42);
  const [size, setSize] = useState(24);
  const [count, setCount] = useState(6000);

  const { image, samples } = useMemo(() => {
    const rng = new RNG(seed);
    const n = size * size;
    const vals = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      if (dist === 'gaussian') vals[i] = mu + sigma * rng.gauss();
      else if (dist === 'uniform') vals[i] = rng.uniformRange(-Math.sqrt(3) * sigma + mu, Math.sqrt(3) * sigma + mu);
      else vals[i] = rng.uniform() < 0.08 ? (rng.uniform() < 0.5 ? 0 : 1) : 0.5;
    }
    const big = new Float64Array(count);
    for (let i = 0; i < count; i++) {
      if (dist === 'gaussian') big[i] = mu + sigma * rng.gauss();
      else if (dist === 'uniform') big[i] = rng.uniformRange(-Math.sqrt(3) * sigma + mu, Math.sqrt(3) * sigma + mu);
      else big[i] = rng.uniform() < 0.08 ? (rng.uniform() < 0.5 ? 0 : 1) : 0.5;
    }
    return { image: vals, samples: big };
  }, [dist, mu, sigma, seed, size, count]);

  const m = mean(samples);
  const v = variance(samples);
  const sd = Math.sqrt(v);
  const display = useMemo(() => {
    // map the noise image into [0,1] for display: v' = 0.5 + v / (4σ) clipped
    const s = Math.max(0.2, sigma * 2);
    return Array.from(image, (x) => Math.min(1, Math.max(0, 0.5 + (x - mu) / (4 * s))));
  }, [image, sigma, mu]);

  const pdf = (x: number) => (1 / (Math.sqrt(2 * Math.PI) * sigma)) * Math.exp(-((x - mu) ** 2) / (2 * sigma * sigma));
  const range: [number, number] = dist === 'saltpepper' ? [-0.1, 1.1] : [mu - 4 * Math.max(0.1, sigma), mu + 4 * Math.max(0.1, sigma)];

  return (
    <Lab num="03" kicker="Foundations · probability" title="Gaussian Noise Lab"
      lede="Diffusion models are built out of one primitive: independent Gaussian noise. Generate it for real, measure it, and see exactly which statistical facts the forward and reverse processes rely on.">

      <div className="grid g3">
        <Panel title="Distribution" tag="sample generator">
          <Seg value={dist} onChange={setDist} options={[{ v: 'gaussian', l: 'Gaussian' }, { v: 'uniform', l: 'Uniform' }, { v: 'saltpepper', l: 'Salt & pepper' }]} />
          <div style={{ height: 10 }} />
          <Slider label="mean μ" min={-3} max={3} step={0.05} value={mu} onChange={setMu} format={(x) => fmt(x, 2)} />
          <Slider label="std σ" min={0.05} max={3} step={0.05} value={sigma} onChange={setSigma} format={(x) => fmt(x, 2)} />
          <Slider label="seed" min={1} max={999} value={seed} onChange={setSeed} />
          <div className="row" style={{ marginTop: 6 }}>
            <button className="btn sm" onClick={() => setSeed(Math.floor(Math.random() * 999) + 1)}>New seed</button>
          </div>
        </Panel>
        <Panel title="Noise tensor" tag={`${size}×${size}`}>
          <Slider label="image size" min={8} max={40} step={4} value={size} onChange={setSize} />
          <div style={{ marginTop: 8 }}>
            <TensorCanvas data={display} w={size} h={size} scale={Math.max(4, Math.floor(200 / size))} grid={size <= 16} />
          </div>
          <div className="small muted" style={{ marginTop: 6 }}>Display is rescaled around μ; the stored values are the raw samples.</div>
        </Panel>
        <Panel title="Measured statistics" tag="not assumed">
          <div className="grid g2">
            <Stat label="sample mean" value={fmt(m)} tone="c" />
            <Stat label="sample std" value={fmt(sd)} tone="g" />
            <Stat label="sample var" value={fmt(v)} tone="a" />
            <Stat label="n samples" value={count.toLocaleString()} />
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            Target μ = {fmt(mu, 2)}, σ = {fmt(sigma, 2)}. With {count.toLocaleString()} samples the standard error of the mean is
            about {fmt(sigma / Math.sqrt(count), 4)}.
          </div>
        </Panel>
      </div>

      <Section title="Histogram against the theoretical density" tag="real samples">
        <Panel>
          <Slider label="sample count" min={500} max={40000} step={500} value={count} onChange={setCount} format={(x) => x.toLocaleString()} />
          <Histogram values={samples} bins={56} range={range} showCurve={dist === 'gaussian' ? pdf : undefined} xLabel="value" />
          <div className="small muted">
            {dist === 'gaussian'
              ? 'The bars are counts of the samples actually drawn; the curve is the analytic N(μ, σ²) density. They converge as n grows.'
              : dist === 'uniform' ? 'A uniform distribution with the same variance (width 2√3σ) — flatter, and with hard edges the Gaussian does not have.' : 'Salt & pepper: 8% of pixels are forced to 0 or 1. This is not the noise diffusion uses; it is here so you can see the difference.'}
          </div>
        </Panel>
      </Section>

      <Section title="Why standard Gaussian noise?" tag="derivation">
        <div className="grid g2">
          <Panel title="1 · It is closed under addition">
            <Equation tex="\varepsilon_1,\varepsilon_2 \sim \mathcal{N}(0, I) \;\Rightarrow\; a\,\varepsilon_1 + b\,\varepsilon_2 \sim \mathcal{N}\!\left(0, (a^2+b^2) I\right)" />
            <p className="small">
              The forward process adds noise {`T`} times in a row. If every increment is Gaussian, the sum is Gaussian too, so
              q(x<sub>t</sub> | x<sub>0</sub>) has a closed form instead of a {`T`}-fold convolution. That is the whole reason
              the closed form in module 06 exists.
            </p>
          </Panel>
          <Panel title="2 · The reverse step stays Gaussian">
            <Equation tex="q(x_{t-1}\mid x_t, x_0) = \mathcal{N}\!\left(\tilde\mu_t(x_t,x_0),\, \tilde\beta_t I\right)" />
            <p className="small">
              With small β<sub>t</sub>, the posterior over the previous state given the current one and x<sub>0</sub> is also Gaussian with a
              known variance β̃<sub>t</sub>. A network then only has to predict the mean (equivalently, ε), not a whole distribution.
            </p>
          </Panel>
        </div>
        <Note kind="honest">
          Gaussian noise is a modelling choice, not a law of nature. Flow matching and rectified flow (module 18) keep the same
          Gaussian conditional paths but train on velocity instead of noise; other generative families use different corruption processes entirely.
        </Note>
      </Section>

      <Section title="Raw samples" tag="numbers">
        <Panel>
          <div className="mono small scroll-x" style={{ whiteSpace: 'nowrap' }}>
            [{Array.from(image.slice(0, 10), (x) => fmt(x, 3)).join(', ')}, …]
          </div>
          <div className="small muted" style={{ marginTop: 6 }}>
            First row of the {size}×{size} tensor with seed {seed}. The same seed reproduces exactly these numbers.
          </div>
        </Panel>
      </Section>

      <Arabic>
        <b>ليه الضوضاء الجاوسية بالتحديد؟</b> لأن مجموع متغيرات جاوسية يفضل جاوسي، فالانتقال من الصورة الأصلية لأي خطوة t ليه صيغة مقفولة
        بدون ما نحسب T خطوة. وكمان الانتقال العكسي (من x_t لـ x_(t−1)) يفضل جاوسي بتباين معروف، فالشبكة بتتعلم تتوقع المتوسط بس.
        جرّب الـuniform وشوف الفرق في الهيستوجرام.
      </Arabic>

      <Pager prev={{ to: '/labs/tensors', label: '02 · Tensors' }} next={{ to: '/labs/forward-diffusion', label: '04 · Forward Diffusion' }} />
    </Lab>
  );
}
