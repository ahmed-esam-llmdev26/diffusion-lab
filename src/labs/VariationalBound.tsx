import React, { useMemo, useState } from 'react';
import { Arabic, CodeBlock, Lab, Note, Panel, Pager, Section, Slider, Stat } from '../components/ui';
import { Equation } from '../components/Eq';
import { LineChart, Bars } from '../components/Plot';
import { makeSchedule } from '../lib/ddpm';
import { fmt } from '../lib/img';

export default function VariationalBound() {
  const [T, setT] = useState(200);
  const [delta, setDelta] = useState(0.35);
  const sched = useMemo(() => makeSchedule('cosine', { T }), [T]);

  // KL between q(x_{t-1}|x_t,x0) and p_θ with a mean error δ and the true posterior variance
  const terms = useMemo(() => {
    const kl: number[] = [];
    const weight: number[] = [];
    for (let t = 1; t < T; t++) {
      const varq = sched.posteriorVar[t];
      kl.push((delta * delta) / (2 * varq));
      // the coefficient that appears when the VLB is rewritten as a weighted noise MSE (Ho et al. eq. 15)
      const beta = sched.beta[t];
      const a = sched.alpha[t];
      const ab = sched.alphaBar[t];
      weight.push((beta * beta) / (2 * (1 - beta) * a * (1 - ab)));
    }
    return { kl, weight };
  }, [sched, delta, T]);

  const totalKL = terms.kl.reduce((a, b) => a + b, 0);
  const weighted = terms.kl.map((k, i) => k * terms.weight[i]);
  const totalWeighted = weighted.reduce((a, b) => a + b, 0);

  const sample = [1, Math.floor(T * 0.1), Math.floor(T * 0.3), Math.floor(T * 0.5), Math.floor(T * 0.75), T - 1];

  return (
    <Lab num="15" kicker="Theory" title="The Variational Bound"
      lede="The simple MSE objective is not arbitrary: it is the variational lower bound with its per-timestep weights thrown away. This page computes both, term by term.">

      <Panel title="Where the loss comes from" tag="derivation">
        <Equation tex="\log p(x_0) \;\ge\; \mathbb{E}_q\left[\log p(x_0\mid x_1)\right] - D_{KL}\!\left(q(x_T\mid x_0)\,\|\,p(x_T)\right) - \sum_{t=2}^{T} D_{KL}\!\left(q(x_{t-1}\mid x_t,x_0)\,\|\,p_\theta(x_{t-1}\mid x_t)\right)" />
        <div className="grid g3">
          <div className="step"><span className="n">1</span><span><b>Reconstruction</b> term: how well x₀ is recovered from x₁. In DDPM it is a discretised Gaussian likelihood.</span></div>
          <div className="step"><span className="n">2</span><span><b>Prior</b> term: q(x_T|x₀) against N(0, I). With a good schedule this is nearly zero, and DDPM drops it.</span></div>
          <div className="step"><span className="n">3</span><span><b>KL terms</b>: each reverse step against the true posterior. These are the terms that train the network.</span></div>
        </div>
      </Panel>

      <Section title="Each KL term, computed" tag="closed form">
        <div className="grid g2">
          <Panel title="The KL in closed form" tag="fixed variance">
            <Equation tex="D_{KL}\!\left(\mathcal{N}(\tilde\mu,\tilde\beta)\,\|\,\mathcal{N}(\mu_\theta,\tilde\beta)\right) = \frac{(\tilde\mu-\mu_\theta)^2}{2\tilde\beta}" />
            <div className="small muted">
              DDPM fixes p_θ's variance to the posterior variance β̃_t, which collapses the KL to a scaled squared error in the mean — and the mean error
              is proportional to the noise-prediction error. That is the bridge from the VLB to the MSE loss.
            </div>
            <Slider label="mean error δ" min={0.01} max={1.5} step={0.01} value={delta} onChange={setDelta} format={(v) => v.toFixed(2)} />
            <Slider label="T" min={50} max={1000} step={50} value={T} onChange={setT} />
          </Panel>
          <Panel title="Terms across the schedule" tag="log scale">
            <LineChart yLog series={[
              { name: 'KL_t (unweighted)', color: 'var(--violet)', points: terms.kl.map((v, i) => [i + 1, Math.max(1e-12, v)] as [number, number]) },
              { name: 'L_simple contribution', color: 'var(--cyan)', points: weighted.map((v, i) => [i + 1, Math.max(1e-12, v)] as [number, number]) },
            ]} xLabel="timestep t" yLabel="value" height={230} />
          </Panel>
        </div>
        <div className="grid g4" style={{ marginTop: 12 }}>
          <Stat label="Σ KL_t" value={fmt(totalKL, 2)} />
          <Stat label="Σ weighted" value={fmt(totalWeighted, 2)} tone="c" />
          <Stat label="max KL_t at t" value={String(terms.kl.indexOf(Math.max(...terms.kl)) + 1)} tone="a" />
          <Stat label="max weight at t" value={String(terms.weight.indexOf(Math.max(...terms.weight)) + 1)} tone="g" />
        </div>
      </Section>

      <Section title="The reweighting that changed everything" tag="Ho et al. 2020, §3.4">
        <div className="grid g2">
          <Panel title="VLB weights" tag="from the derivation">
            <Equation tex="L_{t} = \frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}\,\mathbb{E}\left\|\varepsilon-\varepsilon_\theta\right\|^2" />
            <div className="small muted">
              These weights blow up as t → 0 because β̃_t is tiny there. The VLB therefore spends most of its capacity on imperceptible low-noise detail.
            </div>
          </Panel>
          <Panel title="Simple loss" tag="what everyone trains with">
            <Equation tex="L_{\text{simple}} = \mathbb{E}_{t}\left\|\varepsilon-\varepsilon_\theta\right\|^2 \quad\text{(weights = 1)}" />
            <div className="small muted">
              Dropping the weights emphasises the large-t, high-noise terms, where the model has to learn global structure.
              The paper reports this produces better samples than the exact bound — a rare case where optimising the wrong objective works better.
            </div>
          </Panel>
        </div>
        <Panel title="Per-term comparison" tag="same δ, same schedule">
          <Bars items={sample.map((t) => ({
            label: `t=${t}`,
            value: terms.kl[Math.max(0, t - 1)] ?? 0,
            color: 'var(--violet)',
          }))} />
          <div className="small muted" style={{ marginTop: 8 }}>Unweighted KL (log-ish scale would flatter it): the smallest-t terms dominate the sum by orders of magnitude.</div>
        </Panel>
      </Section>

      <Section title="Code" tag="both objectives">
        <div className="grid g2">
          <Panel title="Exact VLB term" tag="rarely used in practice">
            <CodeBlock lang="python" code={`# per-sample KL for a fixed-variance reverse step
var_q = posterior_variance[t]                  # (B,1,1,1)
mean_q = posterior_mean(x0, xt, t)             # closed form
mean_p = predicted_mean(xt, t)                 # from the model
kl_t = ((mean_q - mean_p) ** 2).sum() / (2 * var_q)

# full bound: reconstruction + prior + sum of KL terms
vlb = recon_term + prior_term + kl_t.sum(dim=0)`} />
          </Panel>
          <Panel title="Simple objective" tag="one line">
            <CodeBlock lang="python" code={`t = torch.randint(0, T, (B,))
eps = torch.randn_like(x0)
xt = sqrt_alphas_bar[t] * x0 + sqrt_one_minus[t] * eps
loss = F.mse_loss(model(xt, t), eps)   # no weights, no KL`} />
          </Panel>
        </div>
        <Note kind="honest">
          The numbers above use an assumed constant mean error δ, so the curve shape is exact but the magnitudes are illustrative.
          With a real trained network δ would vary with t, and the KL terms would come from the model's own predictions.
        </Note>
      </Section>

      <Arabic>
        <b>من فين جت الخسارة؟</b> من الحد الأدنى للتكلفة (ELBO): حد إعادة البناء + حد الـprior + مجموع حدود KL لكل خطوة.
        في DDPM التباين ثابت، فالـKL بتبقى فرق مربعات في المتوسط. حدود KL عند t الصغيرة بتدخل بأوزان ضخمة،
        وعشان كده الأوراق بتحذف الأوزان وتستخدم MSE بسيط — وده فعليًا بيدي نتايج أحسن.
      </Arabic>

      <Pager prev={{ to: '/labs/latent-space', label: '14 · Latent Space' }} next={{ to: '/labs/stable-diffusion', label: '16 · Pipeline' }} />
    </Lab>
  );
}
