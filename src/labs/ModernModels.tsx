import React, { useMemo, useState } from 'react';
import { Arabic, Lab, Note, Panel, Pager, Section, Slider, Stat } from '../components/ui';
import { TensorCanvas, ImagePicker, useImage } from '../components/ImagePicker';
import { Equation } from '../components/Eq';
import { RNG } from '../lib/rng';
import { fmt } from '../lib/img';

export default function ModernModels() {
  const { img, loadExample, loadFile, error } = useImage('face', 32);
  const [patch, setPatch] = useState(8);
  const [reflow, setReflow] = useState(0);

  const tokens = useMemo(() => {
    const n = Math.floor(img.w / patch);
    return { grid: n, count: n * n, dim: 4 * patch * patch };
  }, [img.w, patch]);

  const patches = useMemo(() => {
    const n = Math.floor(img.w / patch);
    const out: { data: Float64Array; w: number }[] = [];
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        const d = new Float64Array(patch * patch);
        for (let dy = 0; dy < patch; dy++) {
          for (let dx = 0; dx < patch; dx++) d[dy * patch + dx] = img.gray[(y * patch + dy) * img.w + (x * patch + dx)] ?? 0;
        }
        out.push({ data: d, w: patch });
      }
    }
    return out;
  }, [img, patch]);

  /* ---------- flow matching in 2-D ---------- */
  const flow = useMemo(() => {
    const rng = new RNG(17);
    const M = 140;
    const noise = Array.from({ length: M }, () => [rng.gauss(), rng.gauss()] as [number, number]);
    const data = Array.from({ length: M }, () => {
      const k = rng.randint(3);
      const c = [[-1.2, 0.6], [1.1, -0.4], [0.2, 1.2]][k];
      return [c[0] + rng.gauss() * 0.32, c[1] + rng.gauss() * 0.32] as [number, number];
    });
    // conditional flow matching: straight path from each noise sample to its paired data point
    const straight = noise.map((n, i) => ({ a: n, b: data[i] }));
    // reflow: re-pair by nearest endpoint (a cheap stand-in for the rectified-flow procedure)
    const used = new Set<number>();
    const reflowed = noise.map((n, i) => {
      let best = -1, bd = Infinity;
      for (let j = 0; j < data.length; j++) {
        if (used.has(j)) continue;
        const d = (data[j][0] - n[0]) ** 2 + (data[j][1] - n[1]) ** 2;
        if (d < bd) { bd = d; best = j; }
      }
      used.add(best);
      return { a: n, b: data[best] };
    });
    const curvature = (paths: { a: number[]; b: number[] }[]) => {
      // length of the straight path vs length of a mid-point detour is zero by construction;
      // measure instead the variance of directions (straightness of the coupling)
      const dirs = paths.map((p) => Math.atan2(p.b[1] - p.a[1], p.b[0] - p.a[0]));
      const mx = dirs.reduce((s, v) => s + Math.cos(v), 0) / dirs.length;
      const my = dirs.reduce((s, v) => s + Math.sin(v), 0) / dirs.length;
      return 1 - Math.hypot(mx, my); // 0 = all paths parallel
    };
    return { straight, reflowed, noise, data, c1: curvature(straight), c2: curvature(reflowed) };
  }, [reflow]);

  const toSvg = (p: number[]) => [310 + p[0] * 88, 150 - p[1] * 88];
  const paths = reflow % 2 === 0 ? flow.straight : flow.reflowed;

  return (
    <Lab num="18" kicker="Systems · modern" title="Modern Diffusion Architectures"
      lede="Two things changed after DDPM: the backbone (U-Net → transformer) and the objective (noise prediction → velocity). Both are visible here with real computation.">

      <Section title="DiT: patchify instead of convolve" tag="real patch extraction">
        <div className="grid g2">
          <Panel title="Patchify" tag={`${tokens.count} tokens of ${tokens.dim} values`}>
            <ImagePicker onExample={loadExample} onFile={loadFile} current={img.label} error={error} size={img.w} />
            <Slider label="patch size p" min={2} max={16} step={2} value={patch} onChange={setPatch} />
            <div className="grid g3" style={{ marginTop: 8 }}>
              <Stat label="tokens" value={tokens.count} />
              <Stat label="token dim (p²·C)" value={tokens.dim} tone="c" />
              <Stat label="grid" value={`${tokens.grid}×${tokens.grid}`} tone="g" />
            </div>
            <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit,minmax(44px,1fr))', marginTop: 10 }}>
              {patches.slice(0, 16).map((p, i) => <TensorCanvas key={i} data={p.data} w={p.w} h={p.w} scale={2} />)}
            </div>
            <div className="small muted" style={{ marginTop: 6 }}>The first 16 patches of your image, cut by the same arithmetic a DiT's patch embedding uses (a strided convolution with kernel = stride = p).</div>
          </Panel>
          <Panel title="adaLN-Zero conditioning" tag="how DiT uses t">
            <Equation tex="\text{DiT block: } x \leftarrow x + \alpha_1\,\text{MSA}(\gamma_1 x),\qquad x \leftarrow x + \alpha_2\,\text{MLP}(\gamma_2 x)" />
            <div className="small muted">
              Instead of injecting the timestep with an addition inside a ResBlock, DiT regresses six per-channel scale/shift/gate vectors from the
              timestep embedding and applies them as LayerNorm modulation. The gates α are zero-initialised, so every block starts as the identity
              and training begins from a clean residual stream.
            </div>
            <div className="scroll-x" style={{ marginTop: 10 }}>
              <table>
                <thead><tr><th></th><th>U-Net</th><th>DiT</th></tr></thead>
                <tbody>
                  <tr><td>locality</td><td>built in (convolutions)</td><td>learned (attention)</td></tr>
                  <tr><td>skip connections</td><td>many, across resolutions</td><td>none</td></tr>
                  <tr><td>conditioning</td><td>added in ResBlocks + cross-attention</td><td>adaLN modulation (+ cross-attention for text)</td></tr>
                  <tr><td>scaling</td><td>saturates</td><td>scales predictably with compute (the paper's main claim)</td></tr>
                </tbody>
              </table>
            </div>
          </Panel>
        </div>
      </Section>

      <Section title="Flow matching and rectified flow" tag="velocity, not noise">
        <div className="grid g2">
          <Panel title="The interpolant" tag="linear path">
            <Equation tex="x_t = (1-t)\,x_0 + t\,x_1,\qquad v_\theta(x_t,t) \approx x_1 - x_0" />
            <div className="small muted">
              x₀ is noise, x₁ is data, t goes from 0 to 1. The target velocity is simply the difference between the two endpoints — no noise schedule,
              no √ᾱ bookkeeping. At sampling time you integrate the learned field from noise to data.
            </div>
            <Equation tex="x_{t+\Delta t} = x_t + \Delta t\; v_\theta(x_t, t)" />
            <div className="grid g2" style={{ marginTop: 8 }}>
              <Stat label="coupling straightness" value={fmt(paths === flow.straight ? flow.c1 : flow.c2, 4)} tone="a" />
              <Stat label="paths" value={paths.length} />
            </div>
            <button className="btn sm" style={{ marginTop: 8 }} onClick={() => setReflow(reflow + 1)}>
              {reflow % 2 === 0 ? 'Apply reflow (re-pair endpoints)' : 'Back to random pairing'}
            </button>
          </Panel>
          <Panel title="Trajectories" tag="2-D, real coordinates">
            <svg className="viz" viewBox="0 0 620 300" style={{ background: 'var(--panel-2)', borderRadius: 10 }}>
              {paths.map((p, i) => {
                const [ax, ay] = toSvg(p.a);
                const [bx, by] = toSvg(p.b);
                return <line key={i} x1={ax} y1={ay} x2={bx} y2={by} stroke="var(--violet)" strokeWidth={0.7} opacity={0.35} />;
              })}
              {flow.noise.map((p, i) => { const [x, y] = toSvg(p); return <circle key={`n${i}`} cx={x} cy={y} r={1.8} fill="var(--cyan)" opacity={0.7} />; })}
              {flow.data.map((p, i) => { const [x, y] = toSvg(p); return <circle key={`d${i}`} cx={x} cy={y} r={2.2} fill="var(--amber)" opacity={0.85} />; })}
            </svg>
            <div className="legend"><span><i style={{ background: 'var(--cyan)' }} />noise</span><span><i style={{ background: 'var(--amber)' }} />data</span><span><i style={{ background: 'var(--violet)' }} />interpolant path</span></div>
            <div className="small muted">
              Left: random pairing gives crossing paths, and a single Euler step cannot follow a crossing field. Reflow re-pairs noise with nearby data,
              straightening the coupling so fewer steps are needed. This is a real re-pairing of the same points, not an animation.
            </div>
          </Panel>
        </div>
        <Note kind="honest">
          The paths above are the exact conditional-flow-matching interpolants for a known pairing. There is no trained velocity network here —
          the point is the geometry of the objective, which is what changed between DDPM and SD3/Flux-class models.
        </Note>
      </Section>

      <Section title="What changed, in order" tag="lineage">
        <Panel>
          <div className="scroll-x">
            <table>
              <thead><tr><th>year</th><th>work</th><th>what it changed</th></tr></thead>
              <tbody>
                <tr><td>2020</td><td>DDPM</td><td>ε-prediction with a fixed variance reverse step; 1000 steps</td></tr>
                <tr><td>2021</td><td>Improved DDPM</td><td>cosine schedule, learned variances, better log-likelihoods</td></tr>
                <tr><td>2020–21</td><td>DDIM</td><td>non-Markovian sampling; deterministic ODE, far fewer steps</td></tr>
                <tr><td>2021</td><td>Latent Diffusion</td><td>denoise in a VAE latent; cross-attention for text</td></tr>
                <tr><td>2022</td><td>Classifier-free guidance</td><td>one model, two predictions, a single scale w</td></tr>
                <tr><td>2022</td><td>DiT</td><td>transformer backbone with adaLN-Zero conditioning</td></tr>
                <tr><td>2022</td><td>Flow matching / rectified flow</td><td>velocity objective, straighter paths, fewer steps</td></tr>
                <tr><td>2024+</td><td>MMDiT (SD3), rectified-flow models</td><td>separate text/image streams in one transformer; flow objectives at scale</td></tr>
              </tbody>
            </table>
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            Dates are the first arXiv posting of each paper; links are on the references page. Claims about specific products are limited to what those papers state.
          </div>
        </Panel>
      </Section>

      <Arabic>
        <b>اللي اتغير بعد DDPM حاجتين:</b> الهيكل (U-Net ← Transformer زي DiT مع adaLN-Zero)،
        والهدف (توقع الضوضاء ← توقع السرعة في flow matching / rectified flow).
        في flow matching المسار خط مستقيم بين الضوضاء والبيانات، والـreflow بيقوّم الاقتران عشان المسارات تبقى مستقيمة أكتر وتحتاج خطوات أقل.
      </Arabic>

      <Pager prev={{ to: '/labs/applications', label: '17 · Applications' }} next={{ to: '/labs/challenges', label: '19 · Challenges' }} />
    </Lab>
  );
}
