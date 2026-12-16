import React, { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { Arabic, CodeBlock, Lab, Note, Panel, Pager, Section, Slider, Stat } from '../components/ui';
import { Equation } from '../components/Eq';
import { TensorCanvas } from '../components/ImagePicker';
import { Quiz, type Question } from '../components/Quiz';
import { brightImage, fmt } from '../lib/img';
import { forwardSample, makeSchedule } from '../lib/ddpm';
import { RNG } from '../lib/rng';

const S = makeSchedule('cosine', { T: 1000 });

const BLOCKS: { id: string; name: string; shape: string; op: string; side: 'enc' | 'dec' | 'mid'; skip?: string }[] = [
  { id: 'in', name: 'input', shape: '4×64×64', op: 'the noisy latent x_t', side: 'enc' },
  { id: 'c1', name: 'conv_in', shape: '320×64×64', op: 'Conv2d 3×3', side: 'enc' },
  { id: 'd1', name: 'down 1', shape: '320×32×32', op: 'ResBlock ×2 + stride 2', side: 'enc' },
  { id: 'd2', name: 'down 2', shape: '640×16×16', op: 'ResBlock ×2 + cross-attn + stride 2', side: 'enc' },
  { id: 'd3', name: 'down 3', shape: '1280×8×8', op: 'ResBlock ×2 + stride 2', side: 'enc' },
  { id: 'mid', name: 'bottleneck', shape: '1280×8×8', op: 'ResBlock + self-attention + ResBlock', side: 'mid' },
  { id: 'u3', name: 'up 3', shape: '1280×16×16', op: 'concat skip + ResBlock ×3', side: 'dec', skip: 'down 2' },
  { id: 'u2', name: 'up 2', shape: '640×32×32', op: 'concat skip + ResBlock ×3 + cross-attn', side: 'dec', skip: 'down 1' },
  { id: 'u1', name: 'up 1', shape: '320×64×64', op: 'concat skip + ResBlock ×3', side: 'dec', skip: 'conv_in' },
  { id: 'out', name: 'conv_out', shape: '4×64×64', op: 'GroupNorm + SiLU + Conv 3×3', side: 'dec' },
];

const CHECK: Question[] = [
  { q: 'Why does the U-Net downsample before upsampling?', options: ['To save disk space', 'To grow the receptive field cheaply, so the network can reason about large structure', 'Because GPUs need square inputs', 'To remove the skip connections'], answer: 1, explain: 'Downsampling shrinks the spatial grid, so deeper layers see a much larger region of the image for the same kernel size.' },
  { q: 'What do the skip connections carry?', options: ['The noise prediction', 'High-resolution detail from the encoder to the matching decoder level', 'The text embedding', 'The loss gradient'], answer: 1, explain: 'Without skips the decoder would have to reinvent fine detail from the bottleneck. Skips hand it the encoder features at the same resolution.' },
  { q: 'How does one network denoise every noise level?', options: ['By having one network per level', 'By conditioning on a timestep embedding injected into every residual block', 'By retraining per step', 'By changing the loss per step'], answer: 1, explain: 'The weights are shared; the timestep embedding modulates the activations so the same convolutions behave differently at different noise levels.' },
  { q: 'What does the network output?', options: ['An RGB image', 'A tensor with the same shape as its input: the predicted noise', 'A single number', 'A class label'], answer: 1, explain: 'For a 4×64×64 latent input, the output is 4×64×64. It predicts ε, not pixels.' },
];

function BlockBox({ id, active, onPick, blocks, wide }: { id: string; active: string; onPick: (v: string) => void; blocks: typeof BLOCKS; wide?: boolean }) {
  const b = blocks.find((x) => x.id === id)!;
  return (
    <button type="button" onClick={() => onPick(id)} className={`unet-box${active === id ? ' on' : ''}`} style={wide ? { gridColumn: '1 / -1' } : undefined}>
      <span className="r1"><span className="nm">{b.name}</span><span className="sh">{b.shape}</span></span>
      {b.skip ? <span className="unet-skip">+ skip from {b.skip}</span> : wide ? <span className="unet-skip">global context · self-attention</span> : null}
    </button>
  );
}

function conv2d(src: Float64Array, w: number, h: number, kernel: number[][], bias = 0) {
  const k = kernel.length;
  const ow = w - k + 1, oh = h - k + 1;
  const out = new Float64Array(ow * oh);
  for (let y = 0; y < oh; y++) {
    for (let x = 0; x < ow; x++) {
      let s = bias;
      for (let ky = 0; ky < k; ky++) for (let kx = 0; kx < k; kx++) s += src[(y + ky) * w + (x + kx)] * kernel[ky][kx];
      out[y * ow + x] = Math.max(0, s);
    }
  }
  return { out, w: ow, h: oh };
}

export default function ArchitectureSection() {
  const [active, setActive] = useState('d2');
  const [t, setT] = useState(300);
  const [embDim, setEmbDim] = useState(16);
  const x0 = useMemo(() => brightImage(32), []);
  const noisy = useMemo(() => forwardSample(x0, new RNG(5).normal(32 * 32), t, S), [x0, t]);
  const block = BLOCKS.find((b) => b.id === active)!;

  const filters = useMemo(() => {
    const k = [
      [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],
      [[1, 2, 1], [0, 0, 0], [-1, -2, -1]],
      [[1, 0, -1], [2, 0, -2], [1, 0, -1]],
    ];
    return k.map((kk) => conv2d(x0, 32, 32, kk));
  }, [x0]);

  const emb = useMemo(() => Array.from({ length: embDim }, (_, i) => Math.sin((t / 999) * Math.exp((-Math.log(10000) * i) / Math.max(1, embDim - 1)))), [t, embDim]);
  const view = (a: ArrayLike<number>) => Array.from(a, (v) => Math.min(1, Math.max(0, v)));

  return (
    <Lab num="E" kicker="Course section E · slides 51–60" title="The denoiser: architecture"
      lede="One network, ten blocks, every noise level. What a U-Net does to a tensor, why the skip connections exist, and how the timestep gets inside.">

      <Section title="1 · The U-Net in one picture" tag="slides 51–52 — click a block">
        <Panel>
          <div className="unet">
            <div className="unet-col">
              <div className="unet-cap">encoder · down</div>
              {['in', 'c1', 'd1', 'd2', 'd3'].map((id, i, arr) => (
                <React.Fragment key={id}>
                  <BlockBox id={id} active={active} onPick={setActive} blocks={BLOCKS} />
                  {i < arr.length - 1 && <div className="unet-arrow">↓</div>}
                </React.Fragment>
              ))}
            </div>
            <div className="unet-col">
              <div className="unet-cap">decoder · up</div>
              {['out', 'u1', 'u2', 'u3'].map((id, i, arr) => (
                <React.Fragment key={id}>
                  <BlockBox id={id} active={active} onPick={setActive} blocks={BLOCKS} />
                  {i < arr.length - 1 && <div className="unet-arrow">↑</div>}
                </React.Fragment>
              ))}
            </div>
            <BlockBox id="mid" active={active} onPick={setActive} blocks={BLOCKS} wide />
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            Read it as a U: down the left side, across the bottom, up the right side. The cyan badges are the skip connections: each one hands the encoder's features at that resolution straight across to the decoder, which is how fine detail survives the bottleneck.
          </div>
          <div className="grid g2" style={{ marginTop: 10 }}>
            <div>
              <div className="row" style={{ gap: 8 }}><h3 style={{ margin: 0 }}>{block.name}</h3><span className="tag v">{block.shape}</span></div>
              <div className="small" style={{ color: 'var(--text-2)', marginTop: 6 }}>{block.op}</div>
            </div>
            <div className="small muted">
              Channels grow as the grid shrinks, then shrink again on the way back. The output shape always equals the input shape: it predicts a tensor, not an image.
            </div>
          </div>
        </Panel>
      </Section>

      <Section title="2 · Downsample, bottleneck, upsample" tag="slides 53–56">
        <Panel>
          <div className="scroll-x">
            <table>
              <thead><tr><th>stage</th><th className="num">channels</th><th className="num">H×W</th><th className="num">values</th><th>what it sees</th></tr></thead>
              <tbody>
                {[['input', 4, 64, 'the noisy latent'], ['conv_in', 320, 64, 'edges, colour blobs'], ['down 1', 320, 32, 'textures'], ['down 2', 640, 16, 'parts'], ['down 3', 1280, 8, 'objects'], ['bottleneck', 1280, 8, 'global context'], ['up 3', 1280, 16, 'parts, again'], ['up 2', 640, 32, 'textures, again'], ['up 1', 320, 64, 'detail'], ['conv_out', 4, 64, 'predicted noise']].map(([n, c, s, w]) => (
                  <tr key={n as string}>
                    <td>{n}</td><td className="num">{c}</td><td className="num">{s}×{s}</td>
                    <td className="num">{((c as number) * (s as number) ** 2).toLocaleString()}</td>
                    <td className="small muted">{w}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            At 8×8 one position covers a quarter of the image, which is why the bottleneck can reason globally — and why the skips are needed to put the detail back.
          </div>
        </Panel>
      </Section>

      <Section title="3 · Real convolutions on a real image" tag="slide 52">
        <Panel>
          <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit,minmax(110px,1fr))' }}>
            <div style={{ minWidth: 0 }}><TensorCanvas data={x0} w={32} h={32} scale={4} /><div className="small mono muted" style={{ marginTop: 4 }}>input</div></div>
            {filters.map((f, i) => (
              <div key={i} style={{ minWidth: 0 }}>
                <TensorCanvas data={Array.from(f.out, (v) => Math.min(1, v * 2))} w={f.w} h={f.h} scale={4} />
                <div className="small mono muted" style={{ marginTop: 4 }}>{['edge (Laplacian)', 'horizontal', 'vertical'][i]} filter</div>
              </div>
            ))}
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>A real 3×3 convolution with fixed kernels, computed here. A trained U-Net learns its own kernels; the arithmetic is identical.</div>
        </Panel>
      </Section>

      <Section title="4 · One U-Net, many noise levels" tag="slides 57–59">
        <div className="grid g2">
          <Panel title="Same weights, different t" tag="slider">
            <Slider label={`t = ${t}`} min={0} max={999} value={t} onChange={setT} />
            <div className="grid g3" style={{ marginTop: 8 }}>
              <div style={{ minWidth: 0 }}><TensorCanvas data={view(noisy)} w={32} h={32} scale={4} /><div className="small mono muted" style={{ marginTop: 4 }}>x_t at t = {t}</div></div>
              <div style={{ minWidth: 0 }}><TensorCanvas data={x0} w={32} h={32} scale={4} /><div className="small mono muted" style={{ marginTop: 4 }}>target x₀</div></div>
              <div style={{ minWidth: 0 }}>
                <div className="heat" style={{ gridTemplateColumns: `repeat(${Math.min(embDim, 8)}, 1fr)` }}>
                  {emb.map((v, i) => (<span key={i} style={{ background: v >= 0 ? `rgba(124,92,255,${0.15 + 0.85 * Math.abs(v)})` : `rgba(34,211,238,${0.15 + 0.85 * Math.abs(v)})` }} />))}
                </div>
                <div className="small mono muted" style={{ marginTop: 4 }}>emb(t), {embDim} dims</div>
              </div>
            </div>
            <div className="small muted" style={{ marginTop: 8 }}>The same network is asked a different question at each t. The embedding is the only thing that tells it which one.</div>
          </Panel>
          <Panel title="How t gets inside" tag="slide 59">
            <Equation tex="h \leftarrow h + W_e\,\text{emb}(t)[:, :, \text{None}, \text{None}]" />
            <CodeBlock lang="python" code={`# inside every ResBlock
h = conv1(x)
h = h + self.emb_proj(temb)[:, :, None, None]   # broadcast over H, W
h = silu(group_norm(h))
h = conv2(x + conv2(silu(h)))

# temb: (B, 4*C) from sinusoidal(t) -> MLP`} />
            <div className="small muted">One vector per batch element, broadcast across every spatial position, added into every residual block. That is the whole mechanism.</div>
          </Panel>
        </div>
        <Link className="btn sm" to="/labs/unet" style={{ marginTop: 8 }}>Full U-Net lab (every block, every shape) →</Link>
      </Section>

      <Section title="5 · The complete DDPM training pipeline" tag="slide 60">
        <Panel>
          <div className="step"><span className="n">1</span><span>Sample a clean image x₀ from the dataset.</span></div>
          <div className="step"><span className="n">2</span><span>Sample a timestep t uniformly from 1…T.</span></div>
          <div className="step"><span className="n">3</span><span>Sample noise ε ~ N(0, I) of the same shape.</span></div>
          <div className="step"><span className="n">4</span><span>Build x_t = √ᾱ_t x₀ + √(1−ᾱ_t) ε.</span></div>
          <div className="step"><span className="n">5</span><span>Predict ε̂ = ε_θ(x_t, t) with the U-Net, conditioned on the timestep embedding.</span></div>
          <div className="step"><span className="n">6</span><span>Take the MSE against ε, backpropagate, step the optimiser.</span></div>
          <Note kind="honest">Only step 5 involves the network. Steps 1–4 are arithmetic you can do by hand, and step 6 is ordinary optimisation.</Note>
        </Panel>
      </Section>

      <Section title="6 · Checkpoint" tag="slide 60 format">
        <Quiz id="section-e" title="Section E checkpoint" questions={CHECK} />
      </Section>

      <Arabic>
        <b>القسم الخامس:</b> الـU-Net في صورة واحدة، والتنزيل والتكبير والـbottleneck ووصلات التخطي،
        وشبكة واحدة لكل مستويات الضوضاء بفضل الـtimestep embedding، وأخيرًا خط التدريب الكامل في ست خطوات.
      </Arabic>

      <Pager prev={{ to: '/learn/training', label: 'D · Posterior & training' }} next={{ to: '/learn/sampling', label: 'F · Sampling' }} />
    </Lab>
  );
}
