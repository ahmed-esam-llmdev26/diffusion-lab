import React, { useMemo, useState } from 'react';
import { Arabic, CodeBlock, Lab, Note, Panel, Pager, Section, Slider, Stat } from '../components/ui';
import { TensorCanvas, ImagePicker, useImage } from '../components/ImagePicker';
import { Equation } from '../components/Eq';
import { fmt } from '../lib/img';
import { RNG } from '../lib/rng';

interface Block {
  id: string;
  name: string;
  kind: 'conv' | 'down' | 'mid' | 'up' | 'attn' | 'out' | 'cond';
  shape: string;
  op: string;
  code: string;
  detail: string;
  x: number; y: number;
}

const BLOCKS: Block[] = [
  { id: 'in', name: 'Input x_t', kind: 'conv', shape: '(B, 4, 64, 64)', op: 'identity', code: 'x = latents  # (B, 4, 64, 64) for SD; (B, 3, H, W) for pixel DDPM', detail: 'The noisy sample. In Stable Diffusion the channel count is 4 because the VAE compresses RGB into a 4-channel latent.', x: 20, y: 60 },
  { id: 'conv1', name: 'Conv 3×3', kind: 'conv', shape: '(B, 320, 64, 64)', op: 'Conv2d(4→320, 3, padding=1)', code: 'h = self.conv_in(x)  # Conv2d(4, 320, 3, padding=1)', detail: 'A 3×3 convolution mixes each pixel with its 8 neighbours. Cheap, local, and the source of the inductive bias that images are smooth.', x: 130, y: 60 },
  { id: 'down1', name: 'Down block 1', kind: 'down', shape: '(B, 320, 32, 32)', op: 'ResBlock ×2 + stride-2 downsample', code: 'h = down1(h)  # 2× ResBlock(320) then downsample ×2', detail: 'Spatial resolution halves, channels stay. Each ResBlock adds the timestep embedding into the activations.', x: 240, y: 60 },
  { id: 'down2', name: 'Down block 2', kind: 'down', shape: '(B, 640, 16, 16)', op: 'ResBlock ×2 + cross-attention + downsample', code: 'h = down2(h)  # 640 ch, text cross-attention inside each block', detail: 'Where text conditioning enters: cross-attention lets every spatial position look at the prompt tokens (module 13).', x: 350, y: 60 },
  { id: 'down3', name: 'Down block 3', kind: 'down', shape: '(B, 1280, 8, 8)', op: 'ResBlock ×2 + downsample', code: 'h = down3(h)  # 1280 ch, 8×8', detail: 'The deepest, smallest, most semantic representation.', x: 460, y: 60 },
  { id: 'mid', name: 'Mid block', kind: 'mid', shape: '(B, 1280, 8, 8)', op: 'ResBlock + self-attention + ResBlock', code: 'h = mid(h)  # ResBlock → Attention(1280) → ResBlock', detail: 'Self-attention at the bottleneck lets distant regions agree with each other — the "global" step of the denoiser.', x: 460, y: 150 },
  { id: 'up3', name: 'Up block 3', kind: 'up', shape: '(B, 1280, 16, 16)', op: 'concat(skip) + ResBlock ×3 + upsample', code: 'h = up3(cat([h, skip3], 1))  # 1280 + 1280 → 1280', detail: 'The skip connection re-injects fine detail that the down path had to throw away.', x: 350, y: 150 },
  { id: 'up2', name: 'Up block 2', kind: 'up', shape: '(B, 640, 32, 32)', op: 'concat(skip) + ResBlock ×3 + cross-attention', code: 'h = up2(cat([h, skip2], 1))', detail: 'Text conditioning is applied again on the way up, at a higher resolution.', x: 240, y: 150 },
  { id: 'up1', name: 'Up block 1', kind: 'up', shape: '(B, 320, 64, 64)', op: 'concat(skip) + ResBlock ×3 + upsample', code: 'h = up1(cat([h, skip1], 1))', detail: 'Last upsampling stage: back to the input resolution.', x: 130, y: 150 },
  { id: 'out', name: 'Output conv', kind: 'out', shape: '(B, 4, 64, 64)', op: 'GroupNorm + SiLU + Conv 3×3', code: 'eps = self.conv_out(F.silu(self.norm_out(h)))  # Conv2d(320, 4, 3, padding=1)', detail: 'The output has the same shape as the input: it predicts the noise tensor ε, not an image.', x: 20, y: 150 },
  { id: 'temb', name: 'Timestep embedding', kind: 'cond', shape: '(B, 1280)', op: 'sinusoidal(t) → MLP → SiLU', code: 'temb = self.time_embed(timesteps_proj(t))  # (B, 1280)', detail: 'One vector per batch element, added into every ResBlock so the same weights behave differently at different noise levels.', x: 240, y: 240 },
];

function conv2d(src: Float64Array, w: number, h: number, kernel: number[][], bias: number, stride = 1): { out: Float64Array; w: number; h: number } {
  const k = kernel.length;
  const ow = Math.floor((w - k) / stride) + 1;
  const oh = Math.floor((h - k) / stride) + 1;
  const out = new Float64Array(ow * oh);
  for (let y = 0; y < oh; y++) {
    for (let x = 0; x < ow; x++) {
      let s = bias;
      for (let ky = 0; ky < k; ky++) {
        for (let kx = 0; kx < k; kx++) {
          const v = src[(y * stride + ky) * w + (x * stride + kx)] ?? 0;
          s += v * kernel[ky][kx];
        }
      }
      out[y * ow + x] = Math.max(0, s);
    }
  }
  return { out, w: ow, h: oh };
}

export default function Unet() {
  const { img, loadExample, loadFile, error } = useImage('face', 32);
  const [active, setActive] = useState<string>('conv1');
  const [kernelSeed, setKernelSeed] = useState(3);
  const block = BLOCKS.find((b) => b.id === active)!;

  const filters = useMemo(() => {
    const rng = new RNG(kernelSeed);
    const kinds = [
      [[0, -1, 0], [-1, 4, -1], [0, -1, 0]],  // laplacian
      [[-1, -1, -1], [-1, 8, -1], [-1, -1, -1]], // high pass
      [[1, 2, 1], [0, 0, 0], [-1, -2, -1]],   // sobel y
      [[1, 0, -1], [2, 0, -2], [1, 0, -1]],   // sobel x
    ];
    const random = Array.from({ length: 4 }, () => Array.from({ length: 3 }, () => Array.from({ length: 3 }, () => rng.gauss())));
    return { fixed: kinds.map((k) => conv2d(img.gray, img.w, img.h, k, 0)), random: random.map((k) => conv2d(img.gray, img.w, img.h, k, 0)) };
  }, [img, kernelSeed]);

  return (
    <Lab num="10" kicker="Architecture" title="Denoiser Architecture Explorer"
      lede="The denoiser is a U-Net: a contracting path, a bottleneck, and an expanding path joined by skip connections. Follow one tensor through it, then look at real convolutions applied to a real image.">

      <Panel title="Data flow" tag="click any block">
        <svg className="viz" viewBox="0 0 580 290" style={{ background: 'var(--panel-2)', borderRadius: 10 }}>
          <defs>
            <marker id="arw" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto">
              <path d="M0,0 L7,3.5 L0,7 z" fill="var(--muted)" />
            </marker>
          </defs>
          {[
            ['in', 'conv1'], ['conv1', 'down1'], ['down1', 'down2'], ['down2', 'down3'], ['down3', 'mid'],
            ['mid', 'up3'], ['up3', 'up2'], ['up2', 'up1'], ['up1', 'out'],
          ].map(([a, b], i) => {
            const A = BLOCKS.find((x) => x.id === a)!;
            const B = BLOCKS.find((x) => x.id === b)!;
            return <line key={i} x1={A.x + 82} y1={A.y + 18} x2={B.x - 4} y2={B.y + 18} stroke="var(--muted)" strokeWidth={1.2} markerEnd="url(#arw)" opacity={0.6} />;
          })}
          {[['down1', 'up1'], ['down2', 'up2'], ['down3', 'up3']].map(([a, b], i) => {
            const A = BLOCKS.find((x) => x.id === a)!;
            const B = BLOCKS.find((x) => x.id === b)!;
            return <path key={i} d={`M${A.x + 40},${A.y + 34} C${A.x + 40},${A.y + 80} ${B.x + 40},${B.y - 40} ${B.x + 40},${B.y - 2}`}
              fill="none" stroke="var(--cyan)" strokeWidth={1.3} strokeDasharray="4 3" markerEnd="url(#arw)" opacity={0.75} />;
          })}
          {BLOCKS.map((b) => (
            <g key={b.id} onClick={() => setActive(b.id)} style={{ cursor: 'pointer' }}>
              <rect x={b.x} y={b.y} width={82} height={34} rx={7}
                fill={active === b.id ? 'var(--violet-soft)' : 'var(--panel)'}
                stroke={active === b.id ? 'var(--violet)' : 'var(--line-strong)'} strokeWidth={active === b.id ? 1.6 : 1} />
              <text x={b.x + 41} y={b.y + 14} textAnchor="middle" style={{ fill: 'var(--text)', fontSize: 9.5 }}>{b.name.split(' ')[0]}</text>
              <text x={b.x + 41} y={b.y + 26} textAnchor="middle" style={{ fontSize: 8 }}>{b.shape.replace('(B, ', '').replace(')', '')}</text>
            </g>
          ))}
          <text x={130} y={215} style={{ fontSize: 9, fill: 'var(--cyan)' }}>skip connections</text>
        </svg>
      </Panel>

      <div className="grid g2" style={{ marginTop: 14 }}>
        <Panel title={block.name} tag={block.kind}>
          <div className="kv" style={{ marginBottom: 10 }}>
            <dt>tensor shape</dt><dd>{block.shape}</dd>
            <dt>operation</dt><dd>{block.op}</dd>
          </div>
          <div className="small" style={{ color: 'var(--text-2)' }}>{block.detail}</div>
          <div style={{ marginTop: 10 }}><CodeBlock lang="python" code={block.code} /></div>
        </Panel>
        <Panel title="Shapes through the network" tag="Stable Diffusion U-Net">
          <div className="scroll-x">
            <table>
              <thead><tr><th>stage</th><th className="num">channels</th><th className="num">H×W</th><th className="num">elements</th></tr></thead>
              <tbody>
                {[
                  ['input', 4, 64], ['conv_in', 320, 64], ['down1', 320, 32], ['down2', 640, 16], ['down3', 1280, 8],
                  ['mid', 1280, 8], ['up3', 1280, 16], ['up2', 640, 32], ['up1', 320, 64], ['conv_out', 4, 64],
                ].map(([n, c, s]) => (
                  <tr key={n as string}>
                    <td>{n}</td><td className="num">{c}</td><td className="num">{s}×{s}</td>
                    <td className="num">{((c as number) * (s as number) ** 2).toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            Channel counts and resolutions are the SD 1.5 U-Net configuration. The parameter count of that network is about 860M — this table is the shape bookkeeping, not a model.
          </div>
        </Panel>
      </div>

      <Section title="Real convolutions on a real image" tag="computed, not schematic">
        <Panel>
          <ImagePicker onExample={loadExample} onFile={loadFile} current={img.label} error={error} size={img.w} />
          <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit,minmax(120px,1fr))', marginTop: 12 }}>
            <div>
              <div className="tag">input</div>
              <TensorCanvas data={img.gray} w={img.w} h={img.h} scale={5} />
            </div>
            {filters.fixed.map((f, i) => (
              <div key={i}>
                <div className="tag">{['Laplacian', 'High-pass', 'Sobel y', 'Sobel x'][i]} + ReLU</div>
                <TensorCanvas data={Array.from(f.out, (v) => Math.min(1, v * 2))} w={f.w} h={f.h} scale={5} />
              </div>
            ))}
          </div>
          <div className="row" style={{ marginTop: 12 }}>
            <button className="btn sm" onClick={() => setKernelSeed(kernelSeed + 1)}>Randomise learned filters</button>
            <span className="small muted">A real 3×3 convolution, executed here in JavaScript, with stride 1 and ReLU.</span>
          </div>
          <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit,minmax(120px,1fr))', marginTop: 10 }}>
            {filters.random.map((f, i) => (
              <div key={i}>
                <div className="tag">random filter {i + 1}</div>
                <TensorCanvas data={Array.from(f.out, (v) => Math.min(1, v))} w={f.w} h={f.h} scale={5} />
              </div>
            ))}
          </div>
          <Note kind="honest">
            The maps above are genuinely computed from your image, but with <b>fixed hand-designed</b> or <b>randomly initialised</b> kernels.
            A trained U-Net's feature maps look different and are not reproducible here without the trained weights — this page never pretends otherwise.
          </Note>
        </Panel>
      </Section>

      <Section title="Why the architecture has this shape" tag="reasoning">
        <div className="grid g2">
          <Panel title="Down then up">
            <Equation tex="\text{down: } H\times W \rightarrow \tfrac{H}{2}\times\tfrac{W}{2} \rightarrow \cdots,\qquad \text{up: the reverse}" />
            <p className="small">
              Denoising needs both local texture (early, high-resolution layers) and global structure (the bottleneck).
              Downsampling buys receptive field cheaply; upsampling restores detail; skips make the high-resolution
              reconstruction conditioned on the original fine detail instead of inventing it.
            </p>
          </Panel>
          <Panel title="One network, all noise levels">
            <Equation tex="\varepsilon_\theta = f(x_t,\ \text{emb}(t))" />
            <p className="small">
              The weights are shared across every timestep. The timestep embedding is added inside each ResBlock,
              which is what lets the same convolution behave like a denoiser at t = 900 and a detail refiner at t = 10.
              Module 11 opens that embedding up.
            </p>
          </Panel>
        </div>
      </Section>

      <Arabic>
        <b>الـU-Net:</b> الجزء النازل بيقلل الأبعاد ويزود القنوات، والجزء الطالع بيرجع الأبعاد، ووصلات التخطي (skip connections)
        بتنقل التفاصيل من النازل للطالع. الـtimestep embedding بيتضاف جوه كل ResBlock عشان نفس الأوزان تشتغل على كل مستويات الضوضاء.
        الخرايط اللي تحت دي التفاف حقيقي (convolution) على صورتك — بس بأوزان مصممة أو عشوائية، مش أوزان موديل مدرّب.
      </Arabic>

      <Pager prev={{ to: '/labs/advanced-math', label: '09 · Mathematics' }} next={{ to: '/labs/timestep-embeddings', label: '11 · Embeddings' }} />
    </Lab>
  );
}
