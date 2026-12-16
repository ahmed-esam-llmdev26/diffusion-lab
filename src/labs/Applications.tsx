import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Arabic, Lab, Note, Panel, Pager, Section, Seg, Slider, Stat } from '../components/ui';
import { ImagePicker, TensorCanvas, useImage } from '../components/ImagePicker';
import { Equation } from '../components/Eq';
import { forwardSample, ddpmStep, makeSchedule } from '../lib/ddpm';
import { N, PATCH } from '../lib/nn';
import { ensureToy, toyEps, type Toy } from '../lib/toy';
import { RNG } from '../lib/rng';
import { fmt } from '../lib/img';

type Tab = 'img2img' | 'inpaint' | 'controlnet' | 'lora';

const SCHED = makeSchedule('cosine', { T: 200 });

export default function Applications() {
  const [tab, setTab] = useState<Tab>('img2img');
  const [toy, setToy] = useState<Toy | null>(null);
  const [progress, setProgress] = useState(0);
  const { img, loadExample, loadFile, error } = useImage('face', PATCH);
  const [strength, setStrength] = useState(0.6);
  const [seed, setSeed] = useState(8);
  const [mask, setMask] = useState<boolean[]>(() => new Array(N).fill(false));
  const painting = useRef(false);
  const [edgeThreshold, setEdgeThreshold] = useState(0.18);
  const [rank, setRank] = useState(4);
  const [alpha, setAlpha] = useState(8);

  useEffect(() => {
    let alive = true;
    ensureToy((p) => alive && setProgress(p)).then((t) => alive && setToy(t));
    return () => { alive = false; };
  }, []);

  /* ---------- img2img ---------- */
  const img2img = useMemo(() => {
    if (!toy) return null;
    const rng = new RNG(seed);
    const t0 = Math.max(1, Math.round(strength * (toy.sched.T - 1)));
    const eps = rng.normal(N);
    const start = forwardSample(img.gray, eps, t0, toy.sched);
    let x = Float64Array.from(start);
    const steps = 24;
    const ts: number[] = [];
    for (let i = 0; i < steps; i++) ts.push(Math.round((t0 * (steps - 1 - i)) / (steps - 1)));
    const frames: Float64Array[] = [Float64Array.from(x)];
    for (const t of ts) {
      const e = toyEps(toy, x, t);
      x = ddpmStep(x, e, t, toy.sched, rng.normal(N));
      frames.push(Float64Array.from(x));
    }
    return { start, result: x, frames, t0 };
  }, [toy, img, strength, seed]);

  /* ---------- inpainting ---------- */
  const inpaint = useMemo(() => {
    if (!toy) return null;
    const rng = new RNG(seed + 3);
    const T = toy.sched.T;
    let x = rng.normal(N);
    const steps = 24;
    const ts: number[] = [];
    for (let i = 0; i < steps; i++) ts.push(Math.round(((T - 1) * (steps - 1 - i)) / (steps - 1)));
    for (let i = 0; i < ts.length; i++) {
      const t = ts[i];
      const tPrev = i + 1 < ts.length ? ts[i + 1] : 0;
      const e = toyEps(toy, x, t);
      const next = ddpmStep(x, e, t, toy.sched, rng.normal(N));
      // keep known pixels consistent with the original image at the new noise level
      const keep = forwardSample(img.gray, rng.normal(N), tPrev, toy.sched);
      for (let k = 0; k < N; k++) if (!mask[k]) next[k] = keep[k];
      x = next;
    }
    return x;
  }, [toy, img, mask, seed]);

  /* ---------- controlnet edges ---------- */
  const edges = useMemo(() => {
    const n = img.w;
    const out = new Float64Array(n * n);
    for (let y = 1; y < n - 1; y++) {
      for (let x = 1; x < n - 1; x++) {
        const gx = (img.gray[y * n + x + 1] - img.gray[y * n + x - 1]) * 0.5;
        const gy = (img.gray[(y + 1) * n + x] - img.gray[(y - 1) * n + x]) * 0.5;
        const m = Math.hypot(gx, gy);
        out[y * n + x] = m > edgeThreshold ? 1 : 0;
      }
    }
    return out;
  }, [img, edgeThreshold]);

  /* ---------- lora ---------- */
  const lora = useMemo(() => {
    const d = 12;
    let s = 99;
    const rnd = () => { s = (s * 1664525 + 1013904223) & 0x7fffffff; return s / 0x7fffffff - 0.5; };
    const W = Array.from({ length: d }, () => Array.from({ length: d }, () => rnd() * 0.6));
    const A = Array.from({ length: rank }, () => Array.from({ length: d }, () => rnd() * 0.8));
    const B = Array.from({ length: d }, () => Array.from({ length: rank }, () => rnd() * 0.8));
    const dW = Array.from({ length: d }, (_, i) => Array.from({ length: d }, (_, j) => {
      let acc = 0;
      for (let r = 0; r < rank; r++) acc += B[i][r] * A[r][j];
      return (alpha / rank) * acc;
    }));
    const frob = (M: number[][]) => Math.sqrt(M.flat().reduce((s2, v) => s2 + v * v, 0));
    return { W, A, B, dW, d, frobW: frob(W), frobDW: frob(dW), params: rank * d * 2, fullParams: d * d };
  }, [rank, alpha]);

  const paint = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!painting.current) return;
    const r = e.currentTarget.getBoundingClientRect();
    const x = Math.floor(((e.clientX - r.left) / r.width) * PATCH);
    const y = Math.floor(((e.clientY - r.top) / r.height) * PATCH);
    const next = [...mask];
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const xx = x + dx, yy = y + dy;
      if (xx >= 0 && yy >= 0 && xx < PATCH && yy < PATCH) next[yy * PATCH + xx] = true;
    }
    setMask(next);
  };

  const maskCanvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = maskCanvas.current;
    if (!c) return;
    const scale = 12;
    c.width = PATCH * scale; c.height = PATCH * scale;
    const ctx = c.getContext('2d')!;
    for (let y = 0; y < PATCH; y++) {
      for (let x = 0; x < PATCH; x++) {
        const v = img.gray[y * PATCH + x] ?? 0;
        const g = Math.round(v * 255);
        ctx.fillStyle = mask[y * PATCH + x] ? 'rgba(255,107,129,.85)' : `rgb(${g},${g},${g})`;
        ctx.fillRect(x * scale, y * scale, scale, scale);
      }
    }
  }, [mask, img]);

  const view = (a: ArrayLike<number>) => Array.from(a, (v) => Math.min(1, Math.max(0, v)));

  if (!toy) {
    return <Lab num="17" kicker="Systems" title="Diffusion Applications Studio" lede="Preparing the denoiser…"><Panel><div className="small muted">Training the shared toy denoiser ({Math.round(progress * 100)}%).</div></Panel></Lab>;
  }

  return (
    <Lab num="17" kicker="Systems" title="Diffusion Applications Studio"
      lede="Four applications built on the same reverse process: image-to-image, inpainting, structural conditioning, and low-rank adaptation. Each tab runs real arithmetic on your image.">

      <div className="row" style={{ marginBottom: 14 }}>
        <div className="seg">
          {([['img2img', 'Image-to-image'], ['inpaint', 'Inpainting'], ['controlnet', 'ControlNet'], ['lora', 'LoRA']] as [Tab, string][]).map(([t, l]) => (
            <button key={t} className={tab === t ? 'on' : ''} onClick={() => setTab(t)}>{l}</button>
          ))}
        </div>
      </div>

      {tab === 'img2img' && img2img && (
        <Section title="Image-to-image" tag="strength = starting timestep">
          <div className="grid g2">
            <Panel title="Inputs">
              <ImagePicker onExample={loadExample} onFile={loadFile} current={img.label} error={error} size={PATCH} />
              <Slider label="denoising strength" min={0.05} max={1} step={0.05} value={strength} onChange={setStrength} format={(v) => v.toFixed(2)} />
              <Slider label="seed" min={1} max={99} value={seed} onChange={setSeed} />
              <div className="grid g2" style={{ marginTop: 8 }}>
                <Stat label="start timestep" value={img2img.t0} />
                <Stat label="√ᾱ at start" value={fmt(toy.sched.sqrtAlphaBar[img2img.t0], 3)} tone="c" />
              </div>
              <div className="small muted" style={{ marginTop: 8 }}>
                Strength s means: noise the input up to t = s·(T−1), then run the reverse process from there. Small s keeps the composition, large s lets the model invent.
              </div>
            </Panel>
            <Panel title="Result" tag="real reverse process">
              <div className="grid g3">
                <div><div className="tag">x₀</div><TensorCanvas data={img.gray} w={PATCH} h={PATCH} scale={6} /></div>
                <div><div className="tag">noised at t={img2img.t0}</div><TensorCanvas data={view(img2img.start)} w={PATCH} h={PATCH} scale={6} /></div>
                <div><div className="tag">denoised</div><TensorCanvas data={view(img2img.result)} w={PATCH} h={PATCH} scale={6} /></div>
              </div>
              <Equation tex="x_{t_0} = \sqrt{\bar\alpha_{t_0}}x_0 + \sqrt{1-\bar\alpha_{t_0}}\,\varepsilon \;\;\longrightarrow\;\; \text{reverse}(t_0 \to 0)" />
            </Panel>
          </div>
          <Note kind="honest">
            The toy denoiser has never seen your upload, so "denoised" here means "the model's reconstruction from partial noise", not a stylised redraw.
            What transfers to a real pipeline is the mechanism: strength picks the entry timestep, and the same reverse loop runs from there.
          </Note>
        </Section>
      )}

      {tab === 'inpaint' && inpaint && (
        <Section title="Inpainting" tag="paint a mask">
          <div className="grid g2">
            <Panel title="Mask" tag="click and drag">
              <canvas ref={maskCanvas} style={{ width: '100%', imageRendering: 'pixelated', borderRadius: 10, cursor: 'crosshair', border: '1px solid var(--line)' }}
                onMouseDown={() => { painting.current = true; }}
                onMouseUp={() => { painting.current = false; }}
                onMouseLeave={() => { painting.current = false; }}
                onMouseMove={paint} />
              <div className="row" style={{ marginTop: 8 }}>
                <button className="btn sm" onClick={() => setMask(new Array(N).fill(false))}>Erase mask</button>
                <button className="btn sm" onClick={() => setMask(new Array(N).fill(true))}>Invert (all)</button>
                <button className="btn sm" onClick={() => setMask(mask.map((m) => !m))}>Invert</button>
                <span className="small muted">{mask.filter(Boolean).length} / {N} masked</span>
              </div>
            </Panel>
            <Panel title="Reconstruction" tag="masked region regenerated">
              <div className="grid g3">
                <div><div className="tag">original</div><TensorCanvas data={img.gray} w={PATCH} h={PATCH} scale={6} /></div>
                <div><div className="tag">mask</div><TensorCanvas data={mask.map((m) => (m ? 1 : 0.15))} w={PATCH} h={PATCH} scale={6} /></div>
                <div><div className="tag">inpainted</div><TensorCanvas data={view(inpaint)} w={PATCH} h={PATCH} scale={6} /></div>
              </div>
              <div className="small muted" style={{ marginTop: 8 }}>
                Each reverse step denoises the whole tensor, then every unmasked pixel is replaced by the original image noised to that same timestep.
                That keeps known content consistent while the masked region is regenerated from noise.
              </div>
            </Panel>
          </div>
        </Section>
      )}

      {tab === 'controlnet' && (
        <Section title="ControlNet-style conditioning" tag="real edge detection">
          <div className="grid g2">
            <Panel title="Structural signal">
              <ImagePicker onExample={loadExample} onFile={loadFile} current={img.label} error={error} size={img.w} />
              <Slider label="edge threshold" min={0.02} max={0.5} step={0.01} value={edgeThreshold} onChange={setEdgeThreshold} format={(v) => v.toFixed(2)} />
              <div className="grid g2" style={{ marginTop: 8 }}>
                <div><div className="tag">input</div><TensorCanvas data={img.gray} w={img.w} h={img.h} scale={5} /></div>
                <div><div className="tag">edges (Sobel + threshold)</div><TensorCanvas data={edges} w={img.w} h={img.h} scale={5} /></div>
              </div>
              <div className="small muted" style={{ marginTop: 8 }}>
                Sobel magnitude is computed here from your pixels; the threshold turns it into the binary conditioning map a Canny ControlNet would consume.
              </div>
            </Panel>
            <Panel title="How the conditioning is injected" tag="architecture">
              <div className="step"><span className="n">1</span><span>The control image is encoded by a <b>copy</b> of the U-Net encoder (weights frozen from the base model).</span></div>
              <div className="step"><span className="n">2</span><span>Its feature maps are added to the base U-Net's decoder features at matching resolutions, through zero-initialised 1×1 convolutions.</span></div>
              <div className="step"><span className="n">3</span><span>Zero initialisation means training starts from the base model's behaviour, then learns to obey the control signal.</span></div>
              <Equation tex="h_{i} \leftarrow h_{i} + \mathcal{Z}_i\!\left(\text{control encoder}_i(\text{edge map})\right)" />
              <Note kind="warn">
                No ControlNet weights are available in this deployment, so this tab shows the conditioning signal and the injection mechanism — it does not generate a
                conditioned image. Claiming otherwise would be fabrication.
              </Note>
            </Panel>
          </div>
        </Section>
      )}

      {tab === 'lora' && (
        <Section title="LoRA: low-rank adaptation" tag="real matrices">
          <div className="grid g2">
            <Panel title="Controls">
              <Slider label="rank r" min={1} max={12} step={1} value={rank} onChange={setRank} />
              <Slider label="alpha α" min={1} max={32} step={1} value={alpha} onChange={setAlpha} />
              <div className="grid g2" style={{ marginTop: 8 }}>
                <Stat label="LoRA params" value={lora.params.toLocaleString()} />
                <Stat label="full matrix" value={lora.fullParams.toLocaleString()} tone="a" />
                <Stat label="‖W‖_F" value={fmt(lora.frobW, 2)} tone="c" />
                <Stat label="‖ΔW‖_F" value={fmt(lora.frobDW, 2)} tone="g" />
              </div>
              <Equation tex="W' = W + \frac{\alpha}{r}\,B A,\qquad B\in\mathbb{R}^{d\times r},\;A\in\mathbb{R}^{r\times d}" />
              <div className="small muted">
                The base weights W stay frozen; only A and B receive gradients. At r = 4 and d = 12 that is {4 * 12 * 2} parameters instead of {12 * 12}.
                In real models d is 768–1280, so a rank-4 adapter is a fraction of a percent of the original matrix.
              </div>
            </Panel>
            <Panel title="Matrices" tag="W, ΔW = BA">
              <div className="grid g3">
                {[{ m: lora.W, t: 'W (frozen)' }, { m: lora.dW, t: 'ΔW = α/r · BA' }].map(({ m, t }) => (
                  <div key={t}>
                    <div className="tag">{t}</div>
                    <div className="heat" style={{ gridTemplateColumns: `repeat(${lora.d}, 1fr)` }}>
                      {m.flat().map((v, i) => {
                        const a = Math.min(1, Math.abs(v) / 0.8);
                        return <span key={i} style={{ background: v >= 0 ? `rgba(124,92,255,${0.08 + a * 0.9})` : `rgba(34,211,238,${0.08 + a * 0.9})` }} />;
                      })}
                    </div>
                  </div>
                ))}
                <div>
                  <div className="tag">A (r×d)</div>
                  <div className="heat" style={{ gridTemplateColumns: `repeat(${lora.d}, 1fr)` }}>
                    {lora.A.flat().map((v, i) => <span key={i} style={{ background: v >= 0 ? `rgba(45,212,167,${Math.min(1, Math.abs(v))})` : `rgba(245,165,36,${Math.min(1, Math.abs(v))})` }} />)}
                  </div>
                </div>
              </div>
            </Panel>
          </div>
          <Panel title="How LoRA compares to the alternatives" tag="methods">
            <div className="scroll-x">
              <table>
                <thead><tr><th>method</th><th>what changes</th><th>typical size</th><th>what it can learn</th></tr></thead>
                <tbody>
                  <tr><td>Full fine-tuning</td><td>every weight of the U-Net</td><td>~860M params</td><td>anything, but expensive and easy to overfit</td></tr>
                  <tr><td>LoRA</td><td>low-rank ΔW on attention projections</td><td>1M–50M params</td><td>style, subject, concept — composable at inference</td></tr>
                  <tr><td>Textual inversion</td><td>one new token embedding</td><td>~1k params</td><td>a concept expressed through the frozen model</td></tr>
                  <tr><td>DreamBooth</td><td>the whole U-Net, on a few images of one subject</td><td>~860M params</td><td>a specific subject, at the cost of a full model copy</td></tr>
                </tbody>
              </table>
            </div>
          </Panel>
        </Section>
      )}

      <Arabic>
        <b>أربع تطبيقات على نفس العملية العكسية:</b> الصورة-لصورة (بتحدد قوة التشويش ببداية الخطوة)،
        الـinpainting (بترسم ماسك والنموذج بيعيد بناء المنطقة المغطاة مع الحفاظ على الباقي)،
        الـControlNet (إشارة هيكلية زي الحدود بتتضاف لخصائص الـU-Net)، والـLoRA (مصفوفتين صغيرتين A وB بدل تعديل المصفوفة الكاملة).
        الـedges والمصفوفات هنا محسوبة فعليًا؛ التوليد الكامل محتاج موديل GPU مش متوصل.
      </Arabic>

      <Pager prev={{ to: '/labs/stable-diffusion', label: '16 · Pipeline' }} next={{ to: '/labs/modern-models', label: '18 · Modern Models' }} />
    </Lab>
  );
}
