import React, { useEffect, useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { Arabic, CodeBlock, Lab, Note, Panel, Pager, Section, Slider } from '../components/ui';
import { TensorCanvas } from '../components/ImagePicker';
import { Equation } from '../components/Eq';
import { cfgCombine, ddimStep, makeSchedule } from '../lib/ddpm';
import { N } from '../lib/nn';
import { ensureToy, toyEps, type Toy } from '../lib/toy';
import { RNG } from '../lib/rng';
import { hashEmbed } from '../lib/mat';
import { fmt } from '../lib/img';

const LAT = 8;
const CH = 4;
const TOKENS_MAX = 8;

interface NodeDef {
  id: string;
  name: string;
  shape: string;
  op: string;
  code: string;
  explain: string;
  link?: { to: string; label: string };
  x: number;
  y: number;
}

const NODES: NodeDef[] = [
  { id: 'prompt', name: 'Text prompt', shape: 'string', op: 'user input', code: 'prompt = "a bright ring"', explain: 'The only thing the user supplies. Everything after this is arithmetic.', x: 12, y: 20 },
  { id: 'tokenizer', name: 'Tokenizer', shape: '(L,) int', op: 'BPE to token ids', code: 'ids = tokenizer(prompt).input_ids  # (L,)', explain: 'Splits text into sub-word tokens and maps each to an id in the CLIP vocabulary (49,408 entries). This page uses a simplified whitespace tokeniser.', x: 150, y: 20, link: { to: '/labs/cross-attention', label: 'Module 13' } },
  { id: 'encoder', name: 'Text encoder', shape: '(L, 768)', op: 'CLIP text transformer', code: 'text_emb = text_encoder(ids)  # (L, 768)', explain: 'A frozen CLIP text transformer turns ids into contextual embeddings. Only the last hidden state reaches the U-Net.', x: 288, y: 20, link: { to: '/labs/cross-attention', label: 'Module 13' } },
  { id: 'latent', name: 'Initial latent', shape: `(${CH}, ${LAT}, ${LAT})`, op: 'sample N(0, I)', code: 'latents = torch.randn(1, 4, 64, 64, generator=g)', explain: 'Text-to-image starts from pure noise. No VAE encoder is involved; the encoder is only needed for image-to-image.', x: 426, y: 20, link: { to: '/labs/latent-space', label: 'Module 14' } },
  { id: 'temb', name: 'Timestep embedding', shape: '(1, 1280)', op: 'sinusoidal + MLP', code: 'temb = time_proj(torch.tensor([t]))', explain: 'Tells the U-Net which noise level it is denoising.', x: 12, y: 120, link: { to: '/labs/timestep-embeddings', label: 'Module 11' } },
  { id: 'unet_c', name: 'U-Net (conditional)', shape: `(${CH}, ${LAT}, ${LAT})`, op: 'eps_theta(x_t, t, text_emb)', code: 'eps_c = unet(latents, t, encoder_hidden_states=text_emb)', explain: 'The conditional prediction: noise given the prompt. Here the denoiser is the toy MLP and conditioning is a synthetic bias added to its input.', x: 150, y: 120, link: { to: '/labs/unet', label: 'Module 10' } },
  { id: 'unet_u', name: 'U-Net (unconditional)', shape: `(${CH}, ${LAT}, ${LAT})`, op: 'eps_theta(x_t, t, empty)', code: 'eps_u = unet(latents, t, encoder_hidden_states=None)', explain: 'The same network with the prompt removed. Classifier-free guidance needs both predictions.', x: 288, y: 120 },
  { id: 'cfg', name: 'CFG combine', shape: `(${CH}, ${LAT}, ${LAT})`, op: 'eps_u + w(eps_c - eps_u)', code: 'eps = eps_u + guidance_scale * (eps_c - eps_u)', explain: 'Pushes the prediction away from the unconditional one. w = 7.5 is the usual Stable Diffusion default.', x: 426, y: 120, link: { to: '/labs/guidance', label: 'Module 09' } },
  { id: 'sched', name: 'Scheduler step', shape: `(${CH}, ${LAT}, ${LAT})`, op: 'DDIM / Euler / DPM', code: 'latents = scheduler.step(eps, t, latents).prev_sample', explain: 'Turns the prediction into the next latent. The scheduler decides how many steps and whether the path is deterministic.', x: 564, y: 120, link: { to: '/labs/samplers', label: 'Module 12' } },
  { id: 'vae', name: 'VAE decoder', shape: '(3, 512, 512)', op: 'latent to image', code: 'image = vae.decode(latents / 0.18215).sample', explain: 'One pass at the very end: decodes the 4-channel latent back to RGB. Here it is a documented block-upsample stand-in, not a trained decoder.', x: 564, y: 220, link: { to: '/labs/latent-space', label: 'Module 14' } },
  { id: 'image', name: 'Output image', shape: '(3, H, W)', op: 'clamp to [0, 1]', code: 'image = (image / 2 + 0.5).clamp(0, 1)', explain: 'The final pixels. Everything before this point happened in latent space.', x: 426, y: 220 },
];

export default function StableDiffusion() {
  const [toy, setToy] = useState<Toy | null>(null);
  const [progress, setProgress] = useState(0);
  const [prompt, setPrompt] = useState('a bright ring');
  const [steps, setSteps] = useState(12);
  const [cfg, setCfg] = useState(7.5);
  const [seed, setSeed] = useState(21);
  const [condStrength, setCondStrength] = useState(0.9);
  const [active, setActive] = useState('prompt');
  const [cursor, setCursor] = useState(0);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    let alive = true;
    ensureToy((p) => alive && setProgress(p)).then((t) => alive && setToy(t));
    return () => { alive = false; };
  }, []);

  const run = useMemo(() => {
    if (!toy) return null;
    const sched = makeSchedule('cosine', { T: 200 });
    const T = sched.T;
    const rng = new RNG(seed);
    const tokens = prompt.toLowerCase().replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter(Boolean).slice(0, TOKENS_MAX);
    const emb = tokens.length ? tokens.map((t, i) => hashEmbed(t, 8, i * 13)) : [new Array(8).fill(0)];
    let s = 7;
    const rnd = () => { s = (s * 1664525 + 1013904223) & 0x7fffffff; return s / 0x7fffffff - 0.5; };
    const bias = new Float64Array(N);
    for (let k = 0; k < N; k++) {
      let acc = 0;
      for (const e of emb) for (let j = 0; j < 8; j++) acc += e[j] * rnd();
      bias[k] = Math.tanh(acc * 0.4);
    }

    const ts: number[] = [];
    for (let i = 0; i < steps; i++) ts.push(Math.round(((T - 1) * (steps - 1 - i)) / (steps - 1)));
    let lat = Array.from({ length: CH }, () => rng.normal(N));
    const frames: { step: number; t: number; lat: Float64Array[]; eps: Float64Array }[] = [];
    for (let i = 0; i < ts.length; i++) {
      const t = ts[i];
      const tPrev = i + 1 < ts.length ? ts[i + 1] : -1;
      const eps: Float64Array[] = [];
      for (let c = 0; c < CH; c++) {
        const condIn = new Float64Array(N);
        for (let k = 0; k < N; k++) condIn[k] = lat[c][k] + condStrength * bias[k];
        const ec = toyEps(toy, condIn, t);
        const eu = toyEps(toy, lat[c], t);
        eps.push(cfgCombine(eu, ec, cfg));
      }
      const next = lat.map((l, c) => ddimStep(l, eps[c], t, tPrev, sched, 0, null));
      frames.push({ step: i, t, lat: lat.map((l) => Float64Array.from(l)), eps: eps[0] });
      lat = next;
    }
    const image = new Float64Array(32 * 32);
    for (let y = 0; y < 32; y++) {
      for (let x = 0; x < 32; x++) {
        let v = 0;
        for (let c = 0; c < CH; c++) v += lat[c][Math.floor(y / 4) * LAT + Math.floor(x / 4)] / CH;
        image[y * 32 + x] = Math.min(1, Math.max(0, v * 0.9 + 0.5));
      }
    }
    return { tokens, emb, ts, frames, finalLat: lat, image, T };
  }, [toy, prompt, steps, cfg, seed, condStrength]);

  const events = useMemo(() => {
    if (!run) return [];
    const list: { node: string; step: number; t: number }[] = [];
    ['prompt', 'tokenizer', 'encoder', 'latent'].forEach((n) => list.push({ node: n, step: -1, t: run.T - 1 }));
    run.frames.forEach((f) => {
      ['temb', 'unet_c', 'unet_u', 'cfg', 'sched'].forEach((n) => list.push({ node: n, step: f.step, t: f.t }));
    });
    list.push({ node: 'vae', step: run.frames.length, t: 0 });
    list.push({ node: 'image', step: run.frames.length, t: 0 });
    return list;
  }, [run]);

  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => {
      setCursor((c) => {
        if (c >= events.length - 1) { setPlaying(false); return c; }
        const next = c + 1;
        setActive(events[next]?.node ?? 'image');
        return next;
      });
    }, 300);
    return () => clearInterval(id);
  }, [playing, events.length]);

  if (!toy || !run) {
    return (
      <Lab num="16" kicker="Systems" title="Stable Diffusion Pipeline" lede="Preparing the denoiser…">
        <Panel><div className="small muted">Training the shared toy denoiser ({Math.round(progress * 100)}%).</div></Panel>
      </Lab>
    );
  }

  const ev = events[Math.min(cursor, events.length - 1)];
  const frame = run.frames[Math.max(0, Math.min(ev?.step ?? 0, run.frames.length - 1))];
  const node = NODES.find((n) => n.id === (ev?.node ?? 'prompt'))!;

  return (
    <Lab num="16" kicker="Systems" title="Stable Diffusion Pipeline"
      lede="The whole inference graph, node by node: prompt, tokens, embeddings, latent noise, U-Net, guidance, scheduler, VAE. Select any node to see its tensor, its operation and its code.">

      <Note kind="honest">
        The <b>graph, shapes, scheduling and CFG arithmetic are real</b> and executed here. The denoiser is the toy 16×16 MLP standing in for a U-Net,
        the text encoder is a hash projection standing in for CLIP, and the VAE decoder is a block upsample. No GPU model is connected to this deployment,
        so nothing here claims to be Stable Diffusion's own output.
      </Note>

      <Panel title="Controls" tag="everything recomputes">
        <div className="grid g2">
          <div>
            <div className="field"><span>Prompt</span><input type="text" value={prompt} onChange={(e) => setPrompt(e.target.value)} /></div>
            <div className="row" style={{ marginTop: 8, gap: 6 }}>
              {run.tokens.map((t, i) => <span key={i} className="tag v">{t}</span>)}
            </div>
          </div>
          <div>
            <Slider label="inference steps" min={4} max={20} value={steps} onChange={setSteps} />
            <Slider label="CFG scale w" min={0} max={12} step={0.5} value={cfg} onChange={setCfg} format={(v) => v.toFixed(1)} />
            <Slider label="conditioning strength (stand-in)" min={0} max={2} step={0.1} value={condStrength} onChange={setCondStrength} format={(v) => v.toFixed(1)} />
          </div>
        </div>
        <div className="row" style={{ marginTop: 10 }}>
          <button className="btn sm primary" onClick={() => { setCursor(0); setPlaying(true); }}>▶ Run all</button>
          <button className="btn sm" onClick={() => setPlaying(false)}>❚❚ Pause</button>
          <button className="btn sm" onClick={() => {
            const next = Math.min(events.length - 1, cursor + 1);
            setCursor(next);
            setActive(events[next]?.node ?? 'image');
          }}>⏭ Execute one step</button>
          <button className="btn sm" onClick={() => { setCursor(0); setActive('prompt'); }}>↺ Reset</button>
          <button className="btn sm" onClick={() => setSeed(seed + 1)}>New seed</button>
          <span className="small mono muted">{cursor} / {events.length - 1} events</span>
        </div>
        <div style={{ marginTop: 10 }}>
          <Slider label="jump to event" min={0} max={events.length - 1} value={cursor} onChange={(v) => { setPlaying(false); setCursor(v); setActive(events[v]?.node ?? 'image'); }} />
        </div>
      </Panel>

      <Section title="The graph" tag="click a node">
        <Panel>
          <svg className="viz" viewBox="0 0 700 270" style={{ background: 'var(--panel-2)', borderRadius: 10 }}>
            <defs>
              <marker id="a2" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 z" fill="var(--muted)" /></marker>
            </defs>
            {[['prompt', 'tokenizer'], ['tokenizer', 'encoder'], ['latent', 'unet_c'], ['encoder', 'unet_c'], ['unet_c', 'cfg'], ['unet_u', 'cfg'], ['cfg', 'sched'], ['sched', 'vae'], ['vae', 'image'], ['temb', 'unet_c']].map(([a, b], i) => {
              const A = NODES.find((n) => n.id === a)!;
              const B = NODES.find((n) => n.id === b)!;
              return <line key={i} x1={A.x + 122} y1={A.y + 17} x2={B.x - 2} y2={B.y + 17} stroke="var(--muted)" strokeWidth={1.1} markerEnd="url(#a2)" opacity={0.55} />;
            })}
            <path d={`M${NODES.find((n) => n.id === 'sched')!.x + 60},${NODES.find((n) => n.id === 'sched')!.y + 36} C520,190 200,190 ${NODES.find((n) => n.id === 'unet_c')!.x + 60},${NODES.find((n) => n.id === 'unet_c')!.y + 36}`}
              fill="none" stroke="var(--cyan)" strokeWidth={1.2} strokeDasharray="4 3" markerEnd="url(#a2)" opacity={0.8} />
            {NODES.map((n) => (
              <g key={n.id} onClick={() => { setActive(n.id); const idx = events.findIndex((e) => e.node === n.id); if (idx >= 0) setCursor(idx); }} style={{ cursor: 'pointer' }}>
                <rect x={n.x} y={n.y} width={122} height={36} rx={7}
                  fill={active === n.id ? 'var(--violet-soft)' : 'var(--panel)'}
                  stroke={active === n.id ? 'var(--violet)' : 'var(--line-strong)'} strokeWidth={active === n.id ? 1.6 : 1} />
                <text x={n.x + 61} y={n.y + 15} textAnchor="middle" style={{ fill: 'var(--text)', fontSize: 8.6 }}>{n.name}</text>
                <text x={n.x + 61} y={n.y + 27} textAnchor="middle" style={{ fontSize: 7.4 }}>{n.shape}</text>
              </g>
            ))}
            <text x={205} y={210} style={{ fontSize: 9, fill: 'var(--cyan)' }}>loop: t = T−1 … 0</text>
          </svg>
        </Panel>
      </Section>

      <Section title="Inspector" tag={node.name}>
        <div className="grid g2">
          <Panel title={node.name} tag={node.shape}>
            <div className="kv" style={{ marginBottom: 8 }}>
              <dt>operation</dt><dd>{node.op}</dd>
              <dt>shape</dt><dd>{node.shape}</dd>
              <dt>timestep</dt><dd>{ev?.t ?? '—'}</dd>
              <dt>event</dt><dd>{cursor} / {events.length - 1}</dd>
            </div>
            <div className="small" style={{ color: 'var(--text-2)' }}>{node.explain}</div>
            <div style={{ marginTop: 10 }}><CodeBlock lang="python" code={node.code} /></div>
            {node.link && <Link className="btn sm" style={{ marginTop: 10 }} to={node.link.to}>Open {node.link.label} →</Link>}
          </Panel>
          <Panel title="Data at this point" tag="live">
            {node.id === 'prompt' && <div className="small">Prompt: “{prompt}”</div>}
            {node.id === 'tokenizer' && (
              <div className="mono small">ids = [{run.tokens.map((t, i) => 1000 + (t.charCodeAt(0) * 37 + i * 11) % 49000).join(', ')}]</div>
            )}
            {node.id === 'encoder' && (
              <div className="mono small">
                {run.emb.slice(0, 3).map((e, i) => <div key={i}>{run.tokens[i]}: [{e.map((v) => fmt(v, 2)).join(', ')}]</div>)}
              </div>
            )}
            {['latent', 'unet_c', 'unet_u', 'cfg', 'sched'].includes(node.id) && (
              <>
                <div className="tag">channel 0 of x_t</div>
                <TensorCanvas data={Array.from(frame.lat[0], (v) => Math.min(1, Math.max(0, 0.5 + v / 4)))} w={LAT} h={LAT} scale={14} grid />
                <div className="mono small" style={{ marginTop: 6 }}>
                  eps range [{fmt(Math.min(...Array.from(frame.eps)), 2)}, {fmt(Math.max(...Array.from(frame.eps)), 2)}]
                </div>
              </>
            )}
            {node.id === 'temb' && <div className="small">Sinusoidal embedding of t={frame.t} (module 11 shows the vector itself).</div>}
            {(node.id === 'vae' || node.id === 'image') && <TensorCanvas data={run.image} w={32} h={32} scale={5} />}
          </Panel>
        </div>
      </Section>

      <Section title="The loop, unrolled" tag="latent trajectory">
        <Panel>
          <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit,minmax(90px,1fr))' }}>
            {run.frames.map((f, i) => (
              <div key={i} onClick={() => { const idx = events.findIndex((e) => e.node === 'sched' && e.step === i); if (idx >= 0) setCursor(idx); }} style={{ cursor: 'pointer' }}>
                <TensorCanvas data={Array.from(f.lat[0], (v) => Math.min(1, Math.max(0, 0.5 + v / 4)))} w={LAT} h={LAT} scale={5} />
                <div className="small mono muted" style={{ textAlign: 'center' }}>t={f.t}</div>
              </div>
            ))}
          </div>
        </Panel>
      </Section>

      <Section title="Training vs inference" tag="do not conflate">
        <div className="grid g2">
          <Panel title="Training" tag="once, offline">
            <div className="step"><span className="n">1</span><span>Sample a real image, encode it with the VAE (cached), add noise at a random t.</span></div>
            <div className="step"><span className="n">2</span><span>Predict ε, compute MSE, backprop through the U-Net only.</span></div>
            <div className="step"><span className="n">3</span><span>Text encoder and VAE stay frozen; the U-Net and its cross-attention weights move.</span></div>
          </Panel>
          <Panel title="Inference" tag="every generation">
            <div className="step"><span className="n">1</span><span>Start from Gaussian noise in latent space. No encoder, no real image.</span></div>
            <div className="step"><span className="n">2</span><span>Loop: predict ε twice (conditional and unconditional), combine with CFG, step the scheduler.</span></div>
            <div className="step"><span className="n">3</span><span>Decode the final latent with the VAE once. Gradients never exist here.</span></div>
          </Panel>
        </div>
        <Equation tex="\text{cost} \approx \underbrace{2}_{\text{CFG}} \times \underbrace{S}_{\text{steps}} \times \underbrace{1\ \text{U-Net pass}}_{\approx 860\text{M params}}" />
      </Section>

      <Arabic>
        <b>خط الأنابيب كامل:</b> برومبت ← توكنات ← تضمينات ← لاتنت عشوائي ← (U-Net شرطي + غير شرطي ← CFG ← scheduler) لكل خطوة ← VAE decoder ← صورة.
        جرّب «Execute one step» وشوف كل عقدة وبياناتها. الحسابات هنا حقيقية لكن الشبكة بديل تعليمي صغير — مفيش موديل GPU متوصل بالموقع.
      </Arabic>

      <Pager prev={{ to: '/labs/variational-bound', label: '15 · Variational Bound' }} next={{ to: '/labs/applications', label: '17 · Applications' }} />
    </Lab>
  );
}
