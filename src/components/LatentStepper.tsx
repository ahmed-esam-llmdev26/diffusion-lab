import React, { useEffect, useMemo, useState } from 'react';
import { Note, Seg, Slider, Stat } from './ui';
import { TensorCanvas } from './ImagePicker';
import { N, paramCount, createModel } from '../lib/nn';
import { fmt } from '../lib/img';
import { signed, view } from '../lib/sampling';
import {
  LAT,
  LATCH,
  LDIM,
  convMacs,
  decode,
  encode,
  ensureLatToy,
  forwardAt,
  latParamCount,
  sampleLatent,
  unscaleCode,
  type LatToy,
} from '../lib/latent';

const BEATS = [
  { id: 'cost', title: 'Why pixels are expensive' },
  { id: 'compress', title: 'Compress first: a real autoencoder' },
  { id: 'latent', title: 'What a latent actually is' },
  { id: 'math', title: 'Same equations, smaller space' },
  { id: 'work', title: 'Where the work goes' },
  { id: 'parts', title: 'The five components' },
  { id: 'pipeline', title: 'Noise to pixels, end to end' },
];

export default function LatentStepper() {
  const [toy, setToy] = useState<LatToy | null>(null);
  const [progress, setProgress] = useState(0);
  const [beat, setBeat] = useState(0);
  const [seed, setSeed] = useState(42);
  const [pick, setPick] = useState(0);
  const [res, setRes] = useState(512);
  const [t, setT] = useState(120);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    let alive = true;
    ensureLatToy((p) => alive && setProgress(p)).then((x) => alive && setToy(x));
    return () => {
      alive = false;
    };
  }, []);

  const run = useMemo(() => {
    if (!toy) return null;
    const T = toy.schedule.T;
    return sampleLatent(toy.model, toy.schedule, seed, [T, Math.floor(T * 0.7), 40, 0], (z) => unscaleCode(toy, z));
  }, [toy, seed]);

  const pixelModelParams = useMemo(() => paramCount(createModel(128, 7)), []);

  if (!toy || !run) {
    return (
      <div className="stepper">
        <div className="small muted" style={{ padding: 18 }}>
          Training in your browser — {Math.round(progress * 100)}%. A linear autoencoder 256 → 64 → 256 on 96 synthetic 16×16 patches, then a small
          noise predictor on the 64-number code with the same DDPM loss the pixel-space toy uses. Both are trained here, not loaded.
        </div>
      </div>
    );
  }

  const T = toy.schedule.T;
  const x = toy.data[pick % toy.data.length];
  const z = encode(toy.ae, x);
  const xh = decode(toy.ae, z);
  const errMap = Array.from(x, (v, i) => Math.abs(v - xh[i]));

  const next = () => setBeat((b) => Math.min(BEATS.length - 1, b + 1));
  const prev = () => setBeat((b) => Math.max(0, b - 1));

  const body = () => {
    switch (BEATS[beat].id) {
      case 'cost': {
        const pos = res * res;
        const macs = convMacs(res, res, 320, 320);
        const macsLat = convMacs(64, 64, 320, 320);
        return (
          <>
            <div className="stp-controls" style={{ display: 'flex', borderTop: 0, paddingTop: 0, marginTop: 0 }}>
              <div className="stp-ctl">
                <span className="stp-lbl">image side</span>
                <Seg value={res} onChange={(v) => setRes(Number(v))} options={[{ v: 256, l: '256' }, { v: 512, l: '512' }, { v: 1024, l: '1024' }]} />
              </div>
            </div>
            <div className="stp-nums" style={{ marginTop: 12 }}>
              <Stat label="spatial locations" value={pos.toLocaleString()} hint={`${res} × ${res}`} />
              <Stat label="raw numbers (RGB)" value={(pos * 3).toLocaleString()} hint="× 3 channels" tone="c" />
              <Stat label="one 3×3 conv, 320→320" value={`${(macs / 1e9).toFixed(1)} G`} hint="multiply-accumulates" tone="a" />
              <Stat label="same layer at 64 × 64" value={`${(macsLat / 1e9).toFixed(2)} G`} hint={`${(macs / macsLat).toFixed(0)}× less`} tone="g" />
            </div>
            <div className="stp-bars" style={{ marginTop: 14 }}>
              <div className="stp-bar">
                <div style={{ width: '100%', background: 'var(--violet)', opacity: 0.55 }} />
              </div>
              <div className="stp-bar" style={{ marginTop: 6 }}>
                <div style={{ width: `${(100 * macsLat) / macs}%`, background: 'var(--green)', opacity: 0.7 }} />
              </div>
              <div className="stp-legend">
                <span><i style={{ background: 'var(--violet)' }} />denoise at {res} × {res}</span>
                <span><i style={{ background: 'var(--green)' }} />denoise at 64 × 64 (a latent)</span>
              </div>
            </div>
            <p className="stp-say">
              The number is the whole argument of slide 81: a denoiser runs on the full grid, and again, and again — 20 to 100 times. Every one of those
              passes pays this cost. If the expensive loop ran on a 64 × 64 grid instead, this single layer would do {(macs / macsLat).toFixed(0)}× fewer
              multiply-accumulates.
            </p>
            <Note kind="honest">
              These are arithmetic on a stated layer (one 3×3 convolution, 320 in, 320 out), not a benchmark of a real model. The real U-Net has dozens
              of such layers, attention blocks and up/down sampling, so its true cost is larger; the ratio between the two resolutions is what the
              arithmetic establishes, and the next beats check that the smaller grid still carries the picture.
            </Note>
          </>
        );
      }

      case 'compress': {
        return (
          <>
            <div className="stp-row three">
              {img(view(x), `x — the input patch (${N} numbers)`)}
              {img(view(xh), 'x̂ — decoded from the 64-number code', 5)}
              {img(view(errMap.map((v) => v * 4)), 'error |x − x̂|, ×4 for visibility')}
              <div className="stp-ask">
                <div className="stp-ask-q">A learned encoder and decoder, trained in this tab.</div>
                <div className="stp-two">
                  <div><span className="stp-k">numbers in</span><span className="mono">{N} (16 × 16 × 1)</span></div>
                  <div><span className="stp-k">numbers in the code</span><span className="mono">{LDIM} ({LAT} × {LAT} × {LATCH})</span></div>
                  <div><span className="stp-k">final training MSE</span><span className="mono">{fmt(toy.ae.recon, 5)}</span></div>
                  <div><span className="stp-k">autoencoder parameters</span><span className="mono">{toy.ae.params.toLocaleString()}</span></div>
                </div>
              </div>
            </div>
            <p className="stp-say">
              The reconstruction is close, not exact: the code holds {LDIM} numbers where the patch had {N}, so something is lost on purpose. That is
              slide 82's point in one picture — the compression is lossy, and what survives is the structure you need to recognise the shape.
            </p>
            <Note kind="honest">
              This is a <b>linear</b> autoencoder (one matrix each way), not a VAE: no KL term, no sampling head, no perceptual loss. Real latent diffusion
              uses a convolutional VAE whose decoder is what makes x̂ look photographic. Everything above is measured on this page's own weights: the
              MSE, the parameter count and the error map are real, the architecture is the labelled stand-in.
            </Note>
          </>
        );
      }

      case 'latent': {
        const chans = Array.from({ length: LATCH }, (_, c) => {
          const m = new Float64Array(LAT * LAT);
          for (let i = 0; i < LAT * LAT; i++) m[i] = z[c * LAT * LAT + i];
          const lo = Math.min(...Array.from(m));
          const hi = Math.max(...Array.from(m));
          return Array.from(m, (v) => (hi - lo < 1e-9 ? 0.5 : (v - lo) / (hi - lo)));
        });
        const thumb = new Float64Array(LAT * LAT);
        const s = 16 / LAT;
        for (let y = 0; y < LAT; y++) {
          for (let xx = 0; xx < LAT; xx++) {
            let a = 0;
            for (let dy = 0; dy < s; dy++) for (let dx = 0; dx < s; dx++) a += x[(y * s + dy) * 16 + (xx * s + dx)];
            thumb[y * LAT + xx] = a / (s * s);
          }
        }
        return (
          <>
            <div className="stp-row three">
              {img(view(x), 'the image', 5)}
              {img(view(thumb), 'a 4 × 4 thumbnail of it (averaged pixels)', 24, LAT, 132)}
              {chans.map((c, i) => img(c, `latent channel c${i + 1} (min–max scaled)`, 24, LAT, 132))}
            </div>
            <p className="stp-say">
              The four squares on the right are the code the denoiser would work on: {LDIM} numbers, arranged as {LAT} × {LAT} with {LATCH} channels. They
              are not a small copy of the picture — each channel is a learned mixture of everything in the patch, and nothing forces it to look like
              anything. Compare it with the thumbnail beside it: that one is just averaged pixels, and the network never sees it.
            </p>
            <Note kind="honest">
              Slide 83's warning is exactly this: a latent is a learned feature tensor, not a resized RGB image. The channels above are min–max scaled
              individually so you can see their structure at all — that scaling is for display, and the sampler works on the raw values.
            </Note>
          </>
        );
      }

      case 'math': {
        const xt = forwardAt(x, t, toy.schedule, seed);
        const zt = forwardAt(z, t, toy.schedule, seed);
        const ztImg = decode(toy.ae, zt);
        const sa = toy.schedule.sqrtAlphaBar[t];
        const sb = toy.schedule.sqrtOneMinusAlphaBar[t];
        return (
          <>
            <Slider label="timestep t" value={t} min={0} max={T - 1} step={1} onChange={setT} format={(v) => `${v} / ${T - 1}`} />
            <div className="stp-row three" style={{ marginTop: 10 }}>
              {img(view(xt), `x_t in pixel space — ${N} numbers`)}
              {img(view(ztImg), `z_t in latent space (${LDIM} numbers), decoded only to look at it`)}
              <div className="stp-ask">
                <div className="stp-ask-q">One equation, two spaces.</div>
                <div className="stp-two">
                  <div><span className="stp-k">√ᾱ_t</span><span className="mono">{fmt(sa, 4)}</span></div>
                  <div><span className="stp-k">√(1 − ᾱ_t)</span><span className="mono">{fmt(sb, 4)}</span></div>
                  <div><span className="stp-k">their squares</span><span className="mono">{fmt(sa * sa + sb * sb, 6)} = 1</span></div>
                  <div><span className="stp-k">same seed, same t</span><span className="mono">both sides</span></div>
                </div>
              </div>
            </div>
            <p className="stp-say">
              Nothing about the schedule changed: the same ᾱ_t multiplies the clean state and the same √(1 − ᾱ_t) multiplies the noise, in a 256-number
              patch and in a 64-number code alike. That is slide 84 in one line — the diffusion mathematics is identical, the representation is not. Move
              the slider and watch the picture arrive on both sides together.
            </p>
            <Note kind="honest">
              The right-hand picture is decoded from z_t only so you can see what the latent is doing; the denoiser never decodes mid-process. And note
              the two panels are not the same noise draw — the pixel side draws 256 Gaussians, the latent side 64 — so they are the same distribution,
              not the same numbers.
            </Note>
          </>
        );
      }

      case 'work': {
        const macsPix = convMacs(512, 512, 320, 320);
        const macsLat = convMacs(64, 64, 320, 320);
        return (
          <>
            <div className="ssp-scroll">
              <table className="ssp-tbl">
                <thead>
                  <tr><th>per denoising step</th><th>pixel space 512²</th><th>latent space 64²</th><th>ratio</th></tr>
                </thead>
                <tbody>
                  <tr><td>tensor the network reads</td><td className="num">512×512×3 = 786,432</td><td className="num">64×64×4 = 16,384</td><td className="num">48×</td></tr>
                  <tr><td>one 3×3 conv, 320→320</td><td className="num">{(macsPix / 1e9).toFixed(1)} G MACs</td><td className="num">{(macsLat / 1e9).toFixed(2)} G MACs</td><td className="num">{(macsPix / macsLat).toFixed(0)}×</td></tr>
                  <tr><td>this page's denoiser</td><td className="num">{pixelModelParams.toLocaleString()} params</td><td className="num">{latParamCount(toy.model).toLocaleString()} params</td><td className="num">{(pixelModelParams / latParamCount(toy.model)).toFixed(1)}×</td></tr>
                  <tr><td>measured: {T} sampling steps here</td><td className="num">—</td><td className="num">{fmt(run.ms, 1)} ms</td><td className="num">{run.nfe} network calls</td></tr>
                </tbody>
              </table>
            </div>
            <p className="stp-say">
              Read the last row carefully: it is the only measurement, and it is this toy on this machine. The arithmetic rows are the argument; the
              measurement is a reminder that a smaller tensor is not automatically a smaller wall-clock time.
            </p>
            <Note kind="honest">
              Slide 85 says the same thing: 64× fewer spatial positions is <b>not</b> a guaranteed 64× speedup. The VAE encoder and decoder are extra
              work the pixel model never pays, and the autoencoder's quality is the price of the whole saving. What latent diffusion buys is a smaller
              loop, not a free one.
            </Note>
          </>
        );
      }

      case 'parts':
        return (
          <>
            <div className="ssp-scroll">
              <table className="ssp-tbl">
                <thead>
                  <tr><th>#</th><th>component</th><th>its one job</th><th>shape on this page</th></tr>
                </thead>
                <tbody>
                  <tr><td>1</td><td>text encoder</td><td>prompt → a sequence of vectors C</td><td className="num">not in this toy (see G)</td></tr>
                  <tr><td>2</td><td>VAE encoder</td><td>image → latent z₀</td><td className="num">256 → {LDIM}</td></tr>
                  <tr><td>3</td><td>denoising network</td><td>predict the noise from z_t, t, C</td><td className="num">{latParamCount(toy.model).toLocaleString()} params</td></tr>
                  <tr><td>4</td><td>scheduler / sampler</td><td>turn the prediction into z_(t−1)</td><td className="num">{T} steps, {run.nfe} calls</td></tr>
                  <tr><td>5</td><td>VAE decoder</td><td>latent → pixels</td><td className="num">{LDIM} → 256</td></tr>
                </tbody>
              </table>
            </div>
            <p className="stp-say">
              Slide 86's point is that Stable Diffusion is a system, not one network. Three of the five parts are not the denoiser at all, and each one
              can be swapped: a different scheduler, a different autoencoder, a transformer backbone instead of a U-Net.
            </p>
            <Note>
              Rows 2, 3 and 5 above are the real objects trained on this page. Row 1 is deliberately absent: this toy has no text encoder, which is why
              the next beat generates without a prompt and says so.
            </Note>
          </>
        );

      default: {
        const shots = run.traj;
        return (
          <>
            <div className="stp-row three">
              {shots.map((s, i) => (
                <div className="stp-img" key={i} style={{ width: 132 }}>
                  <TensorCanvas data={view(decode(toy.ae, s.z))} w={16} h={16} scale={5} />
                  <div className="stp-cap">{i === 0 ? `t = ${s.t}: pure noise in latent space` : i === shots.length - 1 ? 't = 0: the final latent, decoded' : `t = ${s.t}`}</div>
                </div>
              ))}
              <div className="stp-ask">
                <div className="stp-ask-q">The whole pipeline, run once.</div>
                <div className="stp-two">
                  <div><span className="stp-k">seed</span><span className="mono">{seed}</span></div>
                  <div><span className="stp-k">latent</span><span className="mono">{LDIM} numbers</span></div>
                  <div><span className="stp-k">network calls</span><span className="mono">{run.nfe}</span></div>
                  <div><span className="stp-k">measured loop</span><span className="mono">{fmt(run.ms, 1)} ms</span></div>
                  <div><span className="stp-k">denoiser training loss</span><span className="mono">{fmt(toy.loss, 4)}</span></div>
                </div>
              </div>
            </div>
            <p className="stp-say">
              Generation starts from random latent noise, not from an encoded image — slide 88's interview question in practice. The encoder is never
              called here: the loop walks the noise to a code, and the decoder is the only thing that turns that code into pixels, once, at the end. The
              pictures between are decoded just so you can watch it happen.
            </p>
            <Note kind="honest">
              This toy is unconditional: there is no prompt, because it has no text encoder. In the real pipeline the prompt's embeddings enter at the
              denoiser's cross-attention (section G), and the loop is otherwise exactly what you just watched. Two mechanics are stated so the picture
              is not oversold: the codes are standardised to unit variance before the denoiser sees them (the honest cousin of Stable Diffusion's latent
              scaling factor), and the estimate of z₀ is clipped to ±3 in those units, because an unclipped estimate at high t divides by a tiny √ᾱ_t
              and this toy runs away.
            </Note>
          </>
        );
      }
    }
  };

  const summary = `seed ${seed} · latent ${LDIM} · ${T} steps`;

  return (
    <div className="stepper">
      <div className="stp-bar-top">
        <div className="stp-nav">
          <button className="btn ghost sm" onClick={prev} disabled={beat === 0}>← Back</button>
          <div className="stp-where">
            <span className="mono">step {beat + 1} of {BEATS.length}</span>
            <span className="stp-title">{BEATS[beat].title}</span>
          </div>
          <button className="btn sm" onClick={next} disabled={beat === BEATS.length - 1}>Next →</button>
        </div>
        <div className="stp-dots">
          {BEATS.map((s, i) => (
            <button key={s.id} className={i === beat ? 'on' : ''} onClick={() => setBeat(i)} title={s.title}>{i + 1}</button>
          ))}
        </div>
        <button className="stp-summary" onClick={() => setOpen((o) => !o)}>
          <span className="stp-sum-line mono">{summary}</span>
          <span className="stp-sum-toggle">{open ? 'hide' : 'controls'}</span>
        </button>
      </div>

      <div className="stp-controls" data-open={open ? '1' : '0'}>
        <div className="stp-ctl">
          <span className="stp-lbl">seed</span>
          <input className="stp-seed" type="number" value={seed} onChange={(e) => setSeed(Math.max(0, Math.floor(Number(e.target.value) || 0)))} />
          <button className="btn ghost sm" onClick={() => setSeed((s) => s + 1)}>New seed</button>
        </div>
        <div className="stp-ctl">
          <span className="stp-lbl">patch</span>
          <Seg value={pick} onChange={(v) => setPick(Number(v))} options={[0, 1, 2, 3].map((i) => ({ v: i, l: ['disc', 'bar', 'texture', 'ring'][i] }))} />
        </div>
      </div>

      <div className="stp-body">{body()}</div>

      <div className="stp-bottom">
        <button className="btn ghost sm" onClick={prev} disabled={beat === 0}>← Back</button>
        <span className="stp-bottom-count">step {beat + 1} / {BEATS.length}</span>
        <button className="btn sm" onClick={next} disabled={beat === BEATS.length - 1}>Next →</button>
      </div>
    </div>
  );

  function img(data: number[], caption: string, scale = 5, side = 16, width = 132) {
    return (
      <div className="stp-img" style={{ width }}>
        <TensorCanvas data={data} w={side} h={side} scale={scale} />
        <div className="stp-cap">{caption}</div>
      </div>
    );
  }
}

export function signedLatent(z: Float64Array) {
  return signed(z);
}
