import React, { useEffect, useMemo, useState } from 'react';
import { Note, Seg, Stat } from './ui';
import { TensorCanvas } from './ImagePicker';
import { CLASS_NAMES, distToProto, ensureCondToy, pairwiseDiversity, runGuided, type CondToy } from '../lib/cond';
import { FDIM, attnMacs, cosine, features, fitGaussian, frechet, patchTokens } from '../lib/eval';
import { convMacs } from '../lib/latent';
import { fmt } from '../lib/img';

const BEATS = [
  { id: 'props', title: 'Four properties, four numbers' },
  { id: 'sweep', title: 'The metrics disagree' },
  { id: 'debug', title: 'Debugging: symptom to cause' },
  { id: 'arch', title: 'The U-Net is one choice, not the definition' },
  { id: 'close', title: 'The master sheet' },
];

const WS = [2, 5, 7, 12];
const SEEDS = Array.from({ length: 24 }, (_, i) => 1001 + i);

const SYMPTOMS = [
  {
    s: 'The prompt is ignored',
    checks: ['Prompt wording: be specific', 'Guidance scale: is it high enough to matter?', 'Model capability: does it know the concept?'],
    real: 'Nothing on this page can reproduce this one: the toy has no text encoder, so there is no prompt to ignore. That is why section I is code and arithmetic only.',
  },
  {
    s: 'Output is noisy or unfinished',
    checks: ['More inference steps', 'A different sampler', 'Higher resolution, if the model was trained for it'],
    real: 'Section G beat 4 shipped a broken read once: the caption claimed what the equation implies instead of what the cosine measured. The fix was to print the measured number and drop the claim.',
  },
  {
    s: 'Strange colours or artifacts',
    checks: ['Right VAE for the checkpoint', 'Latent scaling factor', 'dtype: fp16 against fp32', 'Colour space and post-processing'],
    real: 'The fp16 VAE overflow on section I: the decoder returns black or NaN images while the latents look fine. Keep the VAE in float32, or decode under autocast.',
  },
  {
    s: 'The same image again and again',
    checks: ['A seed you did not mean to fix', 'A generator object reused across calls', 'Deterministic settings', 'Caching in your own loop'],
    real: 'A torch.Generator is consumed as it runs, so passing the same object to a second call gives a different result. Build a fresh generator per run with the same seed.',
  },
  {
    s: 'CUDA out of memory',
    checks: ['Lower resolution', 'fp16 or bf16', 'Smaller batch', 'Model offloading', 'Memory-efficient attention'],
    real: 'The arithmetic on section I is the first thing to check: parameters × bytes, plus activations. Measure with torch.cuda.max_memory_allocated() rather than estimating.',
  },
  {
    s: 'img2img changes too much',
    checks: ['Lower strength', 'Denoising steps', 'The right sampler', 'A prompt that does not fight the input'],
    real: 'This site shipped the strength-to-timestep mapping inverted, so s = 0 started from pure noise. The symptom was exactly "strength does nothing", and it only showed up because the table was read against the pictures.',
  },
  {
    s: 'The control signal has no effect',
    checks: ['Raise the control scale', 'Make sure the right ControlNet is loaded', 'Check the preprocessing and the map quality'],
    real: 'This page has no ControlNet weights at all, and says so on section J rather than showing a demo that would be fiction.',
  },
];

const SHEET: { q: string; a: string }[] = [
  { q: 'What is a diffusion model?', a: 'A generative model trained to reverse a gradual noising process: start from noise, remove a little at a time, land on data.' },
  { q: 'What is forward diffusion?', a: 'A fixed process that adds Gaussian noise over T steps: q(x_t | x_0) = N(√ᾱ_t x_0, (1 − ᾱ_t) I). No learning happens here.' },
  { q: 'What does the model learn?', a: 'To predict the noise ε that was added at timestep t (or, equivalently, x₀ or the velocity). The loss is a simple MSE on that prediction.' },
  { q: 'Why timestep embeddings?', a: 'The same network is used at every noise level, so it needs to know which level it is denoising. The embedding injects t into every block.' },
  { q: 'Why a U-Net?', a: 'Multi-scale convolutions with skip connections: global structure from the downsampled path, fine detail through the skips. It is a good choice for images, not a requirement.' },
  { q: 'DDPM or DDIM?', a: 'DDPM is stochastic and needs many steps; DDIM is deterministic, can skip steps, and is much faster at similar quality.' },
  { q: 'What is CFG?', a: 'Two predictions, one combination: ε = ε_uncond + w(ε_cond − ε_uncond). Higher w follows the prompt harder, at the cost of diversity and artifacts.' },
  { q: 'What does cross-attention do?', a: 'It lets image features query the text embeddings, so prompt information enters the denoiser at every step.' },
  { q: 'Why latent diffusion?', a: 'The expensive loop runs on a compressed latent (64×64×4) instead of pixels (512×512×3), which is far cheaper per step. The decoder restores pixels once at the end.' },
  { q: 'What is the VAE for?', a: 'It compresses images to latents for training and generation, and decodes the final latent back to pixels. Its quality caps the detail you can get.' },
  { q: 'What does the scheduler do?', a: 'It turns the predicted noise into the next latent: the update rule (DDPM, DDIM, Euler, DPM-Solver) and the noise levels. No weights.' },
  { q: 'What is LoRA?', a: 'A low-rank update W′ = W + BA with r ≪ d, so a new style or domain trains a tiny fraction of the parameters.' },
  { q: 'Does diffusion require a U-Net?', a: 'No. The process is the diffusion; the backbone can be a U-Net, a transformer (DiT) or a hybrid.' },
];

const LAYERS = [
  ['framework', 'DDPM / score-based equations: what noise is added and what is learned'],
  ['backbone', 'U-Net, transformer (DiT) or hybrid: the denoiser itself'],
  ['sampler', 'DDIM, Euler, DPM-Solver: how the prediction becomes the next latent'],
  ['conditioning', 'text, class, control maps, masks: what steers the result'],
  ['adaptation', 'full fine-tune, LoRA, textual inversion, DreamBooth: what changes the model'],
];

export default function EvalStepper() {
  const [toy, setToy] = useState<CondToy | null>(null);
  const [progress, setProgress] = useState(0);
  const [beat, setBeat] = useState(0);
  const [cls, setCls] = useState(0);
  const [wi, setWi] = useState(2);
  const [sym, setSym] = useState(0);
  const [patch, setPatch] = useState(2);
  const [card, setCard] = useState(0);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    let alive = true;
    ensureCondToy((p) => alive && setProgress(p)).then((x) => alive && setToy(x));
    return () => {
      alive = false;
    };
  }, []);

  const M = useMemo(() => {
    if (!toy) return null;
    const realFeats = toy.data.imgs.filter((_, i) => i % 4 === cls).map(features);
    const real = fitGaussian(realFeats, FDIM);
    const proto = toy.data.protos[cls];
    const rows = WS.map((w) => {
      const outs = SEEDS.map((sd) => runGuided(toy, sd, { cls, w, steps: 30 }).out);
      const gen = fitGaussian(outs.map(features), FDIM);
      const align = outs.reduce((acc, o) => acc + cosine(o, proto), 0) / outs.length;
      return {
        w,
        fid: frechet(gen, real, FDIM),
        align,
        div: pairwiseDiversity(outs),
        dist: outs.reduce((acc, o) => acc + distToProto(o, proto), 0) / outs.length,
        sample: outs[0],
      };
    });
    return { rows, real: toy.data.imgs.filter((_, i) => i % 4 === cls).slice(0, 1)[0] };
  }, [toy, cls]);

  if (!toy || !M) {
    return (
      <div className="stepper">
        <div className="small muted" style={{ padding: 18 }}>
          Training in your browser — {Math.round(progress * 100)}%. Then this page generates 96 samples to measure them; it takes a few seconds.
        </div>
      </div>
    );
  }

  const next = () => setBeat((b) => Math.min(BEATS.length - 1, b + 1));
  const prev = () => setBeat((b) => Math.max(0, b - 1));
  const row = M.rows[wi];

  const tokens = patchTokens(64, patch);
  const attn = attnMacs(tokens, 320);
  const conv = convMacs(64, 64, 320, 320);

  const gauge = (label: string, value: number, note: string, tone: 'v' | 'c' | 'g' | 'a') => {
    const pct = Math.max(2, Math.min(100, value * 100));
    const color = tone === 'c' ? 'var(--cyan)' : tone === 'g' ? 'var(--green)' : tone === 'a' ? 'var(--amber)' : 'var(--violet)';
    return (
      <div className="panel tight">
        <div className="small muted" style={{ fontSize: 11.5, textTransform: 'uppercase', letterSpacing: '.04em' }}>{label}</div>
        <div className="mono" style={{ fontSize: 17, marginTop: 3, color }}>{fmt(value, 3)}</div>
        <div className="stp-bar" style={{ marginTop: 6, height: 10 }}>
          <div style={{ width: `${pct}%`, background: color, opacity: 0.75 }} />
        </div>
        <div className="small muted" style={{ fontSize: 11.5, marginTop: 4 }}>{note}</div>
      </div>
    );
  };

  const body = () => {
    switch (BEATS[beat].id) {
      case 'props': {
        return (
          <>
            <div className="stp-controls" style={{ borderTop: 0, paddingTop: 0, marginTop: 0 }}>
              <div className="stp-ctl">
                <span className="stp-lbl">guidance w</span>
                <Seg value={wi} onChange={(v) => setWi(Number(v))} options={WS.map((w, i) => ({ v: i, l: String(w) }))} />
              </div>
              <div className="stp-ctl">
                <span className="stp-lbl">samples measured</span>
                <span className="mono small muted">24 generated vs {Math.floor(360 / 4)} real, class {CLASS_NAMES[cls]}</span>
              </div>
            </div>
            <div className="stp-row" style={{ marginTop: 12 }}>
              <div className="stp-img" style={{ width: 132 }}>
                <TensorCanvas data={row.sample as unknown as number[]} w={16} h={16} scale={5} />
                <div className="stp-cap">one of the 24 samples at w = {row.w}</div>
              </div>
              <div className="stp-img" style={{ width: 132 }}>
                <TensorCanvas data={M.real as unknown as number[]} w={16} h={16} scale={5} />
                <div className="stp-cap">one of the real patches it is compared against</div>
              </div>
              <div style={{ flex: 1, minWidth: 260, display: 'grid', gap: 8 }}>
                {gauge('distribution distance (FID-style)', row.fid / 10, 'lower is closer to the real data', 'c')}
              </div>
            </div>
            <div className="stp-nums" style={{ marginTop: 10 }}>
              <Stat label="Fréchet distance" value={fmt(row.fid, 3)} hint="4×4 pooled features, not Inception" tone="c" />
              <Stat label="alignment (cosine to the class)" value={fmt(row.align, 3)} hint="stand-in for CLIP similarity" />
              <Stat label="diversity across 24 samples" value={fmt(row.div, 3)} hint="mean pairwise distance" tone="g" />
              <Stat label="distance to prototype" value={fmt(row.dist, 3)} hint="mean absolute, per pixel" tone="a" />
            </div>
            <p className="stp-say">
              Slide 106 names four properties and the metrics that stand in for them. Three of those metrics are computed here, for real, on 24 generated
              samples against the {Math.floor(360 / 4)} real patches of the same class: a Fréchet distance in a 16-dimensional feature space, a cosine
              alignment against the class prototype, and a pairwise diversity. The gauge above is the Fréchet distance scaled for the bar; read the number
              next to it.
            </p>
            <Note kind="honest">
              The Fréchet formula is exactly FID's, but the feature space is 4×4 mean-pooled patches of a 16×16 toy, not Inception features on real images.
              So the number is meaningful only relative to itself across settings on this page: never compare it to a published FID, and never call it FID.
            </Note>
          </>
        );
      }
      case 'sweep': {
        return (
          <>
            <div className="ssp-scroll">
              <table className="ssp-tbl">
                <thead>
                  <tr>
                    <th>guidance w</th>
                    <th>Fréchet distance ↓</th>
                    <th>alignment ↑</th>
                    <th>diversity ↑</th>
                    <th>distance to prototype ↓</th>
                  </tr>
                </thead>
                <tbody>
                  {M.rows.map((r, i) => (
                    <tr key={r.w} style={i === wi ? { background: 'rgba(139,92,246,.10)' } : undefined}>
                      <td className="num">{r.w}</td>
                      <td className="num">{fmt(r.fid, 3)}</td>
                      <td className="num">{fmt(r.align, 3)}</td>
                      <td className="num">{fmt(r.div, 3)}</td>
                      <td className="num">{fmt(r.dist, 3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="stp-say">
              One knob, four numbers, and they do not agree. From w = {M.rows[0].w} to w = {M.rows[M.rows.length - 1].w}: the Fréchet distance goes{' '}
              {fmt(M.rows[0].fid, 3)} → {fmt(M.rows[M.rows.length - 1].fid, 3)}, alignment {fmt(M.rows[0].align, 3)} →{' '}
              {fmt(M.rows[M.rows.length - 1].align, 3)}, diversity {fmt(M.rows[0].div, 3)} → {fmt(M.rows[M.rows.length - 1].div, 3)}. A report that quoted
              only the metric that happened to improve would be describing the metric, not the model.
            </p>
            <p className="stp-say">
              Read the columns plainly. At w = {M.rows[0].w} the generated set is closest to the real data ({fmt(M.rows[0].fid, 3)}) with alignment{' '}
              {fmt(M.rows[0].align, 3)}; at w = {M.rows[M.rows.length - 1].w} the distance is {fmt(M.rows[M.rows.length - 1].fid, 3)},{' '}
              {(M.rows[M.rows.length - 1].fid / Math.max(1e-6, M.rows[0].fid)).toFixed(1)}× further from the real distribution, for an alignment change of{' '}
              {fmt(M.rows[M.rows.length - 1].align - M.rows[0].align, 3)}. On this toy guidance buys almost nothing and costs distribution fidelity, which is
              the opposite of the usual real-model story and exactly the kind of thing you only learn by measuring.
            </p>
            <p className="stp-say">
              That is slide 106's warning with numbers behind it: no single metric tells the whole story, and the easiest one to compute is rarely the one you
              care about. Write down which property you are judging, pick the metric that matches it, and say which one you did not measure.
            </p>
            <Note kind="honest">
              All four columns are measured on this toy at seed-fixed settings (24 seeds, 30 steps). They are internally comparable and nothing more.
            </Note>
          </>
        );
      }
      case 'debug': {
        const s = SYMPTOMS[sym];
        return (
          <>
            <div className="stp-ask-grid">
              {SYMPTOMS.map((q, i) => (
                <button key={q.s} className="btn ghost sm" onClick={() => setSym(i)} style={i === sym ? { borderColor: 'var(--violet)', color: 'var(--text)' } : undefined}>
                  {q.s}
                </button>
              ))}
            </div>
            <div className="stp-two" style={{ marginTop: 14 }}>
              {s.checks.map((c) => (
                <div key={c}><span className="stp-k">check</span><span>{c}</span></div>
              ))}
            </div>
            <p className="stp-say">{s.real}</p>
            <Note kind="info">
              Slide 107's general checklist, in order: fix the seed, log the whole config (prompt, model, sampler, steps, guidance, resolution, seed), change
              one variable at a time. Reproducibility turns guessing into debugging.
            </Note>
          </>
        );
      }
      case 'arch': {
        return (
          <>
            <div className="stp-controls" style={{ borderTop: 0, paddingTop: 0, marginTop: 0 }}>
              <div className="stp-ctl">
                <span className="stp-lbl">patch size on a 64 × 64 × 4 latent</span>
                <Seg value={patch} onChange={(v) => setPatch(Number(v))} options={[{ v: 1, l: '1' }, { v: 2, l: '2' }, { v: 4, l: '4' }]} />
              </div>
            </div>
            <div className="stp-nums" style={{ marginTop: 12 }}>
              <Stat label="tokens" value={tokens.toLocaleString()} hint={`(${64 / patch})² patches`} />
              <Stat label="self-attention MACs" value={`${(attn / 1e9).toFixed(1)} G`} hint={`n² · d, n = ${tokens}, d = 320`} tone="c" />
              <Stat label="one 3×3 conv at 64²" value={`${(conv / 1e6).toFixed(0)} M`} hint="320 → 320 channels" tone="g" />
              <Stat label="attention ÷ that conv" value={`${(attn / conv).toFixed(2)}×`} hint="the price of global attention" tone="a" />
            </div>
            <p className="stp-say">
              Slide 108's point, as arithmetic: patchify the latent and the denoiser becomes a transformer over {tokens.toLocaleString()} tokens at patch{' '}
              {patch}. Self-attention costs n², so patch size is the first knob in a DiT. At patch {patch} the attention bill is{' '}
              {(attn / conv).toFixed(2)}× one 3×3 convolution layer at the same resolution; going from patch 4 to patch 1 multiplies the attention cost by 256
              while the convolution cost does not move at all, because it does not care how you sliced the image.
            </p>
            <div className="stp-two">
              {LAYERS.map(([k, v]) => (
                <div key={k}><span className="stp-k">{k}</span><span>{v}</span></div>
              ))}
            </div>
            <Note kind="honest">
              Both costs are counts of multiply-accumulates for one layer with the stated widths, not measured runtimes, and the real blocks are hybrids of
              attention and convolutions. The comparison shows why the architecture choice changes the cost profile; it is not a benchmark.
            </Note>
          </>
        );
      }
      case 'close': {
        const c = SHEET[card];
        return (
          <>
            <div className="stp-ask-grid">
              {SHEET.map((q, i) => (
                <button key={q.q} className="btn ghost sm" onClick={() => setCard(i)} style={i === card ? { borderColor: 'var(--violet)', color: 'var(--text)' } : undefined}>
                  {i + 1}
                </button>
              ))}
            </div>
            <div className="panel" style={{ marginTop: 14 }}>
              <div style={{ fontSize: 14, fontWeight: 550 }}>{c.q}</div>
              <div className="small" style={{ color: 'var(--text-2)', marginTop: 6 }}>{c.a}</div>
            </div>
            <p className="stp-say">
              Slide 109 is thirteen questions you should be able to answer without notes. Click through them; if an answer surprises you, the section that
              builds it is one click away in the course. The deck's closing line is the right one: do not memorise Stable Diffusion, understand the system.
            </p>
            <Note kind="info">
              The last slide's 90-second challenge is the same thirteen questions cut to ten. If you can answer them in a row, out loud, you are ready for the
              interview.
            </Note>
          </>
        );
      }
    }
  };

  const summary = `${CLASS_NAMES[cls]} · w ${row.w} · Fréchet ${fmt(row.fid, 2)}`;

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
          {BEATS.map((b, i) => (
            <button key={b.id} className={i === beat ? 'on' : ''} onClick={() => setBeat(i)} title={b.title}>{i + 1}</button>
          ))}
        </div>
        <button className="stp-summary" onClick={() => setOpen((o) => !o)}>
          <span className="stp-sum-line mono">{summary}</span>
          <span className="stp-sum-toggle">{open ? 'hide' : 'controls'}</span>
        </button>
      </div>

      <div className="stp-controls" data-open={open ? '1' : '0'}>
        <div className="stp-ctl">
          <span className="stp-lbl">class</span>
          <Seg value={cls} onChange={(v) => setCls(Number(v))} options={CLASS_NAMES.map((n, i) => ({ v: i, l: n }))} />
        </div>
        <div className="stp-ctl">
          <span className="stp-lbl">model</span>
          <span className="mono small muted">toy MLP · loss {fmt(toy.loss, 4)}</span>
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
}
