import React, { useEffect, useMemo, useState } from 'react';
import { CodeBlock, Note, Seg, Slider, Stat } from './ui';
import { TensorCanvas } from './ImagePicker';
import { CLASS_NAMES, distToProto, ensureCondToy, pairwiseDiversity, runGuided, saturation, type CondToy } from '../lib/cond';
import { meanAbsDiff } from '../lib/sampling';
import { fmt } from '../lib/img';

const BEATS = [
  { id: 'parts', title: 'What pipe() is made of' },
  { id: 'setup', title: 'Setup: device, dtype, memory' },
  { id: 'load', title: 'Load the pretrained pipeline' },
  { id: 'inspect', title: 'Inspect the black box' },
  { id: 'first', title: 'One call, and the loop inside it' },
  { id: 'seed', title: 'Experiment 1 — the seed' },
  { id: 'sweep', title: 'Experiments 2 and 3 — steps and CFG' },
  { id: 'sched', title: 'Experiment 4 — the scheduler' },
];

const PARTS = [
  {
    k: 'tokenizer',
    role: 'prompt text → token ids',
    cfg: 'pipe.tokenizer.model_max_length',
    weights: 'no weights — a vocabulary + a splitter',
    here: 'Section G, beat 1: how a prompt becomes tokens.',
    code: 'tokens = pipe.tokenizer(prompt)   # {"input_ids": tensor([[49406, ...]]), "attention_mask": ...}',
  },
  {
    k: 'text_encoder',
    role: 'token ids → one embedding vector per token',
    cfg: 'pipe.text_encoder.config.hidden_size',
    weights: 'weights — a CLIP text transformer',
    here: 'Section G, beat 2: what those 77 vectors contain.',
    code: 'emb = pipe.text_encoder(tokens.input_ids)[0]   # (1, 77, hidden)',
  },
  {
    k: 'unet',
    role: 'noisy latent + t + text → predicted noise',
    cfg: 'pipe.unet.config.block_out_channels',
    weights: 'weights — the largest block by far',
    here: 'Section E: the U-Net; section D: what it was trained to predict.',
    code: 'eps = pipe.unet(z_t, t, encoder_hidden_states=emb).sample   # (1, 4, 64, 64)',
  },
  {
    k: 'scheduler',
    role: 'predicted noise → the next latent',
    cfg: 'pipe.scheduler.config.num_train_timesteps',
    weights: 'no weights — pure arithmetic',
    here: 'Section F: the update rule, DDPM against DDIM.',
    code: 'z_next = pipe.scheduler.step(eps, t, z_t).prev_sample',
  },
  {
    k: 'vae',
    role: 'final latent → pixels (and pixels → latent on the way in)',
    cfg: 'pipe.vae.config.scaling_factor',
    weights: 'weights — a decoder (plus an encoder you rarely call)',
    here: 'Section H: the autoencoder, trained in your browser.',
    code: 'image = pipe.vae.decode(z_0 / pipe.vae.config.scaling_factor).sample   # (1, 3, 512, 512)',
  },
];

const CONFIG_KEYS = [
  { k: 'pipe.unet.config.in_channels / out_channels', tells: '4 / 4 — the loop runs on 4-channel latents, not RGB.', why: 'Explains the (1, 4, 64, 64) shape you see in every error message.' },
  { k: 'pipe.unet.config.sample_size', tells: 'the latent side the model was trained at (64 for a 512² model).', why: 'Not a hard limit, but far from it the output degrades — this is where "512 × 512" really comes from.' },
  { k: 'pipe.unet.config.block_out_channels', tells: 'channel widths per resolution level, e.g. [320, 640, 1280, 1280].', why: 'Sets the parameter count and the memory cost.' },
  { k: 'pipe.unet.config.cross_attention_dim', tells: 'the width the text embeddings must have.', why: 'The bridge between the text encoder and the U-Net. Mismatch = shape error at the first step.' },
  { k: 'pipe.scheduler.config.num_train_timesteps', tells: 'how many noise levels the schedule was built for (typically 1000).', why: 'Your 20–50 sampling steps are a subsample of these, not new levels.' },
  { k: 'pipe.vae.config.scaling_factor', tells: 'the constant the latents are multiplied by (0.18215 in SD 1.x).', why: 'Skip it and the decoder gets latents at the wrong scale — grey mush.' },
];

export default function CodeStepper() {
  const [toy, setToy] = useState<CondToy | null>(null);
  const [progress, setProgress] = useState(0);
  const [beat, setBeat] = useState(0);
  const [cls, setCls] = useState(0);
  const [dtype, setDtype] = useState<'fp16' | 'fp32'>('fp16');
  const [params, setParams] = useState(0.9);
  const [part, setPart] = useState(0);
  const [ckey, setCkey] = useState(0);
  const [side, setSide] = useState(64);
  const [hidden, setHidden] = useState(768);
  const [guided, setGuided] = useState(true);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    let alive = true;
    ensureCondToy((p) => alive && setProgress(p)).then((x) => alive && setToy(x));
    return () => {
      alive = false;
    };
  }, []);

  const E = useMemo(() => {
    if (!toy) return null;
    const proto = toy.data.protos[cls];
    const seeds = [42, 123, 999];
    const seedRuns = seeds.map((s) => runGuided(toy, s, { cls, w: 7, steps: 30 }));
    const stepVals = [10, 20, 30, 50];
    const stepRuns = stepVals.map((n) => runGuided(toy, 42, { cls, w: 7, steps: n }));
    const cfgVals = [2, 5, 7, 12];
    const cfgRuns = cfgVals.map((w) => runGuided(toy, 42, { cls, w, steps: 30 }));
    const cfgDiv = cfgVals.map((w) => pairwiseDiversity(seeds.map((s) => runGuided(toy, s, { cls, w, steps: 30 }).out)));
    const detA = runGuided(toy, 42, { cls, w: 7, steps: 30 });
    const detB = runGuided(toy, 42, { cls, w: 7, steps: 30 });
    const stoch = runGuided(toy, 42, { cls, w: 7, steps: 30, eta: 1 });
    const long = runGuided(toy, 42, { cls, w: 7, steps: 200 });
    return { proto, seeds, seedRuns, stepVals, stepRuns, cfgVals, cfgRuns, cfgDiv, detA, detB, stoch, long };
  }, [toy, cls]);

  if (!toy || !E) {
    return (
      <div className="stepper">
        <div className="small muted" style={{ padding: 18 }}>
          Training in your browser — {Math.round(progress * 100)}%. This is the class-conditional denoiser from section G: a small MLP trained here on
          360 synthetic 16×16 patches, four classes. It stands in for the U-Net; it is not a download.
        </div>
      </div>
    );
  }

  const next = () => setBeat((b) => Math.min(BEATS.length - 1, b + 1));
  const prev = () => setBeat((b) => Math.max(0, b - 1));
  const d = (x: Float64Array) => distToProto(x, E.proto);

  const bytes = dtype === 'fp16' ? 2 : 4;
  const weightGB = (params * 1e9 * bytes) / 1e9;
  const latentNums = 4 * side * side;
  const crossMacs = 2 * side * side * 77 * hidden;
  const nfe = guided ? 60 : 30;

  const seedDist = E.seedRuns.map((r) => d(r.out));
  const seedSpan = Math.max(...seedDist) - Math.min(...seedDist);
  const seedDiff01 = meanAbsDiff(E.seedRuns[0].out, E.seedRuns[1].out);
  const seedDiff02 = meanAbsDiff(E.seedRuns[0].out, E.seedRuns[2].out);
  const detDiff = meanAbsDiff(E.detA.out, E.detB.out);
  const stochDiff = meanAbsDiff(E.detA.out, E.stoch.out);
  const longDiff = meanAbsDiff(E.detA.out, E.long.out);

  const body = () => {
    switch (BEATS[beat].id) {
      case 'parts': {
        const p = PARTS[part];
        return (
          <>
            <div className="stp-ask-grid">
              {PARTS.map((q, i) => (
                <button
                  key={q.k}
                  className={'btn ghost sm' + (i === part ? ' on' : '')}
                  onClick={() => setPart(i)}
                  style={i === part ? { borderColor: 'var(--violet)', color: 'var(--text)' } : undefined}
                >
                  <span className="mono">{q.k}</span>
                </button>
              ))}
            </div>
            <div className="stp-two" style={{ marginTop: 14 }}>
              <div><span className="stp-k">does</span><span className="mono">{p.role}</span></div>
              <div><span className="stp-k">weights</span><span className="mono">{p.weights}</span></div>
              <div><span className="stp-k">inspect</span><span className="mono">{p.cfg}</span></div>
            </div>
            <CodeBlock code={p.code} />
            <p className="stp-say">{p.here}</p>
            <p className="stp-say">
              A pipeline is an object that holds these five things and a <span className="mono">__call__</span> that runs the loop. Four of the five carry
              weights; the scheduler carries none. That single fact explains most of what follows: you can swap the scheduler without retraining anything,
              and you cannot swap the U-Net at all.
            </p>
            <Note kind="honest">
              The exact class names and config keys differ between diffusers versions and pipelines (SD 1.5, SDXL, Flux). The five roles do not: every
              text-to-image diffusion pipeline is a text encoder, a denoiser, a scheduler and a decoder, in that order.
            </Note>
          </>
        );
      }
      case 'setup': {
        return (
          <>
            <div className="stp-controls" style={{ borderTop: 0, paddingTop: 0, marginTop: 0, display: 'flex', gap: 18, flexWrap: 'wrap' }}>
              <div className="stp-ctl">
                <span className="stp-lbl">dtype</span>
                <Seg value={dtype} onChange={(v) => setDtype(v as 'fp16' | 'fp32')} options={[{ v: 'fp16', l: 'float16' }, { v: 'fp32', l: 'float32' }]} />
              </div>
              <div className="stp-ctl" style={{ flex: 1, minWidth: 220 }}>
                <span className="stp-lbl">model size — {params.toFixed(1)} B parameters</span>
                <Slider label="parameters" value={params} min={0.5} max={4} step={0.1} onChange={(v) => setParams(Number(v))} format={(v) => `${Number(v).toFixed(1)} B`} />
              </div>
            </div>
            <div className="stp-nums" style={{ marginTop: 12 }}>
              <Stat label="weights in memory" value={`${weightGB.toFixed(2)} GB`} hint={`${params.toFixed(1)} B × ${bytes} bytes`} />
              <Stat label="same model, float32" value={`${((params * 1e9 * 4) / 1e9).toFixed(2)} GB`} hint="2× the float16 figure" tone="c" />
              <Stat label="bytes per weight" value={String(bytes)} hint="float16 halves the file and the VRAM" tone="g" />
            </div>
            <CodeBlock
              code={`# 1. the library
pip install -q diffusers transformers accelerate safetensors

# 2. which device did you actually get?
import torch
print(torch.cuda.is_available())        # True means a GPU is visible
print(torch.cuda.get_device_name(0))    # e.g. "Tesla T4"
free, total = torch.cuda.mem_get_info()
print(f"{free/1e9:.1f} GB free of {total/1e9:.1f} GB")

# 3. dtype: float16 on GPU, float32 on CPU
dtype = torch.float16 if torch.cuda.is_available() else torch.float32`}
            />
            <p className="stp-say">
              The arithmetic is the whole memory story at the first order: a parameter costs {bytes} bytes at {dtype}, so {params.toFixed(1)} B parameters
              is {weightGB.toFixed(2)} GB of weights before anything runs. float16 halves both the download and the resident copy, which is why every
              practical diffusion script sets it.
            </p>
            <Note kind="honest">
              That is a lower bound, not a budget. Activations, attention buffers and the CUDA context add on top, and the peak depends on your image size
              and batch. The number to trust is measured, not calculated: <span className="mono">torch.cuda.max_memory_allocated()/1e9</span> after one
              generation.
            </Note>
          </>
        );
      }
      case 'load': {
        return (
          <>
            <CodeBlock
              code={`from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,      # load half precision directly
    use_safetensors=True,           # safe, faster load
    variant="fp16",                 # use the fp16 weight files if the repo has them
)
pipe = pipe.to("cuda")              # moves every submodule: unet, vae, text_encoder
pipe.set_progress_bar_config(disable=True)

print(pipe.components.keys())       # the five parts, by name`}
            />
            <div className="stp-two">
              <div><span className="stp-k">downloads</span><span className="mono">tokenizer files + text_encoder + unet + vae + scheduler config</span></div>
              <div><span className="stp-k">does not download</span><span className="mono">an image, a dataset, or a trained "style"</span></div>
              <div><span className="stp-k">first call is slow</span><span className="mono">weights are read from disk and moved to VRAM</span></div>
            </div>
            <p className="stp-say">
              <span className="mono">from_pretrained</span> reads a config per component and builds the objects, then fills them with the weights from the
              repo. <span className="mono">.to("cuda")</span> is not cosmetic: forget it and the first generation runs on the CPU, which is minutes per
              image rather than seconds.
            </p>
            <Note kind="warn">
              float16 is the right choice for the U-Net and the text encoder, and a known hazard for the VAE: its decoder can overflow in half precision
              and return black or NaN images. The usual fixes are{' '}
              <span className="mono">pipe.vae.to(torch.float32)</span> (costs a little memory) or running the decode under{' '}
              <span className="mono">torch.autocast</span>. If your images come out black while the latents look sane, this is the first thing to check.
            </Note>
          </>
        );
      }
      case 'inspect': {
        const c = CONFIG_KEYS[ckey];
        return (
          <>
            <div className="stp-ask-grid">
              {CONFIG_KEYS.map((q, i) => (
                <button key={q.k} className="btn ghost sm" onClick={() => setCkey(i)} style={i === ckey ? { borderColor: 'var(--violet)', color: 'var(--text)' } : undefined}>
                  <span className="mono">{q.k.replace('pipe.', '')}</span>
                </button>
              ))}
            </div>
            <div className="stp-two" style={{ marginTop: 14 }}>
              <div><span className="stp-k">what it tells you</span><span>{c.tells}</span></div>
              <div><span className="stp-k">why it matters</span><span>{c.why}</span></div>
            </div>
            <CodeBlock code={`print(${c.k})\nprint(type(${c.k.split('.config')[0]}))`} />
            <p className="stp-say">
              Slide 100's bonus task, taken seriously: printing the configs is how you turn a black box into a diagram you can check. Every number above is
              a property of the model in front of you, not of diffusion in general, so read them off your own copy.
            </p>
            <Note kind="honest">
              The values quoted here are the ones commonly reported for SD 1.x-style pipelines, written down so you know what to expect. They are not read
              from a model on this page: this site has no diffusers and no GPU. Print the configs yourself and compare.
            </Note>
          </>
        );
      }
      case 'first': {
        return (
          <>
            <div className="stp-controls" style={{ borderTop: 0, paddingTop: 0, marginTop: 0, display: 'flex', gap: 18, flexWrap: 'wrap' }}>
              <div className="stp-ctl">
                <span className="stp-lbl">latent side</span>
                <Seg value={side} onChange={(v) => setSide(Number(v))} options={[{ v: 32, l: '32' }, { v: 64, l: '64' }, { v: 128, l: '128' }]} />
              </div>
              <div className="stp-ctl">
                <span className="stp-lbl">text width</span>
                <Seg value={hidden} onChange={(v) => setHidden(Number(v))} options={[{ v: 768, l: '768' }, { v: 1024, l: '1024' }]} />
              </div>
              <div className="stp-ctl">
                <span className="stp-lbl">CFG on</span>
                <Seg value={guided ? 'on' : 'off'} onChange={(v) => setGuided(v === 'on')} options={[{ v: 'on', l: 'cond + uncond' }, { v: 'off', l: 'one pass' }]} />
              </div>
            </div>
            <div className="stp-nums" style={{ marginTop: 12 }}>
              <Stat label="latent tensor" value={`1×4×${side}×${side}`} hint={`${latentNums.toLocaleString()} numbers`} />
              <Stat label="text embeddings" value={`1×77×${hidden}`} hint={`${(77 * hidden).toLocaleString()} numbers`} tone="c" />
              <Stat label="cross-attention MACs / step" value={`${(crossMacs / 1e9).toFixed(2)} G`} hint="QKᵀ + AV, one layer" tone="a" />
              <Stat label="network calls for 30 steps" value={String(nfe)} hint={guided ? 'two per step: conditional + unconditional' : 'one per step'} tone="g" />
            </div>
            <CodeBlock
              code={`image = pipe(
    prompt="A futuristic autonomous robot walking through Cairo at sunset",
    num_inference_steps=30,
    guidance_scale=7.0,
).images[0]
image.save("out.png")`}
            />
            <div className="stp-two">
              <div><span className="stp-k">1 tokenize</span><span className="mono">tokens = tokenizer(prompt) → (1, 77)</span></div>
              <div><span className="stp-k">2 encode</span><span className="mono">text_embeddings → (1, 77, {hidden})</span></div>
              <div><span className="stp-k">3 denoise</span><span className="mono">unet(z_t, t, encoder_hidden_states) → (1, 4, {side}, {side})</span></div>
              <div><span className="stp-k">4 guide</span><span className="mono">ε = ε_u + w(ε_c − ε_u)</span></div>
              <div><span className="stp-k">5 step</span><span className="mono">scheduler.step(ε, t, z_t) → z_(t−1)</span></div>
              <div><span className="stp-k">6 repeat</span><span className="mono">30 times, from t = 999 down</span></div>
              <div><span className="stp-k">7 decode</span><span className="mono">vae.decode(z_0) → (1, 3, 512, 512)</span></div>
            </div>
            <p className="stp-say">
              One line of Python hides seven stages. The last two numbers on the left are the ones worth carrying into a debugging session: at latent side{' '}
              {side} the tensor holds {latentNums.toLocaleString()} numbers, the prompt contributes {77 * hidden} more, and with guidance on the network runs
              twice per step, so {nfe} forward passes for a "30-step" image.
            </p>
            <Note kind="honest">
              These shapes are computed from the side, the text width and the CFG setting you picked, with the standard SD-style layout. A real pipeline adds
              self-attention, up/down blocks and a batch dimension, so the true MAC count is larger; the ratio between sides is exact: doubling the latent side
              quadruples the attention work, because it scales with the number of positions.
            </Note>
          </>
        );
      }
      case 'seed': {
        return (
          <>
            <div className="stp-row">
              {E.seedRuns.map((r, i) => (
                <div className="stp-img" key={E.seeds[i]} style={{ width: 132 }}>
                  <TensorCanvas data={r.out} w={16} h={16} scale={5} />
                  <div className="stp-cap">seed {E.seeds[i]} · distance {fmt(d(r.out), 3)}</div>
                </div>
              ))}
              <div className="stp-img" style={{ width: 132 }}>
                <TensorCanvas data={E.proto} w={16} h={16} scale={5} />
                <div className="stp-cap">class prototype ({CLASS_NAMES[cls]}) — the target</div>
              </div>
            </div>
            <div className="stp-nums" style={{ marginTop: 14 }}>
              <Stat label="distance spread across seeds" value={fmt(seedSpan, 3)} hint="all three land about equally close" />
              <Stat label="42 vs 123" value={fmt(seedDiff01, 3)} hint="mean abs pixel difference" tone="c" />
              <Stat label="42 vs 999" value={fmt(seedDiff02, 3)} hint="same settings, different noise" tone="a" />
              <Stat label="seed 42 again" value={fmt(detDiff, 6)} hint="identical inputs, identical output" tone="g" />
            </div>
            <p className="stp-say">
              Everything except the seed was held fixed: same class, same guidance 7, same 30 steps. The three images differ by {fmt(seedDiff01, 2)} and{' '}
              {fmt(seedDiff02, 2)} on average per pixel, while their distances to the prototype span only {fmt(seedSpan, 3)}. Different pictures, comparable
              quality, which is exactly slide 96's point that the seed is not a quality knob. Running seed 42 twice gives a difference of {fmt(detDiff, 6)}:
              on a fixed device with a fixed library, the same seed reproduces the same result.
            </p>
            <Note kind="honest">
              Measured on this page's toy denoiser, not on Stable Diffusion: 16×16 greyscale patches, one class code, 30 DDIM steps. The direction of the
              effect transfers; the exact numbers do not. Bit-for-bit reproducibility across different GPUs, driver versions or library versions is not
              guaranteed even in the real pipeline.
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
                    <th>steps</th>
                    <th>network calls</th>
                    <th>measured loop</th>
                    <th>distance to prototype</th>
                    <th>saturation</th>
                  </tr>
                </thead>
                <tbody>
                  {E.stepRuns.map((r, i) => (
                    <tr key={E.stepVals[i]}>
                      <td className="num">{E.stepVals[i]}</td>
                      <td className="num">{r.nfe}</td>
                      <td className="num">{fmt(r.ms, 1)} ms</td>
                      <td className="num">{fmt(d(r.out), 3)}</td>
                      <td className="num">{(100 * saturation(r.out)).toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="ssp-scroll" style={{ marginTop: 16 }}>
              <table className="ssp-tbl">
                <thead>
                  <tr>
                    <th>guidance w</th>
                    <th>distance to prototype</th>
                    <th>saturation</th>
                    <th>diversity across 3 seeds</th>
                  </tr>
                </thead>
                <tbody>
                  {E.cfgRuns.map((r, i) => (
                    <tr key={E.cfgVals[i]}>
                      <td className="num">{E.cfgVals[i]}</td>
                      <td className="num">{fmt(d(r.out), 3)}</td>
                      <td className="num">{(100 * saturation(r.out)).toFixed(1)}%</td>
                      <td className="num">{fmt(E.cfgDiv[i], 3)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="stp-say">
              Two sweeps, one variable each, everything else pinned, which is slide 97's rule. Steps {E.stepVals[0]} to{' '}
              {E.stepVals[E.stepVals.length - 1]}: the loop went from {fmt(E.stepRuns[0].ms, 1)} ms to {fmt(E.stepRuns[E.stepRuns.length - 1].ms, 1)} ms,
              and the distance to the prototype from {fmt(d(E.stepRuns[0].out), 3)} to {fmt(d(E.stepRuns[E.stepRuns.length - 1].out), 3)}. Guidance{' '}
              {E.cfgVals[0]} to {E.cfgVals[E.cfgVals.length - 1]}: distance {fmt(d(E.cfgRuns[0].out), 3)} to{' '}
              {fmt(d(E.cfgRuns[E.cfgRuns.length - 1].out), 3)}, saturation {(100 * saturation(E.cfgRuns[0].out)).toFixed(1)}% to{' '}
              {(100 * saturation(E.cfgRuns[E.cfgRuns.length - 1].out)).toFixed(1)}%, diversity {fmt(E.cfgDiv[0], 3)} to{' '}
              {fmt(E.cfgDiv[E.cfgDiv.length - 1], 3)}.
            </p>
            <p className="stp-say">
              Read the tables and nothing else. What they show here: cost scales with the number of network calls, guidance roughly doubles saturation and
              collapses diversity across seeds, and the distance to the prototype barely moves with steps while it <em>rises</em> with guidance. That last one
              is the metric, not the model: a mean distance to the class average punishes a contrastier picture. A report that quoted only the metric would
              draw the wrong conclusion, and that is exactly why slide 97 asks for what you expected next to what you saw.
            </p>
            <Note kind="honest">
              Measured here, on the toy. A real U-Net on a real prompt usually shows a clearer blur-to-detail progression with steps and stronger artifacts at
              w = 12; this model's saturation is small because its outputs are 16×16 patches in a narrow range. Runtime here is CPU JavaScript, so read it as
              "this many network calls", not as seconds on a GPU.
            </Note>
          </>
        );
      }
      case 'sched': {
        return (
          <>
            <div className="ssp-scroll">
              <table className="ssp-tbl">
                <thead>
                  <tr>
                    <th>run</th>
                    <th>update rule</th>
                    <th>network calls</th>
                    <th>distance to prototype</th>
                    <th>difference from the first row</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>seed 42, 30 steps</td>
                    <td className="mono">DDIM, η = 0</td>
                    <td className="num">{E.detA.nfe}</td>
                    <td className="num">{fmt(d(E.detA.out), 3)}</td>
                    <td className="num">same run</td>
                  </tr>
                  <tr>
                    <td>same run, repeated</td>
                    <td className="mono">DDIM, η = 0</td>
                    <td className="num">{E.detB.nfe}</td>
                    <td className="num">{fmt(d(E.detB.out), 3)}</td>
                    <td className="num">{fmt(detDiff, 6)}</td>
                  </tr>
                  <tr>
                    <td>seed 42, 30 steps</td>
                    <td className="mono">DDIM, η = 1 (stochastic)</td>
                    <td className="num">{E.stoch.nfe}</td>
                    <td className="num">{fmt(d(E.stoch.out), 3)}</td>
                    <td className="num">{fmt(stochDiff, 3)}</td>
                  </tr>
                  <tr>
                    <td>seed 42, 200 steps</td>
                    <td className="mono">DDIM, η = 0</td>
                    <td className="num">{E.long.nfe}</td>
                    <td className="num">{fmt(d(E.long.out), 3)}</td>
                    <td className="num">{fmt(longDiff, 3)}</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <CodeBlock
              code={`from diffusers import DDIMScheduler, DPMSolverMultistepScheduler

# the weights do not change. only the update rule does.
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
# or, often a big win in steps:
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

# same prompt, same seed, same guidance, same steps -> compare the two images`}
            />
            <p className="stp-say">
              The first two rows are the same computation twice: difference {fmt(detDiff, 6)}. Row three changes one flag, the stochasticity of the update,
              and the same seed now gives a different picture ({fmt(stochDiff, 2)}). Row four keeps the rule and raises the step count to 200 — more calls (
              {E.long.nfe}), a different trajectory, and a distance of {fmt(d(E.long.out), 3)} against {fmt(d(E.detA.out), 3)}. The scheduler is the only
              part of the pipeline with no weights, and it changes the image anyway.
            </p>
            <Note kind="honest">
              This toy has DDIM with and without stochasticity (η), which is the same family the real scheduler comes from. It does not have Euler or
              DPM-Solver, so this page makes no claim about how those compare. On the real pipeline, swap the scheduler, keep the seed, and measure the
              step count you actually need. That is the whole experiment.
            </Note>
          </>
        );
      }
    }
  };

  const summary = `class ${CLASS_NAMES[cls]} · w 7 · 30 steps · ${dtype}`;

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
          <span className="stp-lbl">target class</span>
          <Seg value={cls} onChange={(v) => setCls(Number(v))} options={CLASS_NAMES.map((n, i) => ({ v: i, l: n }))} />
        </div>
        <div className="stp-ctl">
          <span className="stp-lbl">model</span>
          <span className="mono small muted">toy MLP · loss {fmt(toy.loss, 4)} · {toy.sched.T} train steps</span>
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
