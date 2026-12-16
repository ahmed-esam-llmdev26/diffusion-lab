import React from 'react';
import { Link } from 'react-router-dom';
import { Arabic, CodeBlock, Lab, Note, Panel, Pager, Section, useLocalState } from '../components/ui';
import { Quiz, type Question } from '../components/Quiz';
import CodeStepper from '../components/CodeStepper';

const CHECK: Question[] = [
  {
    q: 'In pipe(prompt).images[0], where did the prompt go?',
    options: [
      'Straight into the U-Net as raw text',
      'Into the tokenizer, then the text encoder, then the U-Net as cross-attention keys and values',
      'Into the scheduler, which uses it to pick timesteps',
      'Into the VAE decoder, which draws the words',
    ],
    answer: 1,
    explain: 'Token ids → one embedding vector per token (1 × 77 × hidden) → the denoiser conditions on them at every step through cross-attention.',
  },
  {
    q: 'During the denoising loop, where is the image being represented?',
    options: ['As pixels, 512 × 512 × 3', 'As a compressed latent, 4 × 64 × 64', 'As text embeddings', 'As the scheduler state'],
    answer: 1,
    explain: 'The loop runs in latent space. Pixels exist only after the final decode, which happens once.',
  },
  {
    q: 'Which network actually performed the denoising?',
    options: ['The tokenizer', 'The U-Net', 'The scheduler', 'The VAE encoder'],
    answer: 1,
    explain: 'The U-Net predicts the noise (or x̂₀, depending on the parameterisation). The scheduler only turns that prediction into the next latent.',
  },
  {
    q: 'What did the scheduler control?',
    options: [
      'The meaning of the prompt',
      'How the predicted noise is turned into the next latent — the numerical update rule',
      'Which pixels get saved',
      'The model weights',
    ],
    answer: 1,
    explain: 'It holds no weights at all. DDPM, DDIM, Euler and DPM-Solver differ exactly here, which is why you can swap it without retraining.',
  },
  {
    q: 'Why did changing the seed change the output?',
    options: [
      'It changed the model weights',
      'It changed the initial noise z_T, and therefore the whole trajectory',
      'It added more inference steps',
      'It changed the guidance scale',
    ],
    answer: 1,
    explain: 'Same model, same prompt, same steps, same guidance: only the starting draw differs. Different result, comparable quality.',
  },
];

const RECIPES: { title: string; tag: string; code: string; note: string }[] = [
  {
    title: 'Setup and device check',
    tag: 'slide 92',
    code: `import torch
from diffusers import StableDiffusionPipeline

print(torch.__version__, torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
free, total = torch.cuda.mem_get_info()
print(f"{free/1e9:.1f} / {total/1e9:.1f} GB free")

dtype = torch.float16 if torch.cuda.is_available() else torch.float32`,
    note: 'Print the device and the free memory before you load anything. Half of "it is slow" and all of "CUDA out of memory" are answered here.',
  },
  {
    title: 'Load the pipeline once',
    tag: 'slide 93',
    code: `pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    use_safetensors=True,
)
pipe = pipe.to("cuda")
print(list(pipe.components.keys()))`,
    note: 'Keep this object alive between generations. Reloading per image is the most common reason a script feels ten times slower than it is.',
  },
  {
    title: 'Inspect before you generate',
    tag: 'slides 94, 100',
    code: `print(type(pipe.tokenizer).__name__)
print(type(pipe.text_encoder).__name__)
print(type(pipe.unet).__name__)
print(type(pipe.vae).__name__)
print(type(pipe.scheduler).__name__)

print(pipe.unet.config.in_channels, pipe.unet.config.out_channels)
print(pipe.unet.config.block_out_channels)
print(pipe.unet.config.cross_attention_dim)
print(pipe.scheduler.config.num_train_timesteps)
print(pipe.vae.config.scaling_factor)`,
    note: 'Write down three things the configs tell you. If you can predict the tensor shape from these numbers, you can read the traceback when something breaks.',
  },
  {
    title: 'One generation, with a seed',
    tag: 'slides 95, 96',
    code: `gen = torch.Generator(device="cuda").manual_seed(42)

image = pipe(
    prompt="A futuristic autonomous robot walking through Cairo at sunset",
    num_inference_steps=30,
    guidance_scale=7.0,
    generator=gen,
).images[0]
image.save("seed42.png")`,
    note: 'The generator is consumed as it runs: reuse the same object for a second call and you get a different result. Build a fresh generator per run with the same seed.',
  },
  {
    title: 'One variable at a time',
    tag: 'slide 97',
    code: `import time

def run(**kw):
    g = torch.Generator(device="cuda").manual_seed(42)
    t0 = time.perf_counter()
    img = pipe(prompt=P, generator=g, **kw).images[0]
    return img, time.perf_counter() - t0

P = "A futuristic autonomous robot walking through Cairo at sunset"
for steps in (10, 20, 30, 50):
    img, dt = run(num_inference_steps=steps, guidance_scale=7.0)
    img.save(f"steps{steps}.png")
    print(steps, round(dt, 1), "s")
# then the same loop over guidance_scale=(2, 5, 7, 12) with steps fixed at 30`,
    note: 'Log the run into a table as you go: what you changed, what you expected, what you saw, how long it took. Slide 100 grades that table, not the picture.',
  },
  {
    title: 'Swap the sampler, keep the weights',
    tag: 'slide 98',
    code: `from diffusers import DDIMScheduler, DPMSolverMultistepScheduler

pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
img_ddim, dt_ddim = run(num_inference_steps=30, guidance_scale=7.0)

pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
img_dpm, dt_dpm = run(num_inference_steps=30, guidance_scale=7.0)

print(round(dt_ddim, 1), round(dt_dpm, 1))`,
    note: 'Nothing is retrained. Same seed, same prompt, same step count — only the update rule changes, so any difference is attributable to the sampler.',
  },
];

const ROWS = [
  { id: 'seed', name: '1 — Seed', change: '42 / 123 / 999' },
  { id: 'steps', name: '2 — Steps', change: '10 / 20 / 30 / 50' },
  { id: 'cfg', name: '3 — CFG', change: '2 / 5 / 7 / 12' },
  { id: 'sched', name: '4 — Scheduler', change: 'DDIM / DPM-Solver' },
];

export default function CodeSection() {
  const [report, setReport] = useLocalState<Record<string, string>>('section-i-report', {});

  return (
    <Lab
      num="I"
      title="From the equation to the library"
      kicker="Slides 91–100"
      lede={<>The loop you built by hand has a name in the real library: <span className="mono">pipe()</span>. This section opens it — the five parts, the
      setup that decides whether it runs at all, the configs worth printing, and the four controlled experiments of the lab sheet, measured in your browser
      before you run them on a GPU.</>}
    >
      <Section title="1 · Eight beats through the code" tag="slides 91–100 — click Next">
        <CodeStepper />
        <div className="small muted" style={{ marginTop: 8 }}>
          What the pipeline is made of, device and dtype arithmetic, loading, inspection, the seven stages inside one call, then the seed, steps, guidance and
          scheduler experiments with real measured numbers.
        </div>
      </Section>

      <Section title="2 · The lab sheet: your report" tag="slide 100 — saved in this browser">
        <Panel>
          <div className="small muted" style={{ marginBottom: 10 }}>
            Run each experiment on a real pipeline, then write what you saw. The rule from slide 97: one parameter changes, everything else is pinned to the
            baseline (seed 42, 30 steps, guidance 7, DDIM). Your notes stay on this device.
          </div>
          <div className="ssp-scroll">
            <table className="ssp-tbl">
              <thead>
                <tr>
                  <th>experiment</th>
                  <th>values</th>
                  <th>what I observed</th>
                </tr>
              </thead>
              <tbody>
                {ROWS.map((r) => (
                  <tr key={r.id}>
                    <td style={{ whiteSpace: 'nowrap' }}>{r.name}</td>
                    <td className="mono" style={{ whiteSpace: 'nowrap' }}>{r.change}</td>
                    <td>
                      <textarea
                        className="inp"
                        rows={2}
                        style={{ width: '100%', resize: 'vertical', fontFamily: 'inherit' }}
                        placeholder="expected → observed → which setting you would ship, and why"
                        value={report[r.id] ?? ''}
                        onChange={(e) => setReport({ ...report, [r.id]: e.target.value })}
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <Note kind="info">
            A report that only says "7 looks best" is not a report. Say what changed in the picture, what it cost in time, and which mechanism in sections
            E–G explains it.
          </Note>
        </Panel>
      </Section>

      <Section title="3 · Six recipes you will actually reuse" tag="slides 92–98">
        <div className="grid g2">
          {RECIPES.map((r) => (
            <Panel key={r.title} title={r.title} tag={r.tag}>
              <CodeBlock code={r.code} />
              <div className="small muted" style={{ marginTop: 8 }}>{r.note}</div>
            </Panel>
          ))}
        </div>
      </Section>

      <Section title="4 · What this section does not have" tag="honest scope">
        <Panel>
          <div className="small" style={{ color: 'var(--text-2)' }}>
            There is no Python, no GPU and no Stable Diffusion checkpoint on this page, so nothing here is a run of the real model. Three kinds of content are
            kept apart on purpose:
          </div>
          <div className="stp-two" style={{ marginTop: 10 }}>
            <div><span className="stp-k">code</span><span>Real diffusers calls, written to be run on your own machine — and worth running, because the numbers you need are yours.</span></div>
            <div><span className="stp-k">arithmetic</span><span>Memory, shapes and network calls, computed from a stated parameter count and latent size. Exact for what it states, a lower bound for a real model.</span></div>
            <div><span className="stp-k">measurement</span><span>The four experiments, run on this page's toy denoiser with real timings. Direction transfers; the numbers are not Stable Diffusion's.</span></div>
          </div>
          <div style={{ marginTop: 10 }}>
            <Link className="btn sm" to="/labs/stable-diffusion">The full pipeline, node by node →</Link>
          </div>
        </Panel>
      </Section>

      <Section title="5 · Checkpoint" tag="slide 100's five questions">
        <Quiz id="section-i" title="Section I checkpoint" questions={CHECK} />
      </Section>

      <Arabic>
        <b>القسم التاسع:</b> اللي عملناه بإيدينا في الأقسام اللي فاتت اسمه في المكتبة سطر واحد: <span className="mono">pipe(prompt)</span>. جوّاه خمس
        حاجات: tokenizer وtext encoder وU-Net وscheduler وVAE. أربعة منهم ليهم أوزان، والـscheduler وحده مفيش فيه ولا وزن — كله حساب. علشان كده تقدر
        تبدّل الـscheduler من غير ما تدرّب حاجة، ومتقدرش تبدّل الـU-Net خالص. أهم تلات حاجات عملية: شغّل على GPU وfloat16 (الذاكرة نص)، واقرا الـconfigs
        قبل ما تولّد، وغيّر متغير واحد كل مرة. ولو الصور طلعت سودا والـlatent سليم، شكّ في VAE بنص دقة.
      </Arabic>

      <Pager prev={{ to: '/learn/latent', label: 'H · Latent diffusion' }} next={{ to: '/materials', label: 'M · Course materials' }} />
    </Lab>
  );
}
