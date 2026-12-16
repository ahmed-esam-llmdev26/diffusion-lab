# Section I — Code & practice (slides 91–100)

Read from `/downloads/slide_1Kifeb4JP07r-1gIN5pUl3Q_eoEdyR67A.pdf`.
Slides 91–95 read earlier (pipeline objects, practical setup, load pretrained, inspect the box, first generation).
Slides 96–100 read this run.

## 96 — Control randomness with a seed
- `generator = torch.Generator(device="cuda").manual_seed(42)`; pass `generator=` into `pipe(...)`.
- Stays the same: model, prompt, steps, guidance scale, scheduler. Changes: only the seed.
- Three pictures, seeds 42 / 123 / 999: all valid, different.
- The seed is not a quality knob; it selects the initial noise z_T ~ N(0, I).
- Same seed helps reproducibility, but bit-for-bit identity also depends on hardware, library and software versions.

## 97 — Controlled experiments, not random tweaking
- Bad experiment: prompt + seed + steps + CFG + scheduler all moved at once → cannot attribute the difference.
- Good experiment: one variable, everything else pinned.
- Experiment A (steps): CFG 7, seed 42, DDIM, steps 10 / 20 / 30 / 50.
- Experiment B (CFG): steps 30, seed 42, DDIM, CFG 2 / 5 / 7 / 12.
- Measure per run: runtime (s), visual quality (1–5), prompt alignment (1–5), artifacts.
- Example table: 10 steps 12.4 s fast/blur; 20 steps 21.7 s better; 30 steps 31.2 s clean.
  These are the slide's illustrative numbers, NOT ours to copy — we measure our own.

## 98 — Same model, different scheduler
- Keep prompt, seed, model, CFG, steps; swap only the sampler.
- `pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)`.
- Weights unchanged, no retraining; the sampling algorithm changes.
- What may change: runtime, sharpness/texture, artifacts, deterministic vs stochastic behaviour.
- Q/A: you can often change the sampler without retraining if it is compatible with the model's prediction setup.

## 99 — What happens inside pipe()
One denoising step conceptually:
1. tokenize: `tokens = tokenizer(prompt)` → ids, e.g. (1, 77)
2. encode text: `text_embeddings = text_encoder(tokens)` → (1, seq, hidden)
3. U-Net: `noise_pred = unet(z_t, t, encoder_hidden_states=text_embeddings)` → (1, 4, 64, 64)
4. CFG: `ε_guided = ε_u + w(ε_c − ε_u)`
5. scheduler: `z_next = scheduler.step(noise_pred, t, z_t)`
6. repeat for each timestep
7. `image = vae.decode(z_0)`
- "High-level APIs save time. Low-level understanding saves you when something breaks."

## 100 — Practical lab: control the generation
- Baseline: seed 42, steps 30, CFG 7, scheduler DDIM (baseline), prompt "A futuristic autonomous robot walking through Cairo at sunset, cinematic photography".
- Four experiments, each changing one thing: seed (42/123/999), steps (10/20/30/50), CFG (2/5/7/12), scheduler (baseline vs DPM-Solver).
- Report per experiment: parameter changed, expected effect, observed effect, runtime, best result, why.
- Bonus: print `pipe.unet.config`, `pipe.vae.config`, `pipe.scheduler.config` and write 3 observations.
- Five questions before you finish: where did the prompt go; where was the image represented during diffusion; which network denoised; what did the scheduler control; why did changing the seed change the output.

## Build plan — section I, route `/#/learn/code`
What this site CAN do honestly: it has a real class-conditional denoiser (section G's toy, `runGuided`) with prototypes,
`distToProto`, `saturation`, `pairwiseDiversity`, and real `performance.now()` timings. It has no Python, no diffusers,
no GPU, and no Stable Diffusion weights. So:

1. **Code beats** (annotated, copy-pasteable) for the real library: parts of `pipe`, install/device/dtype, `from_pretrained`,
   `pipe.unet.config` inspection, first generation, generator seed, scheduler swap. Values printed are *labelled as what to
   verify on your own copy*, not asserted as ours.
2. **Arithmetic beats** that are pure computation and therefore honest: weights memory from a stated parameter count at fp32/fp16,
   tensor shapes for a stated latent side and text width, cross-attention MACs scaling, NFE = steps × (2 if CFG).
3. **Measured beats** on the site's own toy model: the four experiments of slide 100 (seed / steps / CFG / sampler) with real
   numbers from `runGuided` — distance to the class prototype, saturation, pairwise diversity, real milliseconds. Every panel
   labelled "measured on this page's toy, not on Stable Diffusion".
4. **Report table** the student fills in (slide 100's own instrument), saved locally.
5. **Quiz**: slide 100's five questions, as multiple choice with explanations.

Beats: parts → setup → load → inspect → first generation & the loop → seed → sweeps (steps + CFG) → scheduler.
Then: report table, code recipes, quiz, pager (prev H, next M).
