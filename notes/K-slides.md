# Section K — Evaluation, debugging, close (slides 106–110)

Read from `/downloads/slide_1Kifeb4JP07r-1gIN5pUl3Q_eoEdyR67A.pdf`. Last five slides of the deck.

## 106 — Evaluation: is this actually a good generator?
Four properties, four gauges: image quality, prompt alignment, diversity, distribution quality.
Metrics: FID (Fréchet Inception Distance, feature-space distance between generated and real distributions, lower is better),
CLIP-based similarity (cosine between text and image embeddings, higher = better alignment), human evaluation (realism, alignment, preference),
task-specific benchmarks (retrieval, editing, domain-specific).
Warnings: low FID ≠ perfect model; high CLIP similarity ≠ perfect image; human preference ≠ ground truth.
Bottom line: evaluate the property you actually care about, not the metric that is easiest to compute.

## 107 — Debugging bad generations
Symptom → checks:
1. prompt ignored: wording/clarity, guidance scale, model capability.
2. noisy/incomplete: more inference steps, different sampler, higher resolution.
3. strange colours: VAE choice, latent scaling, dtype fp16/fp32, colour space/post-processing.
4. same image again and again: fixed seed, generator reuse, deterministic settings, caching.
5. CUDA out of memory: lower resolution, fp16/bf16, smaller batch, offloading, efficient attention.
6. img2img changes too much: lower strength, denoising steps, right sampler, non-conflicting prompt.
7. ControlNet weak: raise control scale, make sure the right ControlNet is loaded, check preprocessing/map quality.
General checklist: fix the seed, log the full config, change one variable at a time. "Reproducibility turns guessing into debugging."

## 108 — Diffusion is the process, the U-Net is one architecture
U-Net: conv encoder-decoder with skip connections, multi-scale, locality bias.
DiT: patchify the image/latent into tokens, transformer blocks (self-attention + MLP), global relations from the start, scales with model size and data.
Five layers to keep apart: framework (DDPM equations), backbone (U-Net / transformer / hybrid), sampler (DDIM, Euler, DPM-Solver), conditioning, adaptation.
Modern note: velocity prediction, flow matching, rectified flow.
Interview answer: diffusion does not require a U-Net.

## 109 — Interview master sheet (13 questions)
What is a diffusion model; forward diffusion; what the model learns; why timestep embeddings; why U-Net; DDPM vs DDIM; what is CFG;
what cross-attention does; why latent diffusion; the VAE role; the scheduler role; what LoRA is; does diffusion require a U-Net.
"Explain the WHY behind every answer."

## 110 — From data → noise → intelligence → generation
The loop: real data → forward noise → noisy sample/training → denoising network learns ε_θ → pure noise at generation start → reverse generation with a scheduler.
Side panels: text conditioning, CFG (creative ↔ faithful), latent space, control signals, LoRA (W′ = W + ΔW).
90-second challenge: ten questions (why add noise, what the network learns, why t matters, where generation begins, what the scheduler does,
how text enters, what CFG changes, why a latent space, what the VAE does, how to control/adapt the model).

## Build plan — section K, route `/#/learn/eval`
1. **Evaluation dashboard, measured.** Compute on the toy, for guidance w = 2/5/7/12 (seed 42, 30 steps):
   - a real Fréchet distance between the generated set and the real dataset, in a stated feature space (raw 16×16 pixels, and a 4×4 mean-pooled space),
     using ||μ₁−μ₂||² + Tr(Σ₁+Σ₂−2(Σ₁Σ₂)^½) with the 2×2/256×256 covariance — state plainly that this is a pixel-space FID analogue, not Inception FID;
   - alignment: cosine between the sample and the class prototype (a stand-in for CLIP similarity, labelled);
   - diversity: `pairwiseDiversity` across seeds.
   The point is slide 106's warning: the three numbers move in different directions.
2. **Debugging map.** Slide 107's seven symptoms as clickable cards; each card names the cause and, where possible, the *real* bug found while building this
   site (inverted strength→timestep mapping, the outside-mask error, the seed-span metric bug, fp16 VAE). Honest note that the site's bugs are used as
   worked examples of the checklist.
3. **U-Net vs DiT arithmetic.** Patchify a 64×64×4 latent at patch 1/2/4 → token counts (4096/1024/256); self-attention cost ∝ n²d vs a 3×3 conv layer cost
   (reuse `convMacs`). Real numbers showing why patch size is the first knob in a DiT.
4. **Master sheet.** Slide 109's 13 questions as flip cards (question → one-line answer), plus the quiz.
5. **Close.** Slide 110's loop as a small diagram with the side panels named, the 90-second challenge as a 10-question self-check, links to the whole lab.
Pager: prev J, next M materials (or home). This is the last course section.
