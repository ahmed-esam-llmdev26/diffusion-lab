# Diffusion Lab — Understand. Visualize. Experiment.

An interactive laboratory for teaching diffusion models: every equation on the site is evaluated in the browser, not illustrated.
Built for university students, AI engineers and NTI trainees.

Live: https://diffusion-lab.ahmed-esam-llmdev26.workers.dev

## What is in here

20 modules: forward process, noise schedules, Markov chain vs closed form, training a real (tiny) denoiser,
reverse process, guidance and scores, U-Net architecture, timestep embeddings, four samplers, cross-attention,
latent space and the VAE, the variational bound, the full Stable Diffusion graph, applications
(image-to-image, inpainting, ControlNet conditioning, LoRA), modern architectures (DiT, flow matching), challenges,
and a reference list with verified links.

## How it is built

- React 18 + TypeScript, bundled with esbuild into a single `app.js`. No runtime framework CDN, no backend.
- KaTeX for equations; all charts, heatmaps and tensor views are hand-drawn SVG or canvas.
- The mathematics lives in `src/lib/`: `ddpm.ts` (schedules, forward/reverse, DDIM, Euler, DPM-Solver-2, CFG),
  `nn.ts` (a trainable MLP denoiser with hand-written backprop and Adam), `rng.ts`, `mat.ts`, `img.ts`.
- Progress, quiz results and experiment settings are stored in `localStorage`. Uploaded images never leave the page.

## Honesty rules the site follows

- Every loss curve, runtime, NFE count and validation number is measured at the moment you press the button.
- Where a real model would be needed and none is available, the page shows the mechanism and labels the stand-in
  (toy MLP denoiser, hash text projection, block-average VAE, random attention/LoRA matrices).
- No fabricated benchmarks, model outputs or paper claims.

## Run locally

```bash
npm install
node build.mjs      # writes dist/
python3 -m http.server 8080 --directory dist
# open http://localhost:8080
```

## Deploy

`dist/` is a static site. Upload it as Cloudflare Workers static assets (or any static host).
Routes are hash-based, so deep links work without server rewrites.
