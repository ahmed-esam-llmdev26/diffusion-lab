# Section H — Latent & Stable Diffusion (slides 81–90)

Deck: /downloads/slide_1Kifeb4JP07r-1gIN5pUl3Q_eoEdyR67A.pdf (image-only, `tools read --pages a-b`, max 5 pages/call).
Route plan: `/#/learn/latent`. Build files under `src/labs/` + `src/components/`, same stepper rhythm as F and G.

## What each slide says (my summary)

81 The pixel-space problem. 512x512x3 = 786k numbers; denoising runs a big U-Net on full resolution ~50 times; memory and compute are high; 512->1024 multiplies spatial locations by 4 (262,144 -> 1,048,576). Pixels are redundant. Idea: compress first, work in a latent space.

82 Compress first, diffuse later. Encoder (e.g. VAE) maps image x to latent z (example 64x64x4); diffusion happens in z; decoder maps back to x-hat. Compression is lossy (x-hat != x) but perceptual information survives. Point: latent diffusion does the expensive loop in a smaller space.

83 What a latent is. It is a learned compressed tensor, not a resized RGB image: 512x512x3 -> 64x64x4 four learned feature maps c1..c4. 262,144 -> 4,096 spatial positions = 64x fewer. Dimensions are model-specific.

84 Same math, smaller space. Pixel: x_t = sqrt(a_t) x_0 + sqrt(1-a_t) eps. Latent: encode first z_0 = E(x_0), then z_t = sqrt(a_t) z_0 + sqrt(1-a_t) eps. Reverse: start z_T ~ N(0,I), iterate to z_0, decode. Train eps_theta(z_t, t, c) instead of eps_theta(x_t, t, c).

85 Why more efficient. 64x fewer spatial positions -> less GPU memory, compute, latency, and practical high-res generation. Important: 64x is spatial positions in this example, not a guaranteed wall-clock speedup. Trade-off: depends on the autoencoder preserving perceptual quality.

86 Stable Diffusion components (system view): (1) text conditioning prompt -> tokenizer -> token IDs -> text encoder -> embeddings C; (2) VAE encoder image -> latent z_0; (3) denoising U-Net predicts target from z_t, t, C; (4) scheduler/sampler moves along the reverse trajectory; (5) VAE decoder latent -> image. Note: some newer systems use transformer backbones instead of a U-Net, core roles similar. Point: a system of components, not one giant network.

87 Training latent diffusion = DDPM loop on z. Encode image to z_0 (encoder usually pretrained), sample t and eps, build z_t, condition via cross-attention on text embeddings C, predict noise, loss = ||eps - eps_theta(z_t, t, C)||^2. Previously we trained on x_t; now on z_t.

88 Text-to-image generation does NOT start with the VAE encoder. Training uses the encoder; generation starts from random latent noise z_T ~ N(0,I) and denoises with the prompt. The encoder is needed for training, img2img and image-conditioned workflows (inpainting, depth-to-image, ControlNet); the decoder is always needed to get pixels. Interview Q: does SD use the VAE encoder when generating from text? No, not to initialise it.

89 Full inference pipeline, 11 steps: prompt -> tokenizer -> text encoder -> C; initial latent noise z_T (seed); denoise loop T steps: U-Net predicts eps(z_t, t, C) -> CFG combine cond/uncond with scale w -> scheduler updates z_{t-1}; after T steps z_0 -> VAE decoder -> image. Key inference parameters: prompt, seed, steps, CFG scale, scheduler. Note: some implementations apply a model-specific latent scaling factor (e.g. 0.18215 for SD 1.x); use the real config.

90 Checkpoint quiz (6 questions with answers) + mini architecture map. Answers: denoising happens in latent space; VAE encoder = image -> latent; VAE decoder = latent -> image; pure text-to-image does not need an input image (starts from z_T ~ N(0,I)); the text encoder interprets the prompt; the scheduler decides how to move between timesteps.

## Build plan (7 beats, same instrument pattern)

1. Cost of pixel space — interactive: resolution picker (256/512/1024), shows spatial locations and a compute index; one obvious Next.
2. Compress then diffuse — diagram instrument: encoder -> latent -> decoder, with a real toy compression (e.g. 16x16 image -> 4x4x4 latent via a small learned/linear encoder) showing reconstruction error so "lossy" is measured, not asserted.
3. What a latent is — show the 4 feature maps next to a resized RGB image so the difference is visible.
4. Same math, smaller space — run the same noise schedule in pixel and latent space side by side on the same seed; report the numbers.
5. Efficiency — measure actual work (e.g. multiply-adds per denoise step at both resolutions) rather than claiming speedup; label the 64x as spatial positions.
6. The five components — the system map, each component clickable with a one-line job.
7. Full inference pipeline — step through the 11 stages with a seed, showing the latent actually denoising, then the decoder output.

Honesty rules for this section: no fabricated VAE/CLIP weights; if a stand-in encoder is used, label it in place (e.g. "toy linear autoencoder trained here on 16x16 shapes, not a real SD VAE"). Report measured compute ratios as measured; state that a 64x smaller tensor is not a 64x faster pipeline.
