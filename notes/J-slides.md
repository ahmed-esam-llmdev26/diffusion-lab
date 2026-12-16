# Section J — Applications (slides 101–105)

Read from `/downloads/slide_1Kifeb4JP07r-1gIN5pUl3Q_eoEdyR67A.pdf`.

## 101 — Image-to-image: start from an existing image
Flow: original image → VAE encoder → image latent z₀ (4×64×64) → add noise at strength s (z_t = √ᾱ_t z₀ + √(1−ᾱ_t) ε) → denoise with the prompt (CFG) → decode.
Strength 0.25 preserve / 0.55 transform / 0.85 reimagine. One-line summary: img2img = original structure + controlled noise + prompt guidance.

## 102 — Strength: how much of the original survives
- Slider 0.0 → 1.0: preserve ↔ transform heavily.
- Strength ↑ means starting noise ↑ and original preservation ↓.
- Two opposing effects: original information falls, generative freedom rises.
- Strength ≠ quality; keep prompt, seed, scheduler, steps fixed and change only strength.

## 103 — Inpainting: change only what you select
- Inputs: image x + mask m + prompt y → edited image.
- White = regenerate, dark = keep (the slide notes conventions vary by implementation).
- Use cases: object replacement, object removal, image repair, localized creative editing.

## 104 — ControlNet: add structural control
- Text says WHAT; control signals say WHERE and HOW.
- Signals: pose map, Canny edges, depth map, each encoded and injected as extra conditioning.
- c_text + c_structure + z_t → controlled generation.
- Prompt alone may not pin pose, composition or depth.

## 105 — Teaching the model something new (interview topic)
- Full fine-tuning: update most weights; highest flexibility, highest cost.
- LoRA: W′ = W + ΔW, ΔW = BA with rank r ≪ d; low cost, works for style/domain.
- Textual inversion: learn one new token embedding (~768–1280 dims); very low cost, concept only.
- DreamBooth: fine-tune on 3–10 images of a subject; moderate cost, subject identity.
- Selection framework: goal → data → compute → method.

## Build plan — section J, route `/#/learn/apps`
The site already has `/labs/applications` (module 17, "Applications Studio"). Section J is the course section that teaches these five slides with instruments and links to that lab, not a duplicate.

Beats (all measured on the class-conditional toy from G unless stated):
1. **img2img, step by step.** Start from a real dataset patch. "Encoder" is the identity here (the toy is pixel-space), and that is stated. Add noise at strength s using the site's schedule, then run the guided loop from that t. Show original, noisy start, result.
2. **Strength sweep.** s = 0.2 / 0.5 / 0.8: measured MAD to the original (structure kept) and distance to the class prototype (how far it moved), plus images. Real numbers, honest caption: this toy has no VAE, so the "encode" step is a no-op and the numbers isolate the noise level, not the encoder.
3. **Inpainting.** A real mask over the patch: keep the unmasked pixels, denoise the rest. Measure error inside vs outside the mask (outside must be exactly 0), show the mask and the result.
4. **Structure signals.** Compute a real Canny-style edge map and a coarse depth-ish ramp from a patch (pure arithmetic). Show that the class/one-hot conditioning alone leaves position free: measure the centroid spread of the bright region across seeds. State plainly that the toy has no ControlNet; the edge map is the *signal* a real ControlNet consumes.
5. **Adaptation arithmetic.** ΔW = BA parameter counts: for a 320×320 and 1280×1280 matrix at r = 4/8/16/32, compare r(d_in+d_out) against d_in·d_out. Real arithmetic on stated dims. Decision table from slide 105.

Then: quiz (5 questions), links to `/labs/applications`, Arabic summary, pager (prev I, next K placeholder → materials for now).

Reminders: `ensureCondToy` for the model; `makeSchedule('cosine', {T:200})` for ᾱ_t; `runGuided` takes `steps` but starts at t = T−1, so img2img needs its own loop starting at the chosen t (write it in the stepper, mirroring runGuided's body with the same condEps/cfg calls).
