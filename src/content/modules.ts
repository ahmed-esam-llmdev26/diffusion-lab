export interface ModuleMeta {
  num: string;
  id: string;
  route: string;
  title: string;
  short: string;
  blurb: string;
  level: 1 | 2 | 3;
  group: 'Course' | 'Start' | 'Foundations' | 'Training & Sampling' | 'Architecture' | 'Systems' | 'Practice';
  tags: string[];
}

export const MODULES: ModuleMeta[] = [
  { num: 'A', id: 'foundations', route: '/learn/foundations', title: 'A · Foundations', short: 'A · Foundations', blurb: 'Discriminative vs generative, the four families, why step by step, and the question that created diffusion.', level: 1, group: 'Course', tags: ['course', 'gan', 'vae'] },
  { num: 'E', id: 'architecture-sec', route: '/learn/architecture', title: 'E · Architecture', short: 'E · Architecture', blurb: 'The U-Net in one picture, down/up sampling, skip connections, and how the timestep gets inside.', level: 2, group: 'Course', tags: ['course', 'unet', 'architecture'] },
  { num: 'D', id: 'training-sec', route: '/learn/training', title: 'D · Posterior & training', short: 'D · Training', blurb: 'The reverse posterior, predicted noise to clean estimate, one real training example, and the simple loss.', level: 2, group: 'Course', tags: ['course', 'posterior', 'training'] },
  { num: 'C', id: 'forward', route: '/learn/forward', title: 'C · Forward process', short: 'C · Forward', blurb: 'One step, the closed-form shortcut, β and ᾱ over time, and where denoising gets hard.', level: 1, group: 'Course', tags: ['course', 'forward', 'schedule'] },
  { num: 'B', id: 'noise', route: '/learn/noise', title: 'B · Noise & representation', short: 'B · Noise', blurb: 'What noise is, why Gaussian, images as tensors, the αx+βε mixture and the symbol primer.', level: 1, group: 'Course', tags: ['course', 'noise', 'mixture'] },
  { num: 'F', id: 'sampling-sec', route: '/learn/sampling', title: 'F · Sampling', short: 'F · Sampling', blurb: "The reverse loop one beat at a time: the model's one output, the scheduler's update rule, the random draw, the cost, and DDIM against DDPM.", level: 2, group: 'Course', tags: ['course', 'sampling', 'ddim', 'ddpm'] },
  { num: 'G', id: 'conditioning-sec', route: '/learn/conditioning', title: 'G · Conditioning & CFG', short: 'G · CFG', blurb: 'Text conditioning: tokens to embeddings, cross-attention, the classifier-free guidance equation, the scale trade-off, and negative prompts.', level: 2, group: 'Course', tags: ['course', 'cfg', 'conditioning', 'text'] },
  { num: 'H', id: 'latent-sec', route: '/learn/latent', title: 'H · Latent diffusion', short: 'H · Latent', blurb: 'Why pixels are expensive, a real autoencoder trained in the tab, what a latent is, the same equations in a smaller space, and the five components of the Stable Diffusion pipeline.', level: 2, group: 'Course', tags: ['course', 'latent', 'vae', 'stable diffusion'] },
  { num: 'I', id: 'code-sec', route: '/learn/code', title: 'I · Code & practice', short: 'I · Code', blurb: 'The pipeline in code: the five parts, device and dtype, loading and inspecting a pretrained model, and the four controlled experiments from the lab sheet, measured in the tab.', level: 2, group: 'Course', tags: ['course', 'diffusers', 'pipeline', 'experiments'] },
  { num: 'J', id: 'apps-sec', route: '/learn/apps', title: 'J · Applications', short: 'J · Applications', blurb: 'Image-to-image and strength, inpainting with a real mask, why text cannot pin layout, and the arithmetic behind LoRA and the other adaptation methods.', level: 2, group: 'Course', tags: ['course', 'img2img', 'inpainting', 'controlnet', 'lora'] },
  { num: 'K', id: 'eval-sec', route: '/learn/eval', title: 'K · Evaluation & debugging', short: 'K · Evaluation', blurb: 'FID, CLIP similarity and diversity measured together, a symptom-to-cause debugging map built from real bugs, U-Net against DiT as arithmetic, and the interview master sheet.', level: 2, group: 'Course', tags: ['course', 'fid', 'evaluation', 'debugging', 'dit'] },
  { num: 'M', id: 'materials', route: '/materials', title: 'Course materials', short: 'Materials', blurb: 'The lab sheet, interview Q&A bank, cheat sheet and the three notebooks, as downloads.', level: 1, group: 'Course', tags: ['materials', 'downloads', 'notebooks'] },
  { num: '01', id: 'home', route: '/', title: 'Home & Learning Roadmap', short: 'Home', blurb: 'What diffusion models are, how this lab is organised, and where to start.', level: 1, group: 'Start', tags: ['overview', 'roadmap'] },
  { num: '02', id: 'tensors', route: '/labs/tensors', title: 'Image & Tensor Explorer', short: 'Tensors', blurb: 'Pixels, channels, HWC vs CHW, normalisation — the data a diffusion model actually sees.', level: 1, group: 'Foundations', tags: ['image', 'tensor', 'pixels'] },
  { num: '03', id: 'gaussian-noise', route: '/labs/gaussian-noise', title: 'Gaussian Noise Lab', short: 'Noise', blurb: 'Sample real noise, measure it, and see why N(0, I) is the workhorse of DDPM.', level: 1, group: 'Foundations', tags: ['probability', 'noise'] },
  { num: '04', id: 'forward-diffusion', route: '/labs/forward-diffusion', title: 'Forward Diffusion Playground', short: 'Forward', blurb: 'The closed-form forward process: corrupt a real image at any t and watch signal and noise trade places.', level: 1, group: 'Foundations', tags: ['forward', 'schedule'] },
  { num: '05', id: 'noise-schedules', route: '/labs/noise-schedules', title: 'Noise Schedule Explorer', short: 'Schedules', blurb: 'Linear, quadratic, cosine and scaled-linear schedules — and what their coefficients really mean.', level: 2, group: 'Foundations', tags: ['schedule', 'beta', 'alpha'] },
  { num: '06', id: 'markov-chain', route: '/labs/markov-chain', title: 'Markov Chain & Closed Form', short: 'Markov', blurb: 'Step-by-step transitions versus jumping straight to t, and where the two disagree.', level: 2, group: 'Foundations', tags: ['markov', 'closed form'] },
  { num: '07', id: 'training', route: '/labs/training', title: 'Noise Prediction & Training', short: 'Training', blurb: 'Train a real (tiny) denoiser in your browser and watch the loss, the gradients and the predictions.', level: 2, group: 'Training & Sampling', tags: ['training', 'loss', 'mse'] },
  { num: '08', id: 'reverse-diffusion', route: '/labs/reverse-diffusion', title: 'Reverse Diffusion Microscope', short: 'Reverse', blurb: 'Every term of the reverse step, one timestep at a time, on real numbers.', level: 2, group: 'Training & Sampling', tags: ['reverse', 'sampling'] },
  { num: '09', id: 'advanced-math', route: '/labs/advanced-math', title: 'Advanced Mathematics Explorer', short: 'Mathematics', blurb: 'Transitions, Bayes, the ELBO, KL, score matching, parameterisations, DDPM vs DDIM — each with derivation and example.', level: 3, group: 'Foundations', tags: ['elbo', 'kl', 'bayes', 'score'] },
  { num: '10', id: 'unet', route: '/labs/unet', title: 'Denoiser Architecture Explorer', short: 'U-Net', blurb: 'Follow a tensor through a U-Net: shapes, operations, skip connections and timestep conditioning.', level: 2, group: 'Architecture', tags: ['unet', 'architecture'] },
  { num: '11', id: 'timestep-embeddings', route: '/labs/timestep-embeddings', title: 'Timestep Embedding Explorer', short: 'Embeddings', blurb: 'How a scalar t becomes a vector the network can condition on.', level: 2, group: 'Architecture', tags: ['embedding', 'conditioning'] },
  { num: '12', id: 'samplers', route: '/labs/samplers', title: 'Sampling & Scheduler Battle', short: 'Samplers', blurb: 'DDPM, DDIM, Euler and DPM-Solver-2 side by side, with real NFE counts and runtimes.', level: 3, group: 'Training & Sampling', tags: ['ddim', 'euler', 'dpm-solver'] },
  { num: '13', id: 'cross-attention', route: '/labs/cross-attention', title: 'Text Encoder & Cross-Attention', short: 'Attention', blurb: 'Tokens to attention maps: build Q, K, V by hand and watch softmax weights move.', level: 3, group: 'Architecture', tags: ['attention', 'text'] },
  { num: '14', id: 'cfg', route: '/labs/cfg', title: 'Classifier-Free Guidance Explorer', short: 'CFG', blurb: 'Two predictions, one scale: vector geometry, numerical substitution, and what w=0 and w=1 mean.', level: 3, group: 'Architecture', tags: ['cfg', 'guidance', 'conditioning'] },
  { num: '15', id: 'latent-space', route: '/labs/latent-space', title: 'VAE & Latent Space Explorer', short: 'Latent', blurb: 'Pixel space to latent space: encoder, decoder, scaling, and the real compression arithmetic.', level: 3, group: 'Architecture', tags: ['vae', 'latent'] },
  { num: '16', id: 'stable-diffusion', route: '/labs/stable-diffusion', title: 'Stable Diffusion Pipeline', short: 'Pipeline', blurb: 'A node-based walkthrough of the whole inference graph, with every tensor shape and operation exposed.', level: 3, group: 'Systems', tags: ['pipeline', 'cfg', 'vae'] },
  { num: '17', id: 'applications', route: '/labs/applications', title: 'Diffusion Applications Studio', short: 'Applications', blurb: 'Image-to-image, inpainting, ControlNet conditioning and LoRA — built on real pixel and matrix operations.', level: 3, group: 'Systems', tags: ['img2img', 'inpaint', 'lora'] },
  { num: '18', id: 'modern-models', route: '/labs/modern-models', title: 'Modern Diffusion Architectures', short: 'Modern', blurb: 'DiT, flow matching and rectified flow: what changed and why it matters.', level: 3, group: 'Systems', tags: ['dit', 'flow matching'] },
  { num: '19', id: 'equations', route: '/equations', title: 'Equation Library', short: 'Equations', blurb: 'Every major equation, searchable, with glossary, derivation, editable example, Python and a link to its lab.', level: 2, group: 'Practice', tags: ['equations', 'reference'] },
  { num: '20', id: 'challenges', route: '/labs/challenges', title: 'Challenges & Quizzes', short: 'Challenges', blurb: 'Predict-the-output, find-the-mistake, fill-in-the-equation and interview-style questions.', level: 2, group: 'Practice', tags: ['quiz', 'practice'] },
  { num: '21', id: 'references', route: '/references', title: 'References & Glossary', short: 'References', blurb: 'The papers this lab is built on, verified links, and a working glossary.', level: 1, group: 'Practice', tags: ['papers', 'glossary'] },
];

export const GROUPS: ModuleMeta['group'][] = ['Course', 'Start', 'Foundations', 'Training & Sampling', 'Architecture', 'Systems', 'Practice'];

export const PATHS: { name: string; desc: string; ids: string[] }[] = [
  { name: 'Beginner', desc: 'From pixels to the forward process.', ids: ['tensors', 'gaussian-noise', 'forward-diffusion', 'noise-schedules', 'markov-chain'] },
  { name: 'Intermediate', desc: 'Training a denoiser and running the reverse process.', ids: ['training', 'reverse-diffusion', 'advanced-math', 'unet', 'timestep-embeddings'] },
  { name: 'Advanced', desc: 'Samplers, conditioning, latents and modern architectures.', ids: ['samplers', 'cross-attention', 'cfg', 'latent-space', 'stable-diffusion', 'applications', 'modern-models', 'equations'] },
];
