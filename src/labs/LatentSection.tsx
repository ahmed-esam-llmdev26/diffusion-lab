import React from 'react';
import { Link } from 'react-router-dom';
import { Arabic, Lab, Note, Panel, Pager, Section } from '../components/ui';
import { Quiz, type Question } from '../components/Quiz';
import LatentStepper from '../components/LatentStepper';

const CHECK: Question[] = [
  {
    q: 'In a Stable-Diffusion-style latent model, where does the iterative denoising happen?',
    options: ['In raw text space', 'In pixel space', 'In latent space', 'In classifier space'],
    answer: 2,
    explain: 'The whole loop runs on the compressed code z. Pixels appear only at the end, once, when the decoder is called.',
  },
  {
    q: 'What does the VAE encoder do?',
    options: ['Predicts the noise', 'Converts an image into a latent', 'Encodes the prompt', 'Chooses the scheduler'],
    answer: 1,
    explain: 'Image → latent. It is used for training images and for image-conditioned workflows, not to start a text-to-image generation.',
  },
  {
    q: 'Pure text-to-image generation starts from…',
    options: ['The encoded input image', 'Random latent noise z_T ~ N(0, I)', 'The text embeddings alone', 'A blank white image'],
    answer: 1,
    explain: 'No image is encoded. The loop begins at pure noise in latent space and the prompt conditions the denoiser.',
  },
  {
    q: 'A 512 × 512 × 3 image becomes a 64 × 64 × 4 latent. How many times fewer spatial positions is that?',
    options: ['4×', '16×', '64×', '256×'],
    answer: 2,
    explain: '(512/64)² = 64. Slide 85 is careful about the follow-on claim: fewer spatial positions is not a guaranteed 64× wall-clock speedup.',
  },
  {
    q: 'Which component decides how to move from z_t to z_(t−1)?',
    options: ['The text encoder', 'The VAE decoder', 'The scheduler / sampler', 'The loss function'],
    answer: 2,
    explain: 'The network predicts the noise; the scheduler turns that prediction into the next latent. DDPM, DDIM, Euler and DPM-Solver all differ here.',
  },
];

export default function LatentSection() {
  return (
    <Lab
      num="H"
      title="Latent diffusion and the Stable Diffusion pipeline"
      kicker="Slides 81–90"
      lede={<>Everything so far ran on pixels. This section moves the expensive loop into a smaller learned space, then assembles the five components that make a text-to-image system — with a real autoencoder trained in your browser.</>}
    >
      <Section title="1 · Seven beats through latent diffusion" tag="slides 81–90 — click Next">
        <LatentStepper />
        <div className="small muted" style={{ marginTop: 8 }}>
          The cost of pixels, a real autoencoder, what a latent is, the same equations in a smaller space, where the work goes, the five components, and
          one full run from noise to pixels.
        </div>
      </Section>

      <Section title="2 · The inference pipeline, stage by stage" tag="slide 89">
        <Panel>
          <div className="ssp-scroll">
            <table className="ssp-tbl">
              <thead>
                <tr><th>#</th><th>stage</th><th>what goes in</th><th>what comes out</th><th>in this lab</th></tr>
              </thead>
              <tbody>
                <tr><td>1</td><td>prompt</td><td>your text</td><td>a string</td><td>absent: this toy is unconditional</td></tr>
                <tr><td>2</td><td>tokenizer</td><td>string</td><td>token IDs</td><td>—</td></tr>
                <tr><td>3</td><td>text encoder</td><td>token IDs</td><td>C ∈ R^(L×d)</td><td>section G's hash embeddings</td></tr>
                <tr><td>4</td><td>initial noise</td><td>a seed</td><td>z_T ~ N(0, I)</td><td>computed, beat 7</td></tr>
                <tr><td>5</td><td>denoising loop</td><td>z_t, t, C</td><td>z_(t−1)</td><td>computed, beat 7</td></tr>
                <tr><td>6</td><td>guidance</td><td>ε_cond, ε_uncond</td><td>ε_guided</td><td>section G, beat 5</td></tr>
                <tr><td>7</td><td>scheduler</td><td>prediction + coefficients</td><td>the next latent</td><td>ancestral DDPM, computed</td></tr>
                <tr><td>8</td><td>decoder</td><td>z₀</td><td>pixels</td><td>the trained decoder, computed</td></tr>
              </tbody>
            </table>
          </div>
          <Note kind="honest">
            The rows marked "computed" are real arithmetic on this page's own trained weights. The text side is the honest gap: a 4-class lookup in
            section G, nothing here. No CLIP weights, no Stable Diffusion checkpoint and no benchmark numbers appear anywhere in this section.
          </Note>
        </Panel>
      </Section>

      <Section title="3 · Three claims worth keeping apart" tag="slides 85, 87, 88">
        <Panel>
          <div className="grid g3">
            <div>
              <div className="tag">smaller tensor</div>
              <div className="small" style={{ color: 'var(--text-2)' }}>
                A 64 × 64 × 4 latent has 64× fewer spatial positions than 512 × 512. That is arithmetic, and it is all slide 85's number claims.
              </div>
            </div>
            <div>
              <div className="tag">smaller loop</div>
              <div className="small" style={{ color: 'var(--text-2)' }}>
                Fewer positions per pass means less memory, less compute per step and less latency in the loop. It does not mean the whole system is 64×
                faster: the encoder and decoder are work the pixel model never does.
              </div>
            </div>
            <div>
              <div className="tag">not a free lunch</div>
              <div className="small" style={{ color: 'var(--text-2)' }}>
                The saving is paid for by the autoencoder's quality. If the decoder cannot rebuild the detail, a perfectly denoised latent still decodes
                to a soft image.
              </div>
            </div>
          </div>
          <div style={{ marginTop: 10 }}>
            <Link className="btn sm" to="/labs/latent-space">VAE &amp; latent space explorer: encoder, decoder and scaling →</Link>
          </div>
        </Panel>
      </Section>

      <Section title="4 · Checkpoint" tag="slide 90 format">
        <Quiz id="section-h" title="Section H checkpoint" questions={CHECK} />
      </Section>

      <Arabic>
        <b>القسم الثامن:</b> لحد هنا كل حاجة كانت بتشتغل على البكسل. المشكلة إن الدنويزر بيمشي على الشبكة الكاملة عشرات المرات، فالتكلفة بتتكرر.
        الحل: نضغط الصورة الأول بموديل تلقائي (encoder) لتمثيل أصغر، ونعمل حلقة الضوضاء كلها جوّه التمثيل الصغير ده، وبعدين نفكّها (decoder) في الآخر
        مرة واحدة. الرياضيات نفسها ما اتغيرتش: نفس ᾱ_t ونفس √(1−ᾱ_t). اللي اتغير المكان. والضغط خسارة مقصودة: الصورة اللي بترجع قريبة مش مطابقة.
        وفيه فرق مهم: ٦٤× أقل مواقع مش معناه ٦٤× أسرع، لأن الـencoder والـdecoder شغل إضافي، وجودة الـdecoder هي تمن التوفير كله.
      </Arabic>

      <Pager prev={{ to: '/learn/conditioning', label: 'G · Conditioning & CFG' }} next={{ to: '/labs/latent-space', label: 'Latent space explorer (deep dive)' }} />
    </Lab>
  );
}
