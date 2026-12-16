import React from 'react';
import { Link } from 'react-router-dom';
import { Arabic, Lab, Note, Panel, Pager, Section } from '../components/ui';
import { Quiz, type Question } from '../components/Quiz';
import AppsStepper from '../components/AppsStepper';

const CHECK: Question[] = [
  {
    q: 'In image-to-image, what does the strength parameter set?',
    options: [
      'The number of inference steps',
      'How far up the noise schedule the input latent is pushed before denoising starts',
      'The guidance scale',
      'The size of the output image',
    ],
    answer: 1,
    explain: 'Strength picks the starting timestep: z_t = √ᾱ_t z₀ + √(1−ᾱ_t) ε. Low strength starts near the image, high strength starts near pure noise.',
  },
  {
    q: 'Which way do the two effects trade off as strength rises?',
    options: [
      'Original structure preserved rises, generative freedom falls',
      'Original structure preserved falls, generative freedom rises',
      'Both rise together',
      'Both fall together',
    ],
    answer: 1,
    explain: 'Slide 102: more starting noise means less of the original survives and the model has more room to change appearance. It is not a quality knob.',
  },
  {
    q: 'In inpainting, what does the mask decide?',
    options: [
      'Which pixels may change and which are kept',
      'Which prompt words are used',
      'How many steps run',
      'Which scheduler is loaded',
    ],
    answer: 0,
    explain: 'The masked region is regenerated from the prompt; everything outside is preserved. Conventions for which colour means editable differ by implementation.',
  },
  {
    q: 'Why does ControlNet exist?',
    options: [
      'To make generation faster',
      'To pin layout, pose or geometry that the prompt alone does not fix',
      'To compress the VAE further',
      'To replace the text encoder',
    ],
    answer: 1,
    explain: 'Text says what; a pose, edge or depth map says where and how. The control signal enters the denoiser as extra conditioning.',
  },
  {
    q: 'Why is LoRA cheap compared with full fine-tuning?',
    options: [
      'It trains on fewer images',
      'It updates ΔW = BA with rank r ≪ d, so it trains r(d_in + d_out) numbers instead of d_in·d_out',
      'It skips the text encoder',
      'It uses a smaller image size',
    ],
    answer: 1,
    explain: 'The low-rank factorisation is the whole saving. At rank 4 on a 320 × 320 matrix that is 2,560 numbers against 102,400.',
  },
];

export default function AppsSection() {
  return (
    <Lab
      num="J"
      title="Applications: img2img, inpainting, control and adaptation"
      kicker="Slides 101–105"
      lede={<>Everything so far generated from noise. These five slides start from an image you already have, change only part of it, pin its layout, and
      finally change the model itself. Each mechanism is built here on the toy denoiser, with the numbers measured and the parts this page cannot do
      labelled.</>}
    >
      <Section title="1 · Five beats through the applications" tag="slides 101–105 — click Next">
        <AppsStepper />
        <div className="small muted" style={{ marginTop: 8 }}>
          The img2img loop with a strength slider, the strength trade-off as a measured table, inpainting with a real mask, what text cannot pin down, and the
          adaptation arithmetic behind LoRA.
        </div>
      </Section>

      <Section title="2 · The three applications in one table" tag="slides 101, 103, 104">
        <Panel>
          <div className="ssp-scroll">
            <table className="ssp-tbl">
              <thead>
                <tr>
                  <th>method</th>
                  <th>what you give it</th>
                  <th>what it changes</th>
                  <th>the knob that matters</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>img2img</td>
                  <td className="mono">image + prompt</td>
                  <td>appearance, keeping as much structure as strength allows</td>
                  <td className="mono">strength 0.2–0.8</td>
                </tr>
                <tr>
                  <td>inpainting</td>
                  <td className="mono">image + mask + prompt</td>
                  <td>only the masked region</td>
                  <td className="mono">mask quality, strength inside it</td>
                </tr>
                <tr>
                  <td>ControlNet</td>
                  <td className="mono">image + control map + prompt</td>
                  <td>appearance, with layout pinned by the map</td>
                  <td className="mono">control scale, map accuracy</td>
                </tr>
                <tr>
                  <td>LoRA / textual inversion</td>
                  <td className="mono">a few images or one concept</td>
                  <td>the model's behaviour itself</td>
                  <td className="mono">rank, dataset, training steps</td>
                </tr>
              </tbody>
            </table>
          </div>
        </Panel>
      </Section>

      <Section title="3 · What this section does not have" tag="honest scope">
        <Panel>
          <div className="small" style={{ color: 'var(--text-2)' }}>
            This page has a class-conditional denoiser, not Stable Diffusion, and no ControlNet or LoRA weights. What that means for each slide:
          </div>
          <div className="stp-two" style={{ marginTop: 10 }}>
            <div><span className="stp-k">slides 101–102</span><span>Real: the noise level, the guided loop from that level, and the strength trade-off. Missing: the VAE encoder, so the "latent" is the patch itself.</span></div>
            <div><span className="stp-k">slide 103</span><span>Real: the mask, the pinning step and the measured error inside and outside it. Missing: a model that conditions on the mask as an extra channel.</span></div>
            <div><span className="stp-k">slide 104</span><span>Real: the edge map computed from the patch, and the measured spread of where samples land. Missing: the ControlNet itself.</span></div>
            <div><span className="stp-k">slide 105</span><span>Real: the parameter arithmetic. Missing: any actual training of an adapter.</span></div>
          </div>
          <div style={{ marginTop: 10 }}>
            <Link className="btn sm" to="/labs/applications">The applications studio: img2img, inpainting, ControlNet and LoRA, node by node →</Link>
          </div>
        </Panel>
      </Section>

      <Section title="4 · Checkpoint" tag="slides 101–105">
        <Quiz id="section-j" title="Section J checkpoint" questions={CHECK} />
      </Section>

      <Arabic>
        <b>القسم العاشر:</b> لحد دلوقتي كنا بنبدأ من ضوضاء. تطبيقات السلايدز اللي فاتت بتبدأ من صورة موجودة: img2img بياخد الصورة، يضيف عليها ضوضاء لمستوى
        معيّن (strength)، وبعدين يشغّل نفس الحلقة بالبرومبت. الـstrength مش جودة: كل ما يزيد، الصورة الأصلية تضيع أكتر والحريّة تزيد. الـinpainting بيقفل
        البكسل اللي بره الماسك في كل خطوة، فالمعروف يفضل زي ما هو. والـControlNet بيحل مشكلة إن النص بيقول "إيه" مش "فين": بياخد خريطة pose أو edges أو
        depth كشرط إضافي. وأخيراً التخصيص: fine-tuning كامل، أو LoRA (تحديث منخفض الرتبة ΔW = BA بعدد بارامترات صغير جداً)، أو textual inversion لكلمة
        جديدة، أو DreamBooth لشخص معيّن.
      </Arabic>

      <Pager prev={{ to: '/learn/code', label: 'I · Code & practice' }} next={{ to: '/materials', label: 'M · Course materials' }} />
    </Lab>
  );
}
