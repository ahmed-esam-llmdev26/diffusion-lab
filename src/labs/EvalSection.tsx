import React from 'react';
import { Link } from 'react-router-dom';
import { Arabic, Lab, Note, Panel, Pager, Section } from '../components/ui';
import { Quiz, type Question } from '../components/Quiz';
import EvalStepper from '../components/EvalStepper';

const CHECK: Question[] = [
  {
    q: 'What does FID measure?',
    options: [
      'The distance between generated and real images pixel by pixel',
      'The distance between the generated and real feature distributions',
      'How well the image matches the prompt',
      'How fast the model generates',
    ],
    answer: 1,
    explain: 'Fréchet Inception Distance compares two Gaussians fitted to Inception features of the generated and real sets. Lower is closer.',
  },
  {
    q: 'A model with a very low FID can still be bad. Why?',
    options: [
      'FID is always wrong',
      'FID says nothing about prompt alignment, diversity or local artifacts',
      'Because FID needs a GPU',
      'Because FID only works on 512 × 512 images',
    ],
    answer: 1,
    explain: 'Distribution distance is one property. A model can match the distribution and still ignore prompts, collapse to few samples, or smear details.',
  },
  {
    q: 'Why fix the seed first when debugging a bad generation?',
    options: [
      'It makes images sharper',
      'It removes randomness, so any change you see is attributable to the setting you changed',
      'It reduces memory use',
      'It skips the text encoder',
    ],
    answer: 1,
    explain: 'Slide 107: fix the seed, log the whole config, change one variable. Otherwise you cannot tell what caused the difference.',
  },
  {
    q: 'Does diffusion require a U-Net denoiser?',
    options: [
      'Yes, the equations assume convolutions',
      'No: the diffusion process is the noising and denoising; the backbone can be a U-Net, a transformer (DiT) or a hybrid',
      'Only for latent diffusion',
      'Only for text-to-image',
    ],
    answer: 1,
    explain: 'Slide 108: framework, backbone, sampler, conditioning and adaptation are five separate layers. The U-Net is one popular backbone.',
  },
  {
    q: 'What does the scheduler control, compared with the backbone?',
    options: [
      'The scheduler holds the weights, the backbone holds the noise levels',
      'The scheduler is the update rule that turns the prediction into the next latent; the backbone is the network that makes the prediction',
      'They are the same thing',
      'The scheduler decides the prompt',
    ],
    answer: 1,
    explain: 'The scheduler has no weights. DDPM, DDIM, Euler and DPM-Solver differ in how they move from z_t to z_(t−1).',
  },
];

export default function EvalSection() {
  return (
    <Lab
      num="K"
      title="Evaluation, debugging and the whole picture"
      kicker="Slides 106–110"
      lede={<>The course ends with the questions that decide whether any of this worked: how do you measure a generator, what do you check when an image
      comes out wrong, and what is actually essential to diffusion. Three metrics are computed here for real, and the metrics disagree on purpose.</>}
    >
      <Section title="1 · Five beats to the end of the course" tag="slides 106–110 — click Next">
        <EvalStepper />
        <div className="small muted" style={{ marginTop: 8 }}>
          A Fréchet distance, an alignment cosine and a diversity score measured on 24 samples, the same knob moving all three, the debugging map with the
          real bugs from this build, the U-Net against the transformer as arithmetic, and the thirteen-question master sheet.
        </div>
      </Section>

      <Section title="2 · The four properties and what can be measured here" tag="slide 106">
        <Panel>
          <div className="ssp-scroll">
            <table className="ssp-tbl">
              <thead>
                <tr>
                  <th>property</th>
                  <th>usual metric</th>
                  <th>on this page</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>distribution quality</td>
                  <td className="mono">FID</td>
                  <td>a real Fréchet distance in 4×4 pooled pixel features, labelled as a stand-in</td>
                </tr>
                <tr>
                  <td>prompt alignment</td>
                  <td className="mono">CLIP similarity</td>
                  <td>cosine against the class prototype, labelled as a stand-in</td>
                </tr>
                <tr>
                  <td>diversity</td>
                  <td className="mono">pairwise distance, recall</td>
                  <td>measured directly across 24 samples</td>
                </tr>
                <tr>
                  <td>image quality</td>
                  <td className="mono">human rating, task benchmarks</td>
                  <td>not measured: a 16×16 patch has no detail to judge, and this page will not invent a score</td>
                </tr>
              </tbody>
            </table>
          </div>
          <Note kind="honest">
            Nothing on this page is a published benchmark. The Fréchet number uses FID's formula in a feature space this page defines, so it is comparable
            only with itself, across settings, here.
          </Note>
        </Panel>
      </Section>

      <Section title="3 · Checkpoint" tag="slides 106–108">
        <Quiz id="section-k" title="Section K checkpoint" questions={CHECK} />
      </Section>

      <Section title="4 · Where the course goes next" tag="the end of the deck">
        <Panel>
          <div className="grid g3">
            <div>
              <div className="tag">the deck ends here</div>
              <div className="small" style={{ color: 'var(--text-2)' }}>
                Slides 106–110 close the story: evaluate what you care about, debug by changing one thing, and remember that the diffusion process is not
                the U-Net.
              </div>
            </div>
            <div>
              <div className="tag">the labs keep going</div>
              <div className="small" style={{ color: 'var(--text-2)' }}>
                Every mechanism in the deck has an instrument in this site: schedules, the reverse microscope, samplers, cross-attention, latents, the
                pipeline graph and the applications studio.
              </div>
            </div>
            <div>
              <div className="tag">what to do tomorrow</div>
              <div className="small" style={{ color: 'var(--text-2)' }}>
                Run section I's four experiments on a real checkpoint, fill the report table, and measure one property you actually care about with a metric
                you can defend.
              </div>
            </div>
          </div>
          <div style={{ marginTop: 10, display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <Link className="btn sm" to="/materials">Course materials and notebooks →</Link>
            <Link className="btn ghost sm" to="/labs/challenges">Challenges and quizzes →</Link>
            <Link className="btn ghost sm" to="/">Back to the roadmap →</Link>
          </div>
        </Panel>
      </Section>

      <Arabic>
        <b>القسم الأخير:</b> التقييم مش رقم واحد. FID بيقيس قرب التوزيع، والـCLIP بيقيس الالتزام بالبرومبت، والتنوّع حاجة تالتة، والحكم البشري حاجة رابعة —
        وممكن الاتنين يتحسنوا في نفس الوقت اللي التالت بيسوء فيه. علشان كده الصفحة بتحسب تلاتة مع بعض وبتوريك إنهم مش متفقين. وفي التشخيص: ثبّت السيد
        الأول، سجّل الإعدادات كلها، وغيّر حاجة واحدة. وفي الآخر: الديفيوجن هي العملية نفسها؛ الـU-Net مجرد اختيار للشبكة، وفيه DiT وغيره.
      </Arabic>

      <Pager prev={{ to: '/learn/apps', label: 'J · Applications' }} next={{ to: '/materials', label: 'M · Course materials' }} />
    </Lab>
  );
}
