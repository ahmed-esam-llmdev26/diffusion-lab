import React from 'react';
import { Link } from 'react-router-dom';
import { Arabic, Lab, Note, Panel, Pager, Section } from '../components/ui';

type File = { label: string; href: string; meta: string; icon: string };

function FileRow({ f }: { f: File }) {
  return (
    <a className="dl-row" href={f.href} download>
      <span className="dl-ic">{f.icon}</span>
      <span className="dl-body">
        <span className="dl-label">{f.label}</span>
        <span className="dl-meta">{f.meta}</span>
      </span>
      <span className="dl-go">↓</span>
    </a>
  );
}

const SHEET: File[] = [
  { label: 'Student lab sheet — PDF', href: '/materials/lab-sheet.pdf', meta: '199 KB · print and hand out', icon: 'PDF' },
  { label: 'Student lab sheet — DOCX', href: '/materials/lab-sheet.docx', meta: '43 KB · editable, if you want to change the tables', icon: 'DOC' },
];

const QA: File[] = [
  { label: 'Interview Q&A bank — PDF', href: '/materials/interview-qa-bank.pdf', meta: '172 KB · 50 questions with model answers', icon: 'PDF' },
  { label: 'Interview Q&A bank — DOCX', href: '/materials/interview-qa-bank.docx', meta: '45 KB · editable', icon: 'DOC' },
];

const CHEAT: File[] = [
  { label: 'Cheat sheet — PDF', href: '/materials/cheat-sheet.pdf', meta: '141 KB · one page per topic', icon: 'PDF' },
  { label: 'Cheat sheet — DOCX', href: '/materials/cheat-sheet.docx', meta: '41 KB · editable', icon: 'DOC' },
];

const NOTEBOOKS: { title: string; file: File; covers: string; cells: string; maps: string }[] = [
  {
    title: 'Lab 01 — Diffusion from scratch',
    file: { label: 'lab-01-diffusion-from-scratch.ipynb', href: '/materials/lab-01-diffusion-from-scratch.ipynb', meta: '586 KB · 40 cells, 18 of them code', icon: 'IPY' },
    covers: 'Setup and reproducibility, building x₀, Gaussian noise, the β and ᾱ schedule, SNR, the closed-form forward jump, signal decay plots — then a tiny timestep-conditioned denoiser trained in the notebook, a toy reverse loop, and three student experiments.',
    cells: '40 cells',
    maps: 'Sections C and D of this site',
  },
  {
    title: 'Lab 02 — Stable Diffusion practical (Arabic)',
    file: { label: 'lab-02-stable-diffusion-practical-ar.ipynb', href: '/materials/lab-02-stable-diffusion-practical-ar.ipynb', meta: '696 KB · 42 cells, 18 of them code', icon: 'IPY' },
    covers: 'Colab setup and GPU check, loading the pipeline, mapping architecture names onto Python objects, then controlled experiments: seed, inference steps, guidance scale, and scheduler — each with one variable changed at a time. Ends by opening the denoising loop by hand.',
    cells: '42 cells',
    maps: 'Sections F and G of this site',
  },
  {
    title: 'Lab 02 — Stable Diffusion practical (English)',
    file: { label: 'lab-02-stable-diffusion-practical-en.ipynb', href: '/materials/lab-02-stable-diffusion-practical-en.ipynb', meta: '8.1 MB · 79 cells, 30 of them code', icon: 'IPY' },
    covers: 'The same lab in English, expanded: instructor-demo and student-task cells are marked separately, every step has an "expected output" note, and the tokenizer and text-encoder stages are opened up before the generation experiments.',
    cells: '79 cells',
    maps: 'Sections F and G of this site',
  },
  {
    title: 'Lab 03 — Img2img, inpainting, ControlNet',
    file: { label: 'lab-03-img2img-inpainting-controlnet.ipynb', href: '/materials/lab-03-img2img-inpainting-controlnet.ipynb', meta: '41 KB · 72 cells, 28 of them code', icon: 'IPY' },
    covers: 'Building img2img from the same components, the strength parameter, same strength with a different prompt, then masks, inpainting, and ControlNet conditioning. Each stage has a student task and a "read the output left to right" note.',
    cells: '72 cells',
    maps: 'Section I of this site',
  },
];

export default function Materials() {
  return (
    <Lab num="M" kicker="Companion files · his own documents" title="Course materials"
      lede="The four documents that go with the deck, exactly as they sit in the course folder. Nothing here was generated for this site: these are your own lab sheet, question bank, cheat sheet and notebooks, served as downloads.">

      <Section title="1 · Student lab sheet" tag="hand out before lab 01">
        <Panel>
          <div className="small" style={{ color: 'var(--text-2)' }}>
            Practical labs 01–03, as a printable sheet. Name, group and date at the top; then, for each lab, the tables a student fills in while running the notebook: noise mean and standard deviation, what happens to signal and noise as t rises, and the guided questions for the img2img and inpainting labs.
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            Its own rule is the one worth enforcing out loud: change ONE variable at a time, and write observations in technical language, not "this image looks better". The Student Task cells in the notebooks are left unexecuted on purpose.
          </div>
          <div className="dl-list" style={{ marginTop: 12 }}>{SHEET.map((f) => <FileRow key={f.href} f={f} />)}</div>
        </Panel>
      </Section>

      <Section title="2 · Interview Q&A bank" tag="50 questions">
        <Panel>
          <div className="small" style={{ color: 'var(--text-2)' }}>
            Fifty questions in four bands: beginner (core intuition and the essential equations), intermediate (training, sampling, conditioning, latent diffusion), advanced (posterior, SNR, parameterisations, DiT, evaluation) and practical debugging (real pipeline failures and engineering decisions). Every question carries a model answer and an interview note.
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            The bank's own study method is worth keeping: answer first without looking, keep definitions short but explain the why, and do not memorise hyperparameters as universal truths.
          </div>
          <div className="dl-list" style={{ marginTop: 12 }}>{QA.map((f) => <FileRow key={f.href} f={f} />)}</div>
        </Panel>
      </Section>

      <Section title="3 · Cheat sheet" tag="core math · training · sampling · SD">
        <Panel>
          <div className="small" style={{ color: 'var(--text-2)' }}>
            The compressed version of the deck: the forward schedule and the closed-form corruption, SNR, the six training steps and why the timestep embedding exists, the three prediction targets, the reverse sampling loop and what scheduler, seed and step count each control, then the Stable Diffusion system map.
          </div>
          <div className="dl-list" style={{ marginTop: 12 }}>{CHEAT.map((f) => <FileRow key={f.href} f={f} />)}</div>
        </Panel>
      </Section>

      <Section title="4 · The three notebooks" tag="labs 01–03">
        <div className="grid g2">
          {NOTEBOOKS.map((n) => (
            <Panel key={n.file.href} title={n.title} tag={n.cells}>
              <div className="small" style={{ color: 'var(--text-2)' }}>{n.covers}</div>
              <div className="small muted" style={{ marginTop: 8 }}>On this site: {n.maps}.</div>
              <div className="dl-list" style={{ marginTop: 12 }}><FileRow f={n.file} /></div>
            </Panel>
          ))}
        </div>
        <Note kind="honest">
          Lab 02 exists in two versions in your folder, Arabic and English. Both are here unchanged. The English one is the larger file because it carries more stored output.
        </Note>
      </Section>

      <Section title="5 · How these line up with the course pages" tag="mapping">
        <Panel>
          <div className="scroll-x">
            <table>
              <thead><tr><th>Material</th><th>Used with</th><th>What it does in the room</th></tr></thead>
              <tbody>
                <tr><td>Lab sheet</td><td>Labs 01–03</td><td className="small muted">Filled in during the practicals; collected at the end as the written record.</td></tr>
                <tr><td>Notebook 01</td><td><Link to="/learn/forward">C</Link> and <Link to="/learn/training">D</Link></td><td className="small muted">The maths of the forward process and one real trained denoiser.</td></tr>
                <tr><td>Notebook 02</td><td>F and G</td><td className="small muted">A real pipeline, then controlled experiments on seed, steps, guidance and scheduler.</td></tr>
                <tr><td>Notebook 03</td><td>I</td><td className="small muted">Control: img2img, masks, inpainting, ControlNet.</td></tr>
                <tr><td>Q&A bank</td><td>End of course</td><td className="small muted">Interview preparation, and a second pass over the whole deck.</td></tr>
                <tr><td>Cheat sheet</td><td>Any time</td><td className="small muted">One page to keep next to the keyboard.</td></tr>
              </tbody>
            </table>
          </div>
        </Panel>
      </Section>

      <Arabic>
        <b>مواد الكورس:</b> ورقة الطالب العملية، وبنك أسئلة المقابلات، والملخص المختصر، والثلاث نوتبوكس — كلها كما هي في مجلد الكورس،
        ومتاحة هنا للتحميل مباشرة.
      </Arabic>

      <Pager prev={{ to: '/learn/architecture', label: 'E · Architecture' }} next={{ to: '/', label: 'Back to the roadmap' }} />
    </Lab>
  );
}
