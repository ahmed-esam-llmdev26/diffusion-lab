import React from 'react';
import { Link } from 'react-router-dom';
import { Arabic, Lab, Note, Panel, Pager, Section } from '../components/ui';
import { Quiz, type Question } from '../components/Quiz';
import CondStepper from '../components/CondStepper';

const CHECK: Question[] = [
  {
    q: 'A diffusion model is trained on images only, with no captions. What can it generate?',
    options: ['Only the images it was trained on', 'Plausible samples of the training distribution, but not a chosen one', 'Nothing — text is required', 'Only class labels it has seen'],
    answer: 1,
    explain: 'That is the unconditional model ε_θ(x_t, t). It samples the distribution; it cannot follow a request. Conditioning adds the c that says which part of the distribution you want.',
  },
  {
    q: 'What does the text encoder hand to the U-Net?',
    options: ['An image of the prompt', 'A sequence of embedding vectors, C ∈ R^(L×d)', 'A single number per word', 'The prompt string itself'],
    answer: 1,
    explain: 'The encoder produces L vectors of dimension d. The denoiser never sees words — only numbers.',
  },
  {
    q: 'In cross-attention inside a U-Net, where do Q, K and V come from?',
    options: ['Q from the text, K and V from the image', 'Q from the image features, K and V from the text tokens', 'All three from the text', 'All three from the image'],
    answer: 1,
    explain: 'Each spatial feature asks a question (Q) and every text token answers it (K, V). That is why the picture follows the words that describe it.',
  },
  {
    q: 'Classifier-free guidance computes two predictions per step. Why is that not a second model?',
    options: ['Because the empty-prompt prediction is cached from training', 'Because the same weights were trained with the condition dropped to ∅ on some batches', 'Because a small classifier supplies the second one', 'Because the second prediction is the previous step\'s output'],
    answer: 1,
    explain: 'Condition dropout during training teaches one network both ε(x_t, t, c) and ε(x_t, t, ∅). No extra classifier, but two forward passes per step.',
  },
  {
    q: 'Raising the guidance scale from 4 to 16 improves prompt adherence. What usually happens to quality?',
    options: ['It improves as well', 'It stays the same', 'It often degrades: over-saturation, flattened detail, less diversity', 'It becomes deterministic'],
    answer: 2,
    explain: 'Higher CFG ≠ higher quality. It pushes further along the prompt direction, which eventually burns the sample; the sweep in the beat above measures both sides.',
  },
];

export default function ConditioningSection() {
  return (
    <Lab
      num="G"
      title="Text conditioning and classifier-free guidance"
      kicker="Slides 71–80"
      lede={<>The model so far has no prompt. This section adds the c: how words become vectors, where those vectors enter the U-Net, and the two-prediction trick that makes a prompt actually stick.</>}
    >
      <Section title="1 · Seven beats through conditioning" tag="slides 71–80 — click Next">
        <CondStepper />
        <div className="small muted" style={{ marginTop: 8 }}>
          No prompt, then a prompt; words to vectors; the encoder does not draw; cross-attention; the guidance formula with its ratio check; a guidance
          sweep with measured saturation and diversity; and a negative prompt.
        </div>
      </Section>

      <Section title="2 · Classifier guidance against classifier-free guidance" tag="slide 77">
        <Panel>
          <table className="ssp-tbl">
            <thead>
              <tr><th></th><th>Classifier guidance (Dhariwal &amp; Nichol, 2021)</th><th>Classifier-free guidance (Ho &amp; Salimans, 2022)</th></tr>
            </thead>
            <tbody>
              <tr><td>Extra model</td><td>A separate classifier trained on noisy images</td><td>None</td></tr>
              <tr><td>What steers</td><td>The gradient ∇ log p(y | x_t, t) of that classifier</td><td>The difference between the conditional and unconditional predictions</td></tr>
              <tr><td>Cost per step</td><td>Denoiser + classifier forward + backward</td><td>Two denoiser forwards</td></tr>
              <tr><td>Training change</td><td>Train the classifier separately</td><td>Drop the condition to ∅ on a fraction of batches</td></tr>
              <tr><td>Where it is used</td><td>Early guided diffusion, some class-conditional models</td><td>Stable Diffusion, Imagen, DALL·E 2, and most text-to-image systems</td></tr>
            </tbody>
          </table>
          <Note>
            The name is the point: guidance without a classifier. One set of weights, called twice, once with the prompt and once with ∅.
          </Note>
        </Panel>
      </Section>

      <Section title="3 · The guidance equation, read term by term" tag="slide 78">
        <Panel>
          <div className="mono" style={{ fontSize: 15, padding: '6px 0' }}>
            ε_guided = ε_uncond + w · ( ε_cond − ε_uncond )
          </div>
          <table className="ssp-tbl">
            <thead>
              <tr><th>w</th><th>what it does</th><th>what you see</th></tr>
            </thead>
            <tbody>
              <tr><td className="num">0</td><td>ε_guided = ε_uncond: the prompt is switched off</td><td>Unconditional sample — the prompt is ignored</td></tr>
              <tr><td className="num">1</td><td>ε_guided = ε_cond: plain conditional sampling</td><td>Follows the prompt, no amplification</td></tr>
              <tr><td className="num">4–8</td><td>Pushed past the conditional prediction, along the prompt direction</td><td>The usual working range</td></tr>
              <tr><td className="num">16+</td><td>Far past it</td><td>Over-saturation, flat regions, samples that look alike</td></tr>
            </tbody>
          </table>
          <Note kind="honest">
            Conventions differ: some libraries write ε_uncond + w(ε_cond − ε_uncond) (w = 0 means off), others scale the conditional term so w = 1 means
            off. Always check which one you are reading before quoting a number. The beat above uses the first convention and the ratio check proves it.
          </Note>
        </Panel>
      </Section>

      <Section title="4 · Where this section stops" tag="what is a stand-in">
        <Panel>
          <div className="grid g3">
            <div>
              <div className="tag">real, computed here</div>
              <div className="small" style={{ color: 'var(--text-2)' }}>
                The conditioned denoiser (trained in your browser with condition dropout), the guidance arithmetic and its ratio check, the softmax
                attention weights, and every distance, saturation and diversity number.
              </div>
            </div>
            <div>
              <div className="tag">stand-in, labelled in place</div>
              <div className="small" style={{ color: 'var(--text-2)' }}>
                The condition is one of four class codes, not a sentence; the word→class mapping is a lookup table; the per-token embedding is a hash of
                the spelling, not CLIP or T5; the attention tokens are class prototypes, not word tokens.
              </div>
            </div>
            <div>
              <div className="tag">not claimed</div>
              <div className="small" style={{ color: 'var(--text-2)' }}>
                No CLIP numbers, no Stable Diffusion samples, no benchmark scores. The toy shows the mechanism at 16×16; the real system is the same
                mechanism at a scale this page cannot run.
              </div>
            </div>
          </div>
          <div style={{ marginTop: 10 }}>
            <Link className="btn sm" to="/labs/cfg">CFG explorer: vector geometry and numerical substitution →</Link>
          </div>
        </Panel>
      </Section>

      <Section title="5 · Checkpoint" tag="slides 77–80 format">
        <Quiz id="section-g" title="Section G checkpoint" questions={CHECK} />
      </Section>

      <Arabic>
        <b>القسم السابع:</b> الموديل قبل كده مكانش عنده برومبت. الشرط c بيتحوّل لأرقام الأول (توكنز ← متجهات)، وبعدين بيتدخل الشبكة عن طريق
        الـcross-attention: كل بقعة في الصورة بتسأل «أنا ليه علاقة بأنهي كلمة؟». والـCFG بيحسب توقعين بنفس الأوزان، واحد بالبرومبت وواحد فاضي،
        والفرق بينهم هو اتجاه البرومبت اللي بنضربه في w. القياس فوق بيوري إن النسبة بتساوي w بالظبط، وإن زيادة w بتزوّد الالتزام بالبرومبت وتقلل
        التنوع في نفس الوقت.
      </Arabic>

      <Pager prev={{ to: '/learn/sampling', label: 'F · Sampling' }} next={{ to: '/labs/cfg', label: 'CFG explorer (deep dive)' }} />
    </Lab>
  );
}
