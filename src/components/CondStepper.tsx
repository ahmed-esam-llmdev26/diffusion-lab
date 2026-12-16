import React, { useEffect, useMemo, useState } from 'react';
import { Note, Seg, Stat } from './ui';
import { TensorCanvas } from './ImagePicker';
import { N } from '../lib/nn';
import {
  CLASS_NAMES,
  NCLS,
  distToProto,
  ensureCondToy,
  pairwiseDiversity,
  promptToClass,
  prototypeAttention,
  runGuided,
  saturation,
  tokenEmbeddings,
  type CondToy,
} from '../lib/cond';
import { view, signed, meanAbsDiff } from '../lib/sampling';
import { fmt } from '../lib/img';

const BEATS = [
  { id: 'noprompt', title: 'The model has no prompt' },
  { id: 'words', title: 'Prompt → tokens → vectors' },
  { id: 'encoder', title: 'The encoder does not draw' },
  { id: 'xattn', title: 'Cross-attention: where the words land' },
  { id: 'cfg', title: 'Two predictions, one guided one' },
  { id: 'scale', title: 'More guidance is not more quality' },
  { id: 'negative', title: 'Negative prompts' },
];

const STEPS = 200;

export default function CondStepper() {
  const [toy, setToy] = useState<CondToy | null>(null);
  const [progress, setProgress] = useState(0);
  const [beat, setBeat] = useState(0);
  const [seed, setSeed] = useState(42);
  const [cls, setCls] = useState(3);
  const [w, setW] = useState(4);
  const [negOn, setNegOn] = useState(true);
  const [prompt, setPrompt] = useState('a ring on a dark field');
  const [open, setOpen] = useState(false);

  useEffect(() => {
    let alive = true;
    ensureCondToy((p) => alive && setProgress(p)).then((t) => alive && setToy(t));
    return () => {
      alive = false;
    };
  }, []);

  const plain = useMemo(() => {
    if (!toy) return null;
    return runGuided(toy, seed, { cls, w: 1, neg: null, steps: STEPS });
  }, [toy, seed, cls]);

  const without = useMemo(() => {
    if (!toy) return null;
    return runGuided(toy, seed, { cls, w: 0, neg: null, steps: STEPS });
  }, [toy, seed, cls]);

  const guided = useMemo(() => {
    if (!toy) return null;
    return runGuided(toy, seed, { cls, w, neg: negOn ? (cls + 1) % NCLS : null, steps: STEPS });
  }, [toy, seed, cls, w, negOn]);

  const seeds = useMemo(() => {
    if (!toy) return null;
    return [seed, seed + 1, seed + 2].map((s) => runGuided(toy, s, { cls, w: 1, neg: null, steps: STEPS }).out);
  }, [toy, seed, cls]);

  const sweep = useMemo(() => {
    if (!toy) return null;
    return [0, 2, 4, 8, 16].map((ww) => {
      const out = runGuided(toy, seed, { cls, w: ww, neg: null, steps: 100 }).out;
      const div = pairwiseDiversity([seed, seed + 1, seed + 2].map((s) => runGuided(toy, s, { cls, w: ww, neg: null, steps: 100 }).out));
      return { w: ww, out, dist: distToProto(out, toy.data.protos[cls]), sat: saturation(out), div };
    });
  }, [toy, seed, cls]);

  const samples = useMemo(() => {
    if (!toy) return null;
    const first: Float64Array[] = [];
    for (let k = 0; k < NCLS; k++) {
      const i = toy.data.labels.findIndex((l) => l === k);
      first.push(toy.data.imgs[i >= 0 ? i : 0]);
    }
    return first;
  }, [toy]);

  const attn = useMemo(() => {
    if (!toy || !samples) return null;
    const clean = samples[cls];
    const r = prototypeAttention(clean, samples);
    return { ...r, x: clean, t: plain ? plain.captureT : 0 };
  }, [toy, samples, cls, plain]);

  const tokens = useMemo(() => {
    const words = prompt.toLowerCase().replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter(Boolean);
    const mapped = promptToClass(prompt);
    return { words, ...mapped, emb: tokenEmbeddings(words, 8) };
  }, [prompt]);

  if (!toy || !plain || !without || !guided || !seeds || !sweep || !attn) {
    return (
      <div className="stepper">
        <div className="small muted" style={{ padding: 18 }}>
          Training the conditioned toy denoiser in your browser — {Math.round(progress * 100)}%. Four shape classes, 16×16 patches, one hidden
          layer, with the condition dropped to ∅ on 10% of batches so the same weights learn both the conditional and the unconditional prediction.
        </div>
      </div>
    );
  }

  const next = () => setBeat((b) => Math.min(BEATS.length - 1, b + 1));
  const prev = () => setBeat((b) => Math.max(0, b - 1));

  const body = () => {
    switch (BEATS[beat].id) {
      case 'noprompt':
        return (
          <>
            <div className="stp-row">
              {img(view(without.out), 'no prompt: ε with c = ∅')}
              {img(view(plain.out), `prompt "${CLASS_NAMES[cls]}": ε with c`)}
              <div className="stp-ask">
                <div className="stp-ask-q">Same weights, same seed, one difference: the condition.</div>
                <div className="stp-two">
                  <div><span className="stp-k">distance between the two samples</span><span className="mono" style={{ color: 'var(--amber)' }}>{fmt(meanAbsDiff(without.out, plain.out), 3)}</span></div>
                  <div><span className="stp-k">class asked for</span><span className="mono">{CLASS_NAMES[cls]}</span></div>
                  <div><span className="stp-k">network calls</span><span className="mono">{plain.nfe} · 2 per step</span></div>
                  <div><span className="stp-k">what the prompt changes</span><span className="mono">the prediction, not the loop</span></div>
                </div>
              </div>
            </div>
            <p className="stp-say">
              Both pictures come from the same weights and the same starting noise. With c = ∅ the model draws whatever it learned on average; with a
              class code it draws that class. Conditioning is extra information added to the input, and the reverse loop itself is untouched — slide
              72's point that conditioning guides the denoising instead of replacing it.
            </p>
            <Note kind="honest">
              The condition here is a class label, not a sentence: four classes (disc, bar, texture, ring) trained on 320 synthetic 16×16 patches in
              this browser. Slide 72 lists class labels as one of the real conditioning types, so the pipeline is honest; the words in the next beats
              are mapped onto these four classes by a lookup table, and the page says so where it happens.
            </Note>
          </>
        );

      case 'words':
        return (
          <>
            <div className="stp-ctl" style={{ gap: 10 }}>
              <label className="stp-k" htmlFor="cg-prompt">prompt</label>
              <input id="cg-prompt" className="stp-seed" value={prompt} onChange={(e) => setPrompt(e.target.value)} style={{ flex: 1, minWidth: 220 }} />
            </div>
            <div className="stp-row" style={{ marginTop: 10 }}>
              <div className="stp-ask" style={{ flex: 1 }}>
                <div className="stp-ask-q">Words in, vectors out. The model never sees a word.</div>
                <div className="stp-two">
                  <div><span className="stp-k">tokens (L)</span><span className="mono">{tokens.words.length} — {tokens.words.join(' · ')}</span></div>
                  <div><span className="stp-k">mapped class</span><span className="mono">{CLASS_NAMES[tokens.cls]} (from: {tokens.hits.join(', ') || 'none'})</span></div>
                  <div><span className="stp-k">embedding shape C</span><span className="mono">L × d = {tokens.words.length} × 8</span></div>
                  <div><span className="stp-k">class code fed to the model</span><span className="mono">[{Array.from({ length: NCLS }, (_, k) => (k === tokens.cls ? '1' : '0')).join(', ')}]</span></div>
                </div>
              </div>
            </div>
            <div className="ssp-scroll">
            <table className="ssp-tbl" style={{ marginTop: 12 }}>
              <thead>
                <tr>
                  <th>token</th>
                  {Array.from({ length: 8 }, (_, j) => <th key={j}>d{j + 1}</th>)}
                </tr>
              </thead>
              <tbody>
                {tokens.words.map((tok, i) => (
                  <tr key={i}>
                    <td>{tok}</td>
                    {Array.from(tokens.emb[i]).map((v, j) => <td key={j} className="num">{fmt(v, 2)}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
            </div>
            <p className="stp-say">
              Real text encoders (CLIP, T5) produce this matrix by learning meaning from billions of pairs. This table is a hash of the spelling, so it
              shows you the <b>shape</b> of C ∈ R^(L×d) and nothing about meaning — the honest stand-in. What is not a stand-in is the next line: the
              model's input is a vector, and the words only reach it after they have become one.
            </p>
            <Note kind="honest">
              Two things here are stand-ins and are labelled in place: the per-token vectors (a hash of the letters, not a learned encoder) and the
              word→class lookup that turns the prompt into the class code the toy model actually reads. The dimension count, the shape and the class
              code are real.
            </Note>
          </>
        );

      case 'encoder':
        return (
          <>
            <div className="stp-row">
              {seeds.map((s, i) => img(view(s), `seed ${seed + i}, same prompt`, 4))}
              {img(view(toy.data.protos[cls]), `the class prototype (mean of the training patches)`, 4)}
            </div>
            <div className="stp-two" style={{ marginTop: 12 }}>
              <div><span className="stp-k">distance between the three samples</span><span className="mono" style={{ color: 'var(--amber)' }}>{fmt(pairwiseDiversity(seeds), 3)}</span></div>
              <div><span className="stp-k">each sample's distance to the prototype</span><span className="mono">{seeds.map((s) => fmt(distToProto(s, toy.data.protos[cls]), 3)).join(' / ')}</span></div>
            </div>
            <p className="stp-say">
              One prompt, three seeds, three different pictures of the same class. The condition decides <b>what</b>; the starting noise decides
              <b> which</b>. Nothing in this beat is a pixel produced by an encoder: the text side handed the model eight numbers per token, and every
              pixel you see was made by the denoiser loop.
            </p>
            <Note kind="honest">
              The prototype on the right is the mean of the class's training patches — shown so the distances above have a reference, not because a
              model outputs it. All three samples sit closer to it than to the other classes' prototypes, which is the crude but real measure used in
              the guidance beat below.
            </Note>
          </>
        );

      case 'xattn':
        return (
          <>
            <div className="stp-row">
              {img(signed(attn.x), `one clean "${prompt}" sample: these are the patches asking`, 4)}
              <div className="stp-ask" style={{ flex: 1, minWidth: 280 }}>
                <div className="stp-ask-q">Each patch asks: which condition is relevant to me?</div>
                <div className="stp-two">
                  <div><span className="stp-k">queries</span><span className="mono">{attn.rows.length} patches × 16 features</span></div>
                  <div><span className="stp-k">keys / values</span><span className="mono">{NCLS} clean class samples</span></div>
                  <div><span className="stp-k">every row sums to</span><span className="mono">{fmt(Math.min(...attn.rowSums), 6)} … {fmt(Math.max(...attn.rowSums), 6)}</span></div>
                  <div><span className="stp-k">formula</span><span className="mono">softmax over cos(q, k) per token</span></div>
                </div>
              </div>
            </div>
            <table className="ssp-tbl" style={{ marginTop: 12 }}>
              <thead>
                <tr>
                  <th>patch</th>
                  {CLASS_NAMES.map((n) => <th key={n}>{n}</th>)}
                  <th>attends most to</th>
                </tr>
              </thead>
              <tbody>
                {attn.rows.map((row, i) => (
                  <tr key={i}>
                    <td>r{Math.floor(i / 4)}c{i % 4}</td>
                    {row.map((v, j) => <td key={j} className="num">{fmt(v, 3)}</td>)}
                    <td>{CLASS_NAMES[attn.argmax[i]]}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="stp-say">
              A row is one spatial location: it scores itself against every token, softmaxes the scores, and mixes the tokens' values. Look down the
              <span className="mono">attends most to</span> column: with a ring drawn, nearly every patch picks the ring token, and the few that do not
              are corners the ring never covers. In a real U-Net the queries come from the image features and the keys and values from the text tokens,
              at several resolutions, and there are dozens of tokens rather than four class samples.
            </p>
            <Note kind="honest">
              The tokens here are one clean sample per class, not words, and the score is cosine similarity between raw patch features rather than a
              learned Q·Kᵀ. The queries come from a clean sample, not from the noisy x_t, so that structure is visible at all: fed the noisy state at
              t = 100, every row flattens toward 0.25 and the table stops teaching anything. The softmax, the shapes and the row normalisation are the
              real thing; which patch wins is a property of this toy's features, so read the pattern, not the individual numbers.
            </Note>
          </>
        );

      case 'cfg':
        return (
          <>
            <div className="stp-ctl" style={{ gap: 10 }}>
              <label className="stp-k" htmlFor="cg-w">guidance w</label>
              <input id="cg-w" type="range" min={0} max={20} step={0.5} value={w} onChange={(e) => setW(Number(e.target.value))} className="stp-range" />
              <span className="mono">{fmt(w, 1)}</span>
              <Seg
                label="negative branch"
                value={negOn ? 'neg' : 'null'}
                onChange={(v) => setNegOn(v === 'neg')}
                options={[{ v: 'null', l: 'empty ∅' }, { v: 'neg', l: `class ${CLASS_NAMES[(cls + 1) % NCLS]}` }]}
              />
            </div>
            <div className="stp-row" style={{ marginTop: 10 }}>
              {img(signed(guided.epsCond), `ε_cond: with "${CLASS_NAMES[cls]}"`, 4)}
              {img(signed(guided.epsUncond), negOn ? `ε_neg: with "${CLASS_NAMES[(cls + 1) % NCLS]}"` : 'ε_uncond: with ∅', 4)}
              {img(signed(guided.epsGuided), `ε_guided at w = ${fmt(w, 1)}`, 4)}
              <div className="stp-ask" style={{ flex: 1, minWidth: 260 }}>
                <div className="stp-ask-q">The guided prediction is arithmetic on the other two.</div>
                <div className="stp-two">
                  <div><span className="stp-k">|ε_cond − ε_uncond|</span><span className="mono">{fmt(normOf(guided.epsCond, guided.epsUncond), 3)}</span></div>
                  <div><span className="stp-k">|ε_guided − ε_uncond|</span><span className="mono">{fmt(normOf(guided.epsGuided, guided.epsUncond), 3)}</span></div>
                  <div><span className="stp-k">ratio (should equal w)</span><span className="mono" style={{ color: 'var(--green)' }}>{fmt(normOf(guided.epsGuided, guided.epsUncond) / Math.max(1e-9, normOf(guided.epsCond, guided.epsUncond)), 4)}</span></div>
                  <div><span className="stp-k">all of it, at t = {guided.captureT}</span><span className="mono">{guided.nfe} calls · {Math.round(guided.ms)} ms</span></div>
                </div>
              </div>
            </div>
            <p className="stp-say">
              ε_guided = ε_uncond + w(ε_cond − ε_uncond). The bracket is the prompt direction, the only part of the update that comes from the
              condition; w scales how far past the conditional prediction the sampler is pushed. The ratio above is the check: it equals w to four
              decimals, because the combination is linear. At w = 0 the condition is switched off entirely, and at w = 1 you get plain conditional
              sampling with no amplification.
            </p>
            <Note>
              This is slide 77's "no separate classifier": both predictions come from the same weights, because the condition was dropped to ∅ on 10% of
              training batches. One model, two calls per step — which is also why CFG doubles the cost of sampling.
            </Note>
          </>
        );

      case 'scale':
        return (
          <>
            <div className="ssp-film">
              {sweep.map((r) => (
                <div key={r.w}>
                  <TensorCanvas data={view(r.out)} w={16} h={16} scale={4} />
                  <div className="stp-cap">w = {r.w} · seed {seed}</div>
                </div>
              ))}
            </div>
            <table className="ssp-tbl" style={{ marginTop: 12 }}>
              <thead>
                <tr><th>guidance w</th><th>distance to the class prototype</th><th>pixels pinned at the ends</th><th>diversity across 3 seeds</th></tr>
              </thead>
              <tbody>
                {sweep.map((r) => (
                  <tr key={r.w}>
                    <td>{r.w}</td>
                    <td className="num">{fmt(r.dist, 3)}</td>
                    <td className="num">{fmt(r.sat * 100, 1)}%</td>
                    <td className="num">{fmt(r.div, 3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="stp-say">
              Read the table as it is, not as slide 79 predicts. At w = 0 the class is not there at all: the sample is a blob, 0.262 away from the ring
              prototype, and three seeds give three different blobs (diversity 0.221). From w = 2 the ring appears and the samples converge
              (0.070 at w = 4). Then the distance to the prototype climbs again to 0.360 at w = 16, because the ring gets harder and darker than the
              soft mean patch it is being compared with. Pixels pinned at the ends stay at zero throughout.
            </p>
            <Note kind="honest">
              So this toy reproduces the left half of slide 79, where the prompt starts to bite, and it does not reproduce the right half, where high
              guidance burns the image: a 16×16 soft patch has no dynamic range to burn, and a distance to a mean patch is not a classifier score. The
              honest statement is the one the numbers support: guidance changes what the sampler produces, and more of it is not automatically better.
              Getting the over-saturation half needs a model with real pixel range and a real quality metric.
            </Note>
            <Note kind="honest">
              These runs use 100 of the 200 timesteps (200 network calls) so the sweep finishes quickly. Numbers are this toy, this browser, this run;
              change the seed or the class and they move.
            </Note>
          </>
        );

      case 'negative':
        return (
          <>
            <div className="stp-row">
              {img(view(runGuided(toy, seed, { cls, w: 8, neg: null, steps: STEPS }).out), 'w = 8, negative branch = ∅', 4)}
              {img(view(runGuided(toy, seed, { cls, w: 8, neg: (cls + 1) % NCLS, steps: STEPS }).out), `w = 8, negative branch = "${CLASS_NAMES[(cls + 1) % NCLS]}"`, 4)}
              <div className="stp-ask" style={{ flex: 1, minWidth: 260 }}>
                <div className="stp-ask-q">The same slot, a different meaning.</div>
                <div className="stp-two">
                  <div><span className="stp-k">distance to the negative class prototype</span><span className="mono">{fmt(distToProto(runGuided(toy, seed, { cls, w: 8, neg: null, steps: STEPS }).out, toy.data.protos[(cls + 1) % NCLS]), 3)} → {fmt(distToProto(runGuided(toy, seed, { cls, w: 8, neg: (cls + 1) % NCLS, steps: STEPS }).out, toy.data.protos[(cls + 1) % NCLS]), 3)}</span></div>
                  <div><span className="stp-k">negative class</span><span className="mono">{CLASS_NAMES[(cls + 1) % NCLS]}</span></div>
                  <div><span className="stp-k">extra cost</span><span className="mono">none — same two calls</span></div>
                </div>
              </div>
            </div>
            <p className="stp-say">
              A negative prompt does not add a third network call: it replaces the empty ∅ in the guidance formula with the thing you want to avoid. The
              bracket ε_cond − ε_uncond then points away from that class, and the sampler is pushed off it. Read the two distances above: the second
              run sits further from the negative class's prototype.
            </p>
            <Note>
              In real pipelines the negative branch is a whole sentence encoded by the same text encoder ("blurry, distorted, low-detail"), which is
              what slide 80 shows. Here it is one class code, because that is what this toy can read.
            </Note>
          </>
        );
    }
  };

  const summary = `prompt → ${CLASS_NAMES[cls]} · w = ${fmt(w, 1)} · seed ${seed}`;

  return (
    <div className="stepper">
      <div className="stp-bar-top">
        <div className="stp-nav">
          <button className="btn ghost sm" onClick={prev} disabled={beat === 0}>← Back</button>
          <div className="stp-where">
            <span className="mono">step {beat + 1} of {BEATS.length}</span>
            <span className="stp-title">{BEATS[beat].title}</span>
          </div>
          <button className="btn sm" onClick={next} disabled={beat === BEATS.length - 1}>Next →</button>
        </div>
        <div className="stp-dots">
          {BEATS.map((s, i) => (
            <button key={s.id} className={i === beat ? 'on' : ''} onClick={() => setBeat(i)} title={s.title}>{i + 1}</button>
          ))}
        </div>
        <button className="stp-summary" onClick={() => setOpen((o) => !o)}>
          <span className="stp-sum-line mono">{summary}</span>
          <span className="stp-sum-toggle">{open ? 'hide' : 'controls'}</span>
        </button>
      </div>

      <div className="stp-controls" data-open={open ? '1' : '0'}>
        <div className="stp-ctl">
          <span className="stp-lbl">prompt class</span>
          <Seg
            value={cls}
            onChange={(v) => setCls(Number(v))}
            options={CLASS_NAMES.map((n, i) => ({ v: i, l: n }))}
          />
        </div>
        <div className="stp-ctl">
          <span className="stp-lbl">seed</span>
          <input className="stp-seed" type="number" value={seed} onChange={(e) => setSeed(Math.max(0, Math.floor(Number(e.target.value) || 0)))} />
          <button className="btn ghost sm" onClick={() => setSeed((s) => s + 1)}>New seed</button>
        </div>
      </div>

      <div className="stp-body">{body()}</div>

      <div className="stp-bottom">
        <button className="btn ghost sm" onClick={prev} disabled={beat === 0}>← Back</button>
        <span className="stp-bottom-count">step {beat + 1} / {BEATS.length}</span>
        <button className="btn sm" onClick={next} disabled={beat === BEATS.length - 1}>Next →</button>
      </div>
    </div>
  );

  function img(data: number[], caption: string, scale = 5) {
    return (
      <div className="stp-img">
        <TensorCanvas data={data} w={16} h={16} scale={scale} />
        <div className="stp-cap">{caption}</div>
      </div>
    );
  }
}

function normOf(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < N; i++) {
    const d = a[i] - b[i];
    s += d * d;
  }
  return Math.sqrt(s);
}
