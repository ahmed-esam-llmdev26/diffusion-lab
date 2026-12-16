import React, { useEffect, useMemo, useState } from 'react';
import { Note, Seg, Slider, Stat } from './ui';
import { TensorCanvas } from './ImagePicker';
import {
  CLASS_NAMES,
  NULL_CODE,
  cfg,
  condEps,
  distToProto,
  ensureCondToy,
  oneHot,
  type CondToy,
} from '../lib/cond';
import { N } from '../lib/nn';
import { meanAbsDiff } from '../lib/sampling';
import { centroid, img2img, makeMask, sobelEdges } from '../lib/apps';
import { fmt } from '../lib/img';

const BEATS = [
  { id: 'img2img', title: 'Image-to-image, one image at a time' },
  { id: 'strength', title: 'Strength: how much of the original survives' },
  { id: 'inpaint', title: 'Inpainting: change only what you select' },
  { id: 'control', title: 'What text cannot pin down' },
  { id: 'adapt', title: 'Teaching the model something new' },
];

export default function AppsStepper() {
  const [toy, setToy] = useState<CondToy | null>(null);
  const [progress, setProgress] = useState(0);
  const [beat, setBeat] = useState(0);
  const [pick, setPick] = useState(0);
  const [cls, setCls] = useState(0);
  const [s, setS] = useState(0.6);
  const [maskKind, setMaskKind] = useState('block');
  const [open, setOpen] = useState(false);

  useEffect(() => {
    let alive = true;
    ensureCondToy((p) => alive && setProgress(p)).then((x) => alive && setToy(x));
    return () => {
      alive = false;
    };
  }, []);

  const R = useMemo(() => {
    if (!toy) return null;
    const x0 = toy.data.imgs[pick % toy.data.imgs.length];
    const proto = toy.data.protos[cls];
    const main = img2img(toy, x0, { cls, s, w: 7, seed: 42 });
    const sweep = [0.2, 0.5, 0.8].map((sv) => ({ s: sv, run: img2img(toy, x0, { cls, s: sv, w: 7, seed: 42 }) }));
    const mask = makeMask(maskKind);
    const inp = img2img(toy, x0, { cls, s: Math.max(0.25, s), w: 7, seed: 42, mask });
    const insideN = mask ? mask.reduce((a, b) => a + b, 0) : 0;
    const outsideN = mask ? N - insideN : 0;
    const inside = mask ? x0.reduce((acc, v, i) => acc + (mask[i] ? Math.abs(v - inp.out[i]) : 0), 0) / Math.max(1, insideN) : NaN;
    const outside = mask ? x0.reduce((acc, v, i) => acc + (mask[i] ? 0 : Math.abs(v - inp.out[i])), 0) / Math.max(1, outsideN) : NaN;
    const edges = sobelEdges(x0);
    const cents = [42, 123, 999].map((sd) => centroid(img2img(toy, x0, { cls, s: 1, w: 7, seed: sd }).out));
    const cx = cents.map((c) => c.x);
    const cy = cents.map((c) => c.y);
    const spread = Math.max(Math.max(...cx) - Math.min(...cx), Math.max(...cy) - Math.min(...cy));
    return { x0, proto, main, sweep, mask, inp, inside, outside, edges, cents, spread, insideN };
  }, [toy, pick, cls, s, maskKind]);

  if (!toy || !R) {
    return (
      <div className="stepper">
        <div className="small muted" style={{ padding: 18 }}>
          Training in your browser — {Math.round(progress * 100)}%. The same class-conditional denoiser as sections G and I, trained here on 360 synthetic
          16×16 patches.
        </div>
      </div>
    );
  }

  const next = () => setBeat((b) => Math.min(BEATS.length - 1, b + 1));
  const prev = () => setBeat((b) => Math.max(0, b - 1));
  const dist = (x: Float64Array) => distToProto(x, R.proto);

  const img = (data: ArrayLike<number>, caption: string, scale = 5) => (
    <div className="stp-img" style={{ width: 132 }}>
      <TensorCanvas data={data as number[]} w={16} h={16} scale={scale} />
      <div className="stp-cap">{caption}</div>
    </div>
  );

  const maskView = R.mask ? Float64Array.from(R.x0, (v, i) => ((R.mask as Uint8Array)[i] ? 1 : v * 0.35)) : R.x0;

  const lora = (d: number, r: number) => ({ d, r, dw: r * 2 * d, full: d * d });

  const body = () => {
    switch (BEATS[beat].id) {
      case 'img2img': {
        return (
          <>
            <div className="stp-controls" style={{ borderTop: 0, paddingTop: 0, marginTop: 0, display: 'flex', gap: 18, flexWrap: 'wrap' }}>
              <div className="stp-ctl" style={{ flex: 1, minWidth: 240 }}>
                <span className="stp-lbl">strength s — {s.toFixed(2)}</span>
                <Slider label="strength" value={s} min={0} max={1} step={0.05} onChange={(v) => setS(Number(v))} format={(v) => Number(v).toFixed(2)} />
              </div>
              <div className="stp-ctl">
                <span className="stp-lbl">patch</span>
                <Seg value={pick} onChange={(v) => setPick(Number(v))} options={[0, 1, 2, 3].map((i) => ({ v: i, l: ['disc', 'bar', 'texture', 'ring'][i] }))} />
              </div>
            </div>
            <div className="stp-row">
              {img(R.x0, 'input image x₀ (what you start from)')}
              {img(R.main.start, `noised to t = ${R.main.tStart} (level s = ${s.toFixed(2)})`)}
              {img(R.main.out, 'denoised with the class prompt')}
              {img(R.proto, `class prototype (${CLASS_NAMES[cls]})`)}
            </div>
            <div className="stp-nums" style={{ marginTop: 12 }}>
              <Stat label="start timestep" value={String(R.main.tStart)} hint={`of ${toy.sched.T} training levels`} />
              <Stat label="network calls" value={String(R.main.nfe)} hint="two per step (conditional + empty)" tone="c" />
              <Stat label="difference from the input" value={fmt(meanAbsDiff(R.main.out, R.x0), 3)} hint="mean absolute, per pixel" tone="a" />
              <Stat label="distance to the class" value={fmt(dist(R.main.out), 3)} hint="measured, not the slide's promise" tone="g" />
            </div>
            <p className="stp-say">
              Slide 101 in one instrument: the input image is noised up to level {R.main.tStart} (s = {s.toFixed(2)}), then the same guided loop you built in
              sections F and G runs from there to zero. Nothing else changes. Push the slider and watch the two numbers on the right move in opposite
              directions: the more noise you start from, the further the result travels from the input.
            </p>
            <Note kind="honest">
              This toy is pixel-space, so the VAE encoder step of slide 101 is the identity here: the "latent" is the 16×16 patch itself. The noise level,
              the guided denoising and the strength trade-off are the real mechanics; the compression step is not.
            </Note>
          </>
        );
      }
      case 'strength': {
        return (
          <>
            <div className="stp-row">
              {R.sweep.map(({ s: sv, run }) => (
                <div key={sv} style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                  {img(run.out, `s = ${sv.toFixed(2)} · t = ${run.tStart} · from input ${fmt(meanAbsDiff(run.out, R.x0), 3)}`)}
                </div>
              ))}
              {img(R.x0, 'the input, for comparison')}
            </div>
            <div className="ssp-scroll" style={{ marginTop: 14 }}>
              <table className="ssp-tbl">
                <thead>
                  <tr>
                    <th>strength</th>
                    <th>start t</th>
                    <th>noisy start vs input</th>
                    <th>result vs input</th>
                    <th>distance to class prototype</th>
                    <th>network calls</th>
                    <th>measured loop</th>
                  </tr>
                </thead>
                <tbody>
                  {R.sweep.map(({ s: sv, run }) => (
                    <tr key={sv}>
                      <td className="num">{sv.toFixed(2)}</td>
                      <td className="num">{run.tStart}</td>
                      <td className="num">{fmt(meanAbsDiff(run.start, R.x0), 3)}</td>
                      <td className="num">{fmt(meanAbsDiff(run.out, R.x0), 3)}</td>
                      <td className="num">{fmt(dist(run.out), 3)}</td>
                      <td className="num">{run.nfe}</td>
                      <td className="num">{fmt(run.ms, 1)} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="stp-say">
              One variable, three values, everything else pinned at seed 42 and guidance 7. The third column does what slide 102 predicts: the noisy start
              moves away from the input as strength rises, from {fmt(meanAbsDiff(R.sweep[0].run.start, R.x0), 3)} at s = {R.sweep[0].s.toFixed(2)} to{' '}
              {fmt(meanAbsDiff(R.sweep[2].run.start, R.x0), 3)} at s = {R.sweep[2].s.toFixed(2)}, and the loop costs more network calls. The fourth column
              shows what does <em>not</em> happen on this model: the result ends up roughly the same distance from the input at every strength.
            </p>
            <p className="stp-say">
              That is a fact about this toy, and it is worth naming. Its denoiser was trained to turn noise into one clean class prototype and never saw an
              image it was asked to preserve, so it overwrites the input's own detail whatever level you start from. A real img2img model keeps that detail
              because the VAE latent still carries it at low strength, which is why slide 102's slider trades structure for freedom there. The lesson for your
              report: when a knob does nothing on your model, measure the input side, find out why, and write that down instead of quoting the slide.
            </p>
            <Note kind="honest">
              The strength-to-timestep mapping here is the standard one: t = round(s × (T − 1)), so s = 0 starts at t = 0 and s = 1 starts from pure noise.
              What this toy cannot show is structure preservation, for the reason above. Strength is still the knob to tune by eye on a real pipeline, with the
              numbers measured on your own images.
            </Note>
          </>
        );
      }
      case 'inpaint': {
        return (
          <>
            <div className="stp-controls" style={{ borderTop: 0, paddingTop: 0, marginTop: 0, display: 'flex', gap: 18, flexWrap: 'wrap' }}>
              <div className="stp-ctl">
                <span className="stp-lbl">mask</span>
                <Seg value={maskKind} onChange={(v) => setMaskKind(String(v))} options={[{ v: 'block', l: 'centre block' }, { v: 'bar', l: 'bar' }, { v: 'none', l: 'no mask' }]} />
              </div>
              <div className="stp-ctl" style={{ flex: 1, minWidth: 220 }}>
                <span className="stp-lbl">strength inside the mask — {Math.max(0.25, s).toFixed(2)}</span>
                <Slider label="strength" value={s} min={0.25} max={1} step={0.05} onChange={(v) => setS(Number(v))} format={(v) => Number(v).toFixed(2)} />
              </div>
            </div>
            <div className="stp-row">
              {img(R.x0, 'original image')}
              {img(maskView, 'mask: white = regenerate, dark = keep')}
              {img(R.inp.out, 'result: only the white region was denoised')}
            </div>
            <div className="stp-nums" style={{ marginTop: 12 }}>
              <Stat label="error inside the mask" value={fmt(R.inside, 3)} hint="how much it changed" tone="a" />
              <Stat label="error outside the mask" value={fmt(R.outside, 6)} hint="pinned to the original every step" tone="g" />
              <Stat label="masked pixels" value={R.mask ? `${R.insideN} of ${N}` : 'none'} hint="the only pixels that can move" />
            </div>
            <p className="stp-say">
              Slide 103 is one extra line inside the loop: after each scheduler step, the pixels outside the mask are overwritten with the noised original, so
              the known region never drifts. The error outside comes out at {fmt(R.outside, 6)} because it is the same values, not because it was measured to
              be close. Turn the mask off and both numbers become the whole image.
            </p>
            <Note kind="honest">
              Mask conventions differ between implementations, as slide 103 says: here white means editable. A real inpainting model also conditions on the
              mask itself (an extra input channel); this toy only pins pixels, which is the classic blended-latent approach, not the full model.
            </Note>
          </>
        );
      }
      case 'control': {
        return (
          <>
            <div className="stp-row">
              {img(R.x0, 'input patch')}
              {img(R.edges, 'Sobel edge magnitude, a real structure signal')}
              {R.cents.map((c, i) => img(img2img(toy, R.x0, { cls, s: 1, w: 7, seed: [42, 123, 999][i] }).out, `seed ${[42, 123, 999][i]} · centroid (${fmt(c.x, 1)}, ${fmt(c.y, 1)})`))}
            </div>
            <div className="stp-nums" style={{ marginTop: 12 }}>
              <Stat label="centroid spread across seeds" value={`${fmt(R.spread, 1)} px`} hint="same prompt, three seeds" tone="a" />
              <Stat label="bright pixels per sample" value={R.cents.map((c) => c.n).join(' / ')} hint="roughly constant mass" />
              <Stat label="control signals in slide 104" value="pose · canny · depth" hint="each an extra conditioning input" tone="c" />
            </div>
            <p className="stp-say">
              Three samples from the same class, same prompt, three seeds: the object lands in different places, {fmt(R.spread, 1)} pixels apart at the
              centre. Text and a class code say what to draw; they do not say where to put it. That is the gap slide 104 fills: a pose map, an edge map or a
              depth map enters the denoiser as an extra conditioning signal, so layout is pinned while the prompt controls appearance.
            </p>
            <Note kind="honest">
              This page has no ControlNet weights, so nothing here generates from a control map. What is real in the panel: the edge map is computed from the
              patch with a Sobel operator, and the centroid spread is measured from three real samples. The rest of slide 104 stays a diagram.
            </Note>
          </>
        );
      }
      case 'adapt': {
        const rows = [lora(320, 4), lora(320, 16), lora(1280, 8), lora(1280, 32)];
        return (
          <>
            <div className="ssp-scroll">
              <table className="ssp-tbl">
                <thead>
                  <tr>
                    <th>weight matrix</th>
                    <th>rank r</th>
                    <th>ΔW = BA parameters</th>
                    <th>full matrix</th>
                    <th>share of the full update</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((m) => (
                    <tr key={`${m.d}-${m.r}`}>
                      <td className="num">{m.d} × {m.d}</td>
                      <td className="num">{m.r}</td>
                      <td className="num">{m.dw.toLocaleString()}</td>
                      <td className="num">{m.full.toLocaleString()}</td>
                      <td className="num">{((100 * m.dw) / m.full).toFixed(1)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="stp-say">
              Slide 105's LoRA panel, with the arithmetic done: ΔW = BA has r(d_in + d_out) parameters instead of d_in · d_out. At rank 4 on a 320 × 320
              matrix that is {lora(320, 4).dw.toLocaleString()} numbers against {lora(320, 4).full.toLocaleString()}, or{' '}
              {((100 * lora(320, 4).dw) / lora(320, 4).full).toFixed(1)}% of a full update. That ratio, not a training trick, is why LoRA is the default
              answer to a lightweight style change.
            </p>
            <div className="stp-two">
              <div><span className="stp-k">new domain, big behaviour change</span><span>full fine-tuning</span></div>
              <div><span className="stp-k">new style or domain, small compute</span><span>LoRA</span></div>
              <div><span className="stp-k">one new word or concept</span><span>textual inversion</span></div>
              <div><span className="stp-k">one specific subject from 3–10 photos</span><span>DreamBooth-style fine-tuning</span></div>
            </div>
            <Note kind="honest">
              Parameter counts are arithmetic on the matrix sizes shown, which are typical U-Net widths; they are not read from a trained LoRA file. Nothing on
              this page trains an adapter.
            </Note>
          </>
        );
      }
    }
  };

  const summary = `${CLASS_NAMES[cls]} · s ${s.toFixed(2)} · mask ${maskKind}`;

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
          {BEATS.map((b, i) => (
            <button key={b.id} className={i === beat ? 'on' : ''} onClick={() => setBeat(i)} title={b.title}>{i + 1}</button>
          ))}
        </div>
        <button className="stp-summary" onClick={() => setOpen((o) => !o)}>
          <span className="stp-sum-line mono">{summary}</span>
          <span className="stp-sum-toggle">{open ? 'hide' : 'controls'}</span>
        </button>
      </div>

      <div className="stp-controls" data-open={open ? '1' : '0'}>
        <div className="stp-ctl">
          <span className="stp-lbl">prompt (class)</span>
          <Seg value={cls} onChange={(v) => setCls(Number(v))} options={CLASS_NAMES.map((n, i) => ({ v: i, l: n }))} />
        </div>
        <div className="stp-ctl">
          <span className="stp-lbl">model</span>
          <span className="mono small muted">toy MLP · loss {fmt(toy.loss, 4)}</span>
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
}
