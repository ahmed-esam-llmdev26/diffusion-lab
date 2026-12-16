import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Arabic, Lab, Note, Panel, Pager, Section, Seg, Slider, Stat } from '../components/ui';
import { TensorCanvas } from '../components/ImagePicker';
import { LineChart } from '../components/Plot';
import { Equation } from '../components/Eq';
import { CodeBlock } from '../components/ui';
import { createModel, evaluate, makeDataset, paramCount, predict, trainSteps, N, PATCH, type ToyModel } from '../lib/nn';
import { makeSchedule, forwardSample, predictX0 } from '../lib/ddpm';
import { RNG } from '../lib/rng';
import { fmt } from '../lib/img';

const SCHED = makeSchedule('cosine', { T: 200 });
const ALL = makeDataset(360, 3);
const TRAIN = ALL.slice(0, 320);
const VAL = ALL.slice(320);

export default function Training() {
  const [model, setModel] = useState<ToyModel>(() => createModel(128, 7));
  const [lr, setLr] = useState(0.003);
  const [batch, setBatch] = useState(12);
  const [hid, setHid] = useState(128);
  const [target, setTarget] = useState<'eps' | 'x0' | 'v'>('eps');
  const [running, setRunning] = useState(false);
  const [valLoss, setValLoss] = useState<number | null>(null);
  const [, force] = useState(0);
  const [sampleSeed, setSampleSeed] = useState(12);
  const [sampleT, setSampleT] = useState(90);
  const stopRef = useRef(false);

  const params = paramCount(model);
  const history = model.lossHistory;

  const runChunk = (steps = 10) => {
    trainSteps(model, { steps, batch, lr, seed: 7, schedule: SCHED, dataset: TRAIN, target });
    force((x) => x + 1);
  };

  useEffect(() => {
    if (!running) return;
    stopRef.current = false;
    let cancelled = false;
    const tick = () => {
      if (cancelled || stopRef.current) return;
      trainSteps(model, { steps: 6, batch, lr, seed: 7, schedule: SCHED, dataset: TRAIN, target });
      setValLoss(evaluate(model, VAL, SCHED));
      force((x) => x + 1);
      if (model.trainedSteps < 4000) requestAnimationFrame(tick);
      else setRunning(false);
    };
    const id = requestAnimationFrame(tick);
    return () => { cancelled = true; cancelAnimationFrame(id); };
  }, [running, lr, batch, target, model]);

  const reinit = (h = hid) => {
    setRunning(false);
    setModel(createModel(h, 7));
    setValLoss(null);
  };

  // a single held-out example, fixed by seed, for the prediction views
  const example = useMemo(() => {
    const rng = new RNG(sampleSeed);
    const x0 = VAL[rng.randint(VAL.length)];
    const noise = new Float64Array(N);
    for (let i = 0; i < N; i++) noise[i] = rng.gauss();
    const xt = forwardSample(x0, noise, sampleT, SCHED);
    const pred = predict(model, xt, sampleT, SCHED.T);
    const mse = noise.reduce((s, e, i) => s + (e - pred[i]) ** 2, 0) / N;
    const err = Array.from(noise, (e, i) => Math.min(1, Math.abs(e - pred[i]) / 2.5));
    const x0hat = target === 'eps' ? predictX0(xt, pred, sampleT, SCHED) : pred;
    const view = (a: ArrayLike<number>) => Array.from(a, (v) => Math.min(1, Math.max(0, v)));
    return { x0, noise, xt, pred, mse, err, x0hat, view };
  }, [model, sampleSeed, sampleT, target]);

  const weightSample = useMemo(() => Array.from(model.W1.slice(0, 60), (w) => w.toFixed(3)), [model]);

  return (
    <Lab num="07" kicker="Training" title="Noise Prediction & DDPM Training"
      lede="Train a real denoiser here, in this tab, and watch it learn. The network is tiny and the data is synthetic — but the loss, the gradients and the predictions are genuine, not a scripted animation.">

      <div className="grid g2">
        <Panel title="The training objective" tag="L_simple">
          <Equation tex="L_{\text{simple}} = \mathbb{E}_{t,\,x_0,\,\varepsilon}\left[\left\|\varepsilon - \varepsilon_\theta(x_t, t)\right\|^2\right]" vars={[
            { sym: 't', name: 'timestep', desc: 'Sampled uniformly from 1…T for every training example.', value: String(sampleT) },
            { sym: 'ε', name: 'true noise', desc: 'The exact noise tensor that was used to build x_t — this is the regression target.', value: 'N(0,I)' },
            { sym: 'ε_θ', name: 'network output', desc: 'The model predicts the noise that was added, given the noisy image and the timestep.', value: fmt(example.mse, 4) + ' MSE' },
          ]} />
          <div className="step"><span className="n">1</span><span>Sample a clean patch x₀ from the dataset.</span></div>
          <div className="step"><span className="n">2</span><span>Sample t uniformly and ε ~ N(0, I).</span></div>
          <div className="step"><span className="n">3</span><span>Build x_t = √ᾱ_t x₀ + √(1−ᾱ_t) ε in closed form.</span></div>
          <div className="step"><span className="n">4</span><span>Predict ε̂ = ε_θ(x_t, t), take the MSE, backprop, Adam step.</span></div>
          <div className="small muted" style={{ marginTop: 8 }}>
            Implementation: 16×16 grayscale patches, MLP with {params.toLocaleString()} parameters and a sinusoidal timestep embedding,
            Adam with β₁=0.9, β₂=0.999. Forward and backward passes are written out by hand in TypeScript.
          </div>
        </Panel>

        <Panel title="Training controls" tag="real optimisation">
          <div className="grid g2">
            <Slider label="learning rate" min={0.0005} max={0.01} step={0.0005} value={lr} onChange={setLr} format={(v) => v.toFixed(4)} />
            <Slider label="batch size" min={4} max={32} step={4} value={batch} onChange={setBatch} />
            <Slider label="hidden width" min={32} max={256} step={32} value={hid} onChange={(v) => { setHid(v); reinit(v); }} />
            <Seg label="prediction target" value={target} onChange={setTarget} options={[{ v: 'eps', l: 'ε' }, { v: 'x0', l: 'x₀' }, { v: 'v', l: 'v' }]} />
          </div>
          <div className="row" style={{ marginTop: 12 }}>
            {running
              ? <button className="btn sm" onClick={() => setRunning(false)}>❚❚ Stop</button>
              : <button className="btn sm primary" onClick={() => setRunning(true)}>▶ Train</button>}
            <button className="btn sm" onClick={() => runChunk(10)} disabled={running}>+10 steps</button>
            <button className="btn sm" onClick={() => runChunk(100)} disabled={running}>+100 steps</button>
            <button className="btn sm" onClick={() => reinit()}>↺ Reset weights</button>
          </div>
          <div className="grid g3" style={{ marginTop: 12 }}>
            <Stat label="trained steps" value={model.trainedSteps.toLocaleString()} />
            <Stat label="train loss (batch)" value={fmt(history.at(-1)?.loss ?? NaN, 4)} tone="a" />
            <Stat label="val loss (measured)" value={valLoss === null ? '—' : fmt(valLoss, 4)} tone="c" />
          </div>
          <Note kind="warn">
            Learning rate 0.01 on this network will usually diverge — the loss will jump instead of falling. That is a real failure mode, not a bug.
          </Note>
        </Panel>
      </div>

      <Section title="Loss curve" tag="every point measured">
        <Panel>
          {history.length > 1 ? (
            <LineChart
              series={[{ name: 'training loss (batch MSE)', color: 'var(--violet)', points: history.map((h) => [h.step, h.loss] as [number, number]) }]}
              xLabel="optimiser step" yLabel="MSE" height={240} yLog={false}
            />
          ) : (
            <div className="small muted">Press Train (or +10 steps) to record the first points. Each point is the mean squared error of the batch that produced it.</div>
          )}
        </Panel>
      </Section>

      <Section title="What the model actually predicts" tag="held-out patch">
        <div className="grid" style={{ gridTemplateColumns: 'repeat(auto-fit,minmax(120px,1fr))' }}>
          <Panel title="x₀" tight><TensorCanvas data={example.view(example.x0)} w={PATCH} h={PATCH} scale={7} /></Panel>
          <Panel title="ε (true)" tight><TensorCanvas data={example.view(example.noise.map((v) => 0.5 + v / 6))} w={PATCH} h={PATCH} scale={7} /></Panel>
          <Panel title={`x_t at t=${sampleT}`} tight><TensorCanvas data={example.view(example.xt)} w={PATCH} h={PATCH} scale={7} /></Panel>
          <Panel title="ε̂ (predicted)" tight><TensorCanvas data={example.view(Array.from(example.pred, (v) => 0.5 + v / 6))} w={PATCH} h={PATCH} scale={7} /></Panel>
          <Panel title="|ε − ε̂| error" tight><TensorCanvas data={example.err} w={PATCH} h={PATCH} scale={7} /></Panel>
        </div>
        <div className="row" style={{ marginTop: 10 }}>
          <Slider label="example timestep t" min={1} max={199} value={sampleT} onChange={setSampleT} />
          <button className="btn sm" onClick={() => setSampleSeed(sampleSeed + 1)}>Another example</button>
        </div>
        <div className="small muted">MSE on this single example: <span className="mono" style={{ color: 'var(--cyan)' }}>{fmt(example.mse, 4)}</span>. Before training this number is around 1.0 (predicting zero noise is as good as guessing); after training it should fall well below that on the shapes it was trained on.</div>
      </Section>

      <Section title="Prediction targets: ε, x₀ and v" tag="same model, different label">
        <div className="grid g3">
          <Panel title="ε-prediction" tag="DDPM">
            <Equation tex="\varepsilon_\theta(x_t,t) \approx \varepsilon" />
            <div className="small muted">The original DDPM objective. The reverse mean is then a linear function of ε̂.</div>
          </Panel>
          <Panel title="x₀-prediction" tag="equivalent up to scaling">
            <Equation tex="\hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\,\varepsilon}{\sqrt{\bar\alpha_t}}" />
            <div className="small muted">Better behaved at large t where ε-prediction's error is amplified by 1/√ᾱ.</div>
          </Panel>
          <Panel title="v-prediction" tag="progressive distillation">
            <Equation tex="v = \sqrt{\bar\alpha_t}\,\varepsilon - \sqrt{1-\bar\alpha_t}\,x_0" />
            <div className="small muted">Used by Stable Diffusion 2.x and Imagen video; balances both ends of the schedule.</div>
          </Panel>
        </div>
        <Note kind="honest">
          Switching the target above retrains from the current weights. It does not magically convert one predictor into another:
          each is a different regression problem with its own loss scale, so compare losses only within the same target.
        </Note>
      </Section>

      <Section title="Code anatomy" tag="what runs here">
        <div className="grid g2">
          <Panel title="The training loop" tag="TypeScript, this page">
            <CodeBlock lang="ts" code={`for (let step = 0; step < steps; step++) {
  for (let b = 0; b < batch; b++) {
    const x0 = dataset[randint(dataset.length)];
    const t = randint(T);
    const eps = gaussian(N);            // true noise
    const xt = sqrtAlphaBar[t] * x0 + sqrtOneMinusAlphaBar[t] * eps;
    const pred = forward(model, [...xt, sinusoidal(t)]);
    loss += (pred - eps)^2 / N;        // L_simple
    backward(model, dLoss);            // hand-written chain rule
  }
  adamUpdate(model, lr);               // β1=0.9, β2=0.999
}`} />
          </Panel>
          <Panel title="The same thing in PyTorch" tag="reference">
            <CodeBlock lang="python" code={`# x0: (B, 1, 16, 16) clean patches, model: predicts noise
t = torch.randint(0, T, (B,), device=device)
eps = torch.randn_like(x0)
ab = alphas_bar[t].view(B, 1, 1, 1)
xt = ab.sqrt() * x0 + (1 - ab).sqrt() * eps

pred = model(xt, t)                    # (B, 1, 16, 16)
loss = F.mse_loss(pred, eps)           # L_simple
opt.zero_grad(); loss.backward(); opt.step()`} />
          </Panel>
        </div>
      </Section>

      <Section title="Inside the network" tag="parameters">
        <Panel>
          <div className="mono small scroll-x" style={{ whiteSpace: 'nowrap' }}>
            W₁[0, 0:12] = [{weightSample.slice(0, 12).join(', ')}]
          </div>
          <div className="small muted" style={{ marginTop: 6 }}>
            First 12 of {params.toLocaleString()} live parameters (W₁ is {model.hid}×{model.din}, W₂ is {model.dout}×{model.hid}).
            They change as you train — that is the whole of "learning" here.
          </div>
        </Panel>
      </Section>

      <Arabic>
        <b>التدريب:</b> بناخد صورة نظيفة x₀، وضوضاء حقيقية ε، ونقطة زمنية t، وبنكوّن x_t بالصيغة المقفولة.
        الشبكة بتتعلّم تتوقع ε من x_t و t، والخسارة MSE بين اللي توقعته والضوضاء الحقيقية.
        الشبكة هنا صغيرة (16×16 رمادي، MLP) وبياناتها أشكال صناعية — الهدف تعليمي، لكن التدريب حقيقي:
        جرّب lr = 0.01 وشوف الخسارة بتنفجر.
      </Arabic>

      <Pager prev={{ to: '/labs/markov-chain', label: '06 · Markov Chain' }} next={{ to: '/labs/reverse-diffusion', label: '08 · Reverse Diffusion' }} />
    </Lab>
  );
}
