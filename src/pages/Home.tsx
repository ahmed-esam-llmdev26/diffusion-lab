import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { Arabic, Note, Panel, useApp } from '../components/ui';
import { GROUPS, MODULES, PATHS } from '../content/modules';
import { makeSchedule, forwardSample } from '../lib/ddpm';
import { RNG } from '../lib/rng';
import { drawGray, exampleImage, resizeGray } from '../lib/img';

const S = makeSchedule('cosine', { T: 1000 });

function HeroCanvas() {
  const ref = useRef<HTMLCanvasElement>(null);
  const [t, setT] = useState(0);
  const [playing, setPlaying] = useState(true);
  const x0 = useMemo(() => exampleImage('face', 32), []);
  const eps = useMemo(() => new RNG(11).normal(32 * 32), []);

  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    let dir = 1;
    let cur = t;
    const tick = () => {
      cur += dir * 6;
      if (cur >= 999) { cur = 999; dir = -1; }
      if (cur <= 0) { cur = 0; dir = 1; }
      setT(Math.round(cur));
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [playing]);

  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const xt = forwardSample(x0, eps, Math.min(999, t), S);
    drawGray(c, xt, 32, 32, 'gray', 6);
  }, [t, x0, eps]);

  return (
    <div style={{ display: 'grid', gap: 10 }}>
      <div className="canvas-wrap" style={{ borderRadius: 14 }}>
        <canvas ref={ref} width={192} height={192} />
      </div>
      <div className="row" style={{ justifyContent: 'space-between' }}>
        <span className="small mono muted">t = {t} / 999</span>
        <button className="btn sm" onClick={() => setPlaying(!playing)}>{playing ? '❚❚ Pause' : '▶ Play'}</button>
      </div>
      <input type="range" min={0} max={999} value={t} onChange={(e) => { setPlaying(false); setT(parseInt(e.target.value)); }} />
      <div className="small muted">Real forward process x<sub>t</sub> = √ᾱ<sub>t</sub>x₀ + √(1−ᾱ<sub>t</sub>)ε on a procedurally drawn image. No model is involved here.</div>
    </div>
  );
}

export default function Home() {
  const { prefs } = useApp();
  const last = [...prefs.visited].reverse().find((r) => r !== '/');
  const lastMeta = MODULES.find((m) => m.route === last);
  const quizCount = Object.keys(prefs.quizzes).length;

  return (
    <div>
      <div className="hero">
        <div className="grid hero-grid" style={{ alignItems: 'center', gap: 26 }}>
          <div>
            <div className="row" style={{ marginBottom: 6 }}>
              <span className="tag v">Interactive laboratory</span>
              <span className="tag">21 modules</span>
            </div>
            <h1>Understand diffusion models by changing the numbers yourself.</h1>
            <p>
              Every equation on this site is evaluated, not illustrated. Move a slider and the tensors,
              histograms and equations move with it. Train a real denoiser in the browser, run four
              samplers against it, and walk the Stable Diffusion graph node by node.
            </p>
            <div className="row" style={{ marginTop: 14 }}>
              <Link className="btn primary" to={last ?? '/labs/tensors'}>{last ? 'Continue where you left off' : 'Start with the tensor lab'} →</Link>
              <Link className="btn" to="/labs/training">Train a denoiser</Link>
            </div>
            <div className="small muted" style={{ marginTop: 12 }}>
              English interface with optional Arabic explanations · Instructor and student modes · Progress saved locally
            </div>
          </div>
          <HeroCanvas />
        </div>
      </div>

      <Arabic>
        <b>عن المعمل ده:</b> كل معادلة هنا محسوبة فعليًا في المتصفح — مفيش صور جاهزة ولا أرقام مكتوبة باليد.
        حرّك أي متغيّر وشوف التينسورز والرسوم بتتغير معاه. تقدر تدرّب شبكة صغيرة للتنقية (denoiser) جوه المتصفح،
        وتجرّب أربع طرق توليد (samplers) على نفس الشبكة، وتمشي على خط أنابيب Stable Diffusion خطوة بخطوة.
        الصفحات كلها إنجليزي، والشرح العربي بيظهر تحت كل قسم لما تشغّل زر AR.
      </Arabic>

      <div className="grid g4" style={{ marginTop: 18 }}>
        <div className="panel tight"><div className="small muted">Modules completed</div><div className="mono" style={{ fontSize: 20, color: 'var(--violet)' }}>{prefs.visited.filter((v) => v !== '/').length} / 20</div></div>
        <div className="panel tight"><div className="small muted">Quizzes submitted</div><div className="mono" style={{ fontSize: 20, color: 'var(--cyan)' }}>{quizCount}</div></div>
        <div className="panel tight"><div className="small muted">Saved modules</div><div className="mono" style={{ fontSize: 20, color: 'var(--green)' }}>{prefs.bookmarks.length}</div></div>
        <div className="panel tight"><div className="small muted">Execution mode</div><div className="mono" style={{ fontSize: 20, color: 'var(--amber)' }}>A · in-browser</div></div>
      </div>

      <section style={{ marginTop: 30 }}>
        <div className="row" style={{ marginBottom: 12 }}>
          <h2>Learning paths</h2>
          <span className="tag">pick one</span>
        </div>
        <div className="grid g3">
          {PATHS.map((p) => (
            <div className="panel" key={p.name}>
              <h3>{p.name}</h3>
              <p className="small muted" style={{ minHeight: 34 }}>{p.desc}</p>
              <div className="col" style={{ gap: 5, marginTop: 6 }}>
                {p.ids.map((id) => {
                  const m = MODULES.find((x) => x.id === id)!;
                  return (
                    <Link key={id} to={m.route} className="row" style={{ justifyContent: 'space-between', fontSize: 12.5, color: 'var(--text-2)' }}>
                      <span><span className="mono muted" style={{ fontSize: 10.5, marginRight: 6 }}>{m.num}</span>{m.title}</span>
                      {prefs.visited.includes(m.route) && <span style={{ color: 'var(--green)' }}>✓</span>}
                    </Link>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      </section>

      <section style={{ marginTop: 30 }}>
        <div className="row" style={{ marginBottom: 12 }}>
          <h2>Full roadmap</h2>
          <span className="tag">21 modules</span>
        </div>
        {GROUPS.map((g) => (
          <div key={g} style={{ marginBottom: 18 }}>
            <div className="navgroup" style={{ paddingLeft: 0 }}>{g}</div>
            <div className="roadmap">
              {MODULES.filter((m) => m.group === g).map((m) => (
                <Link key={m.id} to={m.route} className="rm-item">
                  <span className="dot">{m.num}</span>
                  <span>
                    <div className="t">{m.title}</div>
                    <div className="d">{m.blurb}</div>
                  </span>
                  <span className="row" style={{ gap: 10 }}>
                    <span className="level" title={`Level ${m.level}`}>
                      {[1, 2, 3].map((i) => <i key={i} className={i <= m.level ? 'on' : ''} />)}
                    </span>
                    {prefs.visited.includes(m.route) && <span style={{ color: 'var(--green)', fontSize: 12 }}>✓</span>}
                  </span>
                </Link>
              ))}
            </div>
          </div>
        ))}
      </section>

      <section style={{ marginTop: 24 }}>
        <div className="grid g2">
          <Panel title="How to read this lab" tag="honesty first">
            <div className="step"><span className="n">A</span><span><b>Mathematical simulation.</b> Real arithmetic in your browser — every lab is built on this and needs no GPU or backend.</span></div>
            <div className="step"><span className="n">B</span><span><b>Verified precomputed results.</b> Used only where a real model run is required, and always labelled with its configuration.</span></div>
            <div className="step"><span className="n">C</span><span><b>Connected model backend.</b> Not available in this deployment. Nothing on this site pretends to be a GPU model output.</span></div>
            <Note kind="honest">Where a demonstration is a toy (a 16×16 MLP denoiser rather than a U-Net trained on faces), the page says so next to the numbers.</Note>
          </Panel>
          <Panel title="Built on primary sources" tag="references">
            <p className="small">
              The mathematics follows the original papers: DDPM (Ho et al. 2020), improved DDPM (Nichol &amp; Dhariwal 2021),
              DDIM (Song et al. 2020), Latent Diffusion (Rombach et al. 2021), classifier-free guidance (Ho &amp; Salimans 2022),
              DiT (Peebles &amp; Xie 2022), flow matching (Lipman et al. 2022) and rectified flow (Liu et al. 2022).
              Links are listed, and checked, on the references page.
            </p>
            <Link className="btn sm" to="/references">Open references &amp; glossary →</Link>
          </Panel>
        </div>
      </section>

      <div className="foot">
        <span>Diffusion Lab · built for teaching</span>
        <span>All computation client-side</span>
        <span>Progress stored locally only</span>
      </div>
    </div>
  );
}
