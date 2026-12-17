import React, { useEffect, useMemo, useState } from 'react';
import { Link, NavLink, Route, Routes, useLocation, useNavigate } from 'react-router-dom';
import { AppProvider, useApp } from './components/ui';
import { GROUPS, MODULES } from './content/modules';
import Home from './pages/Home';
import Foundations from './labs/Foundations';
import NoiseSection from './labs/NoiseSection';
import ForwardSection from './labs/ForwardSection';
import TrainingSection from './labs/TrainingSection';
import ArchitectureSection from './labs/ArchitectureSection';
import SamplingSection from './labs/SamplingSection';
import ConditioningSection from './labs/ConditioningSection';
import LatentSection from './labs/LatentSection';
import CodeSection from './labs/CodeSection';
import AppsSection from './labs/AppsSection';
import EvalSection from './labs/EvalSection';
import Tensors from './labs/Tensors';
import GaussianNoise from './labs/GaussianNoise';
import ForwardDiffusion from './labs/ForwardDiffusion';
import NoiseSchedules from './labs/NoiseSchedules';
import MarkovChain from './labs/MarkovChain';
import Training from './labs/Training';
import ReverseDiffusion from './labs/ReverseDiffusion';
import AdvancedMath from './labs/AdvancedMath';
import Unet from './labs/Unet';
import TimestepEmbeddings from './labs/TimestepEmbeddings';
import Samplers from './labs/Samplers';
import CrossAttention from './labs/CrossAttention';
import LatentSpace from './labs/LatentSpace';
import CFG from './labs/CFG';
import StableDiffusion from './labs/StableDiffusion';
import Applications from './labs/Applications';
import ModernModels from './labs/ModernModels';
import Challenges from './labs/Challenges';
import Materials from './pages/Materials';
import References from './pages/References';
import Equations from './pages/Equations';
import NotFound from './pages/NotFound';

const ROUTES: Record<string, { title: string; el: React.ReactNode }> = {
  '/': { title: 'Home & Learning Roadmap', el: <Home /> },
  '/learn/foundations': { title: 'A · Foundations', el: <Foundations /> },
  '/learn/noise': { title: 'B · Noise & representation', el: <NoiseSection /> },
  '/learn/forward': { title: 'C · Forward process & schedules', el: <ForwardSection /> },
  '/learn/training': { title: 'D · Posterior & training', el: <TrainingSection /> },
  '/learn/architecture': { title: 'E · Architecture', el: <ArchitectureSection /> },
  '/learn/sampling': { title: 'F · Sampling', el: <SamplingSection /> },
  '/learn/conditioning': { title: 'G · Conditioning & CFG', el: <ConditioningSection /> },
  '/learn/latent': { title: 'H · Latent diffusion', el: <LatentSection /> },
  '/learn/code': { title: 'I · Code & practice', el: <CodeSection /> },
  '/learn/apps': { title: 'J · Applications', el: <AppsSection /> },
  '/learn/eval': { title: 'K · Evaluation & debugging', el: <EvalSection /> },
  '/labs/tensors': { title: 'Image & Tensor Explorer', el: <Tensors /> },
  '/labs/gaussian-noise': { title: 'Gaussian Noise Lab', el: <GaussianNoise /> },
  '/labs/forward-diffusion': { title: 'Forward Diffusion Playground', el: <ForwardDiffusion /> },
  '/labs/noise-schedules': { title: 'Noise Schedule Explorer', el: <NoiseSchedules /> },
  '/labs/markov-chain': { title: 'Markov Chain & Closed Form', el: <MarkovChain /> },
  '/labs/training': { title: 'Noise Prediction & Training', el: <Training /> },
  '/labs/reverse-diffusion': { title: 'Reverse Diffusion Microscope', el: <ReverseDiffusion /> },
  '/labs/advanced-math': { title: 'Advanced Mathematics Explorer', el: <AdvancedMath /> },
  '/labs/unet': { title: 'Denoiser Architecture Explorer', el: <Unet /> },
  '/labs/timestep-embeddings': { title: 'Timestep Embedding Explorer', el: <TimestepEmbeddings /> },
  '/labs/samplers': { title: 'Sampling & Scheduler Battle', el: <Samplers /> },
  '/labs/cross-attention': { title: 'Text Encoder & Cross-Attention', el: <CrossAttention /> },
  '/labs/cfg': { title: 'Classifier-Free Guidance Explorer', el: <CFG /> },
  '/labs/latent-space': { title: 'Latent Space & the VAE', el: <LatentSpace /> },
  '/labs/stable-diffusion': { title: 'Stable Diffusion Pipeline', el: <StableDiffusion /> },
  '/labs/applications': { title: 'Diffusion Applications Studio', el: <Applications /> },
  '/labs/modern-models': { title: 'Modern Diffusion Architectures', el: <ModernModels /> },
  '/equations': { title: 'Equation Library', el: <Equations /> },
  '/labs/challenges': { title: 'Challenges & Quizzes', el: <Challenges /> },
  '/materials': { title: 'M · Course materials', el: <Materials /> },
  '/references': { title: 'References & Glossary', el: <References /> },
};

function Search({ onClose }: { onClose: () => void }) {
  const [q, setQ] = useState('');
  const nav = useNavigate();
  const results = useMemo(() => {
    const s = q.trim().toLowerCase();
    if (!s) return MODULES.slice(0, 6);
    return MODULES.filter((m) => (m.title + ' ' + m.blurb + ' ' + m.tags.join(' ')).toLowerCase().includes(s)).slice(0, 8);
  }, [q]);
  return (
    <div style={{ position: 'fixed', inset: 0, background: 'rgba(4,6,10,.66)', backdropFilter: 'blur(3px)', zIndex: 90, display: 'flex', alignItems: 'flex-start', justifyContent: 'center', paddingTop: '12vh' }} onClick={onClose}>
      <div className="panel" style={{ width: 'min(560px,92vw)' }} onClick={(e) => e.stopPropagation()}>
        <input autoFocus type="text" placeholder="Search modules, e.g. guidance, schedule, VAE…" value={q} onChange={(e) => setQ(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && results[0]) { nav(results[0].route); onClose(); }
            if (e.key === 'Escape') onClose();
          }} />
        <div className="col" style={{ gap: 4, marginTop: 10 }}>
          {results.map((m) => (
            <button key={m.id} className="btn ghost" style={{ justifyContent: 'flex-start', textAlign: 'left' }}
              onClick={() => { nav(m.route); onClose(); }}>
              <span className="mono muted" style={{ fontSize: 11 }}>{m.num}</span> {m.title}
            </button>
          ))}
          {results.length === 0 && <div className="small muted">No module matches “{q}”.</div>}
        </div>
      </div>
    </div>
  );
}

function Shell({ children }: { children: React.ReactNode }) {
  const { prefs, set, resetAll } = useApp();
  const loc = useLocation();
  const [open, setOpen] = useState(false);
  const [search, setSearch] = useState(false);
  const title = ROUTES[loc.pathname]?.title ?? 'Not found';

  useEffect(() => { setOpen(false); window.scrollTo(0, 0); }, [loc.pathname]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); setSearch((s) => !s); }
      if (e.key === 'Escape') setSearch(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  return (
    <div className={`app${prefs.mode === 'instructor' ? ' wide' : ''}`}>
      <aside className={`sidebar${open ? ' open' : ''}`}>
        <Link to="/" className="brand">
          <span className="brand-mark" />
          <span>
            <div className="brand-name">Diffusion Lab</div>
            <div className="brand-tag">Understand · Visualize · Experiment</div>
          </span>
        </Link>
        {GROUPS.map((g) => (
          <div key={g}>
            <div className="navgroup">{g}</div>
            {MODULES.filter((m) => m.group === g).map((m) => (
              <NavLink key={m.id} to={m.route} end={m.route === '/'} className={({ isActive }) => `navlink${isActive ? ' active' : ''}`}>
                <span className="num">{m.num}</span>
                <span>{m.short}</span>
                {prefs.visited.includes(m.route) && <span className="done" />}
              </NavLink>
            ))}
          </div>
        ))}
        <div className="navgroup">Settings</div>
        <button className="navlink" onClick={() => set({ mode: prefs.mode === 'student' ? 'instructor' : 'student' })}>
          <span className="num">◨</span><span>{prefs.mode === 'student' ? 'Instructor mode' : 'Student mode'}</span>
        </button>
        <button className="navlink" onClick={() => set({ lang: prefs.lang === 'ar' ? 'en' : 'ar' })}>
          <span className="num">ع</span><span>{prefs.lang === 'ar' ? 'Hide Arabic notes' : 'Show Arabic notes'}</span>
        </button>
        <button className="navlink" onClick={() => set({ theme: prefs.theme === 'dark' ? 'light' : 'dark' })}>
          <span className="num">◐</span><span>{prefs.theme === 'dark' ? 'Light theme' : 'Dark theme'}</span>
        </button>
        <button className="navlink" onClick={() => resetAll()}>
          <span className="num">↺</span><span>Reset all progress</span>
        </button>
        <div style={{ padding: '14px 10px 0', fontSize: 11, color: 'var(--muted)' }}>
          Everything runs in your browser. Progress and experiment settings stay in local storage.
        </div>
      </aside>

      <div className="main">
        <header className="topbar">
          <button className="btn sm menubtn" onClick={() => setOpen(!open)}>☰</button>
          <div className="crumbs">
            <Link to="/">Diffusion Lab</Link>
            <span>/</span>
            <b>{title}</b>
          </div>
          <span className="spacer" />
          <button className="btn sm" onClick={() => setSearch(true)} title="Search (⌘K)">⌕<span className="hide-sm">&nbsp;Search</span></button>
          <div className="seg mode-seg" title="Learning mode">
            <button className={prefs.mode === 'student' ? 'on' : ''} onClick={() => set({ mode: 'student' })}>Student</button>
            <button className={prefs.mode === 'instructor' ? 'on' : ''} onClick={() => set({ mode: 'instructor' })}>Instructor</button>
          </div>
          <button className={`btn sm${prefs.lang === 'ar' ? ' on' : ''}`} onClick={() => set({ lang: prefs.lang === 'ar' ? 'en' : 'ar' })} title="Arabic explanations">AR</button>
          <button className="btn sm" onClick={() => set({ theme: prefs.theme === 'dark' ? 'light' : 'dark' })} title="Theme">{prefs.theme === 'dark' ? 'Light' : 'Dark'}</button>
        </header>
        <main className="content">{children}</main>
      </div>
      {search && <Search onClose={() => setSearch(false)} />}
    </div>
  );
}

function Tracker({ children }: { children: React.ReactNode }) {
  const loc = useLocation();
  const { prefs, set } = useApp();
  useEffect(() => {
    if (loc.pathname !== '/' && !prefs.visited.includes(loc.pathname)) {
      set({ visited: [...prefs.visited, loc.pathname] });
    }
  }, [loc.pathname]);
  return <>{children}</>;
}

export default function App() {
  return (
    <AppProvider>
      <Tracker>
        <Shell>
          <Routes>
            {Object.entries(ROUTES).map(([path, r]) => (
              <Route key={path} path={path} element={r.el} />
            ))}
            <Route path="*" element={<NotFound />} />
          </Routes>
        </Shell>
      </Tracker>
    </AppProvider>
  );
}
