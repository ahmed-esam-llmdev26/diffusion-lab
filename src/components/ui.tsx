import React, { createContext, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { loadPrefs, savePrefs, resetPrefs, type Prefs } from '../lib/progress';

interface Ctx {
  prefs: Prefs;
  set: (p: Partial<Prefs>) => void;
  saveQuiz: (id: string, correct: number, total: number) => void;
  resetAll: () => void;
}
const AppCtx = createContext<Ctx | null>(null);

export function AppProvider({ children }: { children: React.ReactNode }) {
  const [prefs, setPrefs] = useState<Prefs>(() => loadPrefs());
  const set = (p: Partial<Prefs>) => setPrefs((old) => {
    const next = { ...old, ...p };
    savePrefs(next);
    return next;
  });
  const value = useMemo<Ctx>(() => ({
    prefs,
    set,
    saveQuiz: (id, correct, total) => setPrefs((old) => {
      const prev = old.quizzes[id];
      const next = {
        ...old,
        quizzes: { ...old.quizzes, [id]: { correct: Math.max(correct, prev?.correct ?? 0), total, done: true } },
      };
      savePrefs(next);
      return next;
    }),
    resetAll: () => {
      resetPrefs();
      setPrefs(loadPrefs());
    },
  }), [prefs]);
  useEffect(() => {
    document.documentElement.dataset.theme = prefs.theme;
    document.documentElement.dir = 'ltr';
    document.documentElement.lang = 'en';
    document.documentElement.dataset.lang = prefs.lang;
  }, [prefs.theme, prefs.lang]);
  useEffect(() => {
    document.documentElement.dataset.mode = prefs.mode;
  }, [prefs.mode]);
  return <AppCtx.Provider value={value}>{children}</AppCtx.Provider>;
}

export function useApp(): Ctx {
  const c = useContext(AppCtx);
  if (!c) throw new Error('AppProvider missing');
  return c;
}

export function Lab({ num, title, kicker, lede, children }: { num?: string; title: string; kicker?: string; lede?: React.ReactNode; children: React.ReactNode }) {
  return (
    <div>
      <header style={{ marginBottom: 20 }}>
        {(kicker || num) && <div className="row" style={{ marginBottom: 8 }}>
          {num && <span className="tag v">{num}</span>}
          {kicker && <span className="tag">{kicker}</span>}
        </div>}
        <h1>{title}</h1>
        {lede && <p style={{ marginTop: 10, color: 'var(--text-2)', maxWidth: '72ch', fontSize: 15.5 }}>{lede}</p>}
      </header>
      {children}
    </div>
  );
}

export function Section({ title, tag, children, note }: { title: string; tag?: string; children: React.ReactNode; note?: React.ReactNode }) {
  return (
    <section style={{ marginTop: 26 }}>
      <div className="row" style={{ marginBottom: 10 }}>
        <h2>{title}</h2>
        {tag && <span className="tag c">{tag}</span>}
      </div>
      {note && <div className="small muted" style={{ marginBottom: 10, maxWidth: '80ch' }}>{note}</div>}
      {children}
    </section>
  );
}

export function Panel({ title, tag, children, right, tight }: { title?: string; tag?: string; children: React.ReactNode; right?: React.ReactNode; tight?: boolean }) {
  return (
    <div className={`panel${tight ? ' tight' : ''}`}>
      {(title || right) && (
        <div className="row" style={{ marginBottom: 10 }}>
          {title && <h3 style={{ margin: 0 }}>{title}</h3>}
          {tag && <span className="tag">{tag}</span>}
          <span className="spacer" />
          {right}
        </div>
      )}
      {children}
    </div>
  );
}

export function Note({ kind = 'info', children }: { kind?: 'info' | 'warn' | 'honest'; children: React.ReactNode }) {
  return <div className={`note${kind === 'warn' ? ' warn' : kind === 'honest' ? ' honest' : ''}`}>{children}</div>;
}

export function Slider({ label, value, min, max, step = 1, onChange, format, unit }: {
  label: React.ReactNode; value: number; min: number; max: number; step?: number;
  onChange: (v: number) => void; format?: (v: number) => string; unit?: string;
}) {
  return (
    <div className="field">
      <div className="row" style={{ justifyContent: 'space-between' }}>
        <span>{label}</span>
        <span className="mono" style={{ color: 'var(--text)' }}>{format ? format(value) : value}{unit}</span>
      </div>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(parseFloat(e.target.value))} />
    </div>
  );
}

export function Seg<T extends string | number>({ options, value, onChange, label }: { options: { v: T; l: string }[]; value: T; onChange: (v: T) => void; label?: string }) {
  return (
    <div className="field">
      {label && <span>{label}</span>}
      <div className="seg">
        {options.map((o) => (
          <button key={String(o.v)} className={value === o.v ? 'on' : ''} onClick={() => onChange(o.v)}>{o.l}</button>
        ))}
      </div>
    </div>
  );
}

export function Stat({ label, value, hint, tone }: { label: string; value: React.ReactNode; hint?: string; tone?: 'v' | 'c' | 'g' | 'a' }) {
  const color = tone === 'c' ? 'var(--cyan)' : tone === 'g' ? 'var(--green)' : tone === 'a' ? 'var(--amber)' : 'var(--violet)';
  return (
    <div className="panel tight">
      <div className="small muted" style={{ fontSize: 11.5, letterSpacing: '.04em', textTransform: 'uppercase' }}>{label}</div>
      <div className="mono" style={{ fontSize: 17, marginTop: 3, color }}>{value}</div>
      {hint && <div className="small muted" style={{ fontSize: 11.5, marginTop: 2 }}>{hint}</div>}
    </div>
  );
}

export function CodeBlock({ code, lang = 'python' }: { code: string; lang?: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="code">
      <span className="lang">{lang}</span>
      <button className="copy" onClick={async () => {
        try {
          await navigator.clipboard.writeText(code);
          setCopied(true);
          setTimeout(() => setCopied(false), 1400);
        } catch { setCopied(false); }
      }}>{copied ? 'copied' : 'copy'}</button>
      <pre><code>{code}</code></pre>
    </div>
  );
}

export function Arabic({ children }: { children: React.ReactNode }) {
  const { prefs } = useApp();
  if (prefs.lang !== 'ar') return null;
  return (
    <div dir="rtl" lang="ar" className="note" style={{ borderColor: 'var(--cyan)', background: 'var(--cyan-soft)', marginTop: 12, fontSize: 14, lineHeight: 1.85 }}>
      {children}
    </div>
  );
}

export function Toggle({ on, onClick, children }: { on?: boolean; onClick: () => void; children: React.ReactNode }) {
  return <button className={`btn sm${on ? ' on' : ''}`} onClick={onClick}>{children}</button>;
}

export function PlayControls({ playing, onPlay, onPause, onStep, onReset, extra }: {
  playing: boolean; onPlay: () => void; onPause: () => void; onStep: () => void; onReset: () => void; extra?: React.ReactNode;
}) {
  return (
    <div className="row">
      {playing
        ? <button className="btn sm" onClick={onPause}>❚❚ Pause</button>
        : <button className="btn sm primary" onClick={onPlay}>▶ Play</button>}
      <button className="btn sm" onClick={onStep}>⏭ Step</button>
      <button className="btn sm" onClick={onReset}>↺ Reset</button>
      {extra}
    </div>
  );
}

export function useAnimationLoop(active: boolean, cb: () => boolean | void, fps = 20) {
  const ref = useRef(cb);
  ref.current = cb;
  useEffect(() => {
    if (!active) return;
    let raf = 0;
    let last = 0;
    const tick = (t: number) => {
      if (t - last > 1000 / fps) {
        last = t;
        const keep = ref.current();
        if (keep === false) return;
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [active, fps]);
}

export function useLocalState<T>(key: string, initial: T): [T, (v: T) => void] {
  const [v, setV] = useState<T>(() => {
    try {
      const raw = localStorage.getItem('dl-exp/' + key);
      return raw ? (JSON.parse(raw) as T) : initial;
    } catch {
      return initial;
    }
  });
  const set = (nv: T) => {
    setV(nv);
    try { localStorage.setItem('dl-exp/' + key, JSON.stringify(nv)); } catch { /* ignore */ }
  };
  return [v, set];
}

export function Pager({ prev, next }: { prev?: { to: string; label: string }; next?: { to: string; label: string } }) {
  return (
    <div className="pager">
      {prev ? <Link className="btn ghost" to={prev.to}>← {prev.label}</Link> : <span />}
      {next ? <Link className="btn" to={next.to}>{next.label} →</Link> : <span />}
    </div>
  );
}

export function Done({ id }: { id: string }) {
  const { prefs, set } = useApp();
  const on = prefs.bookmarks.includes(id);
  return (
    <button className={`btn sm${on ? ' on' : ''}`} onClick={() => set({ bookmarks: on ? prefs.bookmarks.filter((b) => b !== id) : [...prefs.bookmarks, id] })}>
      {on ? '★ Saved' : '☆ Save'}
    </button>
  );
}
