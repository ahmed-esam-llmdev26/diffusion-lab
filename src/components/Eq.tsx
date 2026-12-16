import React, { useState } from 'react';
import katex from 'katex';

export interface EqVar {
  sym: string;          // symbol shown on the chip, e.g. "ᾱ_t"
  tex?: string;         // optional LaTeX form of the symbol
  name: string;         // human name
  desc: string;         // what it means
  value?: string;       // current numeric value (formatted)
  control?: React.ReactNode; // optional interactive control
}

/** Renders a KaTeX equation with clickable variable chips that expose meaning, value and controls. */
export function Equation({ tex, vars, block = true, caption }: { tex: string; vars?: EqVar[]; block?: boolean; caption?: string }) {
  const [sel, setSel] = useState<number | null>(null);
  const html = katex.renderToString(tex, { displayMode: block, throwOnError: false, output: 'html', strict: false });
  const active = sel !== null ? vars?.[sel] : undefined;
  return (
    <div className="eqwrap">
      <div className="eq" dangerouslySetInnerHTML={{ __html: html }} />
      {caption && <div className="small muted" style={{ marginTop: 2 }}>{caption}</div>}
      {vars && vars.length > 0 && (
        <div className="vars">
          {vars.map((v, i) => (
            <button key={v.sym + i} className={`varchip${sel === i ? ' on' : ''}`} onClick={() => setSel(sel === i ? null : i)}>
              <b dangerouslySetInnerHTML={{ __html: katex.renderToString(v.tex ?? v.sym, { throwOnError: false }) }} />
              <span>{v.value ?? ''}</span>
            </button>
          ))}
        </div>
      )}
      {active && (
        <div className="varpanel">
          <div className="row" style={{ gap: 8, marginBottom: 4 }}>
            <span className="name" dangerouslySetInnerHTML={{ __html: katex.renderToString(active.tex ?? active.sym, { throwOnError: false }) }} />
            <span className="tag v">{active.name}</span>
            {active.value !== undefined && <span className="val">{active.value}</span>}
            <span className="spacer" />
            <button className="btn sm ghost" onClick={() => setSel(null)}>close</button>
          </div>
          <div className="small" style={{ color: 'var(--text-2)' }}>{active.desc}</div>
          {active.control && <div style={{ marginTop: 10, maxWidth: 320 }}>{active.control}</div>}
        </div>
      )}
    </div>
  );
}

export function InlineEq({ tex }: { tex: string }) {
  return <span dangerouslySetInnerHTML={{ __html: katex.renderToString(tex, { throwOnError: false, strict: false }) }} />;
}
