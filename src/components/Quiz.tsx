import React, { useState } from 'react';
import { useApp } from './ui';

export interface Question {
  q: string;
  options: string[];
  answer: number;
  explain: string;
}

export function Quiz({ id, title, questions }: { id: string; title: string; questions: Question[] }) {
  const { saveQuiz } = useApp();
  const [answers, setAnswers] = useState<Record<number, number>>({});
  const [checked, setChecked] = useState<Record<number, boolean>>({});
  const [submitted, setSubmitted] = useState(false);

  const correctCount = questions.reduce((n, q, i) => (checked[i] && answers[i] === q.answer ? n + 1 : n), 0);
  const allChecked = questions.every((_, i) => checked[i]);

  const submit = () => {
    setSubmitted(true);
    saveQuiz(id, correctCount, questions.length);
  };

  return (
    <div className="panel">
      <div className="row" style={{ marginBottom: 12 }}>
        <h3 style={{ margin: 0 }}>{title}</h3>
        <span className="spacer" />
        {submitted && <span className="tag g">{correctCount}/{questions.length} correct</span>}
      </div>
      <div className="col" style={{ gap: 12 }}>
        {questions.map((q, qi) => {
          const picked = answers[qi];
          const isChecked = checked[qi];
          return (
            <div className="q" key={qi}>
              <div style={{ fontWeight: 550, fontSize: 14 }}>{qi + 1}. {q.q}</div>
              {q.options.map((o, oi) => {
                const cls = !isChecked ? (picked === oi ? 'opt sel' : 'opt') : oi === q.answer ? 'opt right' : picked === oi ? 'opt wrong' : 'opt';
                return (
                  <div key={oi} className={cls} onClick={() => !isChecked && setAnswers({ ...answers, [qi]: oi })}>
                    <span className="k">{String.fromCharCode(65 + oi)}</span>
                    <span>{o}</span>
                  </div>
                );
              })}
              <div className="row" style={{ marginTop: 9 }}>
                <button className="btn sm" disabled={picked === undefined || isChecked} onClick={() => setChecked({ ...checked, [qi]: true })}>Check answer</button>
                {isChecked && <span className={picked === q.answer ? 'badge-done' : 'small'} style={{ color: picked === q.answer ? 'var(--green)' : 'var(--red)' }}>
                  {picked === q.answer ? '✓ correct' : '✗ not quite'}
                </span>}
              </div>
              {isChecked && <div className="explain">{q.explain}</div>}
            </div>
          );
        })}
      </div>
      <div className="row" style={{ marginTop: 12 }}>
        <button className="btn primary" disabled={!allChecked || submitted} onClick={submit}>Submit results</button>
        {submitted && <span className="small muted">Saved locally. {correctCount === questions.length ? 'All correct.' : 'Review the explanations and try again later.'}</span>}
      </div>
    </div>
  );
}
