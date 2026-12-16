import React from 'react';
import { Link } from 'react-router-dom';

export default function NotFound() {
  return (
    <div className="panel">
      <h2>That route does not exist</h2>
      <p className="muted">The lab has 20 modules; this address is not one of them.</p>
      <Link className="btn primary" to="/">Back to the roadmap →</Link>
    </div>
  );
}
