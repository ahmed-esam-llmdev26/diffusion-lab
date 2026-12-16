import { build } from 'esbuild';
import { cpSync, mkdirSync, rmSync, existsSync } from 'node:fs';

const out = 'dist';
if (existsSync(out)) rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });

await build({
  entryPoints: ['src/main.tsx'],
  bundle: true,
  minify: true,
  sourcemap: false,
  format: 'esm',
  target: ['es2020'],
  jsx: 'automatic',
  loader: { '.tsx': 'tsx', '.ts': 'ts' },
  define: { 'process.env.NODE_ENV': '"production"' },
  outfile: `${out}/app.js`,
});

// css: bundle our own styles, then append katex css and copy fonts
const katexCss = (await import('node:fs')).readFileSync('node_modules/katex/dist/katex.min.css', 'utf8');
const ours = (await import('node:fs')).readFileSync('src/styles.css', 'utf8');
const merged = katexCss.replace(/url\(fonts\//g, 'url(./fonts/') + '\n' + ours;
(await import('node:fs')).writeFileSync(`${out}/app.css`, merged);
cpSync('node_modules/katex/dist/fonts', `${out}/fonts`, { recursive: true });
cpSync('index.html', `${out}/index.html`);
if (existsSync('favicon.ico')) cpSync('favicon.ico', `${out}/favicon.ico`);
if (existsSync('static')) cpSync('static', out, { recursive: true });
console.log('built dist/');
