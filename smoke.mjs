import puppeteer from 'puppeteer-core';
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join } from 'node:path';

const root = new URL('./dist/', import.meta.url).pathname;
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff', '.ttf': 'font/ttf' };
const server = createServer(async (req, res) => {
  let p = decodeURIComponent(req.url.split('?')[0]);
  if (p === '/') p = '/index.html';
  try {
    const data = await readFile(join(root, p));
    res.writeHead(200, { 'content-type': types[extname(p)] ?? 'application/octet-stream' });
    res.end(data);
  } catch {
    res.writeHead(404); res.end('nf');
  }
});
await new Promise((r) => server.listen(8099, r));

const routes = process.argv.slice(2);
const browser = await puppeteer.launch({
  executablePath: '/usr/bin/google-chrome',
  headless: 'shell',
  args: ['--no-sandbox', '--disable-dev-shm-usage', '--window-size=1440,900'],
});
const page = await browser.newPage();
await page.setViewport({ width: 1440, height: 900, deviceScaleFactor: 1 });
const errors = [];
page.on('console', (m) => { if (m.type() === 'error') errors.push('console: ' + m.text().slice(0, 300)); });
page.on('pageerror', (e) => errors.push('pageerror: ' + String(e).slice(0, 400)));

for (const r of routes) {
  errors.length = 0;
  const url = `http://localhost:8099/#${r}`;
  await page.goto(url, { waitUntil: 'networkidle0', timeout: 30000 });
  await new Promise((res) => setTimeout(res, 1200));
  const info = await page.evaluate(() => ({
    h1: document.querySelector('h1')?.textContent?.slice(0, 80) ?? '(no h1)',
    h2s: [...document.querySelectorAll('h2')].map((h) => h.textContent.slice(0, 40)),
    canvases: document.querySelectorAll('canvas').length,
    svgs: document.querySelectorAll('svg').length,
    katex: document.querySelectorAll('.katex').length,
    text: document.body.innerText.length,
    overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
  }));
  const name = r.replace(/[^a-z0-9]/gi, '_') || 'home';
  await page.screenshot({ path: `/tmp/shot${name}.png`, fullPage: false });
  console.log(JSON.stringify({ route: r, ...info, errors: errors.slice(0, 4) }));
}
await browser.close();
server.close();
