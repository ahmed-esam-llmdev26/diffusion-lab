import puppeteer from 'puppeteer-core';
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join } from 'node:path';

const root = new URL('./dist/', import.meta.url).pathname;
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.woff2': 'font/woff2', '.woff': 'font/woff', '.ttf': 'font/ttf', '.pdf': 'application/pdf', '.ipynb': 'application/json' };
const server = createServer(async (req, res) => {
  let p = decodeURIComponent(req.url.split('?')[0]);
  if (p === '/') p = '/index.html';
  try {
    const data = await readFile(join(root, p));
    res.writeHead(200, { 'content-type': types[extname(p)] ?? 'application/octet-stream' });
    res.end(data);
  } catch { res.writeHead(404); res.end('nf'); }
});
await new Promise((r) => server.listen(8095, r));
const browser = await puppeteer.launch({ executablePath: '/usr/bin/google-chrome', headless: 'shell', args: ['--no-sandbox', '--disable-dev-shm-usage'] });
const page = await browser.newPage();
await page.setViewport({ width: 390, height: 844, deviceScaleFactor: 1, isMobile: true, hasTouch: true });
await page.goto('http://localhost:8095/#/learn/forward', { waitUntil: 'networkidle0', timeout: 45000 });
await new Promise((r) => setTimeout(r, 1500));

const measure = () => page.evaluate(() => {
  const g = (s) => { const e = document.querySelector(s); if (!e) return null; const r = e.getBoundingClientRect(); return { top: Math.round(r.top), bottom: Math.round(r.bottom), h: Math.round(r.height) }; };
  return { scrollY: Math.round(window.scrollY), stepper: g('.stepper'), top: g('.stp-bar-top'), bottom: g('.stp-bottom'), vh: window.innerHeight };
});

for (const beat of [8, 6]) {
  await page.evaluate((n) => document.querySelectorAll('.stp-dots button')[n].click(), beat - 1);
  await new Promise((r) => setTimeout(r, 600));
  await page.evaluate(() => window.scrollTo(0, 0));
  await new Promise((r) => setTimeout(r, 200));
  console.log('beat', beat, 'before', JSON.stringify(await measure()));
  await page.evaluate(() => {
    const st = document.querySelector('.stepper');
    const top = st.getBoundingClientRect().top + window.scrollY;
    window.scrollTo(0, Math.round(top + 240));
  });
  await new Promise((r) => setTimeout(r, 400));
  console.log('beat', beat, 'after ', JSON.stringify(await measure()));
  await page.screenshot({ path: `/downloads/tmp-sticky-${beat}.png` });
}
await browser.close();
server.close();
