import puppeteer from 'puppeteer-core';
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join } from 'node:path';

const root = new URL('./dist/', import.meta.url).pathname;
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.woff2': 'font/woff2', '.pdf': 'application/pdf', '.ipynb': 'application/json' };
const server = createServer(async (req, res) => {
  let p = decodeURIComponent(req.url.split('?')[0]);
  if (p === '/') p = '/index.html';
  try { res.writeHead(200, { 'content-type': types[extname(p)] ?? 'application/octet-stream' }); res.end(await readFile(join(root, p))); }
  catch { res.writeHead(404); res.end('nf'); }
});
await new Promise((r) => server.listen(8099, r));
const browser = await puppeteer.launch({ executablePath: '/usr/bin/google-chrome', headless: 'shell', args: ['--no-sandbox', '--disable-dev-shm-usage'] });
const page = await browser.newPage();
await page.setViewport({ width: 1440, height: 1200, deviceScaleFactor: 2 });
await page.goto('http://localhost:8099/#/learn/forward', { waitUntil: 'networkidle0' });
await new Promise((r) => setTimeout(r, 1200));
await page.evaluate(() => document.querySelectorAll('.stp-dots button')[6].click());
await new Promise((r) => setTimeout(r, 800));
console.log(await page.evaluate(() => {
  const row = document.querySelector('.stp-row.three');
  const cap = row.querySelector('.stp-cap');
  const cw = row.querySelector('.canvas-wrap');
  const cv = cw.querySelector('canvas');
  const r = (e) => { const b = e.getBoundingClientRect(); return [Math.round(b.x), Math.round(b.y), Math.round(b.width), Math.round(b.height)]; };
  const at = (x, y) => { const e = document.elementFromPoint(x, y); return e ? e.className + '/' + e.tagName : 'none'; };
  const cb = cap.getBoundingClientRect();
  return JSON.stringify({
    capRect: r(cap), capScroll: [cap.scrollWidth, cap.scrollHeight, cap.clientWidth, cap.clientHeight],
    capText: cap.innerText, capFont: getComputedStyle(cap).font, capLine: getComputedStyle(cap).lineHeight,
    wrap: r(cw), wrapOv: getComputedStyle(cw).overflow, canvas: r(cv), canvasAttr: [cv.width, cv.height],
    canvasStyle: [getComputedStyle(cv).width, getComputedStyle(cv).height],
    atCap: at(cb.x + 20, cb.y + 4), atCap2: at(cb.x + 20, cb.y + 10),
  }, null, 1);
}));
const el = await page.$('.stp-row.three .stp-img');
await el.screenshot({ path: '/downloads/tmp-cap-zoom.png' });
await browser.close(); server.close();
