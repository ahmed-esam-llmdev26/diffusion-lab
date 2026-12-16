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
await new Promise((r) => server.listen(8097, r));
const browser = await puppeteer.launch({ executablePath: '/usr/bin/google-chrome', headless: 'shell', args: ['--no-sandbox', '--disable-dev-shm-usage'] });
const page = await browser.newPage();
await page.setViewport({ width: 1440, height: 900, deviceScaleFactor: 1 });
await page.goto('http://localhost:8097/#/learn/forward', { waitUntil: 'networkidle0' });
await new Promise((r) => setTimeout(r, 1200));
for (const b of [7, 8]) {
  await page.evaluate((n) => document.querySelectorAll('.stp-dots button')[n].click(), b - 1);
  await new Promise((r) => setTimeout(r, 700));
  console.log('--- beat', b);
  console.log(await page.evaluate(() => {
    const out = [];
    const row = document.querySelector('.stp-row.three') || document.querySelector('.stp-row');
    const r = (e, tag) => { const b = e.getBoundingClientRect(); const cs = getComputedStyle(e); out.push({ tag, cls: e.className, t: Math.round(b.top), b: Math.round(b.bottom), h: Math.round(b.height), w: Math.round(b.width), ov: cs.overflow, mt: cs.marginTop, mb: cs.marginBottom, pos: cs.position }); };
    r(row, 'row');
    [...row.children].forEach((c, i) => r(c, 'child' + i));
    const inner = row.querySelector('.stp-img') || row.querySelector('div');
    if (inner) [...inner.children].forEach((c, i) => r(c, 'inner' + i));
    const nums = row.nextElementSibling;
    if (nums) r(nums, 'next:' + nums.className);
    return JSON.stringify(out, null, 0).replace(/\},\{/g, '},\n{');
  }));
}
await browser.close(); server.close();
