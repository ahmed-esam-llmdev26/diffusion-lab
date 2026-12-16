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
await new Promise((r) => server.listen(8096, r));
const browser = await puppeteer.launch({ executablePath: '/usr/bin/google-chrome', headless: 'shell', args: ['--no-sandbox', '--disable-dev-shm-usage'] });
const page = await browser.newPage();
await page.setViewport({ width: 390, height: 844, deviceScaleFactor: 1, isMobile: true, hasTouch: true });
await page.goto('http://localhost:8096/#/learn/forward', { waitUntil: 'networkidle0' });
await new Promise((r) => setTimeout(r, 1200));
await page.evaluate(() => document.querySelectorAll('.stp-dots button')[7].click());
await new Promise((r) => setTimeout(r, 700));
console.log(await page.evaluate(() => {
  const out = {};
  const seg = document.querySelector('.stp-body .seg') || document.querySelector('.seg');
  const row = document.querySelector(".stp-row.three") || document.querySelector(".stp-row");
  const img = row.querySelector("canvas") || row.querySelector("img");
  const fig = img.parentElement;
  const r = (e) => { const b = e.getBoundingClientRect(); return { t: Math.round(b.top), b: Math.round(b.bottom), h: Math.round(b.height) }; };
  out.seg = r(seg);
  out.segStyle = { mb: getComputedStyle(seg).marginBottom, pos: getComputedStyle(seg).position, z: getComputedStyle(seg).zIndex };
  out.row = r(row);
  out.rowStyle = { mt: getComputedStyle(row).marginTop, pos: getComputedStyle(row).position };
  out.fig = r(fig);
  out.figStyle = { overflow: getComputedStyle(fig).overflow, mt: getComputedStyle(fig).marginTop, pos: getComputedStyle(fig).position };
  out.img = r(img);
  out.imgStyle = { fit: getComputedStyle(img).objectFit, w: getComputedStyle(img).width, h: getComputedStyle(img).height, display: getComputedStyle(img).display };
  return JSON.stringify(out, null, 1);
}));
await browser.close(); server.close();
