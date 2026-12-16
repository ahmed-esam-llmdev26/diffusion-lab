import http from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname } from 'node:path';
import puppeteer from 'puppeteer-core';
const types = { '.js':'text/javascript', '.css':'text/css', '.html':'text/html', '.png':'image/png', '.woff2':'font/woff2', '.json':'application/json', '.pdf':'application/pdf' };
const server = http.createServer(async (req, res) => {
  let p = decodeURIComponent(req.url.split('?')[0]);
  if (p === '/') p = '/index.html';
  try { const buf = await readFile('dist' + p); res.writeHead(200, { 'content-type': types[extname(p)] || 'application/octet-stream' }); res.end(buf); }
  catch { const buf = await readFile('dist/index.html'); res.writeHead(200, { 'content-type': 'text/html' }); res.end(buf); }
});
await new Promise(r => server.listen(8103, r));
const browser = await puppeteer.launch({ executablePath: '/usr/bin/google-chrome', headless: 'shell', args: ['--no-sandbox','--disable-dev-shm-usage'] });
const page = await browser.newPage();
page.on('pageerror', e => console.log('pageerror:', String(e).slice(0,200)));
await page.setViewport({ width: 1440, height: 1000, deviceScaleFactor: 1 });
await page.goto('http://localhost:8103/#/learn/latent', { waitUntil: 'networkidle0', timeout: 60000 });
const t0 = Date.now();
await page.waitForFunction(() => !!document.querySelector('.stp-dots'), { timeout: 120000 });
console.log('ready after ms', Date.now() - t0);
for (const b of [1,2,3,4,5,6,7]) {
  await page.evaluate(n => document.querySelectorAll('.stp-dots button')[n-1].click(), b);
  await new Promise(r => setTimeout(r, 900));
  const rect = await page.evaluate(() => { const r = document.querySelector('.stepper').getBoundingClientRect(); return { y: r.y, h: r.height }; });
  await page.setViewport({ width: 1440, height: Math.min(4000, Math.ceil(rect.y + rect.h + 30)), deviceScaleFactor: 2 });
  await new Promise(r => setTimeout(r, 400));
  const r2 = await page.evaluate(() => { const r = document.querySelector('.stepper').getBoundingClientRect(); return { x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height) }; });
  await page.screenshot({ path: `/downloads/tmp-h-${b}.png`, clip: { x: r2.x, y: r2.y, width: r2.w, height: r2.h } });
  await page.setViewport({ width: 1440, height: 1000, deviceScaleFactor: 2 });
  console.log('shot', b);
}
await browser.close();
server.close();
