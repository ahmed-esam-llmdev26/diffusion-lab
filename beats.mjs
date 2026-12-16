import puppeteer from 'puppeteer-core';
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { readFileSync } from 'node:fs';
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
  } catch (e) { console.log('404 for', p, 'root', root, String(e).slice(0, 120)); res.writeHead(404); res.end('nf'); }
});
await new Promise((r) => server.listen(8094, r));
const browser = await puppeteer.launch({ executablePath: '/usr/bin/google-chrome', headless: 'shell', args: ['--no-sandbox', '--disable-dev-shm-usage'] });

const cfg = JSON.parse(readFileSync(process.argv[2], 'utf8'));
for (const c of cfg) {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.log('pageerror:', String(e).slice(0, 300)));
  page.on('console', (m) => { if (m.type() === 'error') console.log('console-error:', m.text().slice(0, 300)); });
  await page.setViewport({ width: c.w, height: c.h, deviceScaleFactor: 1, isMobile: !!c.mobile, hasTouch: !!c.mobile });
  await page.goto((c.base || 'http://localhost:8094') + '/#' + c.route, { waitUntil: 'networkidle0', timeout: 45000 });
  await new Promise((r) => setTimeout(r, 1500));
  const ok = await page.evaluate(() => !!document.querySelector('.stepper'));
  console.log('stepper present:', ok, 'route', c.route);
  if (!ok) {
    const t = await page.evaluate(() => document.body.innerText.slice(0, 300));
    console.log('body:', t.replace(/\n/g, ' | '));
    await page.close();
    continue;
  }
  for (let i = 0; i < c.beats; i++) {
    await page.evaluate((n) => {
      const dots = document.querySelectorAll('.stp-dots button');
      if (dots[n]) dots[n].click();
    }, i);
    await new Promise((r) => setTimeout(r, 500));
    if (c.scroll) {
      await page.evaluate((y) => window.scrollBy(0, y), c.scroll);
      await new Promise((r) => setTimeout(r, 350));
    }
    const out = c.prefix + '-' + (i + 1) + '.png';
    if (c.viewport) {
      await page.screenshot({ path: out });
    } else {
      const el = await page.$('.stepper');
      await el.screenshot({ path: out });
    }
    const info = await page.evaluate(() => ({ overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth }));
    console.log(JSON.stringify({ beat: i + 1, out, overflow: info.overflow }));
  }
  await page.close();
}
await browser.close();
server.close();
