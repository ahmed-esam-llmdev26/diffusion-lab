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
  } catch { res.writeHead(404); res.end('nf'); }
});
await new Promise((r) => server.listen(8098, r));
const browser = await puppeteer.launch({ executablePath: '/usr/bin/google-chrome', headless: 'shell', args: ['--no-sandbox', '--disable-dev-shm-usage'] });
const shots = JSON.parse(process.argv[2]);
for (const s of shots) {
  const page = await browser.newPage();
  await page.setViewport({ width: s.w ?? 1440, height: s.h ?? 900, deviceScaleFactor: 1, isMobile: !!s.mobile, hasTouch: !!s.mobile });
  if (s.prefs) await page.evaluateOnNewDocument((p) => localStorage.setItem('diffusion-lab/v1', JSON.stringify(p)), s.prefs);
  await page.goto('http://localhost:8098/#' + s.route, { waitUntil: 'networkidle0', timeout: 30000 });
  await new Promise((r) => setTimeout(r, s.wait ?? 1500));
  const info = await page.evaluate(() => ({
    overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
    dir: document.documentElement.dir,
    theme: document.documentElement.dataset.theme,
    text: document.body.innerText.length,
  }));
  await page.screenshot({ path: s.out, fullPage: !!s.full });
  console.log(JSON.stringify({ route: s.route, out: s.out, ...info }));
  await page.close();
}
await browser.close();
server.close();
