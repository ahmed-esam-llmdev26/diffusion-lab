import puppeteer from 'puppeteer-core';
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { extname, join } from 'node:path';
const root = new URL('./dist/', import.meta.url).pathname;
const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.pdf': 'application/pdf', '.ipynb': 'application/json' };
const server = createServer(async (req, res) => {
  let p = decodeURIComponent(req.url.split('?')[0]);
  if (p === '/') p = '/index.html';
  try { res.writeHead(200, { 'content-type': types[extname(p)] ?? 'application/octet-stream' }); res.end(await readFile(join(root, p))); }
  catch { res.writeHead(404); res.end('nf'); }
});
await new Promise((r) => server.listen(8101, r));
const browser = await puppeteer.launch({ executablePath: '/usr/bin/google-chrome', headless: 'shell', args: ['--no-sandbox', '--disable-dev-shm-usage'] });
const page = await browser.newPage();
const errs = [];
page.on('pageerror', (e) => errs.push('pageerror: ' + String(e).slice(0, 300)));
page.on('console', (m) => { if (m.type() === 'error') errs.push('console: ' + m.text().slice(0, 300)); });
await page.setViewport({ width: 1440, height: 1000, deviceScaleFactor: 1 });
await page.goto('http://localhost:8101/#/learn/sampling', { waitUntil: 'networkidle0', timeout: 60000 });
await new Promise((r) => setTimeout(r, 9000));
console.log('errors:', errs.length ? JSON.stringify(errs.slice(0, 6)) : 'none');
console.log('stepper:', await page.evaluate(() => !!document.querySelector('.stepper')));
console.log('title:', await page.evaluate(() => (document.querySelector('.stp-title')||{}).textContent || 'none'));
console.log('body head:', await page.evaluate(() => document.body.innerText.slice(0, 500).replace(/\n+/g, ' | ')));
await page.screenshot({ path: '/downloads/tmp-f-top.png' });
await browser.close(); server.close();
