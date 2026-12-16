import puppeteer from 'puppeteer-core';
const base = 'https://diffusion-lab.ahmed-esam-llmdev26.workers.dev';
const routes = process.argv.slice(2);
const browser = await puppeteer.launch({ executablePath: '/usr/bin/google-chrome', headless: 'shell', args: ['--no-sandbox', '--disable-dev-shm-usage'] });
const page = await browser.newPage();
await page.setViewport({ width: 1440, height: 900 });
const errs = [];
page.on('console', (m) => { if (m.type() === 'error') errs.push(m.text().slice(0, 200)); });
page.on('pageerror', (e) => errs.push('pageerror ' + String(e).slice(0, 300)));
for (const r of routes) {
  errs.length = 0;
  const res = await page.goto(base + '/#' + r, { waitUntil: 'networkidle2', timeout: 45000 });
  await new Promise((x) => setTimeout(x, 3500));
  const info = await page.evaluate(() => ({
    h1: document.querySelector('h1')?.innerText.slice(0, 60),
    canvases: document.querySelectorAll('canvas').length,
    katex: document.querySelectorAll('.katex').length,
    overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
  }));
  const name = r.replace(/[^a-z0-9]/gi, '_') || 'home';
  await page.screenshot({ path: '/tmp/live' + name + '.png' });
  console.log(JSON.stringify({ route: r, http: res ? res.status() : 0, ...info, errs: errs.slice(0, 3) }));
}
await browser.close();
