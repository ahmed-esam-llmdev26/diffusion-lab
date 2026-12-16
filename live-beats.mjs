import puppeteer from 'puppeteer-core';
import { readFileSync } from 'node:fs';

const BASE = 'https://diffusion-lab.ahmed-esam-llmdev26.workers.dev';
const browser = await puppeteer.launch({ executablePath: '/usr/bin/google-chrome', headless: 'shell', args: ['--no-sandbox', '--disable-dev-shm-usage'] });
const jobs = JSON.parse(readFileSync(process.argv[2], 'utf8'));

for (const j of jobs) {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.log('pageerror:', String(e).slice(0, 200)));
  await page.setViewport({ width: j.w, height: j.h, deviceScaleFactor: 1, isMobile: !!j.mobile, hasTouch: !!j.mobile });
  await page.goto(BASE + '/#' + (j.route || '/learn/forward'), { waitUntil: 'networkidle0', timeout: 60000 });
  await new Promise((r) => setTimeout(r, j.waitMs || 1800));
  const ok = await page.evaluate(() => !!document.querySelector('.stepper'));
  console.log('stepper:', ok, j.w + 'x' + j.h);
  if (!ok) { console.log('body:', (await page.evaluate(() => document.body.innerText)).slice(0, 200)); await page.close(); continue; }
  for (const beat of j.beats) {
    await page.evaluate((n) => document.querySelectorAll('.stp-dots button')[n].click(), beat - 1);
    await new Promise((r) => setTimeout(r, 700));
    if (j.mode === 'element') {
      const rect = await page.evaluate(() => { const r = document.querySelector('.stepper').getBoundingClientRect(); return { x: r.x, y: r.y, w: r.width, h: r.height }; });
      await page.setViewport({ width: j.w, height: Math.min(4000, Math.ceil(rect.y + rect.h + 30)), deviceScaleFactor: 2 });
      await new Promise((r) => setTimeout(r, 500));
      const rect2 = await page.evaluate(() => { const r = document.querySelector('.stepper').getBoundingClientRect(); return { x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height) }; });
      await page.screenshot({ path: `${j.prefix}-${beat}.png`, clip: { x: rect2.x, y: rect2.y, width: rect2.w, height: rect2.h }, captureBeyondViewport: false });
      await page.setViewport({ width: j.w, height: j.h, deviceScaleFactor: 2 });
      await new Promise((r) => setTimeout(r, 200));
    } else {
      await page.evaluate(() => {
        const st = document.querySelector('.stepper');
        const top = st.getBoundingClientRect().top + window.scrollY;
        window.scrollTo(0, Math.max(0, Math.round(top - 44)));
      });
      await new Promise((r) => setTimeout(r, 400));
      if (j.dy) { await page.evaluate((d) => window.scrollBy(0, d), j.dy); await new Promise((r) => setTimeout(r, 300)); }
      await page.screenshot({ path: `${j.prefix}-${beat}.png` });
    }
    const ov = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    console.log(JSON.stringify({ beat, out: `${j.prefix}-${beat}.png`, overflow: ov }));
  }
  await page.close();
}
await browser.close();
