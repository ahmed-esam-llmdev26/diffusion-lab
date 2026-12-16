import puppeteer from 'puppeteer-core';
const base = 'https://diffusion-lab.ahmed-esam-llmdev26.workers.dev';
const shots = JSON.parse(process.argv[2]);
const b = await puppeteer.launch({ executablePath: '/usr/bin/google-chrome', headless: 'shell', args: ['--no-sandbox', '--disable-dev-shm-usage'] });
for (const s of shots) {
  const p = await b.newPage();
  await p.setViewport({ width: s.w, height: s.h, deviceScaleFactor: 1, isMobile: !!s.mobile, hasTouch: !!s.mobile });
  await p.goto(base + '/#' + s.route, { waitUntil: 'networkidle2', timeout: 45000 });
  await new Promise((r) => setTimeout(r, s.wait ?? 3000));
  if (s.step) { await p.evaluate(() => { const btns = [...document.querySelectorAll('button')]; const step = btns.find((x) => x.textContent.includes('Step')); for (let i = 0; i < 6; i++) step && step.click(); }); await new Promise((r) => setTimeout(r, 900)); }
  const info = await p.evaluate(() => ({ h1: document.querySelector('h1')?.innerText, text: document.body.innerText.length, overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth }));
  await p.screenshot({ path: s.out });
  console.log(JSON.stringify({ route: s.route, w: s.w, ...info, out: s.out }));
  await p.close();
}
await b.close();
