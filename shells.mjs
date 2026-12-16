import puppeteer from 'puppeteer-core';
const base = 'https://diffusion-lab.ahmed-esam-llmdev26.workers.dev';
const b = await puppeteer.launch({ executablePath: '/usr/bin/google-chrome', headless: 'shell', args: ['--no-sandbox', '--disable-dev-shm-usage'] });
const shots = [
  { route: '/', w: 1440, h: 900, out: '/downloads/shell-home-desktop.png' },
  { route: '/', w: 390, h: 844, mobile: true, out: '/downloads/shell-home-phone.png' },
  { route: '/labs/training', w: 1440, h: 900, out: '/downloads/shell-lab-desktop.png' },
  { route: '/labs/training', w: 390, h: 844, mobile: true, out: '/downloads/shell-lab-phone.png' },
  { route: '/', w: 390, h: 844, mobile: true, menu: true, out: '/downloads/shell-sidebar-phone.png' },
];
for (const s of shots) {
  const p = await b.newPage();
  await p.setViewport({ width: s.w, height: s.h, deviceScaleFactor: 1, isMobile: !!s.mobile, hasTouch: !!s.mobile });
  await p.goto(base + '/#' + s.route, { waitUntil: 'networkidle2', timeout: 45000 });
  await new Promise((r) => setTimeout(r, 4500));
  if (s.menu) {
    await p.evaluate(() => { const b = [...document.querySelectorAll('button')].find((x) => x.textContent.trim() === '☰'); b && b.click(); });
    await new Promise((r) => setTimeout(r, 800));
  }
  const info = await p.evaluate(() => ({ h1: document.querySelector('h1')?.innerText.slice(0, 50), overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth }));
  await p.screenshot({ path: s.out });
  console.log(JSON.stringify({ ...s, ...info }));
  await p.close();
}
await b.close();
