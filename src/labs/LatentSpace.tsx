import React, { useMemo, useState } from 'react';
import { Arabic, Lab, Note, Panel, Pager, Section, Slider, Stat } from '../components/ui';
import { TensorCanvas, ImagePicker, useImage } from '../components/ImagePicker';
import { Equation } from '../components/Eq';
import { fmt } from '../lib/img';

export default function LatentSpace() {
  const { img, loadExample, loadFile, error } = useImage('face', 64);
  const [factor, setFactor] = useState(8);
  const [scaling, setScaling] = useState(0.18215);

  const latent = useMemo(() => {
    const n = img.w;
    const ls = Math.max(1, Math.floor(n / factor));
    const out = new Float64Array(ls * ls);
    const cell = n / ls;
    for (let y = 0; y < ls; y++) {
      for (let x = 0; x < ls; x++) {
        let s = 0, c = 0;
        for (let dy = 0; dy < cell; dy++) {
          for (let dx = 0; dx < cell; dx++) {
            s += img.gray[(y * cell + dy) * n + (x * cell + dx)] ?? 0;
            c++;
          }
        }
        out[y * ls + x] = s / c;
      }
    }
    return { data: out, size: ls };
  }, [img, factor]);

  const recon = useMemo(() => {
    const n = img.w;
    const out = new Float64Array(n * n);
    const ls = latent.size;
    const cell = n / ls;
    for (let y = 0; y < n; y++) {
      for (let x = 0; x < n; x++) {
        out[y * n + x] = latent.data[Math.floor(y / cell) * ls + Math.floor(x / cell)] ?? 0;
      }
    }
    return out;
  }, [latent, img.w]);

  const err = useMemo(() => {
    let s = 0;
    for (let i = 0; i < recon.length; i++) s += (recon[i] - img.gray[i]) ** 2;
    return Math.sqrt(s / recon.length);
  }, [recon, img]);

  const origCount = img.w * img.h * 3;
  const latCount = latent.size * latent.size * 4;
  const ratio = origCount / latCount;

  return (
    <Lab num="14" kicker="Architecture · compression" title="Latent Space & the VAE"
      lede="Stable Diffusion does not denoise pixels. It denoises a 4-channel latent that is 8× smaller in each spatial dimension. This page shows what that compression costs and what it buys.">

      <div className="grid g2">
        <Panel title="Compression arithmetic" tag="512×512 RGB → 64×64×4">
          <div className="scroll-x">
            <table>
              <thead><tr><th>tensor</th><th className="num">shape</th><th className="num">values</th></tr></thead>
              <tbody>
                <tr><td>image (RGB)</td><td className="num">3 × 512 × 512</td><td className="num">786,432</td></tr>
                <tr><td>latent (SD VAE)</td><td className="num">4 × 64 × 64</td><td className="num">16,384</td></tr>
                <tr><td>compression</td><td className="num">8× spatial</td><td className="num">48× fewer values</td></tr>
              </tbody>
            </table>
          </div>
          <Equation tex="z = \mathcal{E}(x)\cdot 0.18215,\qquad \hat x = \mathcal{D}(z / 0.18215)" caption="The 0.18215 factor is the empirical standard deviation of the SD VAE latent — it rescales z to roughly unit variance so the diffusion schedule behaves as it does in pixel space." />
          <div className="grid g3">
            <Stat label="pixels (this image)" value={origCount.toLocaleString()} />
            <Stat label="latent values" value={latCount.toLocaleString()} tone="c" />
            <Stat label="ratio" value={`${ratio.toFixed(1)}×`} tone="g" />
          </div>
        </Panel>
        <Panel title="What this page actually computes" tag="honest">
          <div className="small" style={{ color: 'var(--text-2)' }}>
            A trained VAE encoder is not available in the browser here. Instead this page applies a <b>block-average downsample</b> and a nearest-neighbour upsample,
            which is the same shape transformation with none of the learned structure. The reconstruction error below is real, and it is much worse than a
            trained VAE's — that gap is precisely what the encoder and decoder networks learn.
          </div>
          <div className="grid g2" style={{ marginTop: 10 }}>
            <Stat label="latent grid" value={`${latent.size}×${latent.size}`} />
            <Stat label="RMSE" value={fmt(err, 4)} tone="a" />
          </div>
          <Slider label="downsample factor" min={2} max={16} step={1} value={factor} onChange={setFactor} />
          <Slider label="latent scaling" min={0.05} max={0.5} step={0.005} value={scaling} onChange={setScaling} format={(v) => v.toFixed(3)} />
          <div className="small muted">Scaling only changes the numbers stored, not the picture — it is here so you can see the magnitude a real pipeline uses.</div>
        </Panel>
      </div>

      <Section title="Image → latent → reconstruction" tag="real arithmetic">
        <div className="grid g3">
          <Panel title="x₀" tag={`${img.w}×${img.h}`}><TensorCanvas data={img.gray} w={img.w} h={img.h} scale={4} /></Panel>
          <Panel title="z (latent)" tag={`${latent.size}×${latent.size}`}><TensorCanvas data={latent.data} w={latent.size} h={latent.size} scale={Math.max(2, Math.floor(240 / latent.size))} grid={latent.size <= 16} /></Panel>
          <Panel title="x̂ (decoded)" tag="nearest neighbour"><TensorCanvas data={recon} w={img.w} h={img.h} scale={4} /></Panel>
        </div>
        <div className="grid g2" style={{ marginTop: 14 }}>
          <Panel title="Error map" tag="|x − x̂|">
            <TensorCanvas data={Array.from(img.gray, (v, i) => Math.min(1, Math.abs(v - recon[i]) * 3))} w={img.w} h={img.h} scale={4} />
          </Panel>
          <Panel title="Why latent diffusion works at all" tag="reasoning">
            <p className="small">
              Perceptual quality is carried mostly by low-frequency structure plus a small amount of high-frequency detail. A trained VAE keeps the structure
              in its latent and learns to hallucinate plausible detail on the way back out. Denoising in that space costs about 48× fewer values per step,
              which is what makes 20–50 step sampling practical on a consumer GPU.
            </p>
            <Note kind="warn">
              A VAE encoder is <b>not</b> needed for pure text-to-image generation. There, the initial latent is just Gaussian noise; the encoder is only used for
              image-to-image and inpainting, where you start from a real image.
            </Note>
          </Panel>
        </div>
      </Section>

      <Section title="Inspect the latent" tag="numbers">
        <Panel>
          <div className="scroll-x">
            <table>
              <thead><tr><th>channel</th><th>first 8 values (raw)</th><th>after × {scaling.toFixed(3)}</th></tr></thead>
              <tbody>
                {[0, 1, 2, 3].map((c) => (
                  <tr key={c}>
                    <td>c{c}</td>
                    <td className="mono small">[{Array.from(latent.data.slice(0, 8), (v) => fmt(v, 3)).join(', ')}]</td>
                    <td className="mono small">[{Array.from(latent.data.slice(0, 8), (v) => fmt(v * scaling, 3)).join(', ')}]</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            The four channels are not RGB: they are learned features. The block-average stand-in uses one shared channel, which is why all four rows are identical here.
          </div>
        </Panel>
      </Section>

      <Arabic>
        <b>ليه Latent Diffusion؟</b> لأن الدنوازينج على ٥١٢×٥١٢ بكسل مكلف جدًا. الـVAE بيضغط الصورة لـ٤ قنوات بأبعاد أصغر ٨ مرات
        (عدد قيم أقل بحوالي ٤٨ مرة)، والدنوازينج بيحصل في المساحة دي، وبعدين الـdecoder بيرجعها صورة.
        الصفحة دي بتستخدم متوسط الكتل كبديل تعليمي — مش VAE مدرّب — والفرق في الجودة هو بالظبط اللي الشبكة بتتعلمه.
      </Arabic>

      <Pager prev={{ to: '/labs/cross-attention', label: '13 · Attention' }} next={{ to: '/labs/variational-bound', label: '15 · Variational Bound' }} />
    </Lab>
  );
}
