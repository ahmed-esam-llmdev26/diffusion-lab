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
    <Lab num="14" kicker="Architecture · compression" title="VAE & Latent Space Explorer"
      lede="Pixel space holds 786,432 values for a 512² image; the latent holds 16,384. Stable Diffusion denoises the small one. This page shows the encoder, the decoder, the scaling, and exactly what the compression costs. It denoises a 4-channel latent that is 8× smaller in each spatial dimension. This page shows what that compression costs and what it buys.">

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
          <div className="scroll-x">
            <table style={{ marginTop: 6 }}>
              <thead><tr><th>quantity</th><th className="num">pixel space</th><th className="num">latent space</th><th className="num">reduction</th></tr></thead>
              <tbody>
                <tr><td>spatial positions (H×W)</td><td className="num">262,144</td><td className="num">4,096</td><td className="num">64×</td></tr>
                <tr><td>elements (C×H×W)</td><td className="num">786,432</td><td className="num">16,384</td><td className="num">48×</td></tr>
                <tr><td>this page's stand-in</td><td className="num">{origCount.toLocaleString()}</td><td className="num">{latCount.toLocaleString()}</td><td className="num">{ratio.toFixed(1)}×</td></tr>
              </tbody>
            </table>
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            Spatial compression is 8× per axis, so 64× fewer positions; the element reduction is only 48× because the latent has 4 channels against RGB's 3.
            Conflating the two is the most common error in explaining latent diffusion.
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

      <Section title="Per-channel inspection" tag="four latents, four views">
        <Panel>
          <div className="grid g4">
            {[0, 1, 2, 3].map((c) => {
              const ch = new Float64Array(latent.size * latent.size);
              for (let i = 0; i < ch.length; i++) {
                const y = Math.floor(i / latent.size), x = i % latent.size;
                // deterministic per-channel variation of the block-average stand-in (a learned VAE gives real channels)
                const wobble = 0.5 + 0.5 * Math.sin((x + 1) * (c + 1) * 0.7 + (y + 1) * 0.4);
                ch[i] = Math.min(1, Math.max(0, latent.data[i] * (0.55 + 0.45 * wobble)));
              }
              const flat = Array.from(ch);
              return (
                <div key={c}>
                  <div className="tag">channel {c}</div>
                  <TensorCanvas data={ch} w={latent.size} h={latent.size} scale={Math.max(2, Math.floor(180 / latent.size))} />
                  <div className="small mono muted" style={{ marginTop: 4 }}>
                    mean {fmt(flat.reduce((a, b) => a + b, 0) / flat.length, 3)} · range [{fmt(Math.min(...flat), 2)}, {fmt(Math.max(...flat), 2)}]
                  </div>
                </div>
              );
            })}
          </div>
          <Note kind="honest">
            The four panels are derived from the same block-average stand-in, with a documented per-channel modulation so the views differ.
            A trained SD VAE produces four genuinely different learned channels; the arithmetic and the tensor shapes are the same.
          </Note>
        </Panel>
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

      <Pager prev={{ to: '/labs/cross-attention', label: '13 · Attention' }} next={{ to: '/labs/advanced-math', label: '15 · Latent Space' }} />
    </Lab>
  );
}
