import React, { useMemo, useState } from 'react';
import { Arabic, Lab, Note, Panel, Pager, Section, Seg, Slider, Stat, useApp } from '../components/ui';
import { ImagePicker, TensorCanvas, useImage } from '../components/ImagePicker';
import { fmt, tensorStats } from '../lib/img';

type Channel = 'gray' | 'r' | 'g' | 'b';
type Norm = 'raw' | 'unit' | 'signed' | 'imagenet';

export default function Tensors() {
  const { img, loadExample, loadFile, error } = useImage('face', 16);
  const [channel, setChannel] = useState<Channel>('gray');
  const [norm, setNorm] = useState<Norm>('unit');
  const [picked, setPicked] = useState<{ x: number; y: number } | null>({ x: 7, y: 8 });
  const [edit, setEdit] = useState(0.5);

  const channelData = useMemo(() => {
    if (channel === 'gray' || !img.rgb) return img.gray;
    const idx = channel === 'r' ? 0 : channel === 'g' ? 1 : 2;
    const out = new Float64Array(img.w * img.h);
    for (let i = 0; i < out.length; i++) out[i] = img.rgb[i * 4 + idx] / 255;
    return out;
  }, [channel, img]);

  const applyNorm = (v: number) => {
    if (norm === 'raw') return v * 255;
    if (norm === 'signed') return v * 2 - 1;
    if (norm === 'imagenet') return (v - 0.485) / 0.229;
    return v;
  };

  const display = useMemo(() => {
    if (norm === 'raw') return Array.from(channelData, (v) => v);
    if (norm === 'signed') return Array.from(channelData, (v) => (v + 1) / 2);
    if (norm === 'imagenet') return Array.from(channelData, (v) => Math.min(1, Math.max(0, (v * 0.229 + 0.485))));
    return channelData;
  }, [channelData, norm]);

  const stats = useMemo(() => tensorStats(Array.from(channelData, applyNorm)), [channelData, norm]);
  const px = picked ? Math.round(applyNorm(channelData[picked.y * img.w + picked.x]) * 1000) / 1000 : 0;
  const pxRaw = picked ? channelData[picked.y * img.w + picked.x] : 0;

  const edited = useMemo(() => {
    if (!picked) return display;
    const copy = Array.from(display);
    copy[picked.y * img.w + picked.x] = norm === 'signed' ? (edit + 1) / 2 : edit;
    return copy;
  }, [display, picked, edit, norm, img.w]);

  const { set } = useApp();

  return (
    <Lab num="02" kicker="Foundations · data" title="Image & Tensor Explorer"
      lede="A diffusion model never sees a picture. It sees a tensor of numbers. Inspect one: zoom into pixels, switch channels, change the layout from HWC to CHW, and normalise it the way a real pipeline does.">

      <div className="split">
        <Panel title="Pixels are numbers" tag="click any pixel">
          <TensorCanvas data={edited} w={img.w} h={img.h} scale={18} grid picked={picked} onPick={(x, y) => { setPicked({ x, y }); setEdit(channelData[y * img.w + x]); }} />
          <div className="row" style={{ marginTop: 10, justifyContent: 'space-between' }}>
            <span className="small mono muted">{img.w} × {img.h} · {channel.toUpperCase()} · {norm}</span>
            <span className="small mono" style={{ color: 'var(--amber)' }}>
              pixel ({picked?.x ?? '—'}, {picked?.y ?? '—'}) = {fmt(px)}
            </span>
          </div>
        </Panel>

        <div className="col" style={{ gap: 14 }}>
          <Panel title="Source">
            <ImagePicker onExample={loadExample} onFile={loadFile} current={img.label} error={error} size={img.w} />
          </Panel>
          <Panel title="View">
            <div className="grid g2">
              <Seg label="Channel" value={channel} onChange={setChannel} options={[{ v: 'gray', l: 'Gray' }, { v: 'r', l: 'R' }, { v: 'g', l: 'G' }, { v: 'b', l: 'B' }]} />
              <Seg label="Normalisation" value={norm} onChange={setNorm} options={[{ v: 'raw', l: '0–255' }, { v: 'unit', l: '[0,1]' }, { v: 'signed', l: '[-1,1]' }, { v: 'imagenet', l: 'mean/std' }]} />
            </div>
            <div className="small muted" style={{ marginTop: 8 }}>
              {norm === 'imagenet'
                ? 'The CLIP/ImageNet convention: (x − 0.485) / 0.229 for the red channel (0.456/0.224 green, 0.406/0.225 blue). Shown on this page with the red-channel constants for clarity.'
                : norm === 'signed' ? 'Maps [0,1] to [−1,1]: what many pixel-space diffusion implementations use.'
                : norm === 'raw' ? 'Integer pixel values, 0–255, as stored in the file.' : 'The usual float representation: intensity divided by 255.'}
            </div>
          </Panel>
          <div className="grid g2">
            <Stat label="min" value={fmt(stats.min)} />
            <Stat label="max" value={fmt(stats.max)} tone="c" />
            <Stat label="mean" value={fmt(stats.mean)} tone="g" />
            <Stat label="std" value={fmt(stats.std)} tone="a" />
          </div>
        </div>
      </div>

      <Section title="Edit a pixel, watch the tensor change" tag="live">
        <div className="grid g2">
          <Panel>
            <Slider label={`Pixel (${picked?.x ?? 0}, ${picked?.y ?? 0}) value`} min={0} max={1} step={0.01} value={edit}
              onChange={(v) => { setEdit(v); if (picked) channelData[picked.y * img.w + picked.x] = v; }} format={(v) => fmt(v)} />
            <div className="small muted" style={{ marginTop: 8 }}>
              Editing writes into the working tensor at index <span className="mono">{picked ? picked.y * img.w + picked.x : 0}</span>.
              The highlighted pixel in the image above is the one being changed.
            </div>
            <Note>An image is a function from (row, column, channel) to intensity. That is all a denoiser ever receives.</Note>
          </Panel>
          <Panel title="HWC vs CHW" tag="memory layout">
            <div className="small" style={{ marginBottom: 8 }}>
              The same tensor, two layouts. PyTorch convolutions expect <span className="mono">(C, H, W)</span>; an image file is stored as <span className="mono">(H, W, C)</span>.
              A permute is a change of indexing, not of values.
            </div>
            <div className="grid g2">
              <div>
                <div className="tag">HWC · {img.h}×{img.w}×3</div>
                <div className="mono small" style={{ marginTop: 6, lineHeight: 1.5 }}>
                  {[0, 1, 2].map((y) => (
                    <div key={y}>[{Array.from({ length: 4 }, (_, x) => fmt(channelData[y * img.w + x], 2)).join(', ')}, …]</div>
                  ))}
                </div>
              </div>
              <div>
                <div className="tag">CHW · 3×{img.h}×{img.w}</div>
                <div className="mono small" style={{ marginTop: 6, lineHeight: 1.5 }}>
                  {[0, 1, 2].map((c) => (
                    <div key={c}>C{c}: [{Array.from({ length: 4 }, (_, x) => fmt((channelData[(1 * img.w + x)] ?? 0), 2)).join(', ')}, …]</div>
                  ))}
                </div>
              </div>
            </div>
          </Panel>
        </div>
      </Section>

      <Section title="The neighbourhood of one pixel" tag="numerical">
        <Panel>
          <div className="scroll-x">
            <table>
              <thead>
                <tr><th>row \ col</th>{Array.from({ length: 7 }, (_, i) => <th key={i} className="num">{Math.max(0, (picked?.x ?? 3) - 3) + i}</th>)}</tr>
              </thead>
              <tbody>
                {Array.from({ length: 5 }, (_, dy) => {
                  const y = Math.max(0, Math.min(img.h - 1, (picked?.y ?? 3) - 2 + dy));
                  return (
                    <tr key={dy}>
                      <th>{y}</th>
                      {Array.from({ length: 7 }, (_, dx) => {
                        const x = Math.max(0, Math.min(img.w - 1, (picked?.x ?? 3) - 3 + dx));
                        const isPicked = picked && x === picked.x && y === picked.y;
                        return <td key={dx} className="num" style={isPicked ? { color: 'var(--amber)', background: 'var(--amber-soft)' } : undefined}>{fmt(applyNorm(channelData[y * img.w + x]))}</td>;
                      })}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <div className="small muted" style={{ marginTop: 8 }}>
            Convolutions read exactly this kind of neighbourhood. A 3×3 kernel sees the 3×3 block around a pixel, which is why local structure survives noising longer than fine detail.
          </div>
        </Panel>
      </Section>

      <Section title="Why this matters for diffusion" tag="link">
        <Note kind="honest">
          A pixel-space diffusion model works directly on a tensor shaped <span className="mono">(3, H, W)</span> with values roughly in [−1, 1].
          A latent diffusion model first compresses it (see module 14). Everything downstream — noise, schedules, losses — is arithmetic on this tensor,
          which is why the labs that follow can all run on the numbers you just inspected.
        </Note>
      </Section>

      <Arabic>
        <b>الصورة = تينسور أرقام.</b> كل بكسل عندها ٣ قنوات (أحمر/أخضر/أزرق) وقيمة من ٠ لـ٢٥٥.
        بعد التطبيع بتبقى من ٠ لـ١ أو من −١ لـ١. اضغط على أي بكسل وشوف قيمته، وغيّرها وشوف الصورة بتتغير.
        الفرق بين HWC و CHW هو ترتيب المحاور بس، مش تغيير في القيم — بس PyTorch بيتوقع CHW.
      </Arabic>

      <Pager prev={{ to: '/', label: 'Home' }} next={{ to: '/labs/gaussian-noise', label: '03 · Gaussian Noise Lab' }} />
    </Lab>
  );
}
