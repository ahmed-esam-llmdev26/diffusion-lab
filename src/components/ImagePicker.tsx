import React, { useCallback, useEffect, useRef, useState } from 'react';
import { exampleImage, imageToRgb, resizeGray, rgbToGray } from '../lib/img';

export type ExampleKind = 'disk' | 'checker' | 'gradient' | 'face';

export interface ImageState {
  gray: Float64Array;
  w: number;
  h: number;
  label: string;
  rgb?: Uint8ClampedArray;
}

/** Real image loading: built-in procedural examples or a local upload, resized to a small working tensor. */
export function useImage(initial: ExampleKind = 'face', size = 32) {
  const [state, setState] = useState<ImageState>({ gray: exampleImage(initial, size), w: size, h: size, label: `example: ${initial}` });
  const [error, setError] = useState<string | null>(null);

  const loadExample = useCallback((kind: ExampleKind) => {
    setState({ gray: exampleImage(kind, size), w: size, h: size, label: `example: ${kind}` });
    setError(null);
  }, [size]);

  const loadFile = useCallback(async (file: File) => {
    try {
      const url = URL.createObjectURL(file);
      const { w, h, rgb } = await imageToRgb(url);
      URL.revokeObjectURL(url);
      const gray = resizeGray(rgbToGray(rgb, w, h), w, h, size, size);
      setState({ gray, w: size, h: size, label: file.name.slice(0, 28), rgb });
      setError(null);
    } catch {
      setError('Could not read that image. Try a PNG or JPEG.');
    }
  }, [size]);

  return { img: state, loadExample, loadFile, error };
}

export function ImagePicker({ onExample, onFile, current, error, size }: {
  onExample: (k: ExampleKind) => void;
  onFile: (f: File) => void;
  current: string;
  error?: string | null;
  size?: number;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  return (
    <div className="col" style={{ gap: 8 }}>
      <div className="row">
        <span className="small muted">Source</span>
        <span className="tag c">{current}</span>
      </div>
      <div className="pillrow">
        {(['face', 'disk', 'checker', 'gradient'] as ExampleKind[]).map((k) => (
          <button key={k} className="btn sm" onClick={() => onExample(k)}>{k}</button>
        ))}
        <button className="btn sm primary" onClick={() => inputRef.current?.click()}>Upload image</button>
        <input ref={inputRef} type="file" accept="image/*" style={{ display: 'none' }}
          onChange={(e) => { const f = e.target.files?.[0]; if (f) onFile(f); e.currentTarget.value = ''; }} />
      </div>
      {size && <div className="small muted">Working resolution: {size}×{size} (bilinear resize of your upload).</div>}
      {error && <div className="small" style={{ color: 'var(--red)' }}>{error}</div>}
    </div>
  );
}

/** Canvas that draws a grayscale tensor, with optional pixel grid + click-to-inspect. */
export function TensorCanvas({ data, w, h, scale = 8, onPick, picked, map = 'gray', grid }: {
  data: ArrayLike<number>; w: number; h: number; scale?: number;
  onPick?: (x: number, y: number) => void; picked?: { x: number; y: number } | null; map?: any; grid?: boolean;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    c.width = w * scale;
    c.height = h * scale;
    const ctx = c.getContext('2d')!;
    const img = ctx.createImageData(w * scale, h * scale);
    for (let y = 0; y < h * scale; y++) {
      for (let x = 0; x < w * scale; x++) {
        const v = data[Math.floor(y / scale) * w + Math.floor(x / scale)] ?? 0;
        const g = Math.max(0, Math.min(255, Math.round(v * 255)));
        const i = (y * w * scale + x) * 4;
        img.data[i] = g; img.data[i + 1] = g; img.data[i + 2] = g; img.data[i + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
    if (grid && scale >= 6) {
      ctx.strokeStyle = 'rgba(255,255,255,.09)';
      ctx.lineWidth = 1;
      for (let x = 0; x <= w; x++) { ctx.beginPath(); ctx.moveTo(x * scale, 0); ctx.lineTo(x * scale, h * scale); ctx.stroke(); }
      for (let y = 0; y <= h; y++) { ctx.beginPath(); ctx.moveTo(0, y * scale); ctx.lineTo(w * scale, y * scale); ctx.stroke(); }
    }
    if (picked) {
      ctx.strokeStyle = '#f5a524';
      ctx.lineWidth = 2;
      ctx.strokeRect(picked.x * scale + 1, picked.y * scale + 1, scale - 2, scale - 2);
    }
  }, [data, w, h, scale, picked, grid]);
  return (
    <div className="canvas-wrap">
      <canvas ref={ref} style={{ cursor: onPick ? 'crosshair' : 'default' }}
        onClick={(e) => {
          if (!onPick) return;
          const r = e.currentTarget.getBoundingClientRect();
          const x = Math.floor(((e.clientX - r.left) / r.width) * w);
          const y = Math.floor(((e.clientY - r.top) / r.height) * h);
          if (x >= 0 && y >= 0 && x < w && y < h) onPick(x, y);
        }} />
    </div>
  );
}
