import { useEffect, useRef } from 'react';
import { IMG, ModalityId } from '@/lib/types';
import { Gray, drawGray, grayToImageData } from '@/lib/imaging';
import { GeneratedScan, drawScanToCanvas } from '@/lib/synthetic';

export function GrayCanvas({
  gray,
  size = 256,
  className = '',
  overlay,
  tint,
}: {
  gray: Gray | null;
  size?: number;
  className?: string;
  overlay?: (ctx: CanvasRenderingContext2D, scale: number) => void;
  tint?: (r: number, g: number, b: number, v: number) => [number, number, number];
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext('2d')!;
    ctx.clearRect(0, 0, size, size);
    if (!gray) {
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(0, 0, size, size);
      return;
    }
    // direct upscale of the 64x64 data with smoothing for a soft radiological look
    const src = document.createElement('canvas');
    src.width = IMG;
    src.height = IMG;
    src.getContext('2d')!.putImageData(grayToImageData(gray, tint), 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(src, 0, 0, size, size);
    if (overlay) overlay(ctx, size / IMG);
  }, [gray, size, overlay, tint]);
  return <canvas ref={ref} width={size} height={size} className={className} />;
}

export function ScanCanvas({
  scan,
  size = 256,
  seedOffset = 0,
  className = '',
}: {
  scan: GeneratedScan;
  size?: number;
  seedOffset?: number;
  className?: string;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext('2d')!;
    ctx.clearRect(0, 0, size, size);
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, size, size);
    drawScanToCanvas(ctx, scan, size, seedOffset);
  }, [scan, size, seedOffset]);
  return <canvas ref={ref} width={size} height={size} className={className} />;
}

export function UploadedCanvas({
  modality,
  size = 256,
  className = '',
  overlay,
}: {
  modality: ModalityId;
  size?: number;
  className?: string;
  overlay?: (ctx: CanvasRenderingContext2D, scale: number) => void;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext('2d')!;
    ctx.clearRect(0, 0, size, size);
    ctx.fillStyle = '#0f172a';
    ctx.fillRect(0, 0, size, size);
    const stored = localStorage.getItem(`medigen-upload-${modality}`);
    if (stored) {
      const img = new Image();
      img.onload = () => {
        const side = Math.min(img.width, img.height);
        ctx.drawImage(
          img,
          (img.width - side) / 2,
          (img.height - side) / 2,
          side,
          side,
          0,
          0,
          size,
          size,
        );
        if (overlay) overlay(ctx, size / IMG);
      };
      img.src = stored;
    }
  }, [modality, size, overlay]);
  return <canvas ref={ref} width={size} height={size} className={className} />;
}

export function Histogram({ gray, height = 80 }: { gray: Gray | null; height?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const w = c.width;
    const h = c.height;
    const ctx = c.getContext('2d')!;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#0b1120';
    ctx.fillRect(0, 0, w, h);
    if (!gray) return;
    const bins = 48;
    const hist = new Array<number>(bins).fill(0);
    for (let i = 0; i < gray.length; i++) {
      const b = Math.min(bins - 1, Math.floor(gray[i] * bins));
      hist[b]++;
    }
    const max = Math.max(...hist, 1);
    const bw = w / bins;
    for (let i = 0; i < bins; i++) {
      const bh = (hist[i] / max) * (h - 8);
      const grad = ctx.createLinearGradient(0, h - bh, 0, h);
      grad.addColorStop(0, '#22d3ee');
      grad.addColorStop(1, '#0e7490');
      ctx.fillStyle = grad;
      ctx.fillRect(i * bw + 1, h - bh, bw - 2, bh);
    }
  }, [gray]);
  return <canvas ref={ref} width={320} height={height} className="w-full rounded" style={{ height }} />;
}

export function LossCurves({
  history,
  height = 150,
}: {
  history: { loss: number[]; acc: number[]; valLoss: number[]; valAcc: number[] } | null;
  height?: number;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const ctx = c.getContext('2d')!;
    const w = c.width;
    const h = c.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#0b1120';
    ctx.fillRect(0, 0, w, h);
    if (!history || history.loss.length === 0) return;

    const pad = 24;
    const plotW = w - pad * 2;
    const plotH = h - pad * 2;
    const n = history.loss.length;

    // grid
    ctx.strokeStyle = '#1e293b';
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = pad + (plotH * i) / 4;
      ctx.beginPath();
      ctx.moveTo(pad, y);
      ctx.lineTo(w - pad, y);
      ctx.stroke();
    }

    const maxLoss = Math.max(...history.loss, ...history.valLoss, 0.001);
    const drawScaled = (data: number[], color: string, dashed: boolean) => {
      if (data.length < 2) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.setLineDash(dashed ? [4, 3] : []);
      ctx.beginPath();
      data.forEach((v, i) => {
        const x = pad + (plotW * i) / (n - 1);
        const y = pad + plotH - (v / maxLoss) * plotH * 0.92;
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    };
    drawScaled(history.loss, '#f43f5e', false);
    drawScaled(history.valLoss, '#fb923c', true);

    // accuracy on right axis (normalized to 1)
    const drawAcc = (data: number[], color: string) => {
      if (data.length < 2) return;
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      data.forEach((v, i) => {
        const x = pad + (plotW * i) / (n - 1);
        const y = pad + plotH - Math.min(1, v) * plotH * 0.92;
        i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
      });
      ctx.stroke();
    };
    drawAcc(history.acc, '#34d399');
    drawAcc(history.valAcc, '#22d3ee');

    // axis labels
    ctx.fillStyle = '#64748b';
    ctx.font = '10px ui-sans-serif';
    ctx.fillText(`loss max ${(maxLoss).toFixed(2)}`, pad, 12);
    ctx.fillStyle = '#f43f5e';
    ctx.fillText('— loss', pad, h - 6);
    ctx.fillStyle = '#34d399';
    ctx.fillText('— accuracy', pad + 52, h - 6);
  }, [history]);
  return <canvas ref={ref} width={360} height={height} className="w-full rounded" style={{ height }} />;
}

export function ProbBar({
  label,
  p,
  isPredicted,
  abnormal,
}: {
  label: string;
  p: number;
  isPredicted: boolean;
  abnormal: boolean;
}) {
  const pct = Math.round(p * 100);
  return (
    <div className="flex items-center gap-2">
      <span
        className={`w-36 shrink-0 text-xs ${isPredicted ? 'font-semibold text-white' : 'text-slate-400'}`}
      >
        {label}
        {abnormal && <span className="ml-1 text-rose-400">*</span>}
      </span>
      <div className="h-3 flex-1 overflow-hidden rounded-full bg-slate-800">
        <div
          className={`h-full rounded-full transition-all duration-500 ${
            isPredicted
              ? abnormal
                ? 'bg-gradient-to-r from-rose-500 to-orange-400'
                : 'bg-gradient-to-r from-emerald-500 to-teal-400'
              : 'bg-slate-600'
          }`}
          style={{ width: `${pct}%` }}
        />
      </div>
      <span className={`w-10 text-right text-xs tabular-nums ${isPredicted ? 'text-white' : 'text-slate-500'}`}>
        {pct}%
      </span>
    </div>
  );
}

export { drawGray };

export function Panel({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="rounded-xl border border-slate-700/60 bg-slate-900/60 p-4">
      <h4 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">{title}</h4>
      <div className="space-y-3">{children}</div>
    </div>
  );
}
