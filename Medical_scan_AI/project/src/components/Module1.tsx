import { useMemo, useState } from 'react';
import { Activity, Droplets, SlidersHorizontal, Wand2 } from 'lucide-react';
import { Gray, addGaussianNoise, clahe, gaussianBlur, sobel } from '@/lib/imaging';
import { GrayCanvas, Histogram } from './shared';

export interface Module1Props {
  gray: Gray | null;
  sourceLabel: string;
}

type ViewMode = 'side' | 'denoise' | 'edges' | 'clahe';

export function Module1({ gray, sourceLabel }: Module1Props) {
  const [noise, setNoise] = useState(0.12);
  const [sigma, setSigma] = useState(1.4);
  const [clip, setClip] = useState(1.4);
  const [mode, setMode] = useState<ViewMode>('side');
  const [split, setSplit] = useState(0.5);

  // noisy input (what we demonstrate processing on)
  const noisy = useMemo(() => {
    if (!gray) return null;
    return addGaussianNoise(gray, noise, Math.random);
  }, [gray, noise]);

  const denoised = useMemo(() => (noisy ? gaussianBlur(noisy, sigma) : null), [noisy, sigma]);
  const edges = useMemo(() => {
    if (!denoised) return null;
    const { magnitude } = sobel(clahe(denoised, clip / 100));
    return magnitude;
  }, [denoised, clip]);

  const equalized = useMemo(() => (noisy ? clahe(noisy, clip / 100) : null), [noisy, clip]);

  const leftCanvas = mode === 'edges' ? edges : mode === 'clahe' ? equalized : noisy;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center gap-2">
        {(
          [
            ['side', 'Before / After', SlidersHorizontal],
            ['denoise', 'Gaussian Denoise', Droplets],
            ['edges', 'Sobel Edges', Activity],
            ['clahe', 'CLAHE Contrast', Wand2],
          ] as const
        ).map(([id, label, Icon]) => (
          <button
            key={id}
            onClick={() => setMode(id)}
            className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
              mode === id
                ? 'bg-cyan-500/20 text-cyan-300 ring-1 ring-cyan-400/50'
                : 'bg-slate-800/60 text-slate-400 hover:text-slate-200'
            }`}
          >
            <Icon className="h-3.5 w-3.5" />
            {label}
          </button>
        ))}
      </div>

      <div className="grid gap-4 lg:grid-cols-[auto_1fr]">
        <div className="relative mx-auto" style={{ width: 384, height: 384 }}>
          {mode === 'side' ? (
            <>
              <GrayCanvas gray={noisy} size={384} className="absolute inset-0 rounded-xl border border-slate-700" />
              <div
                className="absolute inset-0 overflow-hidden rounded-xl border border-slate-700"
                style={{ clipPath: `inset(0 0 0 ${split * 100}%)` }}
              >
                <GrayCanvas gray={denoised} size={384} className="rounded-xl" />
              </div>
              {/* slider handle */}
              <div
                className="absolute inset-y-0 z-10 w-0.5 cursor-ew-resize bg-cyan-400"
                style={{ left: `${split * 100}%` }}
                onPointerDown={(e) => {
                  const el = e.currentTarget.parentElement!;
                  const move = (ev: PointerEvent) => {
                    const r = el.getBoundingClientRect();
                    setSplit(Math.min(0.97, Math.max(0.03, (ev.clientX - r.left) / r.width)));
                  };
                  const up = () => {
                    window.removeEventListener('pointermove', move);
                    window.removeEventListener('pointerup', up);
                  };
                  window.addEventListener('pointermove', move);
                  window.addEventListener('pointerup', up);
                }}
              >
                <div className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full bg-cyan-400 p-1.5 shadow-lg">
                  <SlidersHorizontal className="h-3 w-3 text-slate-900" />
                </div>
              </div>
              <span className="absolute left-2 top-2 rounded bg-slate-900/80 px-2 py-0.5 text-[10px] text-slate-300">
                Noisy input
              </span>
              <span className="absolute right-2 top-2 rounded bg-cyan-900/80 px-2 py-0.5 text-[10px] text-cyan-200">
                Denoised
              </span>
            </>
          ) : (
            <GrayCanvas
              gray={leftCanvas ?? rightCanvas}
              size={384}
              className="rounded-xl border border-slate-700"
            />
          )}
          {mode !== 'side' && (
            <span className="absolute left-2 top-2 rounded bg-slate-900/80 px-2 py-0.5 text-[10px] text-slate-300">
              {mode === 'denoise' ? 'Gaussian blur σ=' + sigma.toFixed(1) : mode === 'edges' ? 'Sobel gradient magnitude' : 'CLAHE equalized'}
            </span>
          )}
        </div>

        <div className="space-y-4">
          <Panel title="Noise & Denoising">
            <Slider
              label="Input noise σ"
              value={noise}
              min={0}
              max={0.35}
              step={0.01}
              onChange={setNoise}
              format={(v) => v.toFixed(2)}
            />
            <Slider
              label="Gaussian kernel σ"
              value={sigma}
              min={0.3}
              max={4}
              step={0.1}
              onChange={setSigma}
              format={(v) => v.toFixed(1) + ' px'}
            />
          </Panel>

          <Panel title="Edge Detection">
            <Slider
              label="CLAHE clip limit"
              value={clip}
              min={0.5}
              max={4}
              step={0.1}
              onChange={setClip}
              format={(v) => v.toFixed(1) + '×'}
            />
            <p className="mt-1 text-[11px] leading-relaxed text-slate-500">
              Sobel operators Gx/Gr are applied on the CLAHE-equalized image; the gradient magnitude
              highlights anatomical boundaries and lesion margins.
            </p>
          </Panel>

          <Panel title="Histogram">
            <Histogram gray={noisy} height={72} />
            <p className="mt-1 text-[11px] text-slate-500">Pixel intensity distribution of the current input.</p>
          </Panel>
        </div>
      </div>

      <p className="text-xs text-slate-500">
        Source: {sourceLabel}. All operations run on the 64×64 analysis buffer in real time.
      </p>
    </div>
  );
}

export function Panel({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="rounded-xl border border-slate-700/60 bg-slate-900/60 p-4">
      <h4 className="mb-3 text-xs font-semibold uppercase tracking-wider text-slate-400">{title}</h4>
      <div className="space-y-3">{children}</div>
    </div>
  );
}

export function Slider({
  label,
  value,
  min,
  max,
  step,
  onChange,
  format,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onChange: (v: number) => void;
  format?: (v: number) => string;
}) {
  const ref = useRef<HTMLDivElement>(null);
  void ref;
  return (
    <label className="block">
      <div className="mb-1 flex justify-between text-xs">
        <span className="text-slate-400">{label}</span>
        <span className="tabular-nums text-cyan-300">{format ? format(value) : value}</span>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="h-1.5 w-full cursor-pointer appearance-none rounded-full bg-slate-700 accent-cyan-400
          [&::-webkit-slider-thumb]:h-3.5 [&::-webkit-slider-thumb]:w-3.5 [&::-webkit-slider-thumb]:appearance-none
          [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-cyan-400"
      />
    </label>
  );
}
