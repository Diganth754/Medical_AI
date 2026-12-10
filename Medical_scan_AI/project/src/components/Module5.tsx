import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Play, RotateCcw, Waves } from 'lucide-react';
import { Gray } from '@/lib/imaging';
import { DDPM_T } from '@/lib/models';
import { ModalityBundle } from '@/lib/trainer';
import { IMG, ModalityId } from '@/lib/types';
import { GrayCanvas, Panel } from './shared';
import * as tf from '@tensorflow/tfjs';

export interface Module5Props {
  modality: ModalityId;
  bundle: ModalityBundle | undefined;
  retraining: boolean;
  /** starting image for the forward process (uploaded or synthetic) */
  baseGray: Gray | null;
  baseLabel: string;
}

function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function cosAbars(): number[] {
  const f = (x: number) => Math.cos(((x / DDPM_T + 0.008) / 1.008) * Math.PI * 0.5) ** 2;
  const f0 = f(0);
  return Array.from({ length: DDPM_T + 1 }, (_v, t) => Math.min(1, Math.max(0, f(t) / f0)));
}

export function Module5({ modality, bundle, retraining, baseGray, baseLabel }: Module5Props) {
  const [t, setT] = useState(DDPM_T); // scrubber position: 0=clean, T=pure noise
  const [noisySeries, setNoisySeries] = useState<Gray[] | null>(null);
  const [reverseSeries, setReverseSeries] = useState<Gray[] | null>(null);
  const [direction, setDirection] = useState<'forward' | 'reverse'>('forward');
  const [playing, setPlaying] = useState(false);
  const [busy, setBusy] = useState(false);
  const playRef = useRef<number | null>(null);

  const abars = useMemo(cosAbars, []);

  // Precompute forward noised series with fixed noise per base image
  useEffect(() => {
    if (!baseGray) {
      setNoisySeries(null);
      return;
    }
    const r = rng(baseGray[0] * 1e6 + 7);
    const noises = new Float32Array(IMG * IMG);
    for (let i = 0; i < noises.length; i++) noises[i] = (r() + r() + r() - 1.5) * 0.7;
    const series: Gray[] = [];
    for (let step = 0; step <= DDPM_T; step++) {
      const a = abars[step];
      const g = new Float32Array(IMG * IMG);
      for (let i = 0; i < g.length; i++) {
        g[i] = Math.min(1, Math.max(0, Math.sqrt(a) * baseGray[i] + Math.sqrt(1 - a) * noises[i]));
      }
      series.push(g);
    }
    setNoisySeries(series);
  }, [baseGray, abars]);

  const runReverse = useCallback(async () => {
    if (!bundle || retraining) return;
    setBusy(true);
    try {
      const denoiser = bundle.models.denoiser;
      const r = rng(99 + modality.length);
      // start from pure noise scaled to the data range
      let x = tf.randomNormal([1, IMG, IMG, 1], 0.5, 0.5);
      const steps: Gray[] = [];
      const snap = () => {
        const arr = x.dataSync() as Float32Array;
        const g = new Float32Array(IMG * IMG);
        for (let i = 0; i < g.length; i++) g[i] = Math.min(1, Math.max(0, (arr[i] + 1) / 2));
        steps.push(g);
      };
      for (let step = DDPM_T; step >= 0; step--) {
        const abar = abars[step];
        const tIn = tf.fill([1, IMG, IMG, 1], step / DDPM_T) as tf.Tensor4D;
        const inp = tf.concat([x as tf.Tensor4D, tIn], 3) as tf.Tensor4D;
        const predNoise = denoiser.predict(inp) as tf.Tensor4D;
        // one DDIM-like step toward x_{t-1}
        const xPrev = tf.tidy(() => {
          const x0 = x.sub(predNoise.mul(Math.sqrt(1 - abar))).div(Math.sqrt(Math.max(abar, 1e-3)));
          const prevAbar = abars[Math.max(0, step - 1)];
          return x0.mul(Math.sqrt(prevAbar)).add(predNoise.mul(Math.sqrt(1 - prevAbar)));
        });
        x.dispose();
        tIn.dispose();
        inp.dispose();
        predNoise.dispose();
        x = xPrev as tf.Tensor<tf.Rank>;
        void r;
      }
      snap();
      setReverseSeries(steps);
      setDirection('reverse');
      setT(0);
    } finally {
      setBusy(false);
    }
  }, [bundle, retraining, modality, abars]);

  // playback animation along the scrubber
  useEffect(() => {
    if (!playing) {
      if (playRef.current) window.clearInterval(playRef.current);
      return;
    }
    playRef.current = window.setInterval(() => {
      setT((prev) => {
        const next = prev + (direction === 'forward' ? 1 : -1);
        if (next >= DDPM_T) {
          setDirection('reverse');
          return DDPM_T;
        }
        if (next <= 0) {
          setPlaying(false);
          return 0;
        }
        return next;
      });
    }, 350);
    return () => {
      if (playRef.current) window.clearInterval(playRef.current);
    };
  }, [playing, direction]);

  const currentNoisy = noisySeries?.[t] ?? null;
  const currentReverse = reverseSeries ? reverseSeries[Math.min(reverseSeries.length - 1, DDPM_T - t)] ?? reverseSeries[0] : null;
  const displayGray = direction === 'forward' ? currentNoisy : currentReverse ?? currentNoisy;

  return (
    <div className="space-y-5">
      <div className="grid gap-4 lg:grid-cols-[auto_1fr]">
        <div className="space-y-3">
          <div className="relative mx-auto w-fit">
            <GrayCanvas gray={displayGray} size={288} className="rounded-xl border border-slate-700" />
            <div className="absolute left-2 top-2 rounded bg-slate-900/80 px-2 py-0.5 text-[10px] text-slate-300">
              t = {t} / {DDPM_T} {direction === 'forward' ? '(forward noise)' : '(reverse denoise)'}
            </div>
          </div>

          {/* scrubber */}
          <div className="mx-auto w-full max-w-[288px]">
            <input
              type="range"
              min={0}
              max={DDPM_T}
              step={1}
              value={t}
              onChange={(e) => {
                setPlaying(false);
                setT(parseInt(e.target.value));
              }}
              className="h-2 w-full cursor-pointer appearance-none rounded-full bg-gradient-to-r from-cyan-500 via-slate-700 to-slate-900 accent-cyan-400
                [&::-webkit-slider-thumb]:h-4 [&::-webkit-slider-thumb]:w-4 [&::-webkit-slider-thumb]:appearance-none
                [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-cyan-400 [&::-webkit-slider-thumb]:shadow"
            />
            <div className="mt-1 flex justify-between text-[10px] text-slate-500">
              <span>t=0 clean scan</span>
              <span>t={DDPM_T} pure noise</span>
            </div>
          </div>

          <div className="flex flex-wrap justify-center gap-2">
            <button
              onClick={() => {
                setDirection('forward');
                setT(0);
                setPlaying(true);
              }}
              className="flex items-center gap-1.5 rounded-lg bg-cyan-500/20 px-3 py-1.5 text-xs font-medium text-cyan-300 ring-1 ring-cyan-400/40 hover:bg-cyan-500/30"
            >
              <Play className="h-3.5 w-3.5" />
              Play forward
            </button>
            <button
              onClick={runReverse}
              disabled={busy || retraining || !bundle}
              className="flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-violet-600 to-fuchsia-500 px-3 py-1.5 text-xs font-semibold text-white transition hover:brightness-110 disabled:opacity-40"
            >
              <Waves className="h-3.5 w-3.5" />
              {busy ? 'Denoising…' : 'Run reverse diffusion'}
            </button>
            <button
              onClick={() => {
                setReverseSeries(null);
                setDirection('forward');
                setT(DDPM_T);
              }}
              className="flex items-center gap-1.5 rounded-lg bg-slate-800/60 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-700"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset
            </button>
          </div>
        </div>

        <div className="space-y-4">
          <Panel title="Noise schedule (cosine ᾱ)">
            <div className="flex h-16 items-end gap-0.5">
              {abars.map((a, i) => (
                <button
                  key={i}
                  onClick={() => {
                    setPlaying(false);
                    setDirection('forward');
                    setT(i);
                  }}
                  className={`flex-1 rounded-t transition ${i === t ? 'bg-cyan-400' : 'bg-slate-700 hover:bg-slate-600'}`}
                  style={{ height: `${Math.max(6, a * 100)}%` }}
                  title={`t=${i}, ᾱ=${a.toFixed(3)}`}
                />
              ))}
            </div>
            <p className="text-[11px] leading-relaxed text-slate-500">
              Forward process: q(x_t | x_0) = √ᾱ_t·x_0 + √(1−ᾱ_t)·ε. Click a bar to jump to that
              timestep. The noise-prediction network (3-layer conv net conditioned on t via a
              timestep channel) was trained with MSE against the true Gaussian noise ε.
            </p>
          </Panel>

          <Panel title="Reverse trajectory">
            {reverseSeries ? (
              <div className="grid grid-cols-4 gap-2 sm:grid-cols-6">
                {reverseSeries.map((g, i) => (
                  <button
                    key={i}
                    onClick={() => {
                      setDirection('reverse');
                      setT(DDPM_T - i < 0 ? 0 : DDPM_T - i);
                    }}
                    className={`overflow-hidden rounded border transition ${
                      DDPM_T - i === t ? 'border-cyan-400' : 'border-slate-700 hover:border-slate-500'
                    }`}
                  >
                    <GrayCanvas gray={g} size={80} className="w-full" />
                    <div className="bg-slate-900/80 py-0.5 text-center text-[9px] text-slate-500">
                      t={DDPM_T - i}
                    </div>
                  </button>
                ))}
              </div>
            ) : (
              <p className="text-xs text-slate-500">
                Run reverse diffusion to watch the network denoise pure noise into a {baseLabel.toLowerCase()} step by step.
              </p>
            )}
          </Panel>

          <p className="text-[11px] leading-relaxed text-slate-500">
            Starting image: {baseLabel}. T = {DDPM_T} diffusion timesteps with a cosine schedule;
            reverse sampling uses DDIM-style updates x_{t-1} = √ᾱ·x̂₀ + √(1−ᾱ)·ε̂_θ(x_t, t).
          </p>
        </div>
      </div>
    </div>
  );
}
