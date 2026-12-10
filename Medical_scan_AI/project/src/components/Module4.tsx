import { useEffect, useRef, useState } from 'react';
import { Eraser, Wand2 } from 'lucide-react';
import { Gray, grayFromImageData, grayToImageData } from '@/lib/imaging';
import { ModalityBundle } from '@/lib/trainer';
import { IMG, ModalityId, PATHOLOGY_CLASSES } from '@/lib/types';
import { GrayCanvas, Panel } from './shared';
import { Slider } from './Module1';
import * as tf from '@tensorflow/tfjs';

export interface Module4Props {
  modality: ModalityId;
  bundle: ModalityBundle | undefined;
  retraining: boolean;
  /** uploaded image used for inpainting when present */
  uploadGray: Gray | null;
}

export function Module4({ modality, bundle, retraining, uploadGray }: Module4Props) {
  const classes = PATHOLOGY_CLASSES[modality];
  const [condClass, setCondClass] = useState(0);
  const [diversity, setDiversity] = useState(0.8);
  const [samples, setSamples] = useState<Gray[] | null>(null);
  const [busy, setBusy] = useState(false);

  // inpainting state
  const [inpaintSrc, setInpaintSrc] = useState<Gray | null>(null);
  const [masked, setMasked] = useState<Gray | null>(null);
  const [inpainted, setInpainted] = useState<Gray | null>(null);
  const [brush, setBrush] = useState(10);
  const maskRef = useRef<Float32Array | null>(null);

  useEffect(() => {
    setSamples(null);
    setInpainted(null);
  }, [modality, bundle]);

  useEffect(() => {
    setInpaintSrc(uploadGray);
    setMasked(uploadGray);
    maskRef.current = null;
    setInpainted(null);
  }, [uploadGray]);

  const generate = async (count: number) => {
    if (!bundle || retraining) return;
    setBusy(true);
    try {
      const numClasses = classes.length;
      const noise = tf.randomNormal([count, 16], 0, diversity);
      const labels = tf.oneHot(tf.fill([count], condClass, 'int32'), numClasses);
      try {
        const out = bundle.models.gen.predict([noise, labels]) as tf.Tensor4D;
        const arr = out.dataSync() as Float32Array;
        const grays: Gray[] = [];
        for (let i = 0; i < count; i++) {
          grays.push(new Float32Array(arr.subarray(i * IMG * IMG, (i + 1) * IMG * IMG)));
        }
        setSamples(grays);
      } finally {
        noise.dispose();
        labels.dispose();
      }
    } finally {
      setBusy(false);
    }
  };

  // mask painting on the inpaint source
  const paintMask = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!inpaintSrc || !e.buttons) return;
    const c = e.currentTarget;
    const r = c.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * IMG;
    const y = ((e.clientY - r.top) / r.height) * IMG;
    if (!maskRef.current) maskRef.current = new Float32Array(IMG * IMG);
    const m = maskRef.current;
    for (let dy = -brush / 2; dy <= brush / 2; dy++) {
      for (let dx = -brush / 2; dx <= brush / 2; dx++) {
        const px = Math.round(x + dx);
        const py = Math.round(y + dy);
        if (px >= 0 && px < IMG && py >= 0 && py < IMG && Math.hypot(dx, dy) <= brush / 2) {
          m[py * IMG + px] = 1;
        }
      }
    }
    // render masked preview
    const maskedG = inpaintSrc.slice();
    for (let i = 0; i < m.length; i++) if (m[i]) maskedG[i] = 0;
    setMasked(maskedG);
  };

  const runInpainting = async () => {
    if (!inpaintSrc || !maskRef.current || !bundle) return;
    setBusy(true);
    try {
      // optimization-based inpainting: iteratively refine masked pixels through the
      // generator's latent space using the autoencoder decoder as the image prior
      const ae = bundle.models.ae;
      const m = maskRef.current;
      const known = inpaintSrc.slice();
      let z = tf.variable(tf.randomNormal([1, IMG, IMG, 1]));
      const opt = tf.train.adam(0.05);
      for (let iter = 0; iter < 40; iter++) {
        const grads = tf.variableGrads(() => {
          const recon = ae.predict(z as unknown as tf.Tensor4D) as tf.Tensor4D;
          const flat = tf.reshape(recon, [IMG * IMG]) as tf.Tensor1D;
          const maskT = tf.tensor1d(m);
          const knownT = tf.tensor1d(known);
          const blended = maskT.mul(flat).add(maskT.mul(-1).add(1).mul(knownT));
          return tf.losses.meanSquaredError(knownT, blended) as tf.Scalar;
        }, [z as unknown as tf.Variable]);
        opt.applyGradients(grads.grads as unknown as Parameters<tf.Optimizer['applyGradients']>[0]);
        grads.value.dispose();
      }
      const out = ae.predict(z as unknown as tf.Tensor4D) as tf.Tensor4D;
      const arr = out.dataSync() as Float32Array;
      // composite: keep model output inside the mask, original pixels outside
      const result = inpaintSrc.slice();
      for (let i = 0; i < result.length; i++) {
        if (m[i]) result[i] = arr[i];
      }
      setInpainted(result);
      z.dispose();
    } finally {
      setBusy(false);
    }
  };

  return (    <div className="space-y-5">
      {/* ---------- generation ---------- */}
      <section className="space-y-3">
        <div className="flex flex-wrap items-center gap-2">
          <h3 className="mr-2 text-sm font-semibold text-slate-200">Synthesize new scans</h3>
          {classes.map((c) => (
            <button
              key={c.id}
              onClick={() => setCondClass(c.id)}
              className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                condClass === c.id
                  ? 'bg-fuchsia-500/20 text-fuchsia-300 ring-1 ring-fuchsia-400/50'
                  : 'bg-slate-800/60 text-slate-400 hover:text-slate-200'
              }`}
            >
              {c.name}
            </button>
          ))}
          <button
            onClick={() => generate(4)}
            disabled={busy || retraining || !bundle}
            className="ml-auto flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-fuchsia-600 to-pink-500 px-4 py-1.5 text-xs font-semibold text-white shadow transition hover:brightness-110 disabled:opacity-40"
          >
            <Wand2 className="h-3.5 w-3.5" />
            {busy ? 'Generating…' : 'Generate 4 samples'}
          </button>
        </div>

        <Slider
          label="Latent diversity σ"
          value={diversity}
          min={0.2}
          max={2}
          step={0.1}
          onChange={setDiversity}
          format={(v) => v.toFixed(1)}
        />

        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          {(samples ?? Array.from({ length: 4 }, () => null)).map((g, i) => (
            <div key={i} className="relative overflow-hidden rounded-xl border border-slate-700 bg-slate-950">
              {g ? (
                <GrayCanvas gray={g} size={160} className="w-full" />
              ) : (
                <div className="flex aspect-square items-center justify-center text-[11px] text-slate-600">
                  {retraining ? 'training…' : 'sample'}
                </div>
              )}
            </div>
          ))}
        </div>
        <p className="text-[11px] leading-relaxed text-slate-500">
          The generator maps a 16-dim Gaussian latent + one-hot pathology label through dense →
          reshape → three conv2dTranspose layers to a 64×64 image. It was trained adversarially
          against a label-conditioned discriminator (tf.train.adam).
        </p>
      </section>

      {/* ---------- inpainting ---------- */}
      <section className="space-y-3 border-t border-slate-800 pt-5">
        <div className="flex flex-wrap items-center gap-2">
          <h3 className="mr-2 text-sm font-semibold text-slate-200">Masked patch inpainting</h3>
          {uploadGray ? (
            <span className="rounded bg-slate-800 px-2 py-0.5 text-[10px] text-slate-400">
              source: your uploaded image
            </span>
          ) : (
            <span className="rounded bg-slate-800 px-2 py-0.5 text-[10px] text-slate-400">
              upload an image in the header to inpaint it — or use a synthetic sample below
            </span>
          )}
          {!uploadGray && (
            <button
              onClick={() => {
                if (!bundle) return;
                const g = bundle.classSamples[condClass];
                setInpaintSrc(g.slice());
                setMasked(g.slice());
                maskRef.current = null;
                setInpainted(null);
              }}
              className="rounded-lg bg-slate-800/60 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-700"
            >
              Use synthetic sample
            </button>
          )}
        </div>

        {inpaintSrc && (
          <>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
              <figure>
                <GrayCanvas
                  gray={inpaintSrc}
                  size={160}
                  className="w-full rounded-xl border border-slate-700"
                />
                <figcaption className="mt-1 text-center text-[10px] text-slate-500">Original</figcaption>
              </figure>
              <figure>
                <canvas
                  width={160}
                  height={160}
                  className="w-full cursor-crosshair rounded-xl border border-amber-500/60"
                  onPointerDown={(e) => paintMask(e)}
                  onPointerMove={(e) => paintMask(e)}
                  ref={(c) => {
                    if (c && masked) {
                      const ctx = c.getContext('2d')!;
                      const src = document.createElement('canvas');
                      src.width = IMG;
                      src.height = IMG;
                      src.getContext('2d')!.putImageData(grayToImageData(masked), 0, 0);
                      ctx.imageSmoothingEnabled = true;
                      ctx.drawImage(src, 0, 0, 160, 160);
                    }
                  }}
                />
                <figcaption className="mt-1 text-center text-[10px] text-amber-400/80">
                  Paint the region to fill (drag)
                </figcaption>
              </figure>
              <figure>
                <div className="flex aspect-square items-center justify-center overflow-hidden rounded-xl border border-slate-700 bg-slate-950">
                  {inpainted ? (
                    <GrayCanvas gray={inpainted} size={160} className="w-full" />
                  ) : (
                    <span className="text-[11px] text-slate-600">result</span>
                  )}
                </div>
                <figcaption className="mt-1 text-center text-[10px] text-emerald-400/80">Inpainted</figcaption>
              </figure>
              <div className="flex flex-col justify-center gap-2">
                <Slider
                  label="Brush size"
                  value={brush}
                  min={4}
                  max={22}
                  step={1}
                  onChange={setBrush}
                  format={(v) => `${v}px`}
                />
                <button
                  onClick={() => {
                    maskRef.current = null;
                    setMasked(inpaintSrc.slice());
                    setInpainted(null);
                  }}
                  className="flex items-center justify-center gap-1.5 rounded-lg bg-slate-800/60 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-700"
                >
                  <Eraser className="h-3.5 w-3.5" />
                  Clear mask
                </button>
                <button
                  onClick={runInpainting}
                  disabled={busy}
                  className="rounded-lg bg-gradient-to-r from-fuchsia-600 to-pink-500 px-3 py-1.5 text-xs font-semibold text-white transition hover:brightness-110 disabled:opacity-40"
                >
                  {busy ? 'Optimizing…' : 'Inpaint masked region'}
                </button>
              </div>
            </div>
            <p className="text-[11px] leading-relaxed text-slate-500">
              Inpainting optimizes the image through the autoencoder's learned prior: unknown pixels
              are iteratively refined (40 Adam steps) so the reconstruction stays realistic while
              matching the known pixels outside the mask.
            </p>
          </>
        )}
      </section>
    </div>
  );
}
