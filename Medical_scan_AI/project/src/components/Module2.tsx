import { useEffect, useMemo, useState } from 'react';
import { Crosshair } from 'lucide-react';
import * as tf from '@tensorflow/tfjs';
import { Gray } from '@/lib/imaging';
import { predictClasses, stackGrays, toTensor } from '@/lib/models';
import { ModalityBundle } from '@/lib/trainer';
import { IMG, ModalityId, PATHOLOGY_CLASSES } from '@/lib/types';
import { GrayCanvas, LossCurves, Panel, ProbBar } from './shared';
import { Slider } from './Module1';

export interface Module2Props {
  modality: ModalityId;
  gray: Gray | null;
  sourceLabel: string;
  bundle: ModalityBundle | undefined;
  retraining: boolean;
}

export function Module2({ modality, gray, sourceLabel, bundle, retraining }: Module2Props) {
  const [probs, setProbs] = useState<number[] | null>(null);
  const [heatmapOn, setHeatmapOn] = useState(false);
  const [explainerScale, setExplainerScale] = useState(1);

  const classes = PATHOLOGY_CLASSES[modality];

  useEffect(() => {
    if (!bundle || !gray || retraining) {
      setProbs(null);
      return;
    }
    const t = toTensor(gray);
    try {
      const out = predictClasses(bundle.models.cnn, t);
      setProbs(out[0]);
    } finally {
      t.dispose();
    }
  }, [bundle, gray, retraining, modality]);

  const predicted = probs ? probs.indexOf(Math.max(...probs)) : -1;

  // occlusion sensitivity map: pixel importance via 8x8 patch occlusion
  const sensitivity = useMemo(() => {
    if (!bundle || !gray || !probs || !heatmapOn) return null;
    const model = bundle.models.cnn;
    const base = Math.max(...probs);
    const sens = new Float32Array(IMG * IMG);
    const patch = 6;
    const xs = tf.tidy(() => {
      const batches: Gray[] = [];
      for (let oy = 0; oy < IMG; oy += patch) {
        for (let ox = 0; ox < IMG; ox += patch) {
          const g = gray.slice();
          for (let y = oy; y < Math.min(IMG, oy + patch); y++) {
            for (let x = ox; x < Math.min(IMG, ox + patch); x++) g[y * IMG + x] = 0.5;
          }
          batches.push(g);
        }
      }
      return stackGrays(batches);
    });
    const preds = predictClasses(model, xs);
    xs.dispose();
    preds.forEach((p, i) => {
      const drop = base - p[predicted >= 0 ? predicted : 0];
      const oy = Math.floor(i / (IMG / patch)) * patch;
      const ox = (i % (IMG / patch)) * patch;
      for (let y = oy; y < Math.min(IMG, oy + patch); y++) {
        for (let x = ox; x < Math.min(IMG, ox + patch); x++) {
          sens[y * IMG + x] = Math.max(0, drop) * 6;
        }
      }
    });
    return sens;
  }, [bundle, gray, probs, heatmapOn, predicted]);

  // blend sensitivity as a red overlay canvas
  const sensGray = useMemo(() => {
    if (!sensitivity) return null;
    return sensitivity as unknown as Gray;
  }, [sensitivity]);

  const overlayFn = (ctx: CanvasRenderingContext2D, scale: number) => {
    if (!sensGray) return;
    const ov = document.createElement('canvas');
    ov.width = IMG;
    ov.height = IMG;
    const octx = ov.getContext('2d')!;
    const data = new Uint8ClampedArray(IMG * IMG * 4);
    for (let i = 0; i < IMG * IMG; i++) {
      const v = Math.min(1, sensGray[i] * explainerScale);
      data[i * 4] = Math.round(220 * v);
      data[i * 4 + 1] = Math.round(30 * v);
      data[i * 4 + 2] = Math.round(60 * v);
      data[i * 4 + 3] = Math.round(190 * v);
    }
    octx.putImageData(new ImageData(data, IMG, IMG), 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(ov, 0, 0, IMG * scale, IMG * scale);
  };

  const confidence = probs ? Math.max(...probs) : 0;

  return (
    <div className="grid gap-4 lg:grid-cols-[auto_1fr]">
      <div className="space-y-3">
        <div className="relative mx-auto w-fit">
          {heatmapOn && sensGray ? (
            <GrayCanvas gray={gray} size={288} className="rounded-xl border border-slate-700" overlay={overlayFn} />
          ) : (
            <GrayCanvas gray={gray} size={288} className="rounded-xl border border-slate-700" />
          )}
          {predicted >= 0 && probs && (
            <div className="absolute bottom-2 left-2 right-2 rounded-lg bg-slate-950/85 px-3 py-2 backdrop-blur">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-white">{classes[predicted]?.name}</span>
                <span className={confidence > 0.8 ? 'text-emerald-400' : confidence > 0.5 ? 'text-amber-400' : 'text-rose-400'}>
                  {(confidence * 100).toFixed(1)}% conf.
                </span>
              </div>
            </div>
          )}
        </div>
        <button
          onClick={() => setHeatmapOn(!heatmapOn)}
          className={`mx-auto flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
            heatmapOn ? 'bg-rose-500/20 text-rose-300 ring-1 ring-rose-400/50' : 'bg-slate-800/60 text-slate-400 hover:text-slate-200'
          }`}
        >
          <Crosshair className="h-3.5 w-3.5" />
          Occlusion saliency map
        </button>
      </div>

      <div className="space-y-4">
        <Panel title="Class probabilities">
          {probs ? (
            <div className="space-y-2">
              {classes.map((c) => (
                <ProbBar
                  key={c.id}
                  label={c.name}
                  p={probs[c.id]}
                  isPredicted={predicted === c.id}
                  abnormal={c.abnormal}
                />
              ))}
              <p className="pt-1 text-[11px] text-slate-500">
                <span className="text-rose-400">*</span> pathology class. Prediction from the trained
                softmax layer over the {sourceLabel.toLowerCase()}.
              </p>
            </div>
          ) : (
            <p className="text-xs text-slate-500">{retraining ? 'Retraining in progress…' : 'Waiting for model…'}</p>
          )}
        </Panel>

        {heatmapOn && (
          <Panel title="Saliency detail">
            <Slider
              label="Overlay intensity"
              value={explainerScale}
              min={0.5}
              max={4}
              step={0.1}
              onChange={setExplainerScale}
              format={(v) => v.toFixed(1) + '×'}
            />
            <p className="text-[11px] leading-relaxed text-slate-500">
              Occlusion sensitivity: 6×6 patches of the scan are masked and the drop in the predicted
              class probability is rendered in red. Hot regions are the pixels the CNN relies on most.
            </p>
          </Panel>
        )}

        <Panel title="Training curves">
          {bundle && bundle.history.loss.length > 1 ? (
            <>
              <LossCurves history={bundle.history} />
              <div className="mt-2 flex flex-wrap gap-4 text-[11px] text-slate-500">
                <span><span className="text-rose-400">━</span> training loss</span>
                <span><span className="text-orange-400">╌</span> validation loss</span>
                <span><span className="text-emerald-400">━</span> training accuracy</span>
                <span><span className="text-cyan-400">━</span> validation accuracy</span>
              </div>
            </>
          ) : (
            <p className="text-xs text-slate-500">Training history appears here after the first epoch.</p>
          )}
        </Panel>

        <p className="text-[11px] leading-relaxed text-slate-500">
          Architecture: Conv2D(16, 3×3, ReLU) → MaxPool(2×2) → Conv2D(32, 3×3, ReLU) → MaxPool(2×2)
          → Dropout(0.25) → Flatten → Dense(64, ReLU) → Dropout(0.3) → Dense({classes.length}, Softmax).
          Trained with Adam (lr 0.003), categorical cross-entropy, flip/rotation augmentation.
        </p>
      </div>
    </div>
  );
}
