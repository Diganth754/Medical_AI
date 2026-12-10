import * as tf from '@tensorflow/tfjs';
import { Gray } from './imaging';
import { IMG } from './types';

export async function initBackend(): Promise<string> {
  try {
    await tf.setBackend('webgl');
    await tf.ready();
  } catch {
    await tf.setBackend('cpu');
    await tf.ready();
  }
  return tf.getBackend();
}

/* ------------------------------------------------------------------ */
/* Dataset preparation                                                 */
/* ------------------------------------------------------------------ */

export interface DatasetSample {
  gray: Gray;
  classId: number;
}

export function toTensor(g: Gray): tf.Tensor4D {
  return tf.tensor4d(Array.from(g), [1, IMG, IMG, 1]) as tf.Tensor4D;
}

export function stackGrays(grays: Gray[]): tf.Tensor4D {
  const flat = new Float32Array(grays.length * IMG * IMG);
  grays.forEach((g, i) => flat.set(g, i * IMG * IMG));
  return tf.tensor4d(flat, [grays.length, IMG, IMG, 1]) as tf.Tensor4D;
}

/** Cheap GPU-side augmentation: random horizontal flips per-sample. */
export function augmentBatch(x: tf.Tensor4D, y: tf.Tensor): { x: tf.Tensor4D; y: tf.Tensor } {
  return tf.tidy(() => {
    const [b] = x.shape;
    const flips = tf.randomUniform([b], 0, 2, 'int32');
    const mask = flips
      .expandDims(1)
      .expandDims(2)
      .expandDims(3)
      .tile([1, IMG, IMG, 1])
      .greater(0);
    const flipped = tf.reverse(x, [2]);
    const out = (x as tf.Tensor).where(mask, flipped) as tf.Tensor4D;
    return { x: out, y };
  });
}

/* ------------------------------------------------------------------ */
/* Module 2 — CNN classifier                                           */
/* ------------------------------------------------------------------ */

export interface TrainHistory {
  loss: number[];
  acc: number[];
  valLoss: number[];
  valAcc: number[];
}

export function buildCNN(numClasses: number): tf.Sequential {
  const m = tf.sequential();
  m.add(
    tf.layers.conv2d({
      inputShape: [IMG, IMG, 1],
      filters: 16,
      kernelSize: 3,
      activation: 'relu',
      padding: 'same',
      kernelInitializer: 'heNormal',
    }),
  );
  m.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  m.add(
    tf.layers.conv2d({
      filters: 32,
      kernelSize: 3,
      activation: 'relu',
      padding: 'same',
      kernelInitializer: 'heNormal',
    }),
  );
  m.add(tf.layers.maxPooling2d({ poolSize: 2 }));
  m.add(tf.layers.dropout({ rate: 0.25 }));
  m.add(tf.layers.flatten());
  m.add(tf.layers.dense({ units: 64, activation: 'relu', kernelInitializer: 'heNormal' }));
  m.add(tf.layers.dropout({ rate: 0.3 }));
  m.add(tf.layers.dense({ units: numClasses, activation: 'softmax' }));
  m.compile({
    optimizer: tf.train.adam(0.003),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  });
  return m;
}

export async function trainCNN(
  model: tf.Sequential,
  x: tf.Tensor4D,
  labels: number[],
  numClasses: number,
  epochs: number,
  onEpoch: (h: TrainHistory) => void,
): Promise<void> {
  const ys = tf.oneHot(tf.tensor1d(labels, 'int32'), numClasses);
  const history: TrainHistory = { loss: [], acc: [], valLoss: [], valAcc: [] };
  await model.fit(x, ys, {
    epochs,
    batchSize: Math.min(16, x.shape[0]),
    shuffle: true,
    validationSplit: 0.15,
    callbacks: {
      onEpochEnd: async (_e, logs) => {
        history.loss.push(logs?.loss ?? 0);
        history.acc.push(logs?.acc ?? 0);
        history.valLoss.push(logs?.val_loss ?? 0);
        history.valAcc.push(logs?.val_acc ?? 0);
        onEpoch({ ...history });
        await tf.nextFrame();
      },
    },
  });
  ys.dispose();
}

export function predictClasses(model: tf.Sequential, x: tf.Tensor4D): number[][] {
  const p = model.predict(x) as tf.Tensor2D;
  const out = p.arraySync() as number[][];
  p.dispose();
  return out;
}

/* ------------------------------------------------------------------ */
/* Module 3 — Denoising autoencoder                                    */
/* ------------------------------------------------------------------ */

export function buildAutoencoder(): { encoderLatent: tf.LayersModel; ae: tf.LayersModel } {
  const inp = tf.input({ shape: [IMG, IMG, 1] });

  let t = tf.layers.conv2d({ filters: 16, kernelSize: 3, padding: 'same', activation: 'relu' }).apply(inp) as tf.SymbolicTensor;
  t = tf.layers.maxPooling2d({ poolSize: 2 }).apply(t) as tf.SymbolicTensor;
  t = tf.layers.conv2d({ filters: 8, kernelSize: 3, padding: 'same', activation: 'relu' }).apply(t) as tf.SymbolicTensor;
  // latent bottleneck at 8x8
  const latent = tf.layers.conv2d({ filters: 4, kernelSize: 3, padding: 'same', activation: 'relu', name: 'latent_bottleneck' }).apply(t) as tf.SymbolicTensor;

  let u = tf.layers.conv2dTranspose({ filters: 8, kernelSize: 3, padding: 'same', activation: 'relu' }).apply(latent) as tf.SymbolicTensor;
  u = tf.layers.conv2dTranspose({ filters: 16, kernelSize: 3, strides: 2, padding: 'same', activation: 'relu' }).apply(u) as tf.SymbolicTensor;
  const out = tf.layers
    .conv2dTranspose({ filters: 1, kernelSize: 3, padding: 'same', activation: 'sigmoid' })
    .apply(u) as tf.SymbolicTensor;

  const ae = tf.model({ inputs: inp, outputs: out });
  ae.compile({ optimizer: tf.train.adam(0.004), loss: 'meanSquaredError' });

  const encoderLatent = tf.model({ inputs: inp, outputs: latent });
  return { encoderLatent, ae };
}

export interface AnomalyReport {
  heatmap: Gray; // 0..1 normalized reconstruction error
  meanError: number;
  maxError: number;
  boxes: { x: number; y: number; w: number; h: number; score: number }[];
  lesionAreaMm2: number;
  borderColor: number; // pixels ignored near image border
}

/** Pixel-wise |input-output| with border margin ignored, thresholded into bounding boxes. */
export function computeAnomaly(
  input: Gray,
  recon: Gray,
  pixelMm: number,
  border = 5,
  threshold = 0.16,
): AnomalyReport {
  const n = IMG * IMG;
  const err = new Float32Array(n);
  let sum = 0;
  let max = 0;
  let maxCount = 0;
  for (let y = 0; y < IMG; y++) {
    for (let x = 0; x < IMG; x++) {
      const i = y * IMG + x;
      const inBorder = x < border || y < border || x >= IMG - border || y >= IMG - border;
      const e = inBorder ? 0 : Math.abs(input[i] - recon[i]);
      err[i] = e;
      if (!inBorder) {
        sum += e;
        if (e > max) max = e;
        if (e > threshold) maxCount++;
      }
    }
  }
  const meanError = sum / n;
  // normalize heatmap for display
  const heat = new Float32Array(n);
  for (let i = 0; i < n; i++) heat[i] = Math.min(1, err[i] / Math.max(0.25, max));

  // connected-component clustering on thresholded pixels
  const visited = new Uint8Array(n);
  const boxes: AnomalyReport['boxes'] = [];
  const minErr = (i: number) => err[i];
  for (let y = border; y < IMG - border; y++) {
    for (let x = border; x < IMG - border; x++) {
      const i = y * IMG + x;
      if (visited[i] || err[i] <= threshold) continue;
      // BFS
      let minX = x, maxX = x, minY = y, maxY = y, count = 0, peak = 0;
      const queue = [i];
      visited[i] = 1;
      while (queue.length) {
        const cur = queue.pop()!;
        const cy = Math.floor(cur / IMG);
        const cx = cur % IMG;
        count++;
        peak = Math.max(peak, minErr(cur));
        minX = Math.min(minX, cx); maxX = Math.max(maxX, cx);
        minY = Math.min(minY, cy); maxY = Math.max(maxY, cy);
        for (const [dx, dy] of [[1,0],[-1,0],[0,1],[0,-1],[1,1],[-1,1],[1,-1],[-1,-1]] as const) {
          const nx = cx + dx, ny = cy + dy;
          if (nx < border || ny < border || nx >= IMG - border || ny >= IMG - border) continue;
          const ni = ny * IMG + nx;
          if (!visited[ni] && err[ni] > threshold) {
            visited[ni] = 1;
            queue.push(ni);
          }
        }
      }
      if (count >= 12) {
        boxes.push({ x: minX, y: minY, w: maxX - minX + 1, h: maxY - minY + 1, score: peak });
      }
    }
  }
  boxes.sort((a, b) => b.score - a.score);

  const lesionAreaMm2 = boxes.reduce((acc, b) => acc + b.w * b.h, 0) * pixelMm * pixelMm;
  return { heatmap: heat, meanError, maxError: max, boxes: boxes.slice(0, 4), lesionAreaMm2, borderColor: border };
}

/* ------------------------------------------------------------------ */
/* Module 4 — Conditional GAN                                          */
/* ------------------------------------------------------------------ */

export function buildGenerator(numClasses: number) {
  const noise = tf.input({ shape: [16] });
  const label = tf.input({ shape: [numClasses] });
  const merged = tf.layers
    .concatenate()
    .apply([noise, label]) as tf.SymbolicTensor;
  let t = tf.layers
    .dense({ units: 8 * 8 * 32, activation: 'relu' })
    .apply(merged) as tf.SymbolicTensor;
  t = tf.layers.reshape({ targetShape: [8, 8, 32] }).apply(t) as tf.SymbolicTensor;
  t = tf.layers
    .conv2dTranspose({ filters: 32, kernelSize: 3, strides: 2, padding: 'same', activation: 'relu' })
    .apply(t) as tf.SymbolicTensor; // 16x16
  t = tf.layers
    .conv2dTranspose({ filters: 16, kernelSize: 3, strides: 2, padding: 'same', activation: 'relu' })
    .apply(t) as tf.SymbolicTensor; // 32x32
  t = tf.layers
    .conv2dTranspose({ filters: 16, kernelSize: 3, padding: 'same', activation: 'relu' })
    .apply(t) as tf.SymbolicTensor;
  const out = tf.layers
    .conv2dTranspose({ filters: 1, kernelSize: 3, padding: 'same', activation: 'sigmoid' })
    .apply(t) as tf.SymbolicTensor; // 64x64
  return tf.model({ inputs: [noise, label], outputs: out });
}

export function buildDiscriminator(numClasses: number) {
  const img = tf.input({ shape: [IMG, IMG, 1] });
  const label = tf.input({ shape: [numClasses] });
  let t = tf.layers.conv2d({ filters: 16, kernelSize: 3, strides: 2, padding: 'same' }).apply(img) as tf.SymbolicTensor;
  t = tf.layers.leakyReLU({ alpha: 0.2 }).apply(t) as tf.SymbolicTensor;
  t = tf.layers.conv2d({ filters: 32, kernelSize: 3, strides: 2, padding: 'same' }).apply(t) as tf.SymbolicTensor;
  t = tf.layers.leakyReLU({ alpha: 0.2 }).apply(t) as tf.SymbolicTensor;
  t = tf.layers.flatten().apply(t) as tf.SymbolicTensor;
  const merged = tf.layers.concatenate().apply([t, label]) as tf.SymbolicTensor;
  const out = tf.layers
    .dense({ units: 1, activation: 'sigmoid' })
    .apply(merged) as tf.SymbolicTensor;
  const d = tf.model({ inputs: [img, label], outputs: out });
  d.compile({ optimizer: tf.train.adam(0.0008), loss: 'binaryCrossentropy' });
  return d;
}

/* ------------------------------------------------------------------ */
/* Module 5 — DDPM diffusion                                           */
/* ------------------------------------------------------------------ */

export const DDPM_T = 15;

export function cosineSchedule(t: number): { abar: number } {
  const f = (x: number) => Math.cos(((x / DDPM_T + 0.008) / 1.008) * Math.PI * 0.5) ** 2;
  const abar = Math.min(1, Math.max(0, f(t) / f(0)));
  return { abar };
}

export function buildDenoiser(): tf.Sequential {
  // small U-Net-ish noise prediction net
  const m = tf.sequential();
  m.add(tf.layers.conv2d({ inputShape: [IMG, IMG, 2], filters: 24, kernelSize: 3, padding: 'same', activation: 'relu' }));
  m.add(tf.layers.conv2d({ filters: 24, kernelSize: 3, padding: 'same', activation: 'relu' }));
  m.add(tf.layers.conv2d({ filters: 1, kernelSize: 3, padding: 'same', activation: 'linear' }));
  m.compile({ optimizer: tf.train.adam(0.002), loss: 'meanSquaredError' });
  return m;
}

export function qSample(x0: Gray, t: number): Gray {
  const { abar } = cosineSchedule(t);
  const out = new Float32Array(x0.length);
  for (let i = 0; i < x0.length; i++) {
    out[i] = Math.sqrt(abar) * x0[i];
  }
  return out;
}
