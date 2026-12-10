import * as tf from '@tensorflow/tfjs';
import { Gray } from './imaging';
import {
  DDPM_T,
  buildAutoencoder,
  buildCNN,
  buildDenoiser,
  buildDiscriminator,
  buildGenerator,
  initBackend,
  stackGrays,
  trainCNN,
  TrainHistory,
} from './models';
import { drawScan, drawScanPixels } from './synthetic';
import { IMG, ModalityId, PATHOLOGY_CLASSES } from './types';

export interface TrainedModels {
  cnn: tf.Sequential;
  ae: tf.LayersModel;
  gen: tf.LayersModel;
  disc: tf.LayersModel;
  denoiser: tf.Sequential;
}

export interface TrainingStatus {
  phase: 'idle' | 'training' | 'ready';
  step: string;
  progress: number;
  backend: string;
  history?: TrainHistory;
}

export interface ModalityBundle {
  models: TrainedModels;
  classSamples: Gray[];
  history: TrainHistory;
}

const bundles: Partial<Record<ModalityId, ModalityBundle>> = {};

export function getBundle(m: ModalityId): ModalityBundle | undefined {
  return bundles[m];
}

export interface TrainProgressCB {
  (step: string, progress: number, history?: TrainHistory): void;
}

/** Deterministic RNG so retraining is reproducible per modality. */
function rng(seed: number) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

/**
 * Train all four model families for a modality end-to-end (~4s on WebGL).
 * Every model is a real tf.LayersModel trained with backprop in the browser.
 */
export async function trainModality(
  modality: ModalityId,
  onProgress: TrainProgressCB,
): Promise<ModalityBundle> {
  const backend = await initBackend();
  const classes = PATHOLOGY_CLASSES[modality];
  const numClasses = classes.length;
  const rnd = rng(modality.length * 2654435761 + 17);

  // ---------------- dataset ----------------
  const perClass = 14;
  const grays: Gray[] = [];
  const labels: number[] = [];
  onProgress('Synthesizing training scans', 0.02);
  await tf.nextFrame();
  for (let c = 0; c < numClasses; c++) {
    for (let i = 0; i < perClass; i++) {
      grays.push(drawScanPixels(modality, c, Math.floor(rnd() * 1e9)) as Gray);
      labels.push(c);
    }
  }

  // noisy inputs for the denoising autoencoder
  const noisyGrays: Gray[] = grays.map((g) => {
    const n = new Float32Array(g.length);
    for (let i = 0; i < g.length; i++) n[i] = Math.min(1, Math.max(0, g[i] + (rnd() - 0.5) * 0.35));
    return n;
  });

  // ---------------- CNN classifier ----------------
  onProgress('Training CNN classifier', 0.08);
  await tf.nextFrame();
  const cnn = buildCNN(numClasses);
  const x = stackGrays(grays);
  let history: TrainHistory = { loss: [], acc: [], valLoss: [], valAcc: [] };
  await trainCNN(cnn, x, labels, numClasses, 10, (h) => {
    history = h;
    onProgress('Training CNN classifier', 0.08 + 0.44 * (h.loss.length / 10), h);
  });

  // ---------------- denoising autoencoder ----------------
  onProgress('Training denoising autoencoder', 0.55);
  await tf.nextFrame();
  const { ae } = buildAutoencoder();
  const xNoisy = stackGrays(noisyGrays);
  const xClean = stackGrays(grays);
  await ae.fit(xNoisy, xClean, {
    epochs: 10,
    batchSize: 16,
    shuffle: true,
    callbacks: {
      onEpochEnd: async (epoch) => {
        onProgress('Training denoising autoencoder', 0.55 + 0.2 * ((epoch + 1) / 10), history);
        await tf.nextFrame();
      },
    },
  });

  // ---------------- conditional GAN ----------------
  onProgress('Training conditional GAN', 0.77);
  await tf.nextFrame();
  const gen = buildGenerator(numClasses);
  const disc = buildDiscriminator(numClasses);
  const gOpt = tf.train.adam(0.002);
  const batch = 12;
  const latentDim = 16;
  const realLabels = tf.ones([batch, 1]);
  const fakeLabels = tf.zeros([batch, 1]);
  const dLabels = tf.concat([realLabels, fakeLabels], 0);
  for (let iter = 0; iter < 14; iter++) {
    // --- discriminator step ---
    {
      const noise = tf.randomNormal([batch, latentDim]);
      const cls = tf.randomUniform([batch], 0, numClasses, 'int32');
      const lab = tf.oneHot(cls, numClasses);
      const fake = gen.predict([noise, lab]) as tf.Tensor4D;
      const realArr = new Float32Array(batch * IMG * IMG);
      for (let b = 0; b < batch; b++) {
        realArr.set(grays[Math.floor(rnd() * grays.length)], b * IMG * IMG);
      }
      const real = tf.tensor4d(realArr, [batch, IMG, IMG, 1]);
      const inp = tf.concat([real, fake], 0) as tf.Tensor4D;
      const labIn = tf.concat([lab, lab], 0);
      real.dispose();
      fake.dispose();
      await disc.trainOnBatch([inp, labIn], dLabels);
      inp.dispose();
      labIn.dispose();
      noise.dispose();
      lab.dispose();
      cls.dispose();
    }

    // --- generator step (fool the discriminator) ---
    const gLoss = tf.variableGrads(() => {
      const noise = tf.randomNormal([batch, latentDim]) as tf.Tensor2D;
      const cls = tf.randomUniform([batch], 0, numClasses, 'int32');
      const lab = tf.oneHot(cls, numClasses);
      const fake = gen.apply([noise, lab]) as tf.Tensor4D;
      const verdict = disc.apply([fake, lab]) as tf.Tensor2D;
      return tf.losses.meanSquaredError(tf.onesLike(verdict), verdict) as tf.Scalar;
    }, gen.getWeights(true) as tf.Variable[]);
    gOpt.applyGradients(gLoss.grads as unknown as Parameters<tf.Optimizer['applyGradients']>[0]);
    gLoss.value.dispose();
    await tf.nextFrame();
  }
  realLabels.dispose();
  fakeLabels.dispose();
  dLabels.dispose();

  // ---------------- DDPM noise-prediction net ----------------
  onProgress('Training diffusion denoiser', 0.9);
  await tf.nextFrame();
  const denoiser = buildDenoiser();
  for (let epoch = 0; epoch < 40; epoch++) {
    const bi = Math.floor(rnd() * grays.length);
    const t = Math.floor(rnd() * DDPM_T) + 1;
    const abar = Math.cos(((t / DDPM_T + 0.008) / 1.008) * Math.PI * 0.5) ** 2;
    const x0 = grays[bi];
    const noise = new Float32Array(IMG * IMG);
    for (let i = 0; i < noise.length; i++) noise[i] = (rnd() + rnd() + rnd() - 1.5) * 0.7;
    const xNoisyStep = new Float32Array(IMG * IMG);
    for (let i = 0; i < x0.length; i++) {
      xNoisyStep[i] = Math.sqrt(abar) * x0[i] + Math.sqrt(1 - abar) * noise[i];
    }
    {
      const xt = tf.tensor4d(xNoisyStep, [1, IMG, IMG, 1]);
      const tIn = tf.fill([1, IMG, IMG, 1], t / DDPM_T) as tf.Tensor4D;
      const inp = tf.concat([xt, tIn], 3) as tf.Tensor4D;
      const target = tf.tensor4d(noise, [1, IMG, IMG, 1]);
      await denoiser.trainOnBatch(inp, target);
      xt.dispose();
      tIn.dispose();
      inp.dispose();
      target.dispose();
    }
    if (epoch % 8 === 0) {
      onProgress('Training diffusion denoiser', 0.9 + 0.1 * (epoch / 40));
      await tf.nextFrame();
    }
  }

  x.dispose();
  xNoisy.dispose();
  xClean.dispose();

  const classSamples = classes.map((_c, i) => drawScanPixels(modality, i, 4200 + i * 77) as Gray);
  const bundle: ModalityBundle = {
    models: { cnn, ae, gen, disc, denoiser },
    classSamples,
    history,
  };
  bundles[modality] = bundle;
  onProgress('Ready', 1, history);
  void backend;
  return bundle;
}
