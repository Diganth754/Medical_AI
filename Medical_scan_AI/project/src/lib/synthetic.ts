import { IMG, MODALITIES, ModalityId, PATHOLOGY_CLASSES } from './types';

export interface GeneratedScan {
  label: string;
  classId: number;
  modality: ModalityId;
  abnormal: boolean;
  /** lesion center + radius in pixels, for anomaly detection ground truth */
  lesion?: { cx: number; cy: number; r: number };
  seed: number;
}

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

type Pix = Float32Array; // length IMG*IMG, values 0..1

function idx(x: number, y: number) {
  return y * IMG + x;
}

/** Soft-draw an ellipse blob with smooth falloff. */
function addBlob(
  px: Pix,
  cx: number,
  cy: number,
  rx: number,
  ry: number,
  intensity: number,
  falloff = 2.2,
) {
  const x0 = Math.max(0, Math.floor(cx - rx * falloff));
  const x1 = Math.min(IMG - 1, Math.ceil(cx + rx * falloff));
  const y0 = Math.max(0, Math.floor(cy - ry * falloff));
  const y1 = Math.min(IMG - 1, Math.ceil(cy + ry * falloff));
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const dx = (x - cx) / rx;
      const dy = (y - cy) / ry;
      const d = Math.sqrt(dx * dx + dy * dy);
      if (d < falloff) {
        const v = Math.cos((d / falloff) * (Math.PI / 2)) ** 1.5;
        px[idx(x, y)] += intensity * v;
      }
    }
  }
}

function radialRim(px: Pix, cx: number, cy: number, r: number, intensity: number, thickness: number) {
  for (let y = 0; y < IMG; y++) {
    for (let x = 0; x < IMG; x++) {
      const d = Math.hypot(x - cx, y - cy);
      const t = 1 - Math.min(1, Math.abs(d - r) / thickness);
      if (t > 0) px[idx(x, y)] += intensity * t;
    }
  }
}

function addNoise(px: Pix, rnd: () => number, amount: number) {
  for (let i = 0; i < px.length; i++) px[i] += (rnd() - 0.5) * amount;
}

function normalize(px: Pix) {
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < px.length; i++) {
    if (px[i] < min) min = px[i];
    if (px[i] > max) max = px[i];
  }
  const range = max - min || 1;
  for (let i = 0; i < px.length; i++) px[i] = (px[i] - min) / range;
}

function clamp01(px: Pix) {
  for (let i = 0; i < px.length; i++) px[i] = Math.min(1, Math.max(0, px[i]));
}

/* ---------------- MRI ---------------- */
function drawMRI(classId: number, rnd: () => number): { px: Pix; lesion?: GeneratedScan['lesion'] } {
  const px = new Float32Array(IMG * IMG);
  const cx = IMG / 2 + (rnd() - 0.5) * 4;
  const cy = IMG / 2 + (rnd() - 0.5) * 4;
  const R = 26 + rnd() * 2;

  // skull rim + brain ellipse
  radialRim(px, cx, cy, R + 1.5, 0.85, 1.6);
  addBlob(px, cx, cy, R, R * 0.92, 0.55);

  // brain folds: symmetric gyri
  for (let i = 0; i < 10; i++) {
    const side = i % 2 === 0 ? -1 : 1;
    const gx = cx + side * (5 + rnd() * 14);
    const gy = cy - 18 + rnd() * 34;
    addBlob(px, gx, gy, 1.5 + rnd() * 2.5, 1.2 + rnd() * 2, -0.14, 1.6);
  }

  // ventricles (dark, symmetric)
  addBlob(px, cx - 5, cy + 1, 3.2, 6.5, -0.3);
  addBlob(px, cx + 5, cy + 1, 3.2, 6.5, -0.3);

  let lesion: GeneratedScan['lesion'] | undefined;

  if (classId === 1) {
    // Glioma: irregular necrotic mass deep in one hemisphere
    const lx = cx + (rnd() < 0.5 ? -1 : 1) * (9 + rnd() * 6);
    const ly = cy + (rnd() - 0.5) * 14;
    const lr = 6.5 + rnd() * 3;
    addBlob(px, lx, ly, lr * 1.25, lr, 0.5);
    addBlob(px, lx + lr * 0.3, ly + lr * 0.2, lr * 0.55, lr * 0.5, -0.35); // necrotic core
    addBlob(px, lx, ly, lr * 1.7, lr * 1.55, 0.12); // edema halo
    lesion = { cx: lx, cy: ly, r: lr * 1.4 };
  } else if (classId === 2) {
    // Meningioma: rounded extra-axial mass near skull rim
    const ang = (rnd() - 0.5) * Math.PI * 0.7 + (rnd() < 0.5 ? Math.PI * 0.25 : -Math.PI * 0.25);
    const lx = cx + Math.cos(ang) * (R - 6);
    const ly = cy + Math.sin(ang) * (R - 6) * 0.92;
    const lr = 5.5 + rnd() * 2.5;
    addBlob(px, lx, ly, lr, lr * 0.9, 0.62);
    addBlob(px, lx, ly, lr * 0.55, lr * 0.5, 0.3);
    lesion = { cx: lx, cy: ly, r: lr };
  } else if (classId === 3) {
    // Pituitary: midline sellar mass, lower center
    const lr = 4.5 + rnd() * 2;
    const ly = cy + R * 0.62;
    addBlob(px, cx, ly, lr * 1.3, lr, 0.6);
    addBlob(px, cx, ly, lr * 0.6, lr * 0.5, 0.35);
    lesion = { cx, cy: ly, r: lr * 1.2 };
  }

  addNoise(px, rnd, 0.055);
  normalize(px);
  return { px, lesion };
}

/* ---------------- Chest X-ray ---------------- */
function drawXray(classId: number, rnd: () => number): { px: Pix; lesion?: GeneratedScan['lesion'] } {
  const px = new Float32Array(IMG * IMG);
  const cx = IMG / 2;

  // thorax background: dark air, brighter soft tissue torso
  addBlob(px, cx, IMG / 2, 26, 30, 0.28);

  // spine (vertical bright bar) + ribs
  addBlob(px, cx, IMG / 2, 3, 24, 0.5);
  for (let i = 0; i < 7; i++) {
    const ry = 12 + i * 7 + (rnd() - 0.5) * 1.5;
    for (const side of [-1, 1]) {
      for (let t = 0; t <= 1; t += 0.05) {
        const x = cx + side * (4 + t * 21);
        const y = ry + t * t * 6;
        const xi = Math.round(x);
        const yi = Math.round(y);
        if (xi >= 0 && xi < IMG && yi >= 0 && yi < IMG) px[idx(xi, yi)] += 0.22 * (1 - t * 0.6);
      }
    }
  }

  // lung fields (darker)
  addBlob(px, cx - 13, IMG / 2 + 1, 9.5, 17, -0.22);
  addBlob(px, cx + 13, IMG / 2 + 1, 9.5, 17, -0.22);

  // mediastinum / heart
  addBlob(px, cx + 3, IMG / 2 + 8, 8, 10, 0.45);
  addBlob(px, cx - 4, IMG / 2 - 8, 5, 6, 0.42); // aortic arch region

  let lesion: GeneratedScan['lesion'] | undefined;

  if (classId === 1) {
    // Pneumonia opacity: diffuse fluffy consolidation in one lung field
    const side = rnd() < 0.5 ? -1 : 1;
    const lx = cx + side * 13 + (rnd() - 0.5) * 4;
    const ly = IMG / 2 + 4 + (rnd() - 0.5) * 8;
    const lr = 8 + rnd() * 3;
    addBlob(px, lx, ly, lr * 1.35, lr, 0.4, 2.8);
    addBlob(px, lx + lr * 0.4, ly - lr * 0.3, lr * 0.8, lr * 0.7, 0.3, 2.8);
    lesion = { cx: lx, cy: ly, r: lr * 1.3 };
  } else if (classId === 2) {
    // Nodule: small well-circumscribed dense round lesion
    const side = rnd() < 0.5 ? -1 : 1;
    const lx = cx + side * (10 + rnd() * 5);
    const ly = IMG / 2 - 6 + rnd() * 12;
    const lr = 2.6 + rnd() * 1.6;
    addBlob(px, lx, ly, lr, lr, 0.55, 1.8);
    lesion = { cx: lx, cy: ly, r: lr };
  }

  addNoise(px, rnd, 0.07);
  normalize(px);
  return { px, lesion };
}

/* ---------------- Dermoscopy ---------------- */
function drawDermoscopy(
  classId: number,
  rnd: () => number,
): { px: Pix; lesion?: GeneratedScan['lesion'] } {
  const px = new Float32Array(IMG * IMG);
  const cx = IMG / 2 + (rnd() - 0.5) * 5;
  const cy = IMG / 2 + (rnd() - 0.5) * 5;

  // skin background with subtle texture
  for (let y = 0; y < IMG; y++) {
    for (let x = 0; x < IMG; x++) {
      px[idx(x, y)] =
        0.55 + 0.05 * Math.sin(x * 0.4 + rnd() * 0.2) + 0.05 * Math.cos(y * 0.35) + (rnd() - 0.5) * 0.05;
    }
  }
  // light the lesion area so it stands out from skin
  addBlob(px, cx, cy, 21, 19, 0.18);

  let lesion: GeneratedScan['lesion'] | undefined;

  if (classId === 0) {
    // Benign nevus: uniform round brown lesion, regular border
    const r = 9 + rnd() * 2;
    addBlob(px, cx, cy, r, r, 0.5, 3.2);
    addBlob(px, cx, cy, r * 0.75, r * 0.75, 0.15, 3);
    lesion = { cx, cy, r };
  } else if (classId === 1) {
    // Melanoma: irregular asymmetric lesion, dark, varied structure
    const r = 11 + rnd() * 3;
    // build asymmetric body from several offset blobs
    addBlob(px, cx - r * 0.3, cy - r * 0.2, r * 0.9, r * 0.75, 0.62, 2.2);
    addBlob(px, cx + r * 0.55, cy + r * 0.35, r * 0.55, r * 0.5, 0.58, 2.2);
    addBlob(px, cx + r * 0.1, cy - r * 0.55, r * 0.5, r * 0.45, 0.6, 2.2);
    // blue-white veil
    addBlob(px, cx, cy, r * 0.4, r * 0.35, 0.35, 2);
    // irregular dark streaks at border
    for (let i = 0; i < 5; i++) {
      const a = rnd() * Math.PI * 2;
      addBlob(px, cx + Math.cos(a) * r * 1.05, cy + Math.sin(a) * r * 0.95, 2 + rnd() * 1.5, 1.4, 0.45, 1.6);
    }
    lesion = { cx, cy, r: r * 1.2 };
  } else {
    // BCC: pearly telangiectatic lesion with rolled border + central ulceration
    const r = 10 + rnd() * 2.5;
    addBlob(px, cx, cy, r, r * 0.95, 0.45, 3);
    radialRim(px, cx, cy, r * 0.9, 0.55, 1.8); // rolled pearly border
    addBlob(px, cx + (rnd() - 0.5) * 3, cy + (rnd() - 0.5) * 3, r * 0.35, r * 0.3, -0.3); // central crust
    // arborizing vessels
    for (let i = 0; i < 4; i++) {
      const a = rnd() * Math.PI * 2;
      addBlob(px, cx + Math.cos(a) * r * 0.6, cy + Math.sin(a) * r * 0.6, 1.4, 0.9, 0.4, 1.4);
    }
    lesion = { cx, cy, r };
  }

  clamp01(px);
  return { px, lesion };
}

export function drawScan(modality: ModalityId, classId: number, seed: number): GeneratedScan {
  const rnd = mulberry32(seed);
  let px: Float32Array;
  let lesion: GeneratedScan['lesion'] | undefined;
  if (modality === 'mri') ({ px, lesion } = drawMRI(classId, rnd));
  else if (modality === 'xray') ({ px, lesion } = drawXray(classId, rnd));
  else ({ px, lesion } = drawDermoscopy(classId, rnd));
  const cls = PATHOLOGY_CLASSES[modality][classId];
  return {
    label: cls.name,
    classId,
    modality,
    abnormal: cls.abnormal,
    lesion,
    seed,
  };
}

/** Draw a synthetic scan and return its raw grayscale pixels (0..1) directly. */
export function drawScanPixels(modality: ModalityId, classId: number, seed: number): Float32Array {
  const rnd = mulberry32(seed);
  if (modality === 'mri') return drawMRI(classId, rnd).px;
  if (modality === 'xray') return drawXray(classId, rnd).px;
  return drawDermoscopy(classId, rnd).px;
}

/** Render a scan to grayscale pixel data (0..255) */
export function scanToImageData(scan: GeneratedScan, seedOffset = 0): ImageData {
  const px = drawScanPixels(scan.modality, scan.classId, scan.seed + seedOffset);
  const data = new Uint8ClampedArray(IMG * IMG * 4);
  for (let i = 0; i < IMG * IMG; i++) {
    const v = Math.round(px[i] * 255);
    data[i * 4] = v;
    data[i * 4 + 1] = v;
    data[i * 4 + 2] = v;
    data[i * 4 + 3] = 255;
  }
  return new ImageData(data, IMG, IMG);
}

/** Draw scan pixels into a 2D context, scaling up. */
export function drawScanToCanvas(
  ctx: CanvasRenderingContext2D,
  scan: GeneratedScan,
  size: number,
  seedOffset = 0,
  tint: 'none' | 'heat' = 'none',
) {
  const px = drawScanPixels(scan.modality, scan.classId, scan.seed + seedOffset);
  const src = document.createElement('canvas');
  src.width = IMG;
  src.height = IMG;
  const sctx = src.getContext('2d')!;
  const data = new Uint8ClampedArray(IMG * IMG * 4);
  for (let i = 0; i < IMG * IMG; i++) {
    const v = Math.round(px[i] * 255);
    let r = v;
    let g = v;
    let b = v;
    if (tint === 'heat') {
      // warm radiology tint for generated images
      r = Math.min(255, Math.round(v * 1.12));
      g = Math.round(v * 0.92);
      b = Math.round(v * 0.88);
    }
    data[i * 4] = r;
    data[i * 4 + 1] = g;
    data[i * 4 + 2] = b;
    data[i * 4 + 3] = 255;
  }
  sctx.putImageData(new ImageData(data, IMG, IMG), 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(src, 0, 0, size, size);
}

export function modalitySpec(m: ModalityId) {
  return MODALITIES[m];
}
