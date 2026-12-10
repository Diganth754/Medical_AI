import { IMG } from './types';

export type Gray = Float32Array; // IMG*IMG, 0..1

export function grayFromImageData(id: ImageData): Gray {
  const g = new Float32Array(IMG * IMG);
  for (let i = 0; i < IMG * IMG; i++) {
    // luminance
    g[i] = (id.data[i * 4] * 0.299 + id.data[i * 4 + 1] * 0.587 + id.data[i * 4 + 2] * 0.114) / 255;
  }
  return g;
}

/** Load an uploaded image element into a centered square grayscale crop at IMG resolution. */
export function grayFromImageElement(img: HTMLImageElement): Gray {
  const side = Math.min(img.width, img.height);
  const sx = (img.width - side) / 2;
  const sy = (img.height - side) / 2;
  const c = document.createElement('canvas');
  c.width = IMG;
  c.height = IMG;
  const ctx = c.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(img, sx, sy, side, side, 0, 0, IMG, IMG);
  return grayFromImageData(ctx.getImageData(0, 0, IMG, IMG));
}

export function grayToImageData(g: Gray, tint?: (r: number, gg: number, b: number, v: number) => [number, number, number]): ImageData {
  const data = new Uint8ClampedArray(IMG * IMG * 4);
  for (let i = 0; i < IMG * IMG; i++) {
    const v = Math.round(Math.min(1, Math.max(0, g[i])) * 255);
    let r = v, gg = v, b = v;
    if (tint) [r, gg, b] = tint(r, gg, b, g[i]);
    data[i * 4] = r;
    data[i * 4 + 1] = gg;
    data[i * 4 + 2] = b;
    data[i * 4 + 3] = 255;
  }
  return new ImageData(data, IMG, IMG);
}

export function drawGray(ctx: CanvasRenderingContext2D, g: Gray, size: number) {
  const c = document.createElement('canvas');
  c.width = IMG;
  c.height = IMG;
  c.getContext('2d')!.putImageData(grayToImageData(g), 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(c, 0, 0, size, size);
}

/** Separable Gaussian blur with sigma in pixels. */
export function gaussianBlur(src: Gray, sigma: number): Gray {
  if (sigma <= 0) return src.slice();
  const radius = Math.max(1, Math.ceil(sigma * 2.5));
  const kernel = new Float32Array(radius * 2 + 1);
  let sum = 0;
  for (let i = -radius; i <= radius; i++) {
    const v = Math.exp(-(i * i) / (2 * sigma * sigma));
    kernel[i + radius] = v;
    sum += v;
  }
  for (let i = 0; i < kernel.length; i++) kernel[i] /= sum;

  const tmp = new Float32Array(IMG * IMG);
  const out = new Float32Array(IMG * IMG);
  // horizontal
  for (let y = 0; y < IMG; y++) {
    for (let x = 0; x < IMG; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const xx = Math.min(IMG - 1, Math.max(0, x + k));
        acc += src[y * IMG + xx] * kernel[k + radius];
      }
      tmp[y * IMG + x] = acc;
    }
  }
  // vertical
  for (let y = 0; y < IMG; y++) {
    for (let x = 0; x < IMG; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        const yy = Math.min(IMG - 1, Math.max(0, y + k));
        acc += tmp[yy * IMG + x] * kernel[k + radius];
      }
      out[y * IMG + x] = acc;
    }
  }
  return out;
}

export interface SobelResult {
  magnitude: Gray;
  direction: Gray;
}

export function sobel(src: Gray): SobelResult {
  const mag = new Float32Array(IMG * IMG);
  const dir = new Float32Array(IMG * IMG);
  for (let y = 1; y < IMG - 1; y++) {
    for (let x = 1; x < IMG - 1; x++) {
      const tl = src[(y - 1) * IMG + (x - 1)];
      const t = src[(y - 1) * IMG + x];
      const tr = src[(y - 1) * IMG + (x + 1)];
      const l = src[y * IMG + (x - 1)];
      const r = src[y * IMG + (x + 1)];
      const bl = src[(y + 1) * IMG + (x - 1)];
      const b = src[(y + 1) * IMG + x];
      const br = src[(y + 1) * IMG + (x + 1)];
      const gx = tr + 2 * r + br - tl - 2 * l - bl;
      const gy = bl + 2 * b + br - tl - 2 * t - tr;
      mag[y * IMG + x] = Math.hypot(gx, gy) / 4;
      dir[y * IMG + x] = Math.atan2(gy, gx);
    }
  }
  return { magnitude: mag, direction: dir };
}

/** CLAHE: contrast-limited adaptive histogram equalization over an 8x8 tile grid. */
export function clahe(src: Gray, clipLimit = 0.012, tiles = 8): Gray {
  const tileW = IMG / tiles;
  const histos: Float32Array[] = [];
  for (let t = 0; t < tiles * tiles; t++) histos.push(new Float32Array(256));

  for (let y = 0; y < IMG; y++) {
    for (let x = 0; x < IMG; x++) {
      const tx = Math.min(tiles - 1, Math.floor(x / tileW));
      const ty = Math.min(tiles - 1, Math.floor(y / tileW));
      histos[ty * tiles + tx][Math.round(src[y * IMG + x] * 255)]++;
    }
  }

  // clip + redistribute per tile, build CDFs
  const maps: Float32Array[] = [];
  const perTile = (IMG / tiles) * (IMG / tiles);
  for (const h of histos) {
    const limit = clipLimit * perTile;
    let excess = 0;
    for (let i = 0; i < 256; i++) {
      if (h[i] > limit) {
        excess += h[i] - limit;
        h[i] = limit;
      }
    }
    const bonus = excess / 256;
    let cdf = 0;
    const map = new Float32Array(256);
    for (let i = 0; i < 256; i++) {
      cdf += h[i] + bonus;
      map[i] = cdf / perTile;
    }
    maps.push(map);
  }

  const out = new Float32Array(IMG * IMG);
  for (let y = 0; y < IMG; y++) {
    for (let x = 0; x < IMG; x++) {
      const fx = x / tileW - 0.5;
      const fy = y / tileW - 0.5;
      const x0 = Math.min(tiles - 1, Math.max(0, Math.floor(fx)));
      const x1 = Math.min(tiles - 1, x0 + 1);
      const y0 = Math.min(tiles - 1, Math.max(0, Math.floor(fy)));
      const y1 = Math.min(tiles - 1, y0 + 1);
      const wx = Math.min(1, Math.max(0, fx - x0));
      const wy = Math.min(1, Math.max(0, fy - y0));
      const v = src[y * IMG + x] * 255;
      const a = maps[y0 * tiles + x0][Math.round(v)];
      const b = maps[y0 * tiles + x1][Math.round(v)];
      const c = maps[y1 * tiles + x0][Math.round(v)];
      const d = maps[y1 * tiles + x1][Math.round(v)];
      out[y * IMG + x] =
        a * (1 - wx) * (1 - wy) + b * wx * (1 - wy) + c * (1 - wx) * wy + d * wx * wy;
    }
  }
  return out;
}

export function histogram(g: Gray, bins = 64): number[] {
  const h = new Array<number>(bins).fill(0);
  for (let i = 0; i < g.length; i++) {
    const b = Math.min(bins - 1, Math.floor(g[i] * bins));
    h[b]++;
  }
  const max = Math.max(...h, 1);
  return h.map((v) => v / max);
}

/** Add synthetic Gaussian noise, used to demonstrate denoising. */
export function addGaussianNoise(src: Gray, sigma: number, rnd: () => number): Gray {
  const out = new Float32Array(src.length);
  for (let i = 0; i < src.length; i++) {
    // Box-Muller
    const u1 = Math.max(1e-9, rnd());
    const u2 = rnd();
    const n = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    out[i] = Math.min(1, Math.max(0, src[i] + n * sigma));
  }
  return out;
}
