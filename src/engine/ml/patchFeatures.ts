import {
  CNN_CHANNELS,
  ExtractedPatchSample,
  ML_CLASSES,
  PATCH_SIZE,
  TABULAR_FEATURE_COUNT,
} from './lunarMlTypes';

export interface ImageFeatureFields {
  width: number;
  height: number;
  lum: Float32Array; // 0..1
  localMean: Float32Array; // 0..1
  contrast: Float32Array; // signed local contrast scaled
  gradMag: Float32Array; // 0..1 normalized edge magnitude
  meanLum: number;
  stdLum: number;
}

export function boxMeanField(
  src: Float32Array,
  width: number,
  height: number,
  radius: number
): Float32Array {
  const w1 = width + 1;
  const integral = new Float64Array(w1 * (height + 1));

  for (let y = 0; y < height; y++) {
    let rowSum = 0;
    const rowOff = y * width;
    const intOff = (y + 1) * w1;
    const prevOff = y * w1;
    for (let x = 0; x < width; x++) {
      rowSum += src[rowOff + x];
      integral[intOff + x + 1] = integral[prevOff + x + 1] + rowSum;
    }
  }

  const out = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(height - 1, y + radius);
    for (let x = 0; x < width; x++) {
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(width - 1, x + radius);
      const area = (x1 - x0 + 1) * (y1 - y0 + 1);
      const sum =
        integral[(y1 + 1) * w1 + (x1 + 1)] -
        integral[y0 * w1 + (x1 + 1)] -
        integral[(y1 + 1) * w1 + x0] +
        integral[y0 * w1 + x0];
      out[y * width + x] = sum / area;
    }
  }
  return out;
}

/**
 * Computes normalized luminance, local contrast, and Sobel gradient magnitude
 * purely from RGBA bytes so it runs identically in Node and in the browser.
 */
export function computeImageFeatureFields(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number
): ImageFeatureFields {
  const n = width * height;
  const lum = new Float32Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const r = rgba[i * 4];
    const g = rgba[i * 4 + 1];
    const b = rgba[i * 4 + 2];
    const l = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
    lum[i] = l;
    sum += l;
  }
  const meanLum = sum / Math.max(1, n);
  let varSum = 0;
  for (let i = 0; i < n; i++) {
    const d = lum[i] - meanLum;
    varSum += d * d;
  }
  const stdLum = Math.max(0.02, Math.sqrt(varSum / Math.max(1, n)));

  const localRadius = Math.max(6, Math.min(18, Math.round(Math.min(width, height) * 0.055)));
  const localMean = boxMeanField(lum, width, height, localRadius);

  const contrast = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const c = (lum[i] - localMean[i]) / (stdLum * 2.5);
    contrast[i] = Math.max(-1, Math.min(1, c));
  }

  const gradMag = new Float32Array(n);
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const idx = y * width + x;
      const gx =
        -lum[idx - width - 1] +
        lum[idx - width + 1] -
        2 * lum[idx - 1] +
        2 * lum[idx + 1] -
        lum[idx + width - 1] +
        lum[idx + width + 1];
      const gy =
        -lum[idx - width - 1] -
        2 * lum[idx - width] -
        lum[idx - width + 1] +
        lum[idx + width - 1] +
        2 * lum[idx + width] +
        lum[idx + width + 1];
      gradMag[idx] = Math.min(1, Math.sqrt(gx * gx + gy * gy) * 1.4);
    }
  }

  return { width, height, lum, localMean, contrast, gradMag, meanLum, stdLum };
}

/**
 * Extracts a 16x16x3 patch centered at (cx, cy) spanning `windowPx x windowPx`
 * via bilinear sampling. Works for small boulders and large craters alike.
 */
export function extractCnnPatch(
  fields: ImageFeatureFields,
  cx: number,
  cy: number,
  windowPx: number = PATCH_SIZE,
  rotSteps: number = 0,
  flipX: boolean = false
): Float32Array {
  const out = new Float32Array(PATCH_SIZE * PATCH_SIZE * CNN_CHANNELS);
  const { width, height, lum, contrast, gradMag, meanLum, stdLum } = fields;
  const half = windowPx * 0.5;
  const step = windowPx / PATCH_SIZE;

  for (let py = 0; py < PATCH_SIZE; py++) {
    for (let px = 0; px < PATCH_SIZE; px++) {
      // Optional discrete rotation / flip augmentation in patch coordinates
      let sxIdx = flipX ? PATCH_SIZE - 1 - px : px;
      let syIdx = py;
      const r = ((rotSteps % 4) + 4) % 4;
      if (r === 1) {
        const tmp = sxIdx;
        sxIdx = PATCH_SIZE - 1 - syIdx;
        syIdx = tmp;
      } else if (r === 2) {
        sxIdx = PATCH_SIZE - 1 - sxIdx;
        syIdx = PATCH_SIZE - 1 - syIdx;
      } else if (r === 3) {
        const tmp = sxIdx;
        sxIdx = syIdx;
        syIdx = PATCH_SIZE - 1 - tmp;
      }

      const fx = Math.max(0, Math.min(width - 1.001, cx - half + (sxIdx + 0.5) * step));
      const fy = Math.max(0, Math.min(height - 1.001, cy - half + (syIdx + 0.5) * step));
      const x0 = Math.floor(fx);
      const y0 = Math.floor(fy);
      const tx = fx - x0;
      const ty = fy - y0;
      const i00 = y0 * width + x0;
      const i10 = i00 + 1;
      const i01 = i00 + width;
      const i11 = i01 + 1;

      const sample = (arr: Float32Array) =>
        (1 - ty) * ((1 - tx) * arr[i00] + tx * arr[i10]) +
        ty * ((1 - tx) * arr[i01] + tx * arr[i11]);

      const normLum = Math.max(-1, Math.min(1, (sample(lum) - meanLum) / (stdLum * 2.5)));
      const cont = sample(contrast);
      const grad = sample(gradMag);

      const outIdx = (py * PATCH_SIZE + px) * CNN_CHANNELS;
      out[outIdx] = normLum;
      out[outIdx + 1] = cont;
      out[outIdx + 2] = grad;
    }
  }
  return out;
}

/**
 * Extracts an 8-dimensional handcrafted feature vector from a 16x16x3 patch
 * for the lightweight MLP / neural tabular classifier:
 * [meanLum, stdLum, minLum, maxLum, centerContrast, brightFrac, darkFrac, meanGrad]
 */
export function extractTabularFromCnnPatch(cnnPatch: Float32Array): Float32Array {
  const n = PATCH_SIZE * PATCH_SIZE;
  let sumLum = 0;
  let minLum = 10;
  let maxLum = -10;
  let brightCount = 0;
  let darkCount = 0;
  let gradSum = 0;
  let centerSum = 0;
  let centerCount = 0;

  for (let py = 0; py < PATCH_SIZE; py++) {
    for (let px = 0; px < PATCH_SIZE; px++) {
      const off = (py * PATCH_SIZE + px) * CNN_CHANNELS;
      const l = cnnPatch[off];
      const c = cnnPatch[off + 1];
      const g = cnnPatch[off + 2];

      sumLum += l;
      if (l < minLum) minLum = l;
      if (l > maxLum) maxLum = l;
      if (c > 0.35) brightCount++;
      if (c < -0.35) darkCount++;
      gradSum += g;

      if (px >= 5 && px <= 10 && py >= 5 && py <= 10) {
        centerSum += c;
        centerCount++;
      }
    }
  }

  const meanLum = sumLum / n;
  let varLum = 0;
  for (let i = 0; i < n; i++) {
    const d = cnnPatch[i * CNN_CHANNELS] - meanLum;
    varLum += d * d;
  }
  const stdLum = Math.sqrt(varLum / n);

  return new Float32Array([
    meanLum,
    stdLum,
    minLum,
    maxLum,
    centerSum / Math.max(1, centerCount),
    brightCount / n,
    darkCount / n,
    gradSum / n,
  ]);
}

function mulberry32(seed: number): () => number {
  let t = seed >>> 0;
  return () => {
    t += 0x6d2b79f5;
    let r = Math.imul(t ^ (t >>> 15), 1 | t);
    r ^= r + Math.imul(r ^ (r >>> 7), 61 | r);
    return ((r ^ (r >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Extracts weak-label training patches directly from real lunar image pixels:
 * - Boulders (1): bright specular peak paired with dark shadow gradient nearby
 * - Craters  (2): darker bowl interior surrounded by brighter curved rim annulus
 * - Regolith (0): uniform flat background with low contrast & low edge energy
 */
export function extractWeakLabelSamplesFromFields(
  fields: ImageFeatureFields,
  maxPerClass: number = 90,
  seed: number = 1337
): ExtractedPatchSample[] {
  const { width, height, contrast, gradMag } = fields;
  const rng = mulberry32(seed);
  const margin = 12;

  interface ScoredPt {
    x: number;
    y: number;
    win: number;
    score: number;
  }

  const boulderPts: ScoredPt[] = [];
  const craterPts: ScoredPt[] = [];
  const regolithPts: ScoredPt[] = [];

  const stride = Math.max(4, Math.floor(Math.min(width, height) / 54));

  for (let y = margin; y < height - margin; y += stride) {
    for (let x = margin; x < width - margin; x += stride) {
      const idx = y * width + x;
      const c = contrast[idx];
      const g = gradMag[idx];

      // Sample inner 4x4 vs outer ring (radius 6..10)
      let innerSum = 0;
      let innerMax = -2;
      let innerMin = 2;
      let innerCount = 0;
      for (let dy = -3; dy <= 3; dy += 2) {
        for (let dx = -3; dx <= 3; dx += 2) {
          const v = contrast[(y + dy) * width + (x + dx)];
          innerSum += v;
          if (v > innerMax) innerMax = v;
          if (v < innerMin) innerMin = v;
          innerCount++;
        }
      }
      const innerMean = innerSum / innerCount;

      let ringSum = 0;
      let ringMin = 2;
      let ringMax = -2;
      let ringCount = 0;
      const ringR = 8;
      for (let a = 0; a < 8; a++) {
        const ang = (a / 8) * Math.PI * 2;
        const rx = Math.round(x + Math.cos(ang) * ringR);
        const ry = Math.round(y + Math.sin(ang) * ringR);
        if (rx < 0 || rx >= width || ry < 0 || ry >= height) continue;
        const v = contrast[ry * width + rx];
        ringSum += v;
        if (v < ringMin) ringMin = v;
        if (v > ringMax) ringMax = v;
        ringCount++;
      }
      const ringMean = ringSum / Math.max(1, ringCount);

      // Boulder signature: compact bright peak + adjacent shadow cast + sharp gradient
      if (innerMax > 0.38 && ringMin < -0.22 && innerMax - ringMin > 0.72 && g > 0.14) {
        boulderPts.push({ x, y, win: 16, score: innerMax - ringMin + g });
      }
      // Crater signature: darkened interior bowl relative to brighter outer rim
      else if (innerMean < -0.2 && ringMean - innerMean > 0.25 && innerMin < -0.35) {
        craterPts.push({ x, y, win: 26, score: ringMean - innerMean - innerMean * 0.5 });
      }
      // Regolith signature: low contrast, low gradient flat plain
      else if (Math.abs(c) < 0.18 && Math.abs(innerMean) < 0.15 && Math.abs(ringMean) < 0.15 && g < 0.16) {
        regolithPts.push({ x, y, win: 18, score: 1 - (Math.abs(innerMean) + g) });
      }
    }
  }

  // Sort by confidence score and keep diverse top candidates
  const sortAndTake = (pts: ScoredPt[], limit: number) =>
    pts
      .sort((a, b) => b.score - a.score)
      .filter((pt, i, arr) => {
        if (i === 0) return true;
        // Keep a spatial spread so nearby duplicate centers don't dominate
        for (let j = 0; j < i; j++) {
          const prev = arr[j];
          const dx = pt.x - prev.x;
          const dy = pt.y - prev.y;
          if (dx * dx + dy * dy < 36) return false;
        }
        return true;
      })
      .slice(0, limit);

  const selectedReg = sortAndTake(regolithPts, maxPerClass);
  const selectedBld = sortAndTake(boulderPts, maxPerClass);
  const selectedCrt = sortAndTake(craterPts, maxPerClass);

  // If sparse detections exist for a class on small crops, fall back gently with broader stride
  const samples: ExtractedPatchSample[] = [];
  const emitWithAug = (pts: ScoredPt[], labelIndex: number, augCount: number) => {
    for (const pt of pts) {
      for (let a = 0; a < augCount; a++) {
        const rot = a % 4;
        const flip = a >= 4 || rng() > 0.5;
        const jitterX = a === 0 ? 0 : (rng() - 0.5) * 2.0;
        const jitterY = a === 0 ? 0 : (rng() - 0.5) * 2.0;
        const winScale = a === 0 ? 1 : 0.9 + rng() * 0.2;
        const patch = extractCnnPatch(
          fields,
          pt.x + jitterX,
          pt.y + jitterY,
          pt.win * winScale,
          rot,
          flip
        );
        const tab = extractTabularFromCnnPatch(patch);
        samples.push({
          labelIndex,
          label: ML_CLASSES[labelIndex],
          cnnPatch: patch,
          tabularFeatures: tab,
        });
      }
    }
  };

  // Balance augmentation so all 3 classes have roughly comparable counts
  const targetPerClass = Math.max(48, Math.min(240, maxPerClass * 2));
  const augFor = (count: number) => Math.max(1, Math.min(6, Math.round(targetPerClass / Math.max(1, count))));

  emitWithAug(selectedReg, 0, augFor(selectedReg.length));
  emitWithAug(selectedBld, 1, augFor(selectedBld.length));
  emitWithAug(selectedCrt, 2, augFor(selectedCrt.length));

  return samples;
}

export function stratifiedTrainValSplit(
  samples: ExtractedPatchSample[],
  valRatio: number = 0.25,
  seed: number = 42
): { train: ExtractedPatchSample[]; val: ExtractedPatchSample[] } {
  const rng = mulberry32(seed);
  const byClass: ExtractedPatchSample[][] = [[], [], []];
  for (const s of samples) byClass[s.labelIndex].push(s);

  const train: ExtractedPatchSample[] = [];
  const val: ExtractedPatchSample[] = [];

  for (const bucket of byClass) {
    // Fisher-Yates shuffle
    for (let i = bucket.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [bucket[i], bucket[j]] = [bucket[j], bucket[i]];
    }
    const valCount = Math.max(1, Math.floor(bucket.length * valRatio));
    for (let i = 0; i < bucket.length; i++) {
      if (i < valCount) val.push(bucket[i]);
      else train.push(bucket[i]);
    }
  }

  // Final shuffle of splits
  const shuffle = (arr: ExtractedPatchSample[]) => {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
  };
  shuffle(train);
  shuffle(val);
  return { train, val };
}

export function verifyFeatureLengths(): { cnn: number; tabular: number } {
  return { cnn: PATCH_SIZE * PATCH_SIZE * CNN_CHANNELS, tabular: TABULAR_FEATURE_COUNT };
}
