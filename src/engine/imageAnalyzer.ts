import UTIF from 'utif';
import stripMainUrl from '../assets/lunar/strip_main.png';
import stripBUrl from '../assets/lunar/strip_b.png';
import {
  BoulderRecord,
  CraterDetection,
  HazardClass,
  ImageAnalysisResult,
  LunarSiteConfig,
  PixelBoulderOverlay,
} from '../types/lunar';
import { TERRAIN_SIZE_M, localToLunarLatLon } from './lunarTerrain';
import {
  CHANDRAYAAN_3_CRITERIA,
  classifyChandrayaan3Boulder,
  classifyChandrayaan3Crater,
} from './hazardEngine';
import {
  generateMlProbabilityHeatmap,
  getActiveModelArtifact,
  predictCandidatesWithMl,
} from './ml/lunarMlEngine';
import type { DetectorMode, ImageMlSummary, MlModelKind } from './ml/lunarMlTypes';

export interface SuppliedLunarSample {
  id: string;
  url: string;
  title: string;
  subtitle: string;
  fileLabel: string;
}

export const SUPPLIED_LUNAR_SAMPLES: SuppliedLunarSample[] = [
  {
    id: 'strip-main',
    url: stripMainUrl,
    title: 'Primary Orbital Strip',
    subtitle: '368×215 px · Boulders & craters',
    fileLabel: 'Primary Orbital Strip (image_978ea049.png)',
  },
  {
    id: 'strip-b',
    url: stripBUrl,
    title: 'Supplied Orbital Strip B',
    subtitle: '360×212 px · Boulder & craters',
    fileLabel: 'Supplied Orbital Strip B (image_7f475532.png)',
  },
];

export const SUPPLIED_LUNAR_IMAGE_URL = SUPPLIED_LUNAR_SAMPLES[0].url;

interface ComponentCluster {
  pixels: number[]; // indices y * w + x
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  cx: number;
  cy: number;
  maxLum: number;
  minLum: number;
}

function extractConnectedComponents(
  mask: Uint8Array,
  lum: Float32Array,
  width: number,
  height: number,
  minPixels: number,
  maxPixels: number
): ComponentCluster[] {
  const visited = new Uint8Array(width * height);
  const clusters: ComponentCluster[] = [];
  const queue = new Int32Array(width * height);

  const dirs = [
    [-1, 0],
    [1, 0],
    [0, -1],
    [0, 1],
    [-1, -1],
    [1, -1],
    [-1, 1],
    [1, 1],
  ];

  for (let startIdx = 0; startIdx < mask.length; startIdx++) {
    if (mask[startIdx] === 0 || visited[startIdx]) continue;

    let head = 0;
    let tail = 0;
    queue[tail++] = startIdx;
    visited[startIdx] = 1;

    const pixels: number[] = [];
    let sumX = 0;
    let sumY = 0;
    let minX = width;
    let maxX = 0;
    let minY = height;
    let maxY = 0;
    let maxLum = 0;
    let minLum = 255;

    while (head < tail) {
      const idx = queue[head++];
      pixels.push(idx);
      const px = idx % width;
      const py = Math.floor(idx / width);
      const l = lum[idx];
      if (l > maxLum) maxLum = l;
      if (l < minLum) minLum = l;
      sumX += px;
      sumY += py;
      if (px < minX) minX = px;
      if (px > maxX) maxX = px;
      if (py < minY) minY = py;
      if (py > maxY) maxY = py;

      for (const [dx, dy] of dirs) {
        const nx = px + dx;
        const ny = py + dy;
        if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;
        const nIdx = ny * width + nx;
        if (mask[nIdx] === 1 && visited[nIdx] === 0) {
          visited[nIdx] = 1;
          queue[tail++] = nIdx;
        }
      }
    }

    if (pixels.length >= minPixels && pixels.length <= maxPixels) {
      clusters.push({
        pixels,
        minX,
        maxX,
        minY,
        maxY,
        cx: sumX / pixels.length,
        cy: sumY / pixels.length,
        maxLum,
        minLum,
      });
    }
  }

  return clusters;
}

function minPixelDistance(a: ComponentCluster, b: ComponentCluster, width: number): number {
  const pad = 6;
  if (
    a.maxX + pad < b.minX ||
    b.maxX + pad < a.minX ||
    a.maxY + pad < b.minY ||
    b.maxY + pad < a.minY
  ) {
    return 999;
  }
  let bestSq = Infinity;
  for (let i = 0; i < a.pixels.length; i++) {
    const ap = a.pixels[i];
    const ax = ap % width;
    const ay = (ap - ax) / width;
    for (let j = 0; j < b.pixels.length; j++) {
      const bp = b.pixels[j];
      const bx = bp % width;
      const by = (bp - bx) / width;
      const dSq = (ax - bx) * (ax - bx) + (ay - by) * (ay - by);
      if (dSq < bestSq) bestSq = dSq;
    }
  }
  return Math.sqrt(bestSq);
}

function boxMeanField(
  arr: Float32Array,
  width: number,
  height: number,
  radius: number
): Float32Array {
  const strideW = width + 1;
  const integ = new Float64Array(strideW * (height + 1));
  for (let y = 0; y < height; y++) {
    let rowSum = 0;
    for (let x = 0; x < width; x++) {
      rowSum += arr[y * width + x];
      integ[(y + 1) * strideW + (x + 1)] = integ[y * strideW + (x + 1)] + rowSum;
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
      const s =
        integ[(y1 + 1) * strideW + (x1 + 1)] -
        integ[y0 * strideW + (x1 + 1)] -
        integ[(y1 + 1) * strideW + x0] +
        integ[y0 * strideW + x0];
      out[y * width + x] = s / area;
    }
  }
  return out;
}

async function loadRasterToCanvas(
  imageUrl: string,
  imageLabel: string
): Promise<{ canvas: HTMLCanvasElement; resolvedImageUrl: string }> {
  const isTiffName = /\.tiff?$/i.test(imageLabel) || /\.tiff?(\?|$)/i.test(imageUrl);

  const decodeTiffBuffer = (buf: ArrayBuffer): { canvas: HTMLCanvasElement; resolvedImageUrl: string } => {
    const ifds = UTIF.decode(buf);
    if (!ifds || ifds.length === 0) {
      throw new Error('Empty TIFF file');
    }
    const page = ifds[0];
    UTIF.decodeImage(buf, page, ifds);
    const rgba8 = UTIF.toRGBA8(page);
    const srcW = Math.max(1, page.width);
    const srcH = Math.max(1, page.height);

    const rawCanvas = document.createElement('canvas');
    rawCanvas.width = srcW;
    rawCanvas.height = srcH;
    const rCtx = rawCanvas.getContext('2d')!;
    const imgData = rCtx.createImageData(srcW, srcH);
    imgData.data.set(rgba8);
    rCtx.putImageData(imgData, 0, 0);

    const maxW = 768;
    const scale = srcW > maxW ? maxW / srcW : 1;
    const width = Math.max(64, Math.round(srcW * scale));
    const height = Math.max(64, Math.round(srcH * scale));

    const workCanvas = document.createElement('canvas');
    workCanvas.width = width;
    workCanvas.height = height;
    const ctx = workCanvas.getContext('2d')!;
    ctx.drawImage(rawCanvas, 0, 0, width, height);
    return { canvas: workCanvas, resolvedImageUrl: workCanvas.toDataURL('image/png') };
  };

  if (isTiffName) {
    const resp = await fetch(imageUrl);
    if (!resp.ok) throw new Error(`Failed to read TIFF raster (${resp.status}).`);
    const buf = await resp.arrayBuffer();
    return decodeTiffBuffer(buf);
  }

  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      if (!imageUrl.startsWith('blob:') && !imageUrl.startsWith('data:')) {
        el.crossOrigin = 'anonymous';
      }
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error(`Unable to decode image "${imageLabel}".`));
      el.src = imageUrl;
    });

    if (!img.naturalWidth || !img.naturalHeight) {
      throw new Error(`Image "${imageLabel}" has zero dimensions.`);
    }

    const maxW = 768;
    const scale = img.naturalWidth > maxW ? maxW / img.naturalWidth : 1;
    const width = Math.max(64, Math.round(img.naturalWidth * scale));
    const height = Math.max(64, Math.round(img.naturalHeight * scale));

    const workCanvas = document.createElement('canvas');
    workCanvas.width = width;
    workCanvas.height = height;
    const ctx = workCanvas.getContext('2d')!;
    ctx.drawImage(img, 0, 0, width, height);
    return { canvas: workCanvas, resolvedImageUrl: imageUrl };
  } catch (err) {
    try {
      const resp = await fetch(imageUrl);
      const buf = await resp.arrayBuffer();
      return decodeTiffBuffer(buf);
    } catch {
      throw err instanceof Error
        ? err
        : new Error(`Unsupported or corrupted image file: "${imageLabel}".`);
    }
  }
}

/**
 * Performs deterministic client-side bright-highlight & adjacent cast-shadow
 * pixel segmentation on any supplied lunar orbital image, separating convex
 * boulders (bright sunward face directly abutting cast shadow) from concave
 * crater rims (dark crater floor separated on the opposite side), plus generating
 * a luminance-preserving Red / Orange / Green danger map at `thresholdM`.
 */
export async function analyzeLunarOrbitalImage(
  imageUrl: string,
  imageLabel: string,
  site: LunarSiteConfig,
  gsdMetersPerPixel: number,
  sunElevationDeg: number,
  thresholdM: number = CHANDRAYAAN_3_CRITERIA.boulderSafeMaxM,
  detectorMode: DetectorMode = 'hybrid-cnn'
): Promise<ImageAnalysisResult> {
  const { canvas: workCanvas, resolvedImageUrl } = await loadRasterToCanvas(imageUrl, imageLabel);
  const width = workCanvas.width;
  const height = workCanvas.height;
  const ctx = workCanvas.getContext('2d')!;

  const imgData = ctx.getImageData(0, 0, width, height);
  const rgba = imgData.data;
  const lum = new Float32Array(width * height);

  let sum = 0;
  for (let i = 0; i < lum.length; i++) {
    const r = rgba[i * 4];
    const g = rgba[i * 4 + 1];
    const b = rgba[i * 4 + 2];
    const y = 0.299 * r + 0.587 * g + 0.114 * b;
    lum[i] = y;
    sum += y;
  }
  const meanLum = sum / lum.length;

  let varSum = 0;
  for (let i = 0; i < lum.length; i++) {
    const d = lum[i] - meanLum;
    varSum += d * d;
  }
  const stdLum = Math.sqrt(varSum / lum.length);

  // Fast 17x17 local background luminance contrast via integral box mean
  const localBg = boxMeanField(lum, width, height, 8);
  const craterBg = boxMeanField(lum, width, height, 11);

  // Adaptive global + local-contrast thresholds calibrated for sunlit rocks & cast shadows
  const brightThresh = Math.min(242, Math.max(176, meanLum + Math.max(26, stdLum * 2.15)));
  const darkThresh = Math.max(22, Math.min(92, meanLum - Math.max(30, stdLum * 2.35)));
  const localDeltaBright = Math.max(38, stdLum * 2.15);
  const localDeltaDark = Math.max(38, stdLum * 2.15);

  const brightMask = new Uint8Array(width * height);
  const darkMask = new Uint8Array(width * height);

  for (let y = 2; y < height - 2; y++) {
    for (let x = 2; x < width - 2; x++) {
      const i = y * width + x;
      const l = lum[i];
      const bg = localBg[i];
      if (l >= brightThresh || (l - bg >= localDeltaBright && l >= meanLum + 42)) {
        brightMask[i] = 1;
      }
      if (l <= darkThresh || (bg - l >= localDeltaDark && l <= meanLum - 32)) {
        darkMask[i] = 1;
      }
    }
  }

  const brightClusters = extractConnectedComponents(brightMask, lum, width, height, 2, 2500);
  const darkClusters = extractConnectedComponents(darkMask, lum, width, height, 2, 3500);

  // Estimate dominant sun azimuth from tightly abutting bright->dark pairs (pdist <= 2.5 px)
  let azVecX = 0;
  let azVecY = 0;
  for (const bc of brightClusters) {
    let bestDark: ComponentCluster | null = null;
    let bestScore = -1;
    for (const dc of darkClusters) {
      const pdist = minPixelDistance(bc, dc, width);
      if (pdist <= 2.5) {
        const score = dc.pixels.length / Math.max(1, pdist);
        if (score > bestScore) {
          bestScore = score;
          bestDark = dc;
        }
      }
    }
    if (bestDark) {
      const dx = bc.cx - bestDark.cx;
      const dy = bc.cy - bestDark.cy;
      const dist = Math.hypot(dx, dy);
      if (dist > 0.5) {
        const weight =
          (bc.pixels.length + bestDark.pixels.length) *
          Math.max(1, bc.maxLum - bestDark.minLum);
        // Sunward vector points from dark shadow back toward bright rock face
        azVecX += (dx / dist) * weight;
        azVecY += (dy / dist) * weight;
      }
    }
  }

  let estimatedSunAzimuthDeg = 270; // Default West illumination (shadows cast East)
  if (Math.hypot(azVecX, azVecY) > 0.2) {
    // Matches world/image coords: +x = East (sin), +y/+z = South (cos)
    const rad = Math.atan2(azVecX, azVecY);
    estimatedSunAzimuthDeg = Math.round(((rad * 180) / Math.PI + 360) % 360);
  }

  const azRad = (estimatedSunAzimuthDeg * Math.PI) / 180;
  const shadowUnitX = -Math.sin(azRad);
  const shadowUnitY = -Math.cos(azRad);

  // Sort bright clusters largest-first so primary boulders get lowest IDs
  brightClusters.sort((a, b) => b.pixels.length - a.pixels.length);

  const tanSun = Math.tan((Math.max(4, sunElevationDeg) * Math.PI) / 180);
  const boulders: BoulderRecord[] = [];
  const overlays: PixelBoulderOverlay[] = [];
  const keptClusters: ComponentCluster[] = [];
  const keptShadows: ComponentCluster[] = [];

  for (let i = 0; i < brightClusters.length; i++) {
    const bc = brightClusters[i];

    // Skip sub-fragments located inside or touching an already-accepted larger boulder
    const isSubFragment = keptClusters.some(
      (k) =>
        bc.cx >= k.minX - 3 &&
        bc.cx <= k.maxX + 3 &&
        bc.cy >= k.minY - 3 &&
        bc.cy <= k.maxY + 3
    );
    if (isSubFragment) continue;

    let pairedShadow: ComponentCluster | null = null;
    let bestShadowScore = -1;
    let oppositeCraterInterior = false;

    for (const dc of darkClusters) {
      const cdist = Math.hypot(dc.cx - bc.cx, dc.cy - bc.cy);
      if (cdist > 42 || cdist < 0.5) continue;

      const dx = dc.cx - bc.cx;
      const dy = dc.cy - bc.cy;
      const dot = (dx / cdist) * shadowUnitX + (dy / cdist) * shadowUnitY;
      const pdist = minPixelDistance(bc, dc, width);

      if (pdist <= 3.6 && dot >= 0.32) {
        const score = (dc.pixels.length * dot) / Math.max(1, pdist);
        if (score > bestShadowScore) {
          bestShadowScore = score;
          pairedShadow = dc;
        }
      } else if (
        dot <= -0.25 &&
        cdist <= Math.max(30, Math.sqrt(bc.pixels.length) * 2.5)
      ) {
        // Dark crater bowl lies on the sunward side of a bright rim wall
        oppositeCraterInterior = true;
      }
    }

    if (!pairedShadow) {
      if (oppositeCraterInterior) continue;
      // Only retain unshadowed features if they are compact, high-luminance rock peaks
      const sharpPeakThresh = Math.max(205, meanLum + stdLum * 4.5);
      if (bc.maxLum < sharpPeakThresh || bc.pixels.length > 120) continue;
    }

    keptClusters.push(bc);
    if (pairedShadow) keptShadows.push(pairedShadow);

    const bw = bc.maxX - bc.minX + 1;
    const bh = bc.maxY - bc.minY + 1;
    const eqDiamPx = Math.max(2.0, Math.sqrt((4 * bc.pixels.length) / Math.PI));

    let shadowLenPx = 0;
    let shadowEndX = bc.cx + shadowUnitX * (eqDiamPx * 0.7);
    let shadowEndY = bc.cy + shadowUnitY * (eqDiamPx * 0.7);
    let shadowPxCount = 0;

    if (pairedShadow) {
      shadowPxCount = pairedShadow.pixels.length;
      const dx = pairedShadow.cx - bc.cx;
      const dy = pairedShadow.cy - bc.cy;
      const norm = Math.max(1, Math.hypot(dx, dy));
      const ux = dx / norm;
      const uy = dy / norm;
      const spanX = pairedShadow.maxX - pairedShadow.minX + 1;
      const spanY = pairedShadow.maxY - pairedShadow.minY + 1;
      shadowLenPx = Math.max(2.2, Math.hypot(spanX * Math.abs(ux), spanY * Math.abs(uy)) + 0.8);
      shadowEndX = bc.cx + ux * (eqDiamPx * 0.4 + shadowLenPx);
      shadowEndY = bc.cy + uy * (eqDiamPx * 0.4 + shadowLenPx);
    } else {
      shadowLenPx = Math.max(1.5, eqDiamPx * 0.65);
    }

    // Map image pixel coordinates directly onto [-60, 60] m draped plane
    const cxNorm = bc.cx / width;
    const cyNorm = bc.cy / height;
    const halfSpan = TERRAIN_SIZE_M / 2 - 2;
    const worldX = Math.max(-halfSpan, Math.min(halfSpan, (cxNorm - 0.5) * TERRAIN_SIZE_M));
    const worldZ = Math.max(-halfSpan, Math.min(halfSpan, (cyNorm - 0.5) * TERRAIN_SIZE_M));

    const diameterM = Number(Math.max(0.1, eqDiamPx * gsdMetersPerPixel).toFixed(2));
    const shadowLengthM = Number((shadowLenPx * gsdMetersPerPixel).toFixed(2));
    const heightM = Number(
      Math.max(0.05, Math.min(diameterM * 0.92, shadowLengthM * tanSun)).toFixed(2)
    );
    const uncertaintyM = Number(
      Math.max(0.05, gsdMetersPerPixel * 0.45 * (pairedShadow ? 1.0 : 1.6)).toFixed(2)
    );
    const confidence = Number(
      Math.min(
        0.96,
        Math.max(0.52, (pairedShadow ? 0.76 : 0.56) + Math.min(0.2, bc.pixels.length * 0.008))
      ).toFixed(2)
    );

    const { lat, lon } = localToLunarLatLon(site, worldX, worldZ);
    const idxNum = boulders.length;
    const id = `IMG-${String(idxNum + 1).padStart(3, '0')}`;

    boulders.push({
      id,
      siteId: site.id,
      x: Number(worldX.toFixed(2)),
      z: Number(worldZ.toFixed(2)),
      y: 0,
      lat: Number(lat.toFixed(6)),
      lon: Number(lon.toFixed(6)),
      diameterM,
      heightM,
      shadowLengthM,
      uncertaintyM,
      confidence,
      pSeenHazard: 0,
      hazardClass: classifyChandrayaan3Boulder(diameterM),
      craterProximityM: 0,
      rotationY: (idxNum * 1.37) % (Math.PI * 2),
      seed: 5000 + idxNum * 37,
      isDetectedInSource: true,
    });

    overlays.push({
      boulderId: id,
      cxNorm,
      cyNorm,
      radiusNormX: Math.max(0.012, (bw / width) * 0.75),
      radiusNormY: Math.max(0.018, (bh / height) * 0.75),
      shadowStartXNorm: cxNorm,
      shadowStartYNorm: cyNorm,
      shadowEndXNorm: Math.max(0, Math.min(1, shadowEndX / width)),
      shadowEndYNorm: Math.max(0, Math.min(1, shadowEndY / height)),
      shadowLengthPx: Number(shadowLenPx.toFixed(1)),
      brightPixelCount: bc.pixels.length,
      shadowPixelCount: shadowPxCount,
    });
  }

  // Generate clean transparent PNG overlay masks for confirmed boulder & cast-shadow pixels
  const boulderCanvas = document.createElement('canvas');
  boulderCanvas.width = width;
  boulderCanvas.height = height;
  const bCtx = boulderCanvas.getContext('2d')!;
  const bData = bCtx.createImageData(width, height);

  const shadowCanvas = document.createElement('canvas');
  shadowCanvas.width = width;
  shadowCanvas.height = height;
  const sCtx = shadowCanvas.getContext('2d')!;
  const sData = sCtx.createImageData(width, height);

  if (keptClusters.length > 0) {
    for (const bc of keptClusters) {
      for (const idx of bc.pixels) {
        bData.data[idx * 4] = 34;
        bData.data[idx * 4 + 1] = 211;
        bData.data[idx * 4 + 2] = 238;
        bData.data[idx * 4 + 3] = 220;
      }
    }
    for (const sc of keptShadows) {
      for (const idx of sc.pixels) {
        sData.data[idx * 4] = 56;
        sData.data[idx * 4 + 1] = 189;
        sData.data[idx * 4 + 2] = 248;
        sData.data[idx * 4 + 3] = 215;
      }
    }
  } else {
    for (let i = 0; i < lum.length; i++) {
      if (brightMask[i]) {
        bData.data[i * 4] = 34;
        bData.data[i * 4 + 1] = 211;
        bData.data[i * 4 + 2] = 238;
        bData.data[i * 4 + 3] = 200;
      }
      if (darkMask[i]) {
        sData.data[i * 4] = 56;
        sData.data[i * 4 + 1] = 189;
        sData.data[i * 4 + 2] = 248;
        sData.data[i * 4 + 3] = 190;
      }
    }
  }
  bCtx.putImageData(bData, 0, 0);
  sCtx.putImageData(sData, 0, 0);

  // Build continuous Red (Dangerous) / Amber (Warning) / Green (Safe) danger field
  // calibrated to Chandrayaan-3 boulder Ø (20/25 cm) & crater Ø (0.6/1.2 m) limits
  const safeBoulderM = Math.max(0.05, thresholdM || CHANDRAYAAN_3_CRITERIA.boulderSafeMaxM);
  const rawDanger = new Float32Array(width * height);
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const idx = y * width + x;
      const gx = lum[idx + 1] - lum[idx - 1];
      const gy = lum[(y + 1) * width + x] - lum[(y - 1) * width + x];
      const grad = Math.hypot(gx, gy);
      const dev = Math.abs(lum[idx] - craterBg[idx]);
      const estReliefM =
        ((dev / Math.max(10, stdLum * 1.35)) * 0.08 + (grad / Math.max(14, stdLum * 1.6)) * 0.06) *
        (gsdMetersPerPixel / 0.25) *
        (tanSun / 0.404);
      rawDanger[idx] = Math.min(1, Math.max(0, (estReliefM / safeBoulderM) * 0.72));
    }
  }

  // Detect crater bowls & local micro-relief depressions exceeding crater/boulder threshold
  const craterBowlMask = new Uint8Array(width * height);
  const reliefFeatureMask = new Uint8Array(width * height);
  const reliefDelta = Math.max(12, stdLum * 1.15);
  for (let y = 2; y < height - 2; y++) {
    for (let x = 2; x < width - 2; x++) {
      const i = y * width + x;
      const diff = lum[i] - craterBg[i];
      if (Math.abs(diff) >= reliefDelta) {
        reliefFeatureMask[i] = 1;
      }
      if (craterBg[i] - lum[i] >= Math.max(11, stdLum * 0.95)) {
        craterBowlMask[i] = 1;
      }
    }
  }

  // Extract explicit CraterDetection records from concave dark depression bowls not already claimed by boulder cast shadows
  const craterBowlClusters = extractConnectedComponents(craterBowlMask, lum, width, height, 6, 4000);
  const craters: CraterDetection[] = [];
  const halfSpan = TERRAIN_SIZE_M / 2 - 2;

  for (const cc of craterBowlClusters) {
    // Skip clusters that are actually a confirmed boulder's cast shadow
    const isBoulderShadow = keptShadows.some(
      (sc) => Math.hypot(sc.cx - cc.cx, sc.cy - cc.cy) < 6
    );
    if (isBoulderShadow) continue;

    const spanX = cc.maxX - cc.minX + 1;
    const spanY = cc.maxY - cc.minY + 1;
    const span = Math.max(spanX, spanY);
    const eqDiamPx = Math.max(3.0, Math.sqrt((4 * cc.pixels.length) / Math.PI) * 1.35);
    const diameterM = Number(Math.max(0.3, eqDiamPx * gsdMetersPerPixel).toFixed(2));
    const depthRaw = Math.max(0.12, span * 0.42) * gsdMetersPerPixel * tanSun;
    const depthM = Number(Math.min(diameterM * 0.24, depthRaw).toFixed(2));
    if (diameterM < 0.3) continue;

    const cxNorm = cc.cx / width;
    const cyNorm = cc.cy / height;
    const worldX = Math.max(-halfSpan, Math.min(halfSpan, (cxNorm - 0.5) * TERRAIN_SIZE_M));
    const worldZ = Math.max(-halfSpan, Math.min(halfSpan, (cyNorm - 0.5) * TERRAIN_SIZE_M));
    const { lat, lon } = localToLunarLatLon(site, worldX, worldZ);

    // Chandrayaan-3 crater diameter limits: <0.6 m SAFE, 0.6-1.2 m WARNING, >1.2 m DANGEROUS
    const hazardClass: HazardClass = classifyChandrayaan3Crater(diameterM);

    craters.push({
      id: `CRT-${String(craters.length + 1).padStart(3, '0')}`,
      cxNorm,
      cyNorm,
      radiusNorm: Math.max(0.015, (eqDiamPx * 0.5) / Math.max(width, height)),
      worldX: Number(worldX.toFixed(2)),
      worldZ: Number(worldZ.toFixed(2)),
      lat: Number(lat.toFixed(6)),
      lon: Number(lon.toFixed(6)),
      diameterM,
      depthM,
      hazardClass,
    });
  }

  const reliefClusters = extractConnectedComponents(reliefFeatureMask, lum, width, height, 4, 4000);
  for (const rc of reliefClusters) {
    const eqRadius = Math.max(1.8, Math.sqrt(rc.pixels.length / Math.PI));
    const estDiamM = Math.min(18, eqRadius * 2.0 * gsdMetersPerPixel);
    if (estDiamM < CHANDRAYAAN_3_CRITERIA.craterSafeMaxM) continue;

    const exceedsThresh = estDiamM > CHANDRAYAAN_3_CRITERIA.craterWarningMaxM;
    const redR = exceedsThresh ? Math.min(20, Math.max(3.0, eqRadius * 1.15)) : 0;
    const amberR = Math.min(30, Math.max(4.5, (exceedsThresh ? redR : Math.max(2.6, eqRadius)) * 1.55));
    const x0 = Math.max(0, Math.floor(rc.cx - amberR));
    const x1 = Math.min(width - 1, Math.ceil(rc.cx + amberR));
    const y0 = Math.max(0, Math.floor(rc.cy - amberR));
    const y1 = Math.min(height - 1, Math.ceil(rc.cy + amberR));

    for (let py = y0; py <= y1; py++) {
      for (let px = x0; px <= x1; px++) {
        const d = Math.hypot(px - rc.cx, py - rc.cy);
        let val = 0;
        if (redR > 0 && d <= redR) {
          val = 0.88 - 0.18 * (d / redR);
        } else if (d <= amberR) {
          const base = redR > 0 ? 0.62 : 0.54;
          const denom = Math.max(1, amberR - redR);
          val = base - 0.26 * ((d - redR) / denom);
        }
        const pIdx = py * width + px;
        if (val > rawDanger[pIdx]) rawDanger[pIdx] = val;
      }
    }
  }

  // Stamp confirmed boulder & cast-shadow hazard halos directly from measured heights
  for (let i = 0; i < keptClusters.length; i++) {
    const bc = keptClusters[i];
    const bRec = boulders[i];
    const ov = overlays[i];
    if (!bRec || !ov) continue;

    const bCls = classifyChandrayaan3Boulder(bRec.diameterM);
    const isRed = bCls === 'UNSAFE';
    const isOrange = bCls === 'CAUTION';
    if (!isRed && !isOrange) continue;

    const eqR = Math.max(2.2, Math.sqrt(bc.pixels.length / Math.PI));
    const redR = isRed ? Math.min(24, Math.max(3.6, eqR * 1.35)) : 0;
    const amberR = Math.min(34, Math.max(5.5, (isRed ? redR : eqR * 1.2) * 1.65));
    const shCx = ((ov.shadowStartXNorm + ov.shadowEndXNorm) * 0.5) * width;
    const shCy = ((ov.shadowStartYNorm + ov.shadowEndYNorm) * 0.5) * height;

    for (const [cx, cy] of [
      [bc.cx, bc.cy],
      [shCx, shCy],
    ]) {
      const x0 = Math.max(0, Math.floor(cx - amberR));
      const x1 = Math.min(width - 1, Math.ceil(cx + amberR));
      const y0 = Math.max(0, Math.floor(cy - amberR));
      const y1 = Math.min(height - 1, Math.ceil(cy + amberR));
      for (let py = y0; py <= y1; py++) {
        for (let px = x0; px <= x1; px++) {
          const d = Math.hypot(px - cx, py - cy);
          let val = 0;
          if (redR > 0 && d <= redR) {
            val = 0.92 - 0.18 * (d / redR);
          } else if (d <= amberR) {
            const base = redR > 0 ? 0.64 : 0.55;
            const denom = Math.max(1, amberR - redR);
            val = base - 0.27 * ((d - redR) / denom);
          }
          const pIdx = py * width + px;
          if (val > rawDanger[pIdx]) rawDanger[pIdx] = val;
        }
      }
    }
  }

  const smoothPass1 = boxMeanField(rawDanger, width, height, 5);
  const smoothPass2 = boxMeanField(smoothPass1, width, height, 4);

  const dangerCanvas = document.createElement('canvas');
  dangerCanvas.width = width;
  dangerCanvas.height = height;
  const dCtx = dangerCanvas.getContext('2d')!;
  const dData = dCtx.createImageData(width, height);

  let safePixels = 0;
  let cautionPixels = 0;
  let unsafePixels = 0;

  const smoothStep = (edge0: number, edge1: number, x: number) => {
    const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
    return t * t * (3 - 2 * t);
  };
  const overlayChannel = (baseL: number, tint: number) =>
    baseL < 128
      ? (2 * baseL * tint) / 255
      : 255 - (2 * (255 - baseL) * (255 - tint)) / 255;

  for (let i = 0; i < lum.length; i++) {
    const d = Math.min(1, Math.max(smoothPass2[i], rawDanger[i] * 0.82));
    if (d >= 0.65) unsafePixels++;
    else if (d >= 0.34) cautionPixels++;
    else safePixels++;

    // Photorealistic subtle Green -> Orange -> Red glaze preserving natural lunar regolith detail
    const wOrange = smoothStep(0.28, 0.40, d);
    const wRed = smoothStep(0.59, 0.70, d);

    // Subtle sage-green [52, 168, 108] -> warm amber [245, 158, 11] -> crimson [225, 45, 55]
    const gToOrR = 52 + (245 - 52) * wOrange;
    const gToOrG = 168 + (158 - 168) * wOrange;
    const gToOrB = 108 + (11 - 108) * wOrange;

    const tr = gToOrR + (225 - gToOrR) * wRed;
    const tg = gToOrG + (45 - gToOrG) * wRed;
    const tb = gToOrB + (55 - gToOrB) * wRed;

    // Keep safe plain mostly photorealistic grayscale (~9% tint), highlight caution (24%) and danger (38%)
    const strength = 0.09 + wOrange * 0.15 + wRed * 0.14;
    const origR = rgba[i * 4];
    const origG = rgba[i * 4 + 1];
    const origB = rgba[i * 4 + 2];
    const baseL = lum[i];

    const ovR = overlayChannel(baseL, tr);
    const ovG = overlayChannel(baseL, tg);
    const ovB = overlayChannel(baseL, tb);

    dData.data[i * 4] = Math.max(0, Math.min(255, Math.round(origR * (1 - strength) + ovR * strength)));
    dData.data[i * 4 + 1] = Math.max(0, Math.min(255, Math.round(origG * (1 - strength) + ovG * strength)));
    dData.data[i * 4 + 2] = Math.max(0, Math.min(255, Math.round(origB * (1 - strength) + ovB * strength)));
    dData.data[i * 4 + 3] = 255;
  }
  dCtx.putImageData(dData, 0, 0);

  const totalPx = Math.max(1, lum.length);
  const dangerStats = {
    safePct: Number(((safePixels / totalPx) * 100).toFixed(1)),
    cautionPct: Number(((cautionPixels / totalPx) * 100).toFixed(1)),
    unsafePct: Number(((unsafePixels / totalPx) * 100).toFixed(1)),
    thresholdCm: Number((safeBoulderM * 100).toFixed(1)),
  };

  // Build 192x192 photometric Shape-from-Shading + crater/boulder DEM heightfield
  const heightGridSize = 192;
  const sunUx = Math.sin(azRad);
  const sunUy = Math.cos(azRad);
  const coarseSlope = new Float32Array(heightGridSize * heightGridSize);

  for (let gy = 0; gy < heightGridSize; gy++) {
    const py = Math.min(height - 1, Math.floor((gy / (heightGridSize - 1)) * (height - 1)));
    for (let gx = 0; gx < heightGridSize; gx++) {
      const px = Math.min(width - 1, Math.floor((gx / (heightGridSize - 1)) * (width - 1)));
      const idx = py * width + px;
      coarseSlope[gy * heightGridSize + gx] = (lum[idx] - craterBg[idx]) / Math.max(18, stdLum);
    }
  }

  // Bidirectional damped photoclinometry integration along sun azimuth vector
  const demFwd = new Float32Array(heightGridSize * heightGridSize);
  const stepN = 28;
  const decay = 0.88;
  for (let gy = 0; gy < heightGridSize; gy++) {
    for (let gx = 0; gx < heightGridSize; gx++) {
      let accFwd = 0;
      let accBwd = 0;
      let w = 1;
      for (let s = 1; s <= stepN; s++) {
        w *= decay;
        const sxF = Math.round(gx - sunUx * s);
        const syF = Math.round(gy - sunUy * s);
        if (sxF >= 0 && sxF < heightGridSize && syF >= 0 && syF < heightGridSize) {
          accFwd += coarseSlope[syF * heightGridSize + sxF] * w;
        }
        const sxB = Math.round(gx + sunUx * s);
        const syB = Math.round(gy + sunUy * s);
        if (sxB >= 0 && sxB < heightGridSize && syB >= 0 && syB < heightGridSize) {
          accBwd -= coarseSlope[syB * heightGridSize + sxB] * w;
        }
      }
      demFwd[gy * heightGridSize + gx] = (accFwd + accBwd) * 0.14;
    }
  }

  // Combine integrated photoclinometry slope relief + local luminance micro-relief
  const heightGrid = new Float32Array(heightGridSize * heightGridSize);
  let demSum = 0;
  for (let i = 0; i < heightGrid.length; i++) {
    const val = demFwd[i] + coarseSlope[i] * 0.42;
    heightGrid[i] = val;
    demSum += val;
  }
  const demMean = demSum / heightGrid.length;
  for (let i = 0; i < heightGrid.length; i++) {
    heightGrid[i] -= demMean;
  }

  // Sculpt real 3D concave crater bowls & raised ejecta rims at detected crater locations
  for (const cr of craters) {
    const cxG = cr.cxNorm * (heightGridSize - 1);
    const cyG = cr.cyNorm * (heightGridSize - 1);
    const rG = Math.max(3.5, (cr.diameterM / TERRAIN_SIZE_M) * heightGridSize * 0.55);
    const depthScale = Math.min(2.6, Math.max(0.75, cr.depthM * 4.5));
    const x0 = Math.max(0, Math.floor(cxG - rG * 1.65));
    const x1 = Math.min(heightGridSize - 1, Math.ceil(cxG + rG * 1.65));
    const y0 = Math.max(0, Math.floor(cyG - rG * 1.65));
    const y1 = Math.min(heightGridSize - 1, Math.ceil(cyG + rG * 1.65));
    for (let gy = y0; gy <= y1; gy++) {
      for (let gx = x0; gx <= x1; gx++) {
        const norm = Math.hypot(gx - cxG, gy - cyG) / rG;
        if (norm < 1.0) {
          const bowl = -depthScale * (1 - norm * norm);
          const rim = Math.pow(norm, 4) * (depthScale * 0.28);
          heightGrid[gy * heightGridSize + gx] += bowl + rim;
        } else if (norm < 1.65) {
          heightGrid[gy * heightGridSize + gx] += depthScale * 0.28 * Math.exp(-(norm - 1.0) * 3.8);
        }
      }
    }
  }

  // Light smoothing pass so terrain vertices stay silky without staircase artifacts
  const smoothedGrid = boxMeanField(heightGrid, heightGridSize, heightGridSize, 1);

  // Run genuine TensorFlow.js CNN/MLP inference on candidate patches + coarse spatial heatmap
  let mlSummary: ImageMlSummary | null = null;
  if (detectorMode !== 'photometric') {
    const mlKind: MlModelKind = detectorMode === 'hybrid-cnn' ? 'cnn' : 'mlp';
    const overlayByBoulderId = new Map(overlays.map((o) => [o.boulderId, o]));
    const queries = [
      ...boulders.map((b) => {
        const ov = overlayByBoulderId.get(b.id);
        return {
          cxPx: ov ? ov.cxNorm * width : width * 0.5,
          cyPx: ov ? ov.cyNorm * height : height * 0.5,
          windowPx: ov ? Math.max(14, Math.min(34, Math.max(ov.radiusNormX * width, ov.radiusNormY * height) * 4.2)) : 18,
        };
      }),
      ...craters.map((c) => ({
        cxPx: c.cxNorm * width,
        cyPx: c.cyNorm * height,
        windowPx: Math.max(20, Math.min(54, c.radiusNorm * Math.max(width, height) * 2.8)),
      })),
    ];

    try {
      const [{ predictions, inferenceMs, artifact }, heatmapRes] = await Promise.all([
        predictCandidatesWithMl(rgba, width, height, queries, mlKind),
        generateMlProbabilityHeatmap(rgba, width, height, mlKind, 22, 14),
      ]);

      let verifiedBoulders = 0;
      let sumBldConf = 0;
      for (let i = 0; i < boulders.length; i++) {
        const pred = predictions[i];
        if (!pred) continue;
        boulders[i].mlPrediction = pred;
        boulders[i].mlPredictedClass = pred.predictedClass;
        // Blend geometric confidence with live neural-network P(boulder)
        const pBld = pred.probabilities.boulder;
        boulders[i].confidence = Number(Math.max(0.2, Math.min(0.99, pBld * 0.65 + boulders[i].confidence * 0.35)).toFixed(3));
        sumBldConf += pBld;
        if (pred.predictedClass === 'boulder' || pBld >= 0.45) {
          verifiedBoulders++;
        }
      }

      let verifiedCraters = 0;
      let sumCrtConf = 0;
      for (let i = 0; i < craters.length; i++) {
        const pred = predictions[boulders.length + i];
        if (!pred) continue;
        craters[i].mlPrediction = pred;
        const pCrt = pred.probabilities.crater;
        sumCrtConf += pCrt;
        if (pred.predictedClass === 'crater' || pCrt >= 0.45) {
          verifiedCraters++;
        }
      }

      const activeArt = artifact ?? getActiveModelArtifact(mlKind);
      mlSummary = {
        modelId: activeArt.modelId,
        modelName: activeArt.displayName,
        modelKind: mlKind,
        detectorMode,
        inferenceMs: Number((inferenceMs + heatmapRes.inferenceMs).toFixed(1)),
        evaluatedBoulders: boulders.length,
        verifiedBoulders,
        evaluatedCraters: craters.length,
        verifiedCraters,
        meanBoulderConfidence: boulders.length > 0 ? Number((sumBldConf / boulders.length).toFixed(4)) : 0,
        meanCraterConfidence: craters.length > 0 ? Number((sumCrtConf / craters.length).toFixed(4)) : 0,
        heatmapDataUrl: heatmapRes.heatmapDataUrl,
        gridCols: 22,
        gridRows: 14,
        highProbTiles: heatmapRes.highProbTiles,
      };
    } catch (mlErr) {
      console.warn('LUNARIS ML inference fallback to photometric:', mlErr);
      mlSummary = null;
    }
  }

  return {
    imageUrl: resolvedImageUrl,
    imageLabel,
    width,
    height,
    gsdMetersPerPixel,
    estimatedSunAzimuthDeg,
    meanLuminance: Number(meanLum.toFixed(1)),
    stdLuminance: Number(stdLum.toFixed(1)),
    boulderMaskDataUrl: boulderCanvas.toDataURL('image/png'),
    shadowMaskDataUrl: shadowCanvas.toDataURL('image/png'),
    dangerMapDataUrl: dangerCanvas.toDataURL('image/png'),
    dangerStats,
    heightGrid: smoothedGrid,
    heightGridSize,
    boulders,
    craters,
    overlays,
    mlSummary,
  };
}

