import { BoulderRecord, CraterSpec, ImageAnalysisResult, LunarSiteConfig } from '../types/lunar';

export const TERRAIN_SIZE_M = 120; // 120m x 120m operational patch
export const GRID_DIM = 24; // 24 x 24 cells
export const CELL_SIZE_M = TERRAIN_SIZE_M / GRID_DIM; // 5m per cell
export const METERS_PER_DEGREE_LAT = 30323; // ~1737.4 km lunar radius

export const LUNAR_SITES: Record<LunarSiteConfig['id'], LunarSiteConfig> = {
  'chandrayaan-3': {
    id: 'chandrayaan-3',
    name: 'Chandrayaan-3 · Shiv Shakti Point',
    shortName: 'Chandrayaan-3',
    regionLabel: 'Southern Highlands Inter-Crater Plain',
    centerLat: -69.373,
    centerLon: 32.348,
    coordinateLabel: '69.373°S, 32.348°E',
    missionAgency: 'ISRO / South Polar Margin',
    defaultSunElevationDeg: 14,
    defaultSunAzimuthDeg: 228,
    terrainRoughness: 0.42,
    sfdSlopeAlpha: 2.38,
    sfdDensityK: 0.048,
    description:
      'Representative southern highlands regolith patch modeled after low-sun polar illumination between Manzinus C and Simpelius N.',
    provenanceNote:
      'Synthetic 120 m × 120 m procedural relief & illustrative boulder population calibrated to polar highland distributions.',
    craters: [
      { id: 'CR-C3-1', x: -24, z: -18, radius: 17, depth: 3.1, rimHeight: 0.95 },
      { id: 'CR-C3-2', x: 26, z: 16, radius: 13, depth: 2.3, rimHeight: 0.72 },
      { id: 'CR-C3-3', x: 18, z: -30, radius: 9.5, depth: 1.55, rimHeight: 0.48 },
      { id: 'CR-C3-4', x: -34, z: 27, radius: 11, depth: 1.85, rimHeight: 0.56 },
      { id: 'CR-C3-5', x: 2, z: 6, radius: 6.2, depth: 0.95, rimHeight: 0.28 },
      { id: 'CR-C3-6', x: -8, z: 36, radius: 7.4, depth: 1.15, rimHeight: 0.34 },
      { id: 'CR-C3-7', x: 41, z: -11, radius: 8.0, depth: 1.35, rimHeight: 0.40 },
    ],
    defaultStartCell: [21, 2],
    defaultGoalCell: [2, 21],
  },
  'apollo-15': {
    id: 'apollo-15',
    name: 'Apollo 15 · Hadley-Apennine Mare',
    shortName: 'Apollo 15',
    regionLabel: 'Palus Putredinis Basalt Plain',
    centerLat: 26.132,
    centerLon: 3.634,
    coordinateLabel: '26.132°N, 3.634°E',
    missionAgency: 'NASA / Mare-Highland Boundary',
    defaultSunElevationDeg: 22,
    defaultSunAzimuthDeg: 145,
    terrainRoughness: 0.31,
    sfdSlopeAlpha: 2.15,
    sfdDensityK: 0.036,
    description:
      'Smoother mare basalt regolith with crisp rimmed secondary craters and localized blocky ejecta aprons.',
    provenanceNote:
      'Synthetic procedural mare surface & illustrative boulder catalogue for OHRC high-resolution comparison.',
    craters: [
      { id: 'CR-A15-1', x: -16, z: 12, radius: 15, depth: 2.7, rimHeight: 0.85 },
      { id: 'CR-A15-2', x: 29, z: -19, radius: 14, depth: 2.45, rimHeight: 0.78 },
      { id: 'CR-A15-3', x: -36, z: -28, radius: 10, depth: 1.65, rimHeight: 0.50 },
      { id: 'CR-A15-4', x: 8, z: 32, radius: 8.5, depth: 1.35, rimHeight: 0.42 },
      { id: 'CR-A15-5', x: 5, z: -4, radius: 5.5, depth: 0.85, rimHeight: 0.25 },
    ],
    defaultStartCell: [20, 3],
    defaultGoalCell: [3, 20],
  },
};

export function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function hash2D(ix: number, iz: number, seed: number): number {
  const n = Math.sin(ix * 127.1 + iz * 311.7 + seed * 74.7) * 43758.5453123;
  return n - Math.floor(n);
}

function valueNoise2D(x: number, z: number, seed: number): number {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);

  const a = hash2D(ix, iz, seed);
  const b = hash2D(ix + 1, iz, seed);
  const c = hash2D(ix, iz + 1, seed);
  const d = hash2D(ix + 1, iz + 1, seed);

  return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz;
}

function fbm2D(x: number, z: number, seed: number): number {
  let value = 0;
  let amp = 0.5;
  let freq = 1;
  for (let i = 0; i < 4; i++) {
    value += amp * (valueNoise2D(x * freq, z * freq, seed + i * 19) * 2 - 1);
    freq *= 2.05;
    amp *= 0.48;
  }
  return value;
}

function craterProfile(dx: number, dz: number, crater: CraterSpec): number {
  const r = Math.sqrt(dx * dx + dz * dz);
  const norm = r / crater.radius;
  if (norm > 1.85) return 0;

  if (norm < 1.0) {
    // Parabolic bowl transitioning smoothly up to rim crest
    const bowl = -crater.depth * (1 - norm * norm);
    const rimBlend = Math.pow(norm, 4) * crater.rimHeight;
    return bowl + rimBlend;
  }
  // Exponential ejecta rim decay outside crater
  const t = norm - 1.0;
  return crater.rimHeight * Math.exp(-t * 3.8);
}

export function getSiteSeed(siteId: LunarSiteConfig['id']): number {
  return siteId === 'chandrayaan-3' ? 3091 : 1571;
}

export function getTerrainHeight(
  siteId: LunarSiteConfig['id'],
  x: number,
  z: number
): number {
  const site = LUNAR_SITES[siteId];
  const seed = getSiteSeed(siteId);

  // Broad undulating lunar highland/mare swells
  let h = fbm2D(x * 0.025, z * 0.025, seed) * (1.8 * site.terrainRoughness + 0.55);
  h += fbm2D(x * 0.09, z * 0.09, seed + 97) * (0.28 * site.terrainRoughness);

  if (siteId === 'chandrayaan-3') {
    h += Math.cos(x * 0.022 - z * 0.018) * 0.65;
  }

  // Superimpose analytical impact craters
  for (const crater of site.craters) {
    h += craterProfile(x - crater.x, z - crater.z, crater);
  }

  return h;
}

export function getTerrainSlopeDeg(
  siteId: LunarSiteConfig['id'],
  x: number,
  z: number
): number {
  const eps = 0.6;
  const hL = getTerrainHeight(siteId, x - eps, z);
  const hR = getTerrainHeight(siteId, x + eps, z);
  const hD = getTerrainHeight(siteId, x, z - eps);
  const hU = getTerrainHeight(siteId, x, z + eps);
  const dx = (hR - hL) / (2 * eps);
  const dz = (hU - hD) / (2 * eps);
  const grad = Math.sqrt(dx * dx + dz * dz);
  return (Math.atan(grad) * 180) / Math.PI;
}

export function sampleSurfaceHeight(
  siteId: LunarSiteConfig['id'],
  x: number,
  z: number,
  imageAnalysis: ImageAnalysisResult | null
): number {
  if (!imageAnalysis) {
    return getTerrainHeight(siteId, x, z);
  }
  const n = imageAnalysis.heightGridSize;
  const u = Math.max(0, Math.min(1, (x + TERRAIN_SIZE_M / 2) / TERRAIN_SIZE_M));
  const v = Math.max(0, Math.min(1, (z + TERRAIN_SIZE_M / 2) / TERRAIN_SIZE_M));
  const fx = u * (n - 1);
  const fy = v * (n - 1);
  const x0 = Math.floor(fx);
  const y0 = Math.floor(fy);
  const x1 = Math.min(n - 1, x0 + 1);
  const y1 = Math.min(n - 1, y0 + 1);
  const tx = fx - x0;
  const ty = fy - y0;

  const g = imageAnalysis.heightGrid;
  const h00 = g[y0 * n + x0];
  const h10 = g[y0 * n + x1];
  const h01 = g[y1 * n + x0];
  const h11 = g[y1 * n + x1];
  const hx0 = h00 + (h10 - h00) * tx;
  const hx1 = h01 + (h11 - h01) * tx;
  return hx0 + (hx1 - hx0) * ty;
}

export function sampleSurfaceSlopeDeg(
  siteId: LunarSiteConfig['id'],
  x: number,
  z: number,
  imageAnalysis: ImageAnalysisResult | null,
  baselineM = 1.8
): { slopeDeg: number; gradX: number; gradZ: number } {
  const hL = sampleSurfaceHeight(siteId, x - baselineM, z, imageAnalysis);
  const hR = sampleSurfaceHeight(siteId, x + baselineM, z, imageAnalysis);
  const hD = sampleSurfaceHeight(siteId, x, z - baselineM, imageAnalysis);
  const hU = sampleSurfaceHeight(siteId, x, z + baselineM, imageAnalysis);
  const gradX = (hR - hL) / (2 * baselineM);
  const gradZ = (hU - hD) / (2 * baselineM);
  const grad = Math.hypot(gradX, gradZ);
  const slopeDeg = (Math.atan(grad) * 180) / Math.PI;
  return { slopeDeg, gradX, gradZ };
}

export function localToLunarLatLon(
  site: LunarSiteConfig,
  x: number,
  z: number
): { lat: number; lon: number } {
  const lat = site.centerLat - z / METERS_PER_DEGREE_LAT;
  const cosLat = Math.max(0.08, Math.cos((site.centerLat * Math.PI) / 180));
  const lon = site.centerLon + x / (METERS_PER_DEGREE_LAT * cosLat);
  return { lat, lon };
}

export function generateSiteBoulders(
  siteId: LunarSiteConfig['id'],
  sunElevationDeg: number,
  detectionLimitM: number
): BoulderRecord[] {
  const site = LUNAR_SITES[siteId];
  const rng = createSeededRng(getSiteSeed(siteId) + 404);
  const boulders: BoulderRecord[] = [];
  const tanSun = Math.tan((Math.max(4, sunElevationDeg) * Math.PI) / 180);

  // Generate realistic boulders clustered naturally near crater rims & ejecta fields
  const count = siteId === 'apollo-15' ? 46 : 54;

  for (let i = 0; i < count; i++) {
    let bx = 0;
    let bz = 0;

    if (i < count * 0.68) {
      // Cluster around crater ejecta rims (real lunar boulder genesis)
      const crater = site.craters[Math.floor(rng() * site.craters.length)];
      const angle = rng() * Math.PI * 2;
      const dist = crater.radius * (0.88 + rng() * 0.72);
      bx = crater.x + Math.cos(angle) * dist;
      bz = crater.z + Math.sin(angle) * dist;
    } else {
      bx = (rng() - 0.5) * (TERRAIN_SIZE_M - 12);
      bz = (rng() - 0.5) * (TERRAIN_SIZE_M - 12);
    }

    bx = Math.max(-55, Math.min(55, bx));
    bz = Math.max(-55, Math.min(55, bz));

    // Keep immediate start/goal landing pads clearer for navigable demonstrations
    const startX = -TERRAIN_SIZE_M / 2 + (site.defaultStartCell[1] + 0.5) * CELL_SIZE_M;
    const startZ = -TERRAIN_SIZE_M / 2 + (site.defaultStartCell[0] + 0.5) * CELL_SIZE_M;
    const goalX = -TERRAIN_SIZE_M / 2 + (site.defaultGoalCell[1] + 0.5) * CELL_SIZE_M;
    const goalZ = -TERRAIN_SIZE_M / 2 + (site.defaultGoalCell[0] + 0.5) * CELL_SIZE_M;
    if (Math.hypot(bx - startX, bz - startZ) < 6.5 || Math.hypot(bx - goalX, bz - goalZ) < 6.5) {
      bx += 9.5;
    }

    // Power-law-like diameter sample between 0.34 m and 2.65 m
    const u = rng();
    const diameterM = Number((0.36 * Math.pow(1 - u * 0.88, -0.58)).toFixed(2));
    const aspectH = 0.42 + rng() * 0.28; // lunar rocks typical H/D ~ 0.42..0.70
    const heightM = Number((diameterM * aspectH).toFixed(2));
    const shadowLengthM = Number((heightM / tanSun).toFixed(2));
    const uncertaintyM = Number((0.04 + (diameterM < 0.7 ? 0.05 : 0.03) + rng() * 0.04).toFixed(2));

    let minCraterRimDist = 999;
    for (const c of site.craters) {
      const d = Math.abs(Math.hypot(bx - c.x, bz - c.z) - c.radius);
      if (d < minCraterRimDist) minCraterRimDist = d;
    }

    const y = getTerrainHeight(siteId, bx, bz);
    const { lat, lon } = localToLunarLatLon(site, bx, bz);
    const isDetectedInSource = diameterM >= detectionLimitM * 0.92;
    const confidence = Number(
      Math.min(0.97, Math.max(0.54, 0.58 + (diameterM - 0.35) * 0.28 - uncertaintyM * 0.4)).toFixed(2)
    );

    boulders.push({
      id: `BLD-${String(i + 1).padStart(3, '0')}`,
      siteId,
      x: Number(bx.toFixed(2)),
      z: Number(bz.toFixed(2)),
      y: Number(y.toFixed(3)),
      lat: Number(lat.toFixed(6)),
      lon: Number(lon.toFixed(6)),
      diameterM,
      heightM,
      shadowLengthM,
      uncertaintyM,
      confidence,
      pSeenHazard: 0, // computed in hazardEngine
      hazardClass: 'CAUTION',
      craterProximityM: Number(minCraterRimDist.toFixed(1)),
      rotationY: rng() * Math.PI * 2,
      seed: Math.floor(rng() * 10000),
      isDetectedInSource,
    });
  }

  return boulders;
}
