import {
  BoulderRecord,
  HazardCell,
  ImageAnalysisResult,
  LandingCandidate,
  LunarSiteConfig,
  OptimalLandingSolution,
} from '../types/lunar';
import {
  CELL_SIZE_M,
  GRID_DIM,
  LUNAR_SITES,
  localToLunarLatLon,
  sampleSurfaceHeight,
  sampleSurfaceSlopeDeg,
} from './lunarTerrain';

export const LANDER_CLEARANCE_LIMIT_M = 0.2; // 20 cm Chandrayaan-3 safe boulder diameter limit
export const LANDER_FOOTPRINT_RADIUS_M = 3.05; // meters covering all 4 footpads + ~0.8 m safety margin
export const MAX_LANDER_SLOPE_DEG = 10; // Chandrayaan-3 max allowed slope (5°-10° warning, >10° dangerous)
export const MAX_FOOTPAD_TILT_DEG = 10; // Chandrayaan-3 max differential footpad tilt
export const MIN_OPEN_COMPONENT_CELLS = 10; // minimum connected safe cells for rover path establishment

export function formatThresholdCm(meters: number): string {
  const cm = meters * 100;
  if (cm < 1) return `${cm.toFixed(2)} cm`;
  return `${Number.isInteger(cm) ? cm : cm.toFixed(1)} cm`;
}

export function formatThresholdDisplay(meters: number): string {
  const cm = meters * 100;
  if (cm < 1) return `${cm.toFixed(2)} cm`;
  return `${Math.round(cm)} cm (${meters.toFixed(2)} m)`;
}

interface HeadingSpec {
  deg: number;
  compass: string;
  dr: number;
  dc: number;
  dirX: number;
  dirZ: number;
  yawRad: number;
}

const HEADINGS: HeadingSpec[] = [
  { deg: 0, compass: 'N', dr: -1, dc: 0, dirX: 0, dirZ: -1, yawRad: Math.atan2(0, -1) },
  { deg: 45, compass: 'NE', dr: -1, dc: 1, dirX: Math.SQRT1_2, dirZ: -Math.SQRT1_2, yawRad: Math.atan2(Math.SQRT1_2, -Math.SQRT1_2) },
  { deg: 90, compass: 'E', dr: 0, dc: 1, dirX: 1, dirZ: 0, yawRad: Math.atan2(1, 0) },
  { deg: 135, compass: 'SE', dr: 1, dc: 1, dirX: Math.SQRT1_2, dirZ: Math.SQRT1_2, yawRad: Math.atan2(Math.SQRT1_2, Math.SQRT1_2) },
  { deg: 180, compass: 'S', dr: 1, dc: 0, dirX: 0, dirZ: 1, yawRad: Math.atan2(0, 1) },
  { deg: 225, compass: 'SW', dr: 1, dc: -1, dirX: -Math.SQRT1_2, dirZ: Math.SQRT1_2, yawRad: Math.atan2(-Math.SQRT1_2, Math.SQRT1_2) },
  { deg: 270, compass: 'W', dr: 0, dc: -1, dirX: -1, dirZ: 0, yawRad: Math.atan2(-1, 0) },
  { deg: 315, compass: 'NW', dr: -1, dc: -1, dirX: -Math.SQRT1_2, dirZ: -Math.SQRT1_2, yawRad: Math.atan2(-Math.SQRT1_2, -Math.SQRT1_2) },
];

const DIRS_8: [number, number][] = [
  [-1, 0],
  [1, 0],
  [0, -1],
  [0, 1],
  [-1, -1],
  [-1, 1],
  [1, -1],
  [1, 1],
];

interface CraterDisc {
  x: number;
  z: number;
  radius: number;
  depthM: number;
}

function idxOf(r: number, c: number): number {
  return r * GRID_DIM + c;
}

function isTraversable(cell: HazardCell | undefined): boolean {
  return Boolean(cell && cell.hasData && cell.hazardClass !== 'UNSAFE');
}

function extractCriticalCraters(
  site: LunarSiteConfig,
  imageAnalysis: ImageAnalysisResult | null,
  craterLimitDiamM: number
): CraterDisc[] {
  if (imageAnalysis) {
    return imageAnalysis.craters
      .filter((cr) => cr.diameterM > craterLimitDiamM)
      .map((cr) => ({
        x: cr.worldX,
        z: cr.worldZ,
        radius: Math.max(0.5, cr.diameterM * 0.5),
        depthM: cr.depthM,
      }));
  }
  return site.craters
    .filter((cr) => cr.radius * 2 > craterLimitDiamM)
    .map((cr) => ({
      x: cr.x,
      z: cr.z,
      radius: cr.radius * 0.88,
      depthM: cr.depth,
    }));
}

function minEdgeDistToBoulders(x: number, z: number, criticalBoulders: BoulderRecord[]): number {
  let nearest = 60;
  for (const b of criticalBoulders) {
    const d = Math.hypot(b.x - x, b.z - z) - b.diameterM * 0.5;
    if (d < nearest) nearest = d;
  }
  return nearest;
}

function minEdgeDistToCraters(x: number, z: number, criticalCraters: CraterDisc[]): number {
  let nearest = 60;
  for (const cr of criticalCraters) {
    const d = Math.hypot(cr.x - x, cr.z - z) - cr.radius;
    if (d < nearest) nearest = d;
  }
  return nearest;
}

export function computeOptimalLandingSite(
  siteId: LunarSiteConfig['id'],
  cells: HazardCell[],
  boulders: BoulderRecord[],
  goalCell: [number, number],
  imageAnalysis: ImageAnalysisResult | null = null,
  clearanceLimitM: number = LANDER_CLEARANCE_LIMIT_M
): OptimalLandingSolution {
  const site = LUNAR_SITES[siteId];
  const total = GRID_DIM * GRID_DIM;
  const grid: (HazardCell | undefined)[] = new Array(total);
  for (const c of cells) {
    grid[idxOf(c.row, c.col)] = c;
  }

  // Chandrayaan-3 hazard exclusion for purple optimum landing zones:
  // Exclude DANGEROUS boulders (> 25 cm Ø) and DANGEROUS craters (> 1.2 m Ø),
  // or tighten dynamically if a smaller clearanceLimitM is explicitly passed.
  const boulderLimitDiamM = Math.max(clearanceLimitM, 0.25);
  const craterLimitDiamM = clearanceLimitM < 0.2 ? Math.max(0.6, clearanceLimitM * 4) : 1.2;
  const criticalBoulders = boulders.filter((b) => b.diameterM > boulderLimitDiamM);
  const criticalCraters = extractCriticalCraters(site, imageAnalysis, craterLimitDiamM);

  // Mark cells free of dangerous boulders/craters for rover path establishment
  const cellClearForRover = new Uint8Array(total);
  for (let i = 0; i < total; i++) {
    const cell = grid[i];
    if (!isTraversable(cell) || !cell) continue;
    const bDist = minEdgeDistToBoulders(cell.centerX, cell.centerZ, criticalBoulders);
    const cDist = minEdgeDistToCraters(cell.centerX, cell.centerZ, criticalCraters);
    if (bDist >= 0.4 && cDist >= 0.25) {
      cellClearForRover[i] = 1;
    }
  }

  // 1. Precompute connected traversable exploration components via BFS (preferring strict clear cells)
  const componentId = new Int32Array(total).fill(-1);
  const componentSizes: number[] = [];
  const componentCentroids: { x: number; z: number }[] = [];

  for (let i = 0; i < total; i++) {
    if (componentId[i] !== -1 || !isTraversable(grid[i])) continue;
    const compIdx = componentSizes.length;
    const queue = [i];
    componentId[i] = compIdx;
    let head = 0;
    let sumX = 0;
    let sumZ = 0;
    while (head < queue.length) {
      const curr = queue[head++];
      const cell = grid[curr]!;
      sumX += cell.centerX;
      sumZ += cell.centerZ;
      const r = Math.floor(curr / GRID_DIM);
      const c = curr % GRID_DIM;
      for (const [dr, dc] of DIRS_8) {
        const nr = r + dr;
        const nc = c + dc;
        if (nr < 0 || nr >= GRID_DIM || nc < 0 || nc >= GRID_DIM) continue;
        const nIdx = idxOf(nr, nc);
        if (componentId[nIdx] === -1 && isTraversable(grid[nIdx])) {
          componentId[nIdx] = compIdx;
          queue.push(nIdx);
        }
      }
    }
    componentSizes.push(queue.length);
    componentCentroids.push({
      x: sumX / queue.length,
      z: sumZ / queue.length,
    });
  }

  // 2. Reverse Dijkstra from goalCell over traversable cells to get shortest safe cost & next-hop direction
  const INF = Number.POSITIVE_INFINITY;
  const distToGoal = new Float64Array(total).fill(INF);
  const nextTowardGoal = new Int32Array(total).fill(-1);

  const safeGoalR = Math.max(0, Math.min(GRID_DIM - 1, goalCell[0]));
  const safeGoalC = Math.max(0, Math.min(GRID_DIM - 1, goalCell[1]));
  const goalIdx = idxOf(safeGoalR, safeGoalC);
  const visited = new Uint8Array(total);
  const pq: number[] = [];

  if (grid[goalIdx]?.hasData) {
    distToGoal[goalIdx] = 0;
    pq.push(goalIdx);
  }

  while (pq.length > 0) {
    let bestPos = 0;
    for (let i = 1; i < pq.length; i++) {
      if (distToGoal[pq[i]] < distToGoal[pq[bestPos]]) bestPos = i;
    }
    const u = pq[bestPos];
    pq[bestPos] = pq[pq.length - 1];
    pq.pop();
    if (visited[u]) continue;
    visited[u] = 1;

    const ur = Math.floor(u / GRID_DIM);
    const uc = u % GRID_DIM;
    const uCell = grid[u]!;
    for (const [dr, dc] of DIRS_8) {
      const nr = ur + dr;
      const nc = uc + dc;
      if (nr < 0 || nr >= GRID_DIM || nc < 0 || nc >= GRID_DIM) continue;
      const v = idxOf(nr, nc);
      const vCell = grid[v];
      if (!isTraversable(vCell)) continue;
      const stepM = Math.hypot(dr, dc) * CELL_SIZE_M;
      const riskCost =
        (uCell.hazardClass === 'CAUTION' ? 4.5 : 0) + uCell.pCombined * 18;
      const cand = distToGoal[u] + stepM + riskCost;
      if (cand < distToGoal[v]) {
        distToGoal[v] = cand;
        nextTowardGoal[v] = u;
        pq.push(v);
      }
    }
  }

  const unsafeOrNoDataCells = cells.filter(
    (c) => !c.hasData || c.hazardClass === 'UNSAFE'
  );
  const totalValidCells = Math.max(1, cells.filter((c) => c.hasData).length);
  const maxComponentSize = componentSizes.reduce((m, s) => Math.max(m, s), 0);

  let totalInteriorCells = 0;
  let excludedByHazardGrid = 0;
  let excludedByBoulder = 0;
  let excludedByCrater = 0;
  let excludedBySlope = 0;
  let excludedByNoPath = 0;

  // 3. Evaluate ALL interior landing cells against Chandrayaan-3 boulder Ø, crater Ø, slope & rover path rules
  const strictOptimalZones: LandingCandidate[] = [];
  const relaxedCandidates: LandingCandidate[] = [];

  for (let r = 1; r < GRID_DIM - 1; r++) {
    for (let c = 1; c < GRID_DIM - 1; c++) {
      totalInteriorCells++;
      const padIdx = idxOf(r, c);
      const padCell = grid[padIdx];
      if (!isTraversable(padCell) || !padCell) {
        excludedByHazardGrid++;
        continue;
      }

      const cx = padCell.centerX;
      const cz = padCell.centerZ;
      const elevationM = sampleSurfaceHeight(siteId, cx, cz, imageAnalysis);
      const { slopeDeg } = sampleSurfaceSlopeDeg(siteId, cx, cz, imageAnalysis, 1.9);

      // 4-footpad levelness check (~2.1 m leg diagonal)
      const legR = 1.65;
      const hFL = sampleSurfaceHeight(siteId, cx - legR, cz - legR, imageAnalysis);
      const hFR = sampleSurfaceHeight(siteId, cx + legR, cz - legR, imageAnalysis);
      const hRL = sampleSurfaceHeight(siteId, cx - legR, cz + legR, imageAnalysis);
      const hRR = sampleSurfaceHeight(siteId, cx + legR, cz + legR, imageAnalysis);
      const maxLegDiff = Math.max(hFL, hFR, hRL, hRR) - Math.min(hFL, hFR, hRL, hRR);
      const footpadTiltDeg = (Math.atan(maxLegDiff / (legR * 2.2)) * 180) / Math.PI;

      // Exact edge clearances from dangerous boulders (>25 cm Ø) and craters (>1.2 m Ø)
      const rawNearestBoulderM = minEdgeDistToBoulders(cx, cz, criticalBoulders);
      const rawNearestCraterM = minEdgeDistToCraters(cx, cz, criticalCraters);
      const nearestBoulderM = Math.max(0, rawNearestBoulderM);
      const nearestCraterM = Math.max(0, rawNearestCraterM);

      // Also track nearest UNSAFE/NO_DATA grid cell for telemetry
      let nearestHazardM = Math.min(nearestBoulderM, nearestCraterM);
      for (const uc of unsafeOrNoDataCells) {
        const d = Math.max(0, Math.hypot(uc.centerX - cx, uc.centerZ - cz) - CELL_SIZE_M * 0.5);
        if (d < nearestHazardM) nearestHazardM = d;
      }

      // Hard gates for strict purple optimum landing zones:
      const isBoulderClear = rawNearestBoulderM >= LANDER_FOOTPRINT_RADIUS_M;
      const isCraterClear = rawNearestCraterM >= LANDER_FOOTPRINT_RADIUS_M * 0.72;
      const isSlopeSafe = slopeDeg <= MAX_LANDER_SLOPE_DEG && footpadTiltDeg <= MAX_FOOTPAD_TILT_DEG;

      // Distance from goal cell (avoid sitting directly on top of destination target)
      const distGoalCells = Math.hypot(r - safeGoalR, c - safeGoalC);

      let padScore = 56;
      if (padCell.hazardClass === 'NO_HAZARD_DETECTED') padScore += 22;
      else if (padCell.hazardClass === 'CAUTION') padScore -= 6;
      if (slopeDeg < 5) padScore += 8;
      padScore -= padCell.pCombined * 18;
      padScore -= Math.min(26, slopeDeg * 2.1);
      padScore -= Math.min(18, footpadTiltDeg * 1.8);
      padScore += Math.min(12, nearestBoulderM * 1.2);
      padScore += Math.min(10, nearestCraterM * 1.0);
      if (distGoalCells < 2.2) padScore -= 20;

      // Neighbor clearance count
      let safeNeighbors = 0;
      for (const [dr, dc] of DIRS_8) {
        const nc = grid[idxOf(r + dr, c + dc)];
        if (nc?.hasData && nc.hazardClass !== 'UNSAFE') safeNeighbors++;
      }
      padScore += safeNeighbors * 1.2;

      const { lat, lon } = localToLunarLatLon(site, cx, cz);

      // Test each of the 8 egress ramp orientations to verify the rover has open space to deploy & establish a path
      let bestStrictForCell: LandingCandidate | null = null;
      let bestRelaxedForCell: LandingCandidate | null = null;

      for (const h of HEADINGS) {
        const er = r + h.dr;
        const ec = c + h.dc;
        const egressIdx = idxOf(er, ec);
        const egressCell = grid[egressIdx];
        if (!isTraversable(egressCell) || !egressCell) continue;

        // Check midpoint along the deployed ramp (between lander hull and egress cell center)
        const rampMidX = cx + h.dirX * (CELL_SIZE_M * 0.55);
        const rampMidZ = cz + h.dirZ * (CELL_SIZE_M * 0.55);
        const rampBoulderDist = minEdgeDistToBoulders(rampMidX, rampMidZ, criticalBoulders);
        const rampCraterDist = minEdgeDistToCraters(rampMidX, rampMidZ, criticalCraters);
        const rampCorridorClear = rampBoulderDist >= 0.7 && rampCraterDist >= 0.35;

        const egressBoulderDist = minEdgeDistToBoulders(egressCell.centerX, egressCell.centerZ, criticalBoulders);
        const egressCraterDist = minEdgeDistToCraters(egressCell.centerX, egressCell.centerZ, criticalCraters);
        const egressHazardClear = egressBoulderDist >= 0.65 && egressCraterDist >= 0.25;

        // Count consecutive clear runway cells ahead along heading
        let runwayClearCells = 0;
        for (let step = 1; step <= 3; step++) {
          const sr = r + h.dr * step;
          const sc = c + h.dc * step;
          if (sr < 0 || sr >= GRID_DIM || sc < 0 || sc >= GRID_DIM) break;
          const sCell = grid[idxOf(sr, sc)];
          if (!isTraversable(sCell)) break;
          if (step === 1 && !egressHazardClear) break;
          runwayClearCells++;
        }

        const egressElev = sampleSurfaceHeight(
          siteId,
          egressCell.centerX,
          egressCell.centerZ,
          imageAnalysis
        );
        const stepDist = Math.hypot(egressCell.centerX - cx, egressCell.centerZ - cz);
        const rampSlopeDeg =
          (Math.atan(Math.abs(egressElev - elevationM) / Math.max(1, stepDist)) * 180) /
          Math.PI;

        const compIdx = componentId[egressIdx];
        const reachableCellsCount = compIdx >= 0 ? componentSizes[compIdx] : 1;
        const reachableAreaPct = Number(
          Math.min(100, (reachableCellsCount / totalValidCells) * 100).toFixed(1)
        );
        const pathToGoalReachable = Number.isFinite(distToGoal[egressIdx]);
        const hasOpenRunway =
          rampCorridorClear &&
          egressHazardClear &&
          runwayClearCells >= 2 &&
          (pathToGoalReachable || reachableCellsCount >= Math.min(MIN_OPEN_COMPONENT_CELLS, maxComponentSize));

        // Compute alignment between ramp vector and exploration departure vector
        let depX = h.dirX;
        let depZ = h.dirZ;
        const nextIdx = nextTowardGoal[egressIdx];
        if (nextIdx >= 0 && grid[nextIdx]) {
          const nCell = grid[nextIdx]!;
          const vx = nCell.centerX - egressCell.centerX;
          const vz = nCell.centerZ - egressCell.centerZ;
          const vLen = Math.hypot(vx, vz);
          if (vLen > 0.1) {
            depX = vx / vLen;
            depZ = vz / vLen;
          }
        } else if (compIdx >= 0) {
          const cent = componentCentroids[compIdx];
          const vx = cent.x - egressCell.centerX;
          const vz = cent.z - egressCell.centerZ;
          const vLen = Math.hypot(vx, vz);
          if (vLen > 0.1) {
            depX = vx / vLen;
            depZ = vz / vLen;
          }
        }

        const alignDot = Math.max(-1, Math.min(1, h.dirX * depX + h.dirZ * depZ));
        const pathAlignmentDeg = Math.round((Math.acos(alignDot) * 180) / Math.PI);

        let orientScore = padScore;
        if (egressCell.hazardClass === 'NO_HAZARD_DETECTED') orientScore += 10;
        else orientScore -= 4;
        orientScore -= egressCell.pCombined * 12;
        orientScore -= Math.min(14, rampSlopeDeg * 1.3);
        orientScore += runwayClearCells * 2.5;
        if (pathToGoalReachable) orientScore += 16;
        else orientScore -= 18;
        orientScore += (reachableCellsCount / totalValidCells) * 14;
        orientScore += alignDot * 10;

        if (!isBoulderClear) orientScore -= 40;
        if (!isCraterClear) orientScore -= 40;
        if (!isSlopeSafe) orientScore -= 25;

        const clampedScore = Number(Math.max(0, Math.min(99.9, orientScore)).toFixed(1));
        const cand: LandingCandidate = {
          landerCell: [r, c],
          egressCell: [er, ec],
          centerX: Number(cx.toFixed(2)),
          centerZ: Number(cz.toFixed(2)),
          elevationM: Number(elevationM.toFixed(2)),
          lat: Number(lat.toFixed(6)),
          lon: Number(lon.toFixed(6)),
          orientationDeg: h.deg,
          compassLabel: `${h.compass} · ${String(h.deg).padStart(3, '0')}°`,
          yawRad: h.yawRad,
          slopeDeg: Number(slopeDeg.toFixed(1)),
          footpadTiltDeg: Number(footpadTiltDeg.toFixed(1)),
          nearestHazardM: Number(nearestHazardM.toFixed(1)),
          nearestBoulderM: Number(nearestBoulderM.toFixed(1)),
          nearestCraterM: Number(nearestCraterM.toFixed(1)),
          reachableCellsCount,
          reachableAreaPct,
          runwayClearCells,
          pathToGoalReachable,
          pathAlignmentDeg,
          suitabilityScore: clampedScore,
          rationale: `Chandrayaan-3 ${slopeDeg < 5 ? 'SAFE' : 'WARNING'} pad (boulder clr ${nearestBoulderM.toFixed(1)} m, crater clr ${nearestCraterM.toFixed(1)} m, slope ${slopeDeg.toFixed(1)}°). ${h.compass} (${String(h.deg).padStart(3, '0')}°) ramp gives ${runwayClearCells}-cell runway into ${reachableAreaPct}% terrain${pathToGoalReachable ? ' with continuous path to goal.' : '.'}`,
        };

        if (!bestRelaxedForCell || cand.suitabilityScore > bestRelaxedForCell.suitabilityScore) {
          bestRelaxedForCell = cand;
        }
        if (hasOpenRunway) {
          if (!bestStrictForCell || cand.suitabilityScore > bestStrictForCell.suitabilityScore) {
            bestStrictForCell = cand;
          }
        }
      }

      if (bestRelaxedForCell) {
        relaxedCandidates.push(bestRelaxedForCell);
      }

      if (!isBoulderClear) {
        excludedByBoulder++;
        continue;
      }
      if (!isCraterClear) {
        excludedByCrater++;
        continue;
      }
      if (!isSlopeSafe) {
        excludedBySlope++;
        continue;
      }
      if (!bestStrictForCell) {
        excludedByNoPath++;
        continue;
      }

      strictOptimalZones.push(bestStrictForCell);
    }
  }

  strictOptimalZones.sort((a, b) => b.suitabilityScore - a.suitabilityScore);
  relaxedCandidates.sort((a, b) => b.suitabilityScore - a.suitabilityScore);

  const hasStrictSafeZone = strictOptimalZones.length > 0;

  // Pick optimalZones to highlight in purple:
  // Return ALL pads qualifying under Chandrayaan-3 boulder Ø, crater Ø, slope & rover egress rules.
  const optimalZones = strictOptimalZones;

  let primary: LandingCandidate;
  let alternatives: LandingCandidate[] = [];

  if (optimalZones.length > 0) {
    primary = optimalZones[0];
    for (const cand of optimalZones.slice(1)) {
      const farFromPrimary =
        Math.hypot(cand.centerX - primary.centerX, cand.centerZ - primary.centerZ) >= 18;
      const farFromAlts = alternatives.every(
        (a) => Math.hypot(cand.centerX - a.centerX, cand.centerZ - a.centerZ) >= 16
      );
      if (farFromPrimary && farFromAlts) {
        alternatives.push(cand);
        if (alternatives.length >= 4) break;
      }
    }
  } else if (relaxedCandidates.length > 0) {
    primary = {
      ...relaxedCandidates[0],
      rationale: `No interior pad met Chandrayaan-3 limits (≤ 25 cm boulder Ø, ≤ 1.2 m crater Ø, ≤ 10° slope) + runway gate; showing least-constrained fallback pad.`,
    };
    alternatives = relaxedCandidates.slice(1, 3);
  } else {
    const [fr, fc] = site.defaultStartCell;
    const fCell = grid[idxOf(fr, fc)] ?? cells[0];
    const er = Math.max(0, fr - 1);
    const ec = Math.min(GRID_DIM - 1, fc + 1);
    const h = HEADINGS[1];
    primary = {
      landerCell: [fCell.row, fCell.col],
      egressCell: [er, ec],
      centerX: fCell.centerX,
      centerZ: fCell.centerZ,
      elevationM: sampleSurfaceHeight(siteId, fCell.centerX, fCell.centerZ, imageAnalysis),
      lat: fCell.lat,
      lon: fCell.lon,
      orientationDeg: h.deg,
      compassLabel: `${h.compass} · ${String(h.deg).padStart(3, '0')}°`,
      yawRad: h.yawRad,
      slopeDeg: 4.5,
      footpadTiltDeg: 2.1,
      nearestHazardM: 0,
      nearestBoulderM: 0,
      nearestCraterM: 0,
      reachableCellsCount: 1,
      reachableAreaPct: 1,
      runwayClearCells: 0,
      pathToGoalReachable: false,
      pathAlignmentDeg: 0,
      suitabilityScore: 15,
      rationale: 'Fallback touchdown pad; terrain is heavily obstructed at current threshold.',
    };
  }

  return {
    primary,
    alternatives,
    optimalZones,
    clearanceLimitM,
    footprintRadiusM: LANDER_FOOTPRINT_RADIUS_M,
    hasStrictSafeZone,
    exclusionStats: {
      totalInteriorCells,
      excludedByBoulder,
      excludedByCrater,
      excludedBySlope,
      excludedByNoPath,
      excludedByHazardGrid,
      qualifyingPurpleCount: optimalZones.length,
    },
  };
}
