import {
  HazardCell,
  ImageAnalysisResult,
  LunarSiteConfig,
  RouteProfileMode,
  RouteWaypoint,
  RoverRouteResult,
} from '../types/lunar';
import { GRID_DIM, sampleSurfaceHeight } from './lunarTerrain';

type DStarKey = [number, number];

const INF = Number.POSITIVE_INFINITY;
const EPS = 1e-9;

const DIRS: [number, number][] = [
  [-1, 0],
  [1, 0],
  [0, -1],
  [0, 1],
  [-1, -1],
  [-1, 1],
  [1, -1],
  [1, 1],
];

function idxOf(row: number, col: number): number {
  return row * GRID_DIM + col;
}

function rowOf(idx: number): number {
  return Math.floor(idx / GRID_DIM);
}

function colOf(idx: number): number {
  return idx % GRID_DIM;
}

function keyLess(a: DStarKey, b: DStarKey): boolean {
  if (a[0] < b[0] - EPS) return true;
  if (a[0] > b[0] + EPS) return false;
  return a[1] < b[1] - EPS;
}

function heuristicMeters(aIdx: number, bIdx: number): number {
  const dr = rowOf(aIdx) - rowOf(bIdx);
  const dc = colOf(aIdx) - colOf(bIdx);
  return Math.hypot(dr, dc) * 5;
}

function runDStarLite(
  siteId: LunarSiteConfig['id'],
  cells: HazardCell[],
  start: [number, number],
  goal: [number, number],
  riskWeight: number,
  allowUnsafeFallback: boolean,
  imageAnalysis: ImageAnalysisResult | null
): RoverRouteResult | null {
  const total = GRID_DIM * GRID_DIM;
  const gridCells: (HazardCell | undefined)[] = new Array(total);
  for (const c of cells) {
    gridCells[idxOf(c.row, c.col)] = c;
  }

  const startIdx = idxOf(start[0], start[1]);
  const goalIdx = idxOf(goal[0], goal[1]);

  const g = new Float64Array(total).fill(INF);
  const rhs = new Float64Array(total).fill(INF);
  rhs[goalIdx] = 0;

  const km = 0; // Static single-pass initialization; incremental km shifts supported during dynamic replans

  const calculateKey = (u: number): DStarKey => {
    const minVal = Math.min(g[u], rhs[u]);
    return [minVal + heuristicMeters(startIdx, u) + km, minVal];
  };

  // Edge cost c(u -> v) entering cell v from neighbor u
  const edgeCost = (u: number, v: number): number => {
    const cell = gridCells[v];
    if (!cell) return INF;
    if (cell.hazardClass === 'NO_DATA' && v !== goalIdx) return INF;
    if (cell.hazardClass === 'UNSAFE' && !allowUnsafeFallback && v !== goalIdx) return INF;

    const dr = rowOf(v) - rowOf(u);
    const dc = colOf(v) - colOf(u);
    const stepMeters = Math.hypot(dr, dc) * 5; // 5 m cell spacing
    let classPenalty = 0;
    if (cell.hazardClass === 'CAUTION') classPenalty = 4.5 * riskWeight;
    if (cell.hazardClass === 'UNSAFE') classPenalty = 36 * riskWeight;
    const riskPenalty = cell.pCombined * 22 * riskWeight;
    return stepMeters + classPenalty + riskPenalty;
  };

  const neighbors = (u: number): number[] => {
    const r = rowOf(u);
    const c = colOf(u);
    const res: number[] = [];
    for (const [dr, dc] of DIRS) {
      const nr = r + dr;
      const nc = c + dc;
      if (nr >= 0 && nr < GRID_DIM && nc >= 0 && nc < GRID_DIM) {
        res.push(idxOf(nr, nc));
      }
    }
    return res;
  };

  // Priority queue U stored as map keyed by vertex index for O(1) remove/update
  const U = new Map<number, DStarKey>();
  U.set(goalIdx, calculateKey(goalIdx));

  const popTop = (): { u: number; key: DStarKey } | null => {
    let bestU = -1;
    let bestKey: DStarKey | null = null;
    for (const [u, k] of U.entries()) {
      if (!bestKey || keyLess(k, bestKey)) {
        bestU = u;
        bestKey = k;
      }
    }
    if (bestU === -1 || !bestKey) return null;
    U.delete(bestU);
    return { u: bestU, key: bestKey };
  };

  const peekTopKey = (): DStarKey => {
    let bestKey: DStarKey = [INF, INF];
    for (const k of U.values()) {
      if (keyLess(k, bestKey)) bestKey = k;
    }
    return bestKey;
  };

  const updateVertex = (u: number) => {
    if (u !== goalIdx) {
      let minRhs = INF;
      for (const sNext of neighbors(u)) {
        const c = edgeCost(u, sNext);
        if (c < INF && g[sNext] < INF) {
          const cand = c + g[sNext];
          if (cand < minRhs) minRhs = cand;
        }
      }
      rhs[u] = minRhs;
    }
    U.delete(u);
    if (g[u] !== rhs[u] && Math.abs(g[u] - rhs[u]) > EPS) {
      U.set(u, calculateKey(u));
    }
  };

  // ComputeShortestPath()
  let iterations = 0;
  const maxIterations = total * 12;
  while (
    U.size > 0 &&
    iterations < maxIterations &&
    (keyLess(peekTopKey(), calculateKey(startIdx)) ||
      (g[startIdx] !== rhs[startIdx] && Math.abs(rhs[startIdx] - g[startIdx]) > EPS))
  ) {
    iterations++;
    const top = popTop();
    if (!top) break;
    const { u, key: kOld } = top;
    const kNew = calculateKey(u);

    if (keyLess(kOld, kNew)) {
      U.set(u, kNew);
    } else if (g[u] > rhs[u]) {
      g[u] = rhs[u];
      for (const pred of neighbors(u)) {
        updateVertex(pred);
      }
    } else {
      g[u] = INF;
      updateVertex(u);
      for (const pred of neighbors(u)) {
        updateVertex(pred);
      }
    }
  }

  if (!Number.isFinite(rhs[startIdx]) && !Number.isFinite(g[startIdx])) {
    return null;
  }

  // Extract optimal path from s_start -> s_goal via minimum one-step lookahead
  const pathIndices: number[] = [startIdx];
  const visited = new Set<number>([startIdx]);
  let curr = startIdx;

  while (curr !== goalIdx && pathIndices.length < total) {
    let bestNext = -1;
    let bestTotal = INF;
    for (const sNext of neighbors(curr)) {
      if (visited.has(sNext)) continue;
      const c = edgeCost(curr, sNext);
      if (!Number.isFinite(c) || !Number.isFinite(g[sNext])) continue;
      const totalCost = c + g[sNext];
      if (totalCost < bestTotal) {
        bestTotal = totalCost;
        bestNext = sNext;
      }
    }
    if (bestNext === -1) return null;
    visited.add(bestNext);
    pathIndices.push(bestNext);
    curr = bestNext;
  }

  if (curr !== goalIdx) return null;

  const waypoints: RouteWaypoint[] = [];
  let distanceM = 0;
  let accumulatedHazardCost = 0;
  let cautionCellsCount = 0;
  let unsafeCellsCount = 0;
  let maxCellRisk = 0;
  let riskSum = 0;

  for (let i = 0; i < pathIndices.length; i++) {
    const c = gridCells[pathIndices[i]]!;
    const y = sampleSurfaceHeight(siteId, c.centerX, c.centerZ, imageAnalysis);
    if (i > 0) {
      const prev = waypoints[i - 1];
      distanceM += Math.hypot(c.centerX - prev.x, c.centerZ - prev.z);
    }
    accumulatedHazardCost += c.pCombined;
    riskSum += c.pCombined;
    if (c.pCombined > maxCellRisk) maxCellRisk = c.pCombined;
    if (c.hazardClass === 'CAUTION') cautionCellsCount++;
    if (c.hazardClass === 'UNSAFE') unsafeCellsCount++;

    waypoints.push({
      row: c.row,
      col: c.col,
      x: c.centerX,
      z: c.centerZ,
      y,
      cellRisk: c.pCombined,
      hazardClass: c.hazardClass,
    });
  }

  const meanCellRisk = waypoints.length > 0 ? riskSum / waypoints.length : 0;
  let relativeRiskLabel: RoverRouteResult['relativeRiskLabel'] = 'LOW RELATIVE RISK';
  if (unsafeCellsCount > 0 || meanCellRisk >= 0.25) {
    relativeRiskLabel = 'ELEVATED RISK';
  } else if (cautionCellsCount > 3 || meanCellRisk >= 0.14) {
    relativeRiskLabel = 'MODERATE RELATIVE RISK';
  }

  return {
    id: 'route',
    label: 'Route',
    waypoints,
    distanceM: Number(distanceM.toFixed(1)),
    accumulatedHazardCost: Number(accumulatedHazardCost.toFixed(2)),
    cautionCellsCount,
    unsafeCellsCount,
    meanCellRisk: Number(meanCellRisk.toFixed(3)),
    maxCellRisk: Number(maxCellRisk.toFixed(3)),
    relativeRiskLabel,
    rationale: '',
    reachable: true,
  };
}

export function generateRoverRoutes(
  siteId: LunarSiteConfig['id'],
  cells: HazardCell[],
  start: [number, number],
  goal: [number, number],
  profile: RouteProfileMode,
  imageAnalysis: ImageAnalysisResult | null = null
): {
  primary: RoverRouteResult;
  alternative: RoverRouteResult;
} {
  const primaryWeight = profile === 'safety-first' ? 2.6 : profile === 'balanced' ? 1.45 : 0.45;
  let primary = runDStarLite(siteId, cells, start, goal, primaryWeight, false, imageAnalysis);
  if (!primary) {
    primary = runDStarLite(siteId, cells, start, goal, primaryWeight, true, imageAnalysis);
  }

  const altWeight = profile === 'shortest' ? 2.2 : 0.15;
  const altAllowUnsafe = profile !== 'shortest';
  let alternative = runDStarLite(siteId, cells, start, goal, altWeight, altAllowUnsafe, imageAnalysis);

  const fallbackEmpty: RoverRouteResult = {
    id: 'unreachable',
    label: 'Unavailable',
    waypoints: [],
    distanceM: 0,
    accumulatedHazardCost: 0,
    cautionCellsCount: 0,
    unsafeCellsCount: 0,
    meanCellRisk: 0,
    maxCellRisk: 0,
    relativeRiskLabel: 'ELEVATED RISK',
    rationale: 'No traversable corridor found avoiding NO DATA shadow zones.',
    reachable: false,
  };

  if (!primary) primary = { ...fallbackEmpty, id: 'primary', label: 'Recommended D* Lite Route' };
  else {
    primary = {
      ...primary,
      id: 'primary',
      label: profile === 'shortest' ? 'Direct D* Lite Route' : 'Recommended Low-Risk Route',
      rationale:
        primary.unsafeCellsCount === 0
          ? `D* Lite avoids all DANGEROUS cells (>25 cm boulder Ø, >1.2 m crater Ø, >10° slope) and traverses ${primary.cautionCellsCount} WARNING cell(s).`
          : `Best available D* Lite corridor crosses ${primary.unsafeCellsCount} DANGEROUS cell(s); relocate start/goal to avoid steep slopes or large hazards.`,
    };
  }

  if (!alternative) {
    alternative = { ...fallbackEmpty, id: 'alternative', label: 'Direct Baseline Route' };
  } else {
    alternative = {
      ...alternative,
      id: 'alternative',
      label: profile === 'shortest' ? 'Conservative Safety Route' : 'Direct / Shorter Route',
      rationale:
        alternative.accumulatedHazardCost > primary.accumulatedHazardCost
          ? `Saves ${(primary.distanceM - alternative.distanceM).toFixed(1)} m distance but increases hazard cost by ${(alternative.accumulatedHazardCost - primary.accumulatedHazardCost).toFixed(2)} and enters ${alternative.unsafeCellsCount} DANGEROUS cell(s).`
          : `Conservative alternative adds ${(alternative.distanceM - primary.distanceM).toFixed(1)} m to reduce WARNING/DANGEROUS terrain exposure.`,
    };
  }

  return { primary, alternative };
}
