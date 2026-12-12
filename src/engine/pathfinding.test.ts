import test from 'node:test';
import assert from 'node:assert/strict';
import { generateRoverRoutes } from './pathfinding';
import { GRID_DIM, TERRAIN_SIZE_M, CELL_SIZE_M } from './lunarTerrain';
import { HazardCell } from '../types/lunar';

function makeGrid(override?: (r: number, c: number) => Partial<HazardCell>): HazardCell[] {
  const cells: HazardCell[] = [];
  for (let row = 0; row < GRID_DIM; row++) {
    for (let col = 0; col < GRID_DIM; col++) {
      const base: HazardCell = {
        row,
        col,
        cellId: `C-${row}-${col}`,
        centerX: -TERRAIN_SIZE_M / 2 + (col + 0.5) * CELL_SIZE_M,
        centerZ: -TERRAIN_SIZE_M / 2 + (row + 0.5) * CELL_SIZE_M,
        lat: 0,
        lon: 0,
        hasData: true,
        boulderIds: [],
        observedBoulderCount: 0,
        maxObservedDiameterM: 0,
        maxObservedHeightM: 0,
        maxCraterDiameterM: 0,
        slopeDeg: 1.5,
        upperBoundHeightM: 0,
        uncertaintyM: 0,
        pSeen: 0,
        pHidden: 0.03,
        pCombined: 0.03,
        inferredSubpixelDensityPerM2: 0.01,
        hazardClass: 'NO_HAZARD_DETECTED',
        rationale: '',
      };
      cells.push({ ...base, ...(override ? override(row, col) : {}) });
    }
  }
  return cells;
}

test('D* Lite routes cleanly around a DANGEROUS barrier wall', () => {
  const cells = makeGrid((r, c) => {
    if (c === 10 && r >= 4 && r <= 18) {
      return { hazardClass: 'UNSAFE', pCombined: 0.95 };
    }
    return {};
  });

  const { primary } = generateRoverRoutes('chandrayaan-3', cells, [10, 4], [10, 16], 'safety-first');
  assert.equal(primary.reachable, true);
  assert.equal(primary.unsafeCellsCount, 0);
  assert.ok(primary.waypoints.length > 12);
});

test('D* Lite reports unreachable when goal is sealed by NO_DATA', () => {
  const cells = makeGrid((r, c) => {
    if (Math.abs(r - 20) <= 1 && Math.abs(c - 20) <= 1 && !(r === 20 && c === 20)) {
      return { hazardClass: 'NO_DATA', hasData: false };
    }
    return {};
  });

  const { primary } = generateRoverRoutes('chandrayaan-3', cells, [2, 2], [20, 20], 'safety-first');
  assert.equal(primary.reachable, false);
  assert.equal(primary.waypoints.length, 0);
});
