import test from 'node:test';
import assert from 'node:assert/strict';
import {
  LANDER_CLEARANCE_LIMIT_M,
  LANDER_FOOTPRINT_RADIUS_M,
  computeOptimalLandingSite,
} from './landingOptimizer';
import { evaluateHazardField } from './hazardEngine';
import {
  GRID_DIM,
  LUNAR_SITES,
  TERRAIN_SIZE_M,
  CELL_SIZE_M,
  generateSiteBoulders,
} from './lunarTerrain';
import { BoulderRecord, HazardCell, ImageAnalysisResult } from '../types/lunar';

function makeFlatSafeCells(): HazardCell[] {
  const cells: HazardCell[] = [];
  for (let row = 0; row < GRID_DIM; row++) {
    for (let col = 0; col < GRID_DIM; col++) {
      cells.push({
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
        slopeDeg: 1.0,
        upperBoundHeightM: 0,
        uncertaintyM: 0,
        pSeen: 0,
        pHidden: 0.02,
        pCombined: 0.02,
        inferredSubpixelDensityPerM2: 0.004,
        hazardClass: 'NO_HAZARD_DETECTED',
        rationale: 'Clean flat test surface',
      });
    }
  }
  return cells;
}

function makeFlatImageAnalysis(craters: ImageAnalysisResult['craters'] = []): ImageAnalysisResult {
  const size = 64;
  return {
    imageUrl: 'data:image/png;base64,test',
    imageLabel: 'test.png',
    width: 64,
    height: 64,
    gsdMetersPerPixel: 0.25,
    estimatedSunAzimuthDeg: 270,
    meanLuminance: 120,
    stdLuminance: 20,
    boulderMaskDataUrl: '',
    shadowMaskDataUrl: '',
    dangerMapDataUrl: '',
    dangerStats: { safePct: 100, cautionPct: 0, unsafePct: 0, thresholdCm: 20 },
    heightGrid: new Float32Array(size * size),
    heightGridSize: size,
    boulders: [],
    craters,
    overlays: [],
  };
}

test('excludes dangerous boulders (>25 cm Ø) from purple optimal landing zones', () => {
  const cells = makeFlatSafeCells();
  const boulderAtCenter: BoulderRecord = {
    id: 'BLD-TEST-1',
    siteId: 'apollo-15',
    x: 2.5,
    z: 2.5,
    y: 0,
    lat: 0,
    lon: 0,
    diameterM: 0.4, // 40 cm > 25 cm dangerous limit
    heightM: 0.2,
    shadowLengthM: 0.4,
    uncertaintyM: 0.02,
    confidence: 0.9,
    pSeenHazard: 0.95,
    hazardClass: 'UNSAFE',
    craterProximityM: 10,
    rotationY: 0,
    seed: 1,
    isDetectedInSource: true,
  };

  const result = computeOptimalLandingSite(
    'apollo-15',
    cells,
    [boulderAtCenter],
    [2, 21],
    makeFlatImageAnalysis(),
    LANDER_CLEARANCE_LIMIT_M
  );

  assert.equal(result.hasStrictSafeZone, true);
  assert.ok(result.optimalZones.length > 50, 'should highlight open safe pads');
  for (const pad of result.optimalZones) {
    const edgeDist =
      Math.hypot(pad.centerX - boulderAtCenter.x, pad.centerZ - boulderAtCenter.z) -
      boulderAtCenter.diameterM * 0.5;
    assert.ok(
      edgeDist >= LANDER_FOOTPRINT_RADIUS_M - 1e-6,
      `pad [${pad.landerCell}] too close to dangerous boulder (${edgeDist.toFixed(2)}m)`
    );
    assert.ok(pad.runwayClearCells >= 2, 'pad must have clear runway for rover egress');
  }
  assert.ok(result.exclusionStats.excludedByBoulder >= 1);
});

test('allows safe boulders (<20 cm Ø) on purple optimal landing zones', () => {
  const cells = makeFlatSafeCells();
  const smallRock: BoulderRecord = {
    id: 'PEB-1',
    siteId: 'apollo-15',
    x: 2.5,
    z: 2.5,
    y: 0,
    lat: 0,
    lon: 0,
    diameterM: 0.16, // 16 cm < 20 cm safe limit
    heightM: 0.08,
    shadowLengthM: 0.15,
    uncertaintyM: 0.01,
    confidence: 0.85,
    pSeenHazard: 0.05,
    hazardClass: 'NO_HAZARD_DETECTED',
    craterProximityM: 10,
    rotationY: 0,
    seed: 2,
    isDetectedInSource: true,
  };

  const result = computeOptimalLandingSite(
    'apollo-15',
    cells,
    [smallRock],
    [2, 21],
    makeFlatImageAnalysis(),
    LANDER_CLEARANCE_LIMIT_M
  );

  assert.equal(result.exclusionStats.excludedByBoulder, 0);
});

test('excludes dangerous craters (>1.2 m Ø) from purple optimal landing zones', () => {
  const cells = makeFlatSafeCells();
  const img = makeFlatImageAnalysis([
    {
      id: 'CRT-TEST-1',
      cxNorm: 0.5,
      cyNorm: 0.5,
      radiusNorm: 0.08,
      worldX: 0,
      worldZ: 0,
      lat: 0,
      lon: 0,
      diameterM: 12,
      depthM: 1.8,
      hazardClass: 'UNSAFE',
    },
  ]);

  const result = computeOptimalLandingSite(
    'apollo-15',
    cells,
    [],
    [2, 21],
    img,
    LANDER_CLEARANCE_LIMIT_M
  );
  assert.equal(result.hasStrictSafeZone, true);
  assert.ok(result.exclusionStats.excludedByCrater > 0);
  for (const pad of result.optimalZones) {
    const distToCraterEdge = Math.hypot(pad.centerX, pad.centerZ) - 6.0;
    assert.ok(
      distToCraterEdge >= LANDER_FOOTPRINT_RADIUS_M * 0.72 - 1e-6,
      `pad [${pad.landerCell}] overlaps crater (${distToCraterEdge.toFixed(2)}m)`
    );
  }
});

test('remaining sites (Chandrayaan-3 & Apollo 15) produce valid purple pads obeying <=10° slope limit', () => {
  for (const siteId of Object.keys(LUNAR_SITES) as Array<keyof typeof LUNAR_SITES>) {
    const site = LUNAR_SITES[siteId];
    const boulders = generateSiteBoulders(siteId, site.defaultSunElevationDeg, 0.75);
    const evalRes = evaluateHazardField(
      siteId,
      boulders,
      LANDER_CLEARANCE_LIMIT_M,
      'OHRC',
      site.defaultSunElevationDeg
    );
    const sol = computeOptimalLandingSite(
      siteId,
      evalRes.cells,
      evalRes.annotatedBoulders,
      site.defaultGoalCell,
      null,
      LANDER_CLEARANCE_LIMIT_M
    );
    assert.ok(sol.optimalZones.length > 0, `${siteId} should have purple optimum landing zones`);
    for (const pad of sol.optimalZones) {
      assert.ok(pad.slopeDeg <= 10, `pad slope ${pad.slopeDeg}° exceeds Chandrayaan-3 10° limit`);
      assert.ok(pad.runwayClearCells >= 2);
      assert.ok(pad.reachableCellsCount >= 10);
    }
  }
});
