import test from 'node:test';
import assert from 'node:assert/strict';
import {
  CHANDRAYAAN_3_CRITERIA,
  classifyChandrayaan3Boulder,
  classifyChandrayaan3Cell,
  classifyChandrayaan3Crater,
  classifyChandrayaan3Slope,
  evaluateHazardField,
  formatHazardClassLabel,
} from './hazardEngine';
import { LUNAR_SITES, generateSiteBoulders } from './lunarTerrain';

test('Mangalyaan is completely removed from LUNAR_SITES', () => {
  const keys = Object.keys(LUNAR_SITES);
  assert.deepEqual(keys.sort(), ['apollo-15', 'chandrayaan-3']);
  assert.equal('mangalyaan' in LUNAR_SITES, false);
});

test('Chandrayaan-3 boulder diameter classification (<20 cm safe, 20-25 cm warning, >25 cm dangerous)', () => {
  assert.equal(formatHazardClassLabel(classifyChandrayaan3Boulder(0.19)), 'SAFE');
  assert.equal(formatHazardClassLabel(classifyChandrayaan3Boulder(0.199)), 'SAFE');
  assert.equal(formatHazardClassLabel(classifyChandrayaan3Boulder(0.20)), 'WARNING');
  assert.equal(formatHazardClassLabel(classifyChandrayaan3Boulder(0.225)), 'WARNING');
  assert.equal(formatHazardClassLabel(classifyChandrayaan3Boulder(0.25)), 'WARNING');
  assert.equal(formatHazardClassLabel(classifyChandrayaan3Boulder(0.251)), 'DANGEROUS');
  assert.equal(formatHazardClassLabel(classifyChandrayaan3Boulder(0.8)), 'DANGEROUS');
});

test('Chandrayaan-3 crater diameter classification (<0.6 m safe, 0.6-1.2 m warning, >1.2 m dangerous)', () => {
  assert.equal(formatHazardClassLabel(classifyChandrayaan3Crater(0.4)), 'SAFE');
  assert.equal(formatHazardClassLabel(classifyChandrayaan3Crater(0.599)), 'SAFE');
  assert.equal(formatHazardClassLabel(classifyChandrayaan3Crater(0.6)), 'WARNING');
  assert.equal(formatHazardClassLabel(classifyChandrayaan3Crater(0.9)), 'WARNING');
  assert.equal(formatHazardClassLabel(classifyChandrayaan3Crater(1.2)), 'WARNING');
  assert.equal(formatHazardClassLabel(classifyChandrayaan3Crater(1.21)), 'DANGEROUS');
  assert.equal(formatHazardClassLabel(classifyChandrayaan3Crater(3.5)), 'DANGEROUS');
});

test('Chandrayaan-3 slope classification (<5° safe, 5-10° warning, >10° dangerous)', () => {
  assert.equal(formatHazardClassLabel(classifyChandrayaan3Slope(0)), 'SAFE');
  assert.equal(formatHazardClassLabel(classifyChandrayaan3Slope(4.99)), 'SAFE');
  assert.equal(formatHazardClassLabel(classifyChandrayaan3Slope(5.0)), 'WARNING');
  assert.equal(formatHazardClassLabel(classifyChandrayaan3Slope(7.5)), 'WARNING');
  assert.equal(formatHazardClassLabel(classifyChandrayaan3Slope(10.0)), 'WARNING');
  assert.equal(formatHazardClassLabel(classifyChandrayaan3Slope(10.01)), 'DANGEROUS');
  assert.equal(formatHazardClassLabel(classifyChandrayaan3Slope(18.0)), 'DANGEROUS');
});

test('Chandrayaan-3 combined cell classification picks worst severity across all 3 criteria', () => {
  assert.equal(
    formatHazardClassLabel(
      classifyChandrayaan3Cell({
        maxBoulderDiameterM: 0.15,
        maxCraterDiameterM: 0.4,
        slopeDeg: 3.2,
      }).hazardClass
    ),
    'SAFE'
  );

  // Warning triggered solely by slope
  assert.equal(
    formatHazardClassLabel(
      classifyChandrayaan3Cell({
        maxBoulderDiameterM: 0.1,
        maxCraterDiameterM: 0.3,
        slopeDeg: 6.5,
      }).hazardClass
    ),
    'WARNING'
  );

  // Warning triggered solely by crater diameter
  assert.equal(
    formatHazardClassLabel(
      classifyChandrayaan3Cell({
        maxBoulderDiameterM: 0.0,
        maxCraterDiameterM: 0.9,
        slopeDeg: 2.0,
      }).hazardClass
    ),
    'WARNING'
  );

  // Dangerous triggered solely by boulder diameter > 25 cm
  assert.equal(
    formatHazardClassLabel(
      classifyChandrayaan3Cell({
        maxBoulderDiameterM: 0.3,
        maxCraterDiameterM: 0.2,
        slopeDeg: 1.5,
      }).hazardClass
    ),
    'DANGEROUS'
  );

  // Dangerous triggered solely by slope > 10°
  assert.equal(
    formatHazardClassLabel(
      classifyChandrayaan3Cell({
        maxBoulderDiameterM: 0.12,
        maxCraterDiameterM: 0.3,
        slopeDeg: 12.1,
      }).hazardClass
    ),
    'DANGEROUS'
  );
});

test('evaluateHazardField populates slope, crater Ø, boulder Ø consistently on Chandrayaan-3 site', () => {
  const site = LUNAR_SITES['chandrayaan-3'];
  const boulders = generateSiteBoulders('chandrayaan-3', site.defaultSunElevationDeg, 0.75);
  const res = evaluateHazardField(
    'chandrayaan-3',
    boulders,
    CHANDRAYAAN_3_CRITERIA.boulderSafeMaxM,
    'OHRC',
    site.defaultSunElevationDeg
  );

  assert.equal(res.stats.totalCells, 576);
  assert.ok(res.stats.unsafeCount > 0, 'site with large craters/boulders must have dangerous cells');
  assert.ok(res.stats.noHazardCount + res.stats.cautionCount > 0, 'site must have safe/warning plain cells');
  for (const cell of res.cells) {
    assert.equal(Number.isFinite(cell.slopeDeg), true);
    assert.equal(Number.isFinite(cell.maxObservedDiameterM), true);
    assert.equal(Number.isFinite(cell.maxCraterDiameterM), true);
  }
});
