import {
  BoulderRecord,
  HazardCell,
  HazardClass,
  ImageAnalysisResult,
  ImagerySourceId,
  LunarSiteConfig,
  SfdBin,
} from '../types/lunar';
import {
  CELL_SIZE_M,
  GRID_DIM,
  LUNAR_SITES,
  TERRAIN_SIZE_M,
  localToLunarLatLon,
  sampleSurfaceSlopeDeg,
} from './lunarTerrain';

/**
 * Chandrayaan-3 safety classification envelope:
 * - SAFE (NO_HAZARD_DETECTED): boulder Ø < 20 cm, crater Ø < 0.6 m, slope < 5°
 * - WARNING (CAUTION):         boulder Ø 20–25 cm, crater Ø 0.6–1.2 m, slope 5°–10°
 * - DANGEROUS (UNSAFE):        boulder Ø > 25 cm, crater Ø > 1.2 m, or slope > 10°
 */
export const CHANDRAYAAN_3_CRITERIA = {
  boulderSafeMaxM: 0.2,
  boulderWarningMaxM: 0.25,
  craterSafeMaxM: 0.6,
  craterWarningMaxM: 1.2,
  slopeSafeMaxDeg: 5,
  slopeWarningMaxDeg: 10,
} as const;

export function classifyChandrayaan3Boulder(diameterM: number): HazardClass {
  if (!Number.isFinite(diameterM) || diameterM < 0) return 'NO_DATA';
  if (diameterM > CHANDRAYAAN_3_CRITERIA.boulderWarningMaxM) return 'UNSAFE';
  if (diameterM >= CHANDRAYAAN_3_CRITERIA.boulderSafeMaxM) return 'CAUTION';
  return 'NO_HAZARD_DETECTED';
}

export function classifyChandrayaan3Crater(diameterM: number): HazardClass {
  if (!Number.isFinite(diameterM) || diameterM < 0) return 'NO_DATA';
  if (diameterM > CHANDRAYAAN_3_CRITERIA.craterWarningMaxM) return 'UNSAFE';
  if (diameterM >= CHANDRAYAAN_3_CRITERIA.craterSafeMaxM) return 'CAUTION';
  return 'NO_HAZARD_DETECTED';
}

export function classifyChandrayaan3Slope(slopeDeg: number): HazardClass {
  if (!Number.isFinite(slopeDeg) || slopeDeg < 0) return 'NO_DATA';
  if (slopeDeg > CHANDRAYAAN_3_CRITERIA.slopeWarningMaxDeg) return 'UNSAFE';
  if (slopeDeg >= CHANDRAYAAN_3_CRITERIA.slopeSafeMaxDeg) return 'CAUTION';
  return 'NO_HAZARD_DETECTED';
}

export function worstHazardClass(...classes: HazardClass[]): HazardClass {
  if (classes.includes('UNSAFE')) return 'UNSAFE';
  if (classes.includes('CAUTION')) return 'CAUTION';
  if (classes.every((c) => c === 'NO_DATA')) return 'NO_DATA';
  return 'NO_HAZARD_DETECTED';
}

export function classifyChandrayaan3Cell(metrics: {
  maxBoulderDiameterM: number;
  maxCraterDiameterM: number;
  slopeDeg: number;
}): { hazardClass: HazardClass; reasons: string[] } {
  const bCls =
    metrics.maxBoulderDiameterM > 0
      ? classifyChandrayaan3Boulder(metrics.maxBoulderDiameterM)
      : 'NO_HAZARD_DETECTED';
  const cCls =
    metrics.maxCraterDiameterM > 0
      ? classifyChandrayaan3Crater(metrics.maxCraterDiameterM)
      : 'NO_HAZARD_DETECTED';
  const sCls = classifyChandrayaan3Slope(metrics.slopeDeg);

  const hazardClass = worstHazardClass(bCls, cCls, sCls);
  const reasons: string[] = [];

  if (bCls === 'UNSAFE') {
    reasons.push(`Boulder ${(metrics.maxBoulderDiameterM * 100).toFixed(0)} cm (> 25 cm)`);
  } else if (bCls === 'CAUTION') {
    reasons.push(`Boulder ${(metrics.maxBoulderDiameterM * 100).toFixed(0)} cm (20–25 cm)`);
  }

  if (cCls === 'UNSAFE') {
    reasons.push(`Crater ${metrics.maxCraterDiameterM.toFixed(2)} m (> 1.2 m)`);
  } else if (cCls === 'CAUTION') {
    reasons.push(`Crater ${metrics.maxCraterDiameterM.toFixed(2)} m (0.6–1.2 m)`);
  }

  if (sCls === 'UNSAFE') {
    reasons.push(`Slope ${metrics.slopeDeg.toFixed(1)}° (> 10°)`);
  } else if (sCls === 'CAUTION') {
    reasons.push(`Slope ${metrics.slopeDeg.toFixed(1)}° (5°–10°)`);
  }

  return { hazardClass, reasons };
}

export function formatHazardClassLabel(
  cls: HazardClass
): 'SAFE' | 'WARNING' | 'DANGEROUS' | 'NO DATA' {
  if (cls === 'UNSAFE') return 'DANGEROUS';
  if (cls === 'CAUTION') return 'WARNING';
  if (cls === 'NO_HAZARD_DETECTED') return 'SAFE';
  return 'NO DATA';
}

export function getSourceSpecs(source: ImagerySourceId): {
  gsdM: number;
  detectionLimitM: number;
  label: string;
} {
  if (source === 'SUPPLIED') {
    return {
      gsdM: 0.25,
      detectionLimitM: 0.7,
      label: 'Supplied Orbital Strip (0.25 m/px est.)',
    };
  }
  if (source === 'OHRC') {
    return {
      gsdM: 0.25,
      detectionLimitM: 0.75, // ~3 px minimum reliable boulder diameter
      label: 'Chandrayaan-2 OHRC (0.25 m/px)',
    };
  }
  return {
    gsdM: 0.28,
    detectionLimitM: 0.78,
    label: 'Uploaded Geo-Image (0.28 m/px est.)',
  };
}

function normalCdfApprox(z: number): number {
  const t = 1 / (1 + 0.2316419 * Math.abs(z));
  const d = 0.3989423 * Math.exp((-z * z) / 2);
  const prob =
    d *
    t *
    (0.3193815 +
      t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
  return z > 0 ? 1 - prob : prob;
}

export function evaluateHazardField(
  siteId: LunarSiteConfig['id'],
  boulders: BoulderRecord[],
  roverThresholdM: number,
  imagerySource: ImagerySourceId,
  sunElevationDeg: number,
  imageAnalysis: ImageAnalysisResult | null = null
): {
  cells: HazardCell[];
  annotatedBoulders: BoulderRecord[];
  sfdBins: SfdBin[];
  stats: {
    totalCells: number;
    noHazardCount: number;
    cautionCount: number;
    unsafeCount: number;
    noDataCount: number;
    meanPHidden: number;
    meanPCombined: number;
    observedAboveLimit: number;
    inferredSubpixelCount: number;
  };
} {
  const site = LUNAR_SITES[siteId];
  const { detectionLimitM } = getSourceSpecs(imagerySource);
  const cellAreaM2 = CELL_SIZE_M * CELL_SIZE_M; // 25 m^2
  const roverFootprintSweptM2 = 3.2;

  // Classify every boulder deterministically by Chandrayaan-3 diameter limits (<20 cm safe, 20-25 cm warning, >25 cm dangerous)
  const annotatedBoulders: BoulderRecord[] = boulders.map((b) => {
    const zScore =
      (b.diameterM - CHANDRAYAAN_3_CRITERIA.boulderSafeMaxM) /
      Math.max(0.03, b.uncertaintyM);
    const pSeenHazard = Number(
      Math.min(0.99, Math.max(0.02, normalCdfApprox(zScore))).toFixed(3)
    );
    const hazardClass = classifyChandrayaan3Boulder(b.diameterM);

    return {
      ...b,
      pSeenHazard,
      hazardClass,
    };
  });

  // Gather active craters (real detected craters when image-driven, otherwise site craters)
  const craterSources = imageAnalysis
    ? imageAnalysis.craters.map((cr) => ({
        x: cr.worldX,
        z: cr.worldZ,
        radius: Math.max(0.3, cr.diameterM * 0.5),
        diameterM: cr.diameterM,
      }))
    : site.craters.map((cr) => ({
        x: cr.x,
        z: cr.z,
        radius: cr.radius,
        diameterM: cr.radius * 2,
      }));

  const isImageDriven = imagerySource === 'SUPPLIED' || imagerySource === 'CUSTOM';
  const cells: HazardCell[] = [];
  let noHazardCount = 0;
  let cautionCount = 0;
  let unsafeCount = 0;
  let noDataCount = 0;
  let hiddenSum = 0;
  let combinedSum = 0;
  let validCount = 0;

  for (let row = 0; row < GRID_DIM; row++) {
    for (let col = 0; col < GRID_DIM; col++) {
      const centerX = -TERRAIN_SIZE_M / 2 + (col + 0.5) * CELL_SIZE_M;
      const centerZ = -TERRAIN_SIZE_M / 2 + (row + 0.5) * CELL_SIZE_M;
      const { lat, lon } = localToLunarLatLon(site, centerX, centerZ);
      const cellId = `C-${String(row).padStart(2, '0')}-${String(col).padStart(2, '0')}`;

      // Measure actual local terrain slope (image heightfield when image-driven, procedural DEM otherwise)
      const { slopeDeg: rawSlopeDeg } = sampleSurfaceSlopeDeg(
        siteId,
        centerX,
        centerZ,
        imageAnalysis,
        1.8
      );
      const slopeDeg = Number(rawSlopeDeg.toFixed(1));

      // Determine NO_DATA from permanent / deep grazing solar shadow inside major craters
      let isShadowOccluded = false;
      let craterRimFactor = 0;
      if (!isImageDriven) {
        for (const c of site.craters) {
          const dist = Math.hypot(centerX - c.x, centerZ - c.z);
          const rimDist = Math.abs(dist - c.radius);
          if (rimDist < c.radius * 0.55) {
            craterRimFactor = Math.max(craterRimFactor, 1 - rimDist / (c.radius * 0.55));
          }
          if (dist < c.radius * 0.48 && c.depth >= 2.2 && sunElevationDeg <= 16) {
            isShadowOccluded = true;
          }
        }
      }

      // Edge telemetry calibration strip (2 cells in far corner) to show swath boundary
      if (row === 0 && col >= 22) {
        isShadowOccluded = true;
      }

      const cellBoulders = annotatedBoulders.filter(
        (b) =>
          b.isDetectedInSource &&
          Math.abs(b.x - centerX) <= CELL_SIZE_M * 0.52 &&
          Math.abs(b.z - centerZ) <= CELL_SIZE_M * 0.52
      );

      // Find largest crater intersecting this 5m x 5m cell footprint
      let maxCraterDiameterM = 0;
      for (const cr of craterSources) {
        const dist = Math.hypot(cr.x - centerX, cr.z - centerZ);
        if (dist <= cr.radius + CELL_SIZE_M * 0.45) {
          if (cr.diameterM > maxCraterDiameterM) {
            maxCraterDiameterM = cr.diameterM;
          }
        }
      }
      maxCraterDiameterM = Number(maxCraterDiameterM.toFixed(2));

      if (isShadowOccluded) {
        noDataCount++;
        cells.push({
          row,
          col,
          cellId,
          centerX,
          centerZ,
          lat,
          lon,
          hasData: false,
          boulderIds: [],
          observedBoulderCount: 0,
          maxObservedDiameterM: 0,
          maxObservedHeightM: 0,
          maxCraterDiameterM,
          slopeDeg,
          upperBoundHeightM: 0,
          uncertaintyM: 0,
          pSeen: 0,
          pHidden: 0,
          pCombined: 0,
          inferredSubpixelDensityPerM2: 0,
          hazardClass: 'NO_DATA',
          rationale:
            'Solar shadow occlusion inside crater interior or swath boundary prevents boulder/shadow extraction (NO DATA).',
        });
        continue;
      }

      let complementSeen = 1.0;
      let maxH = 0;
      let maxD = 0;
      let maxUnc = 0.06;
      for (const b of cellBoulders) {
        complementSeen *= 1 - b.pSeenHazard * 0.88;
        if (b.heightM > maxH) {
          maxH = b.heightM;
          maxUnc = b.uncertaintyM;
        }
        if (b.diameterM > maxD) {
          maxD = b.diameterM;
        }
      }
      maxD = Number(maxD.toFixed(2));
      const pSeen = Number((1 - complementSeen).toFixed(3));

      // Sub-pixel hidden-boulder population inferred via SFD power law
      const criticalDiamM = Math.max(0.18, roverThresholdM);
      const upperDiamM = Math.max(criticalDiamM + 0.04, detectionLimitM);
      const alpha = site.sfdSlopeAlpha;
      const localMultiplier = 0.72 + craterRimFactor * 1.65 + cellBoulders.length * 0.35;
      const kLocal = site.sfdDensityK * localMultiplier;

      const nAboveCrit = kLocal * Math.pow(criticalDiamM, -alpha);
      const nAboveLimit = kLocal * Math.pow(upperDiamM, -alpha);
      const inferredSubpixelDensityPerM2 = Number(
        Math.max(0.004, nAboveCrit - nAboveLimit).toFixed(4)
      );

      const thresholdContactScale = Math.min(
        1,
        Math.pow(Math.max(0.02, roverThresholdM) / 0.3, 1.5)
      );
      const pHiddenRaw =
        1 -
        Math.exp(
          -inferredSubpixelDensityPerM2 *
            roverFootprintSweptM2 *
            0.42 *
            thresholdContactScale
        );
      const pHidden = Number(Math.min(0.84, Math.max(0.02, pHiddenRaw)).toFixed(3));
      const pCombined = Number((1 - (1 - pSeen) * (1 - pHidden)).toFixed(3));

      const upperBoundHeightM = Number(
        (maxH > 0 ? maxH + maxUnc : Math.min(detectionLimitM * 0.58, 0.08 + pHidden * 0.12)).toFixed(2)
      );

      // Apply exact Chandrayaan-3 safety classification:
      // SAFE: <20 cm boulder Ø, <0.6 m crater Ø, <5° slope
      // WARNING: 20-25 cm boulder Ø, 0.6-1.2 m crater Ø, 5-10° slope
      // DANGEROUS: >25 cm boulder Ø, >1.2 m crater Ø, or >10° slope
      const { hazardClass, reasons } = classifyChandrayaan3Cell({
        maxBoulderDiameterM: maxD,
        maxCraterDiameterM,
        slopeDeg,
      });

      let rationale = '';
      if (hazardClass === 'UNSAFE') {
        unsafeCount++;
        rationale = `DANGEROUS (Chandrayaan-3): ${reasons.join(' · ')}.`;
      } else if (hazardClass === 'CAUTION') {
        cautionCount++;
        rationale = `WARNING (Chandrayaan-3): ${reasons.join(' · ')}.`;
      } else {
        noHazardCount++;
        rationale = `SAFE (Chandrayaan-3): Boulder Ø < 20 cm, crater Ø < 0.6 m, slope ${slopeDeg.toFixed(1)}° (< 5°).`;
      }

      hiddenSum += pHidden;
      combinedSum += pCombined;
      validCount++;

      cells.push({
        row,
        col,
        cellId,
        centerX,
        centerZ,
        lat,
        lon,
        hasData: true,
        boulderIds: cellBoulders.map((b) => b.id),
        observedBoulderCount: cellBoulders.length,
        maxObservedDiameterM: maxD,
        maxObservedHeightM: Number(maxH.toFixed(2)),
        maxCraterDiameterM,
        slopeDeg,
        upperBoundHeightM,
        uncertaintyM: Number(maxUnc.toFixed(2)),
        pSeen,
        pHidden,
        pCombined,
        inferredSubpixelDensityPerM2,
        hazardClass,
        rationale,
      });
    }
  }

  // Generate Log-Log SFD bins from 0.20 m to 2.50 m
  const binEdges = [0.2, 0.3, 0.45, 0.65, 0.9, 1.25, 1.75, 2.5];
  const areaKm2 = (TERRAIN_SIZE_M * TERRAIN_SIZE_M) / 1_000_000;
  const sfdBins: SfdBin[] = [];

  for (let i = 0; i < binEdges.length - 1; i++) {
    const dMin = binEdges[i];
    const dMax = binEdges[i + 1];
    const dMid = Number(Math.sqrt(dMin * dMax).toFixed(2));
    const isSubpixel = dMid < detectionLimitM;

    const modelCum = site.sfdDensityK * 1_000_000 * Math.pow(dMid, -site.sfdSlopeAlpha);
    const inferredCountPerKm2 = Math.round(modelCum);
    const lowerBoundPerKm2 = Math.round(modelCum * (isSubpixel ? 0.62 : 0.82));
    const upperBoundPerKm2 = Math.round(modelCum * (isSubpixel ? 1.54 : 1.21));

    const obsRaw = annotatedBoulders.filter(
      (b) => b.isDetectedInSource && b.diameterM >= dMid
    ).length;
    const observedCountPerKm2 = isSubpixel ? null : Math.round(obsRaw / areaKm2);

    sfdBins.push({
      diameterMinM: dMin,
      diameterMaxM: dMax,
      diameterMidM: dMid,
      observedCountPerKm2,
      inferredCountPerKm2,
      lowerBoundPerKm2,
      upperBoundPerKm2,
      isSubpixel,
    });
  }

  const observedAboveLimit = annotatedBoulders.filter((b) => b.isDetectedInSource).length;
  const totalInferredSubpixelDensity = cells
    .filter((c) => c.hasData)
    .reduce((acc, c) => acc + c.inferredSubpixelDensityPerM2 * cellAreaM2, 0);

  return {
    cells,
    annotatedBoulders,
    sfdBins,
    stats: {
      totalCells: cells.length,
      noHazardCount,
      cautionCount,
      unsafeCount,
      noDataCount,
      meanPHidden: validCount > 0 ? Number((hiddenSum / validCount).toFixed(3)) : 0,
      meanPCombined: validCount > 0 ? Number((combinedSum / validCount).toFixed(3)) : 0,
      observedAboveLimit,
      inferredSubpixelCount: Math.round(totalInferredSubpixelDensity),
    },
  };
}
