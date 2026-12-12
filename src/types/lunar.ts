import type { ImageMlSummary, MlClassLabel, MlPrediction } from '../engine/ml/lunarMlTypes';

export type ModuleId = 'home' | 'mission-control' | 'lander' | 'rover-simulator';

export type TerrainVisMode =
  | 'natural'
  | 'boulder-detection'
  | 'shadow-analysis'
  | 'hazard-classification'
  | 'hidden-risk'
  | 'rover-route';

export type ImagerySourceId = 'SUPPLIED' | 'OHRC' | 'CUSTOM';

export interface PixelBoulderOverlay {
  boulderId: string;
  cxNorm: number; // 0..1 image X
  cyNorm: number; // 0..1 image Y
  radiusNormX: number;
  radiusNormY: number;
  shadowStartXNorm: number;
  shadowStartYNorm: number;
  shadowEndXNorm: number;
  shadowEndYNorm: number;
  shadowLengthPx: number;
  brightPixelCount: number;
  shadowPixelCount: number;
}

export interface CraterDetection {
  id: string;
  cxNorm: number;
  cyNorm: number;
  radiusNorm: number;
  worldX: number;
  worldZ: number;
  lat: number;
  lon: number;
  diameterM: number;
  depthM: number;
  hazardClass: HazardClass;
  mlPrediction?: MlPrediction;
}

export interface ImageAnalysisResult {
  imageUrl: string;
  imageLabel: string;
  width: number;
  height: number;
  gsdMetersPerPixel: number;
  estimatedSunAzimuthDeg: number;
  meanLuminance: number;
  stdLuminance: number;
  boulderMaskDataUrl: string;
  shadowMaskDataUrl: string;
  dangerMapDataUrl: string;
  dangerStats: {
    safePct: number;
    cautionPct: number;
    unsafePct: number;
    thresholdCm: number;
  };
  heightGrid: Float32Array; // 192x192 photometric relief approximation
  heightGridSize: number;
  boulders: BoulderRecord[];
  craters: CraterDetection[];
  overlays: PixelBoulderOverlay[];
  mlSummary?: ImageMlSummary | null;
}

export type HazardClass =
  | 'NO_HAZARD_DETECTED'
  | 'CAUTION'
  | 'UNSAFE'
  | 'NO_DATA';

export type PipelineStageId =
  | 'INGEST'
  | 'PREPROCESS'
  | 'DETECT'
  | 'SEGMENT'
  | 'MEASURE'
  | 'ASSESS';

export type RouteProfileMode = 'safety-first' | 'balanced' | 'shortest';

export interface CraterSpec {
  id: string;
  x: number; // local meters [-60, 60]
  z: number; // local meters [-60, 60]
  radius: number; // meters
  depth: number; // meters
  rimHeight: number; // meters
}

export interface LunarSiteConfig {
  id: 'chandrayaan-3' | 'apollo-15';
  name: string;
  shortName: string;
  regionLabel: string;
  centerLat: number; // degrees (+N / -S)
  centerLon: number; // degrees (+E)
  coordinateLabel: string;
  missionAgency: string;
  defaultSunElevationDeg: number;
  defaultSunAzimuthDeg: number;
  terrainRoughness: number;
  sfdSlopeAlpha: number; // Power-law exponent
  sfdDensityK: number; // Scale density (rocks/m^2 at 1m)
  description: string;
  provenanceNote: string;
  craters: CraterSpec[];
  defaultStartCell: [number, number];
  defaultGoalCell: [number, number];
}

export interface BoulderRecord {
  id: string;
  siteId: LunarSiteConfig['id'];
  x: number; // meters [-56, 56]
  z: number; // meters [-56, 56]
  y: number; // terrain elevation at center
  lat: number;
  lon: number;
  diameterM: number;
  heightM: number;
  shadowLengthM: number;
  uncertaintyM: number;
  confidence: number; // 0..1
  pSeenHazard: number; // 0..1 contribution at current threshold
  hazardClass: HazardClass;
  craterProximityM: number;
  rotationY: number;
  seed: number;
  isDetectedInSource: boolean; // false if below imagery pixel limit
  mlPrediction?: MlPrediction;
  mlPredictedClass?: MlClassLabel;
}

export interface HazardCell {
  row: number; // 0..23
  col: number; // 0..23
  cellId: string;
  centerX: number; // meters
  centerZ: number; // meters
  lat: number;
  lon: number;
  hasData: boolean;
  boulderIds: string[];
  observedBoulderCount: number;
  maxObservedDiameterM: number;
  maxObservedHeightM: number;
  maxCraterDiameterM: number;
  slopeDeg: number;
  upperBoundHeightM: number;
  uncertaintyM: number;
  pSeen: number; // 0..1
  pHidden: number; // 0..1
  pCombined: number; // 1 - (1 - pSeen)(1 - pHidden)
  inferredSubpixelDensityPerM2: number;
  hazardClass: HazardClass;
  rationale: string;
}

export interface SfdBin {
  diameterMinM: number;
  diameterMaxM: number;
  diameterMidM: number;
  observedCountPerKm2: number | null; // null below pixel detection limit
  inferredCountPerKm2: number;
  lowerBoundPerKm2: number;
  upperBoundPerKm2: number;
  isSubpixel: boolean;
}

export interface RouteWaypoint {
  row: number;
  col: number;
  x: number;
  z: number;
  y: number;
  cellRisk: number;
  hazardClass: HazardClass;
}

export interface RoverRouteResult {
  id: string;
  label: string;
  waypoints: RouteWaypoint[];
  distanceM: number;
  accumulatedHazardCost: number;
  cautionCellsCount: number;
  unsafeCellsCount: number;
  meanCellRisk: number;
  maxCellRisk: number;
  relativeRiskLabel: 'LOW RELATIVE RISK' | 'MODERATE RELATIVE RISK' | 'ELEVATED RISK';
  rationale: string;
  reachable: boolean;
}

export interface AnalyticalEvent {
  id: string;
  timestamp: string;
  module: string;
  message: string;
  severity: 'info' | 'caution' | 'warning';
}

export interface ImageryRecord {
  id: string;
  title: string;
  source: ImagerySourceId;
  siteId: LunarSiteConfig['id'];
  gsdMetersPerPixel: number;
  detectionLimitM: number;
  sunElevationDeg: number;
  sunAzimuthDeg: number;
  demAvailable: boolean;
  provenance: 'Sample Orbital Strip' | 'Synthetic Procedural DEM' | 'User Uploaded Raster';
  analysisStatus: 'Processed' | 'Ready' | 'Pending';
  processedAt: string;
}

export interface LandingCandidate {
  landerCell: [number, number];
  egressCell: [number, number];
  centerX: number;
  centerZ: number;
  elevationM: number;
  lat: number;
  lon: number;
  orientationDeg: number; // 0 = North (-Z), 90 = East (+X), 180 = South (+Z), 270 = West (-X)
  compassLabel: string;
  yawRad: number;
  slopeDeg: number;
  footpadTiltDeg: number;
  nearestHazardM: number;
  nearestBoulderM: number;
  nearestCraterM: number;
  reachableCellsCount: number;
  reachableAreaPct: number;
  runwayClearCells: number;
  pathToGoalReachable: boolean;
  pathAlignmentDeg: number;
  suitabilityScore: number;
  rationale: string;
}

export interface OptimalLandingSolution {
  primary: LandingCandidate;
  alternatives: LandingCandidate[];
  optimalZones: LandingCandidate[];
  clearanceLimitM: number;
  footprintRadiusM: number;
  hasStrictSafeZone: boolean;
  exclusionStats: {
    totalInteriorCells: number;
    excludedByBoulder: number;
    excludedByCrater: number;
    excludedBySlope: number;
    excludedByNoPath: number;
    excludedByHazardGrid: number;
    qualifyingPurpleCount: number;
  };
}
