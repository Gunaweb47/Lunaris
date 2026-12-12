import {
  AlertCircle,
  ArrowRight,
  Check,
  ChevronDown,
  Compass,
  Crosshair,
  FolderArchive,
  Grid3x3,
  Layers,
  Loader2,
  Navigation,
  ShieldCheck,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import {
  AnalyticalEvent,
  BoulderRecord,
  HazardCell,
  ImageAnalysisResult,
  ImagerySourceId,
  LunarSiteConfig,
  ModuleId,
  OptimalLandingSolution,
  RoverRouteResult,
} from '../../types/lunar';
import { SUPPLIED_LUNAR_SAMPLES } from '../../engine/imageAnalyzer';
import {
  CHANDRAYAAN_3_CRITERIA,
  formatHazardClassLabel,
} from '../../engine/hazardEngine';
import {
  formatThresholdCm,
  formatThresholdDisplay,
} from '../../engine/landingOptimizer';
import { LUNAR_SITES } from '../../engine/lunarTerrain';
import { CameraPresetId, LunarTerrainCanvas } from '../three/LunarTerrainCanvas';
import { MlModelPanel } from './MlModelPanel';
import type {
  DetectorMode,
  MlModelKind,
  TrainedModelArtifact,
  TrainingEpochMetric,
} from '../../engine/ml/lunarMlTypes';
import {
  PanelCard,
  SectionHeading,
  StatusBadge,
  type BadgeTone,
} from '../ui/DesignSystem';

export interface UploadedStripItem {
  id: string;
  url: string;
  fileName: string;
  sizeLabel?: string;
  dimensions?: string;
  boulderCount?: number;
  craterCount?: number;
  sourceZip?: string;
}

interface MissionControlViewProps {
  site: LunarSiteConfig;
  imageAnalysis?: ImageAnalysisResult | null;
  isAnalyzing: boolean;
  isExtractingZip: boolean;
  analysisError: string | null;
  onDismissError: () => void;
  onSelectSite: (siteId: LunarSiteConfig['id']) => void;
  imagerySource: ImagerySourceId;
  onChangeImagerySource: (src: ImagerySourceId) => void;
  suppliedSampleId: string;
  onSelectSuppliedSample: (sampleId: string) => void;
  uploadedStrips: UploadedStripItem[];
  activeUploadedStripId: string | null;
  onSelectUploadedStrip: (id: string) => void;
  onRemoveUploadedStrip: (id: string) => void;
  onUploadImages: (files: FileList) => void;
  roverThresholdM: number;
  onChangeRoverThreshold: (val: number) => void;
  sunElevationDeg: number;
  onChangeSunElevation: (val: number) => void;
  sunAzimuthDeg: number;
  boulders: BoulderRecord[];
  cells: HazardCell[];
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
  primaryRoute: RoverRouteResult | null;
  optimalLanding: OptimalLandingSolution;
  showOptimalZones: boolean;
  onToggleOptimalZones: () => void;
  onSelectLanderPad: (cell: [number, number]) => void;
  events: AnalyticalEvent[];
  onNavigate: (module: ModuleId) => void;
  detectorMode: DetectorMode;
  onChangeDetectorMode: (mode: DetectorMode) => void;
  activeMlArtifact: TrainedModelArtifact;
  isTrainingMl: boolean;
  mlTrainProgress: { current: number; total: number; lastMetric: TrainingEpochMetric | null };
  mlTrainError: string | null;
  onFineTuneMl: (kind: MlModelKind) => void;
  onResetMlModel: (kind: MlModelKind) => void;
  onExportMlModel: (kind: MlModelKind) => void;
  onImportMlModel: (kind: MlModelKind, files: FileList) => void;
}

function hazardTone(cls: BoulderRecord['hazardClass']): BadgeTone {
  if (cls === 'UNSAFE') return 'unsafe';
  if (cls === 'CAUTION') return 'caution';
  if (cls === 'NO_HAZARD_DETECTED') return 'safe';
  return 'neutral';
}

function hazardLabel(cls: BoulderRecord['hazardClass']): string {
  return formatHazardClassLabel(cls);
}

export function MissionControlView({
  site,
  imageAnalysis = null,
  isAnalyzing,
  isExtractingZip,
  analysisError,
  onDismissError,
  onSelectSite,
  imagerySource,
  onChangeImagerySource,
  suppliedSampleId,
  onSelectSuppliedSample,
  uploadedStrips,
  activeUploadedStripId,
  onSelectUploadedStrip,
  onRemoveUploadedStrip,
  onUploadImages,
  roverThresholdM,
  onChangeRoverThreshold,
  sunElevationDeg,
  onChangeSunElevation,
  sunAzimuthDeg,
  boulders,
  cells,
  stats,
  primaryRoute,
  optimalLanding,
  showOptimalZones,
  onToggleOptimalZones,
  onSelectLanderPad,
  events,
  onNavigate,
  detectorMode,
  onChangeDetectorMode,
  activeMlArtifact,
  isTrainingMl,
  mlTrainProgress,
  mlTrainError,
  onFineTuneMl,
  onResetMlModel,
  onExportMlModel,
  onImportMlModel,
}: MissionControlViewProps) {
  const [previewMode, setPreviewMode] = useState<'3d' | 'overlays'>('3d');
  const [overlaysMenuOpen, setOverlaysMenuOpen] = useState<boolean>(false);
  const [showMorphedGrid, setShowMorphedGrid] = useState<boolean>(true);
  const [surfaceShading, setSurfaceShading] = useState<'shaded' | 'natural'>('shaded');
  const [showBoulderMask, setShowBoulderMask] = useState<boolean>(true);
  const [showShadowMask, setShowShadowMask] = useState<boolean>(true);
  const [showDlHeatmap, setShowDlHeatmap] = useState<boolean>(false);
  const [isDragOver, setIsDragOver] = useState<boolean>(false);
  const [selectedBoulder, setSelectedBoulder] = useState<BoulderRecord | null>(null);
  const [selectedCell, setSelectedCell] = useState<HazardCell | null>(null);
  const [cameraPreset, setCameraPreset] = useState<CameraPresetId>('oblique');
  const [cameraTrigger, setCameraTrigger] = useState(0);
  const [detectionFilter, setDetectionFilter] = useState<'all' | 'boulders' | 'craters'>('all');

  const overlaysMenuRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      if (overlaysMenuRef.current && !overlaysMenuRef.current.contains(e.target as Node)) {
        setOverlaysMenuOpen(false);
      }
    };
    const handleEscape = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOverlaysMenuOpen(false);
    };
    if (overlaysMenuOpen) {
      document.addEventListener('mousedown', handleClickOutside);
      document.addEventListener('keydown', handleEscape);
    }
    return () => {
      document.removeEventListener('mousedown', handleClickOutside);
      document.removeEventListener('keydown', handleEscape);
    };
  }, [overlaysMenuOpen]);

  useEffect(() => {
    const handlePaste = (e: ClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      const dt = new DataTransfer();
      for (let i = 0; i < items.length; i++) {
        if (items[i].type.startsWith('image/')) {
          const file = items[i].getAsFile();
          if (file) dt.items.add(file);
        }
      }
      if (dt.files.length > 0) {
        onUploadImages(dt.files);
      }
    };
    window.addEventListener('paste', handlePaste);
    return () => window.removeEventListener('paste', handlePaste);
  }, [onUploadImages]);

  const siteList = Object.values(LUNAR_SITES);
  const totalValid = Math.max(1, stats.totalCells - stats.noDataCount);
  const pctNoHazard = (stats.noHazardCount / stats.totalCells) * 100;
  const pctCaution = (stats.cautionCount / stats.totalCells) * 100;
  const pctUnsafe = (stats.unsafeCount / stats.totalCells) * 100;
  const pctNoData = (stats.noDataCount / stats.totalCells) * 100;

  const activeBoulder = selectedBoulder
    ? boulders.find((b) => b.id === selectedBoulder.id) ?? null
    : null;
  const activeCell = selectedCell
    ? cells.find((c) => c.cellId === selectedCell.cellId) ?? null
    : null;

  const activeCellPurplePad = activeCell
    ? optimalLanding.optimalZones.find(
        (z) => z.landerCell[0] === activeCell.row && z.landerCell[1] === activeCell.col
      ) ?? null
    : null;

  const activeThresholdLabel = formatThresholdDisplay(roverThresholdM);
  const gateLabel = formatThresholdCm(CHANDRAYAAN_3_CRITERIA.boulderSafeMaxM);

  const detectionRows = [
    ...(detectionFilter === 'craters'
      ? []
      : boulders.map((b) => ({
          key: b.id,
          id: b.id,
          type: 'Boulder' as const,
          reliefM: b.heightM,
          diameterM: b.diameterM,
          shadowM: b.shadowLengthM,
          confidencePct: Math.round(b.confidence * 100),
          mlLabel: b.mlPrediction?.predictedClass ?? null,
          mlProbPct: b.mlPrediction
            ? Math.round(b.mlPrediction.confidence * 100)
            : null,
          hazardClass: b.hazardClass,
          sourceRef: b,
        }))),
    ...(detectionFilter === 'boulders' || !imageAnalysis
      ? []
      : imageAnalysis.craters.map((c) => ({
          key: c.id,
          id: c.id,
          type: 'Crater' as const,
          reliefM: c.depthM,
          diameterM: c.diameterM,
          shadowM: null as number | null,
          confidencePct: c.mlPrediction
            ? Math.round(c.mlPrediction.probabilities.crater * 100)
            : null,
          mlLabel: c.mlPrediction?.predictedClass ?? null,
          mlProbPct: c.mlPrediction
            ? Math.round(c.mlPrediction.confidence * 100)
            : null,
          hazardClass: c.hazardClass,
          sourceRef: null as BoulderRecord | null,
        }))),
  ].sort((a, b) => b.reliefM - a.reliefM);

  return (
    <div className="max-w-[1440px] mx-auto px-5 sm:px-8 py-7 space-y-6">
      {/* Page Title & Section Jump Actions */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#DCE3EC] pb-5">
        <div className="space-y-1">
          <div className="font-mono-tabular text-[11px] uppercase tracking-[0.14em] text-[#0284C7] font-medium">
            Orbital Imagery &amp; Hazard Analysis
          </div>
          <h1 className="font-display text-2xl sm:text-3xl font-semibold tracking-tight text-[#0B1526]">
            Mission Control
          </h1>
          <p className="text-sm text-[#475569]">
            {site.name} · <span className="font-mono-tabular">{site.coordinateLabel}</span> ·{' '}
            {site.regionLabel}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {(isAnalyzing || isExtractingZip) && (
            <StatusBadge tone="info" className="gap-1.5 py-1">
              <Loader2 className="w-3 h-3 animate-spin" />
              {isExtractingZip ? 'Unzipping Dataset' : 'Analyzing Imagery'}
            </StatusBadge>
          )}
          <button
            onClick={() => onNavigate('lander')}
            className="flex items-center gap-1.5 px-3.5 py-2 bg-[#F5F3FF] hover:bg-[#EDE9FE] border border-[#DDD6FE] text-[#6D28D9] text-xs font-semibold rounded-md transition-colors cursor-pointer whitespace-nowrap"
          >
            <ShieldCheck className="w-3.5 h-3.5" />
            <span>Lander Planner</span>
          </button>
          <button
            onClick={() => onNavigate('rover-simulator')}
            className="flex items-center gap-1.5 px-3.5 py-2 bg-[#0B1526] hover:bg-[#132238] text-white text-xs font-semibold rounded-md transition-colors cursor-pointer whitespace-nowrap"
          >
            <span>Rover Sim</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Inline Analysis / ZIP Upload Warning */}
      {analysisError && (
        <div
          role="alert"
          className="flex items-start justify-between gap-3 bg-[#FEF2F2] border border-[#FECACA] rounded-md px-4 py-3 text-xs text-[#991B1B]"
        >
          <div className="flex items-start gap-2.5">
            <AlertCircle className="w-4 h-4 text-[#DC2626] shrink-0 mt-0.5" />
            <div className="space-y-0.5">
              <div className="font-semibold">Dataset Warning</div>
              <div>{analysisError}</div>
            </div>
          </div>
          <button
            onClick={onDismissError}
            aria-label="Dismiss error"
            className="text-[#991B1B] hover:text-[#450A0A] cursor-pointer p-0.5"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>
      )}

      {/* Primary Workspace Split: Controls & Dark Technical 3D Viewport */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* Left Control Column */}
        <PanelCard className="lg:col-span-4 p-5 flex flex-col justify-between gap-5">
          <div className="space-y-5">
            {/* Landing Site Selector */}
            <div className="space-y-2.5">
              <div className="flex items-center justify-between">
                <label className="text-xs font-semibold text-[#0B1526]">
                  Active Lunar Region
                </label>
                <span className="font-mono-tabular text-[11px] text-[#64748B]">
                  {siteList.length} sites
                </span>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-1 xl:grid-cols-2 gap-2">
                {siteList.map((item) => {
                  const active = item.id === site.id;
                  return (
                    <button
                      key={item.id}
                      onClick={() => {
                        setSelectedBoulder(null);
                        setSelectedCell(null);
                        onSelectSite(item.id);
                      }}
                      className={`text-left px-3 py-2.5 border rounded-md transition-colors cursor-pointer ${
                        active
                          ? 'bg-[#F0F9FF] border-[#0284C7] text-[#0B1526]'
                          : 'bg-[#F8FAFC] border-[#DCE3EC] text-[#475569] hover:border-[#94A3B8] hover:text-[#0B1526]'
                      }`}
                    >
                      <div className="text-xs font-semibold truncate">{item.shortName}</div>
                      <div className="font-mono-tabular text-[10px] text-[#64748B] mt-0.5 truncate">
                        {item.coordinateLabel}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Dataset + ZIP Folder Upload Dropzone */}
            <div className="space-y-2.5 pt-4 border-t border-[#E2E8F0]">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-[#0B1526]">Lunar Image Dataset</span>
                <span className="font-mono-tabular text-[11px] text-[#64748B]">
                  {uploadedStrips.length > 0
                    ? `${uploadedStrips.length} loaded`
                    : 'PNG · JPG · TIF · ZIP'}
                </span>
              </div>

              <label
                onDragOver={(e) => {
                  e.preventDefault();
                  setIsDragOver(true);
                }}
                onDragLeave={() => setIsDragOver(false)}
                onDrop={(e) => {
                  e.preventDefault();
                  setIsDragOver(false);
                  if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                    onUploadImages(e.dataTransfer.files);
                  }
                }}
                className={`flex flex-col items-center justify-center gap-1.5 border border-dashed rounded-md px-4 py-4 text-center transition-colors cursor-pointer ${
                  isDragOver
                    ? 'border-[#0284C7] bg-[#F0F9FF] text-[#0369A1]'
                    : 'border-[#CBD5E1] bg-[#F8FAFC] hover:border-[#0284C7] hover:bg-[#F0F9FF]/60 text-[#334155]'
                }`}
              >
                <div className="flex items-center gap-1.5">
                  <div className="w-8 h-8 rounded-full bg-white border border-[#DCE3EC] flex items-center justify-center">
                    {isExtractingZip ? (
                      <Loader2 className="w-4 h-4 text-[#0284C7] animate-spin" />
                    ) : (
                      <Upload className="w-4 h-4 text-[#0284C7]" />
                    )}
                  </div>
                  <div className="w-8 h-8 rounded-full bg-white border border-[#DCE3EC] flex items-center justify-center">
                    <FolderArchive className="w-4 h-4 text-[#7C3AED]" />
                  </div>
                </div>
                <span className="font-semibold text-xs text-[#0B1526]">
                  Upload Moon images or a .zip folder
                </span>
                <span className="text-[11px] text-[#64748B] leading-snug">
                  Supports zipped image folders, drag &amp; drop, or clipboard paste
                </span>
                <input
                  type="file"
                  accept="image/*,.tif,.tiff,.zip,application/zip"
                  multiple
                  aria-label="Upload lunar dataset images or zip folder"
                  onChange={(e) => {
                    if (e.target.files && e.target.files.length > 0) {
                      onUploadImages(e.target.files);
                      e.target.value = '';
                    }
                  }}
                  className="sr-only"
                />
              </label>

              {/* Built-in Samples & OHRC Switcher */}
              <div className="flex flex-wrap items-center gap-1 p-1 bg-[#EEF2F7] border border-[#DCE3EC] rounded-md">
                {SUPPLIED_LUNAR_SAMPLES.map((sample) => {
                  const isActive = imagerySource === 'SUPPLIED' && suppliedSampleId === sample.id;
                  return (
                    <button
                      key={sample.id}
                      onClick={() => onSelectSuppliedSample(sample.id)}
                      className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                        isActive
                          ? 'bg-white text-[#0B1526] shadow-xs border border-[#DCE3EC]'
                          : 'text-[#475569] hover:text-[#0B1526]'
                      }`}
                    >
                      {sample.title.replace('Supplied Orbital ', '')}
                    </button>
                  );
                })}
                <button
                  onClick={() => onChangeImagerySource('OHRC')}
                  className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors cursor-pointer whitespace-nowrap ${
                    imagerySource === 'OHRC'
                      ? 'bg-white text-[#0B1526] shadow-xs border border-[#DCE3EC]'
                      : 'text-[#475569] hover:text-[#0B1526]'
                  }`}
                >
                  OHRC
                </button>
              </div>

              {/* Uploaded / Unzipped Real Image Queue */}
              {uploadedStrips.length > 0 && (
                <div className="space-y-1.5 max-h-[144px] overflow-y-auto pr-1">
                  {uploadedStrips.map((strip) => {
                    const isActive =
                      imagerySource === 'CUSTOM' && activeUploadedStripId === strip.id;
                    return (
                      <div
                        key={strip.id}
                        className={`flex items-center justify-between gap-2 px-3 py-2 border rounded-md text-[11px] ${
                          isActive
                            ? 'bg-[#F0F9FF] border-[#7DD3FC] text-[#0B1526]'
                            : 'bg-[#F8FAFC] border-[#DCE3EC] text-[#334155]'
                        }`}
                      >
                        <button
                          onClick={() => onSelectUploadedStrip(strip.id)}
                          className="flex-1 text-left min-w-0 cursor-pointer"
                        >
                          <div className="font-mono-tabular truncate font-medium">
                            {strip.fileName}
                          </div>
                          <div className="font-mono-tabular text-[10px] text-[#64748B]">
                            {strip.sourceZip ? `${strip.sourceZip} · ` : ''}
                            {strip.dimensions ?? strip.sizeLabel ?? 'Ready'}
                            {typeof strip.boulderCount === 'number'
                              ? ` · ${strip.boulderCount} rocks · ${strip.craterCount ?? 0} craters`
                              : ''}
                          </div>
                        </button>
                        <button
                          onClick={() => onRemoveUploadedStrip(strip.id)}
                          aria-label={`Remove ${strip.fileName}`}
                          className="text-[#64748B] hover:text-[#DC2626] p-1 cursor-pointer shrink-0"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Calibration Sliders */}
            <div className="space-y-4 pt-4 border-t border-[#E2E8F0] text-xs">
              <div className="space-y-1.5">
                <div className="flex justify-between items-center gap-2">
                  <span className="font-medium text-[#334155]">Boulder Ø Threshold</span>
                  <div className="flex items-center gap-1.5">
                    <span className="font-mono-tabular font-semibold text-[#B45309]">
                      {activeThresholdLabel}
                    </span>
                    <button
                      onClick={() => onChangeRoverThreshold(CHANDRAYAAN_3_CRITERIA.boulderSafeMaxM)}
                      className={`px-1.5 py-0.5 text-[10px] font-mono-tabular rounded border cursor-pointer transition-colors ${
                        Math.abs(roverThresholdM - CHANDRAYAAN_3_CRITERIA.boulderSafeMaxM) < 0.005
                          ? 'bg-[#ECFDF5] border-[#6EE7B7] text-[#047857] font-semibold'
                          : 'bg-white border-[#CBD5E1] text-[#475569] hover:text-[#0B1526]'
                      }`}
                    >
                      20 cm
                    </button>
                    <button
                      onClick={() => onChangeRoverThreshold(CHANDRAYAAN_3_CRITERIA.boulderWarningMaxM)}
                      className={`px-1.5 py-0.5 text-[10px] font-mono-tabular rounded border cursor-pointer transition-colors ${
                        Math.abs(roverThresholdM - CHANDRAYAAN_3_CRITERIA.boulderWarningMaxM) < 0.005
                          ? 'bg-[#FFFBEB] border-[#FCD34D] text-[#B45309] font-semibold'
                          : 'bg-white border-[#CBD5E1] text-[#475569] hover:text-[#0B1526]'
                      }`}
                    >
                      25 cm
                    </button>
                  </div>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={0.4}
                  step={0.01}
                  value={roverThresholdM}
                  onChange={(e) => onChangeRoverThreshold(Number(e.target.value))}
                  aria-label="Boulder diameter threshold"
                  className="w-full accent-[#0284C7] cursor-pointer"
                />
                <div className="flex justify-between text-[10px] text-[#64748B] font-mono-tabular">
                  <span>10 cm</span>
                  <span>20 cm Safe</span>
                  <span>25 cm Warn</span>
                  <span>40 cm</span>
                </div>
              </div>

              <label className="block space-y-1.5">
                <div className="flex justify-between items-center">
                  <span className="font-medium text-[#334155]">Sun Elevation (Shadow Sweep)</span>
                  <span className="font-mono-tabular font-semibold text-[#0369A1]">
                    {sunElevationDeg}°
                  </span>
                </div>
                <input
                  type="range"
                  min={6}
                  max={45}
                  step={1}
                  value={sunElevationDeg}
                  onChange={(e) => onChangeSunElevation(Number(e.target.value))}
                  className="w-full accent-[#0284C7] cursor-pointer"
                />
              </label>
            </div>
          </div>
        </PanelCard>

        {/* Right Dark Technical 3D Terrain & Overlays Panel */}
        <PanelCard
          tone="dark"
          className={`lg:col-span-8 flex flex-col min-h-[540px] overflow-hidden ${
            isDragOver ? 'ring-2 ring-[#0284C7]' : ''
          }`}
        >
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragOver(true);
            }}
            onDragLeave={() => setIsDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragOver(false);
              if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
                onUploadImages(e.dataTransfer.files);
              }
            }}
            className="flex flex-col flex-1"
          >
            {/* Dark Viewport Toolbar (NO 2D Danger Map; Overlays has dropdown menu) */}
            <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 border-b border-[#1E2B3E] bg-[#0F172A]">
              <div className="flex items-center gap-2 text-xs text-slate-200 font-medium whitespace-nowrap">
                <Compass className="w-3.5 h-3.5 text-sky-400" />
                <span>{previewMode === '3d' ? '3D Terrain' : 'Mask Overlays'}</span>
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                <button
                  onClick={() => {
                    setPreviewMode('3d');
                    setOverlaysMenuOpen(false);
                  }}
                  className={`px-2.5 py-1 text-[11px] font-medium rounded border cursor-pointer whitespace-nowrap transition-colors ${
                    previewMode === '3d'
                      ? 'bg-[#0284C7] border-[#38BDF8] text-white'
                      : 'bg-[#132238] border-[#263549] text-slate-300 hover:text-white'
                  }`}
                >
                  3D
                </button>

                {/* Overlays Dropdown with Boulder Mask & Shadow Mask */}
                <div ref={overlaysMenuRef} className="relative">
                  <button
                    onClick={() => {
                      if (previewMode !== 'overlays') {
                        setPreviewMode('overlays');
                        setOverlaysMenuOpen(true);
                      } else {
                        setOverlaysMenuOpen((open) => !open);
                      }
                    }}
                    aria-expanded={overlaysMenuOpen}
                    aria-haspopup="menu"
                    className={`flex items-center gap-1 px-2.5 py-1 text-[11px] font-medium rounded border cursor-pointer whitespace-nowrap transition-colors ${
                      previewMode === 'overlays'
                        ? 'bg-[#0284C7] border-[#38BDF8] text-white'
                        : 'bg-[#132238] border-[#263549] text-slate-300 hover:text-white'
                    }`}
                  >
                    <Layers className="w-3 h-3" />
                    <span>Overlays</span>
                    <ChevronDown
                      className={`w-3 h-3 transition-transform ${
                        overlaysMenuOpen ? 'rotate-180' : ''
                      }`}
                    />
                  </button>

                  {overlaysMenuOpen && (
                    <div
                      role="menu"
                      className="absolute right-0 top-[calc(100%+6px)] z-30 w-48 bg-[#0B1526] border border-[#263549] rounded-md shadow-xl p-1.5 space-y-1 text-[11px]"
                    >
                      <button
                        role="menuitemcheckbox"
                        aria-checked={showBoulderMask}
                        onClick={() => {
                          setPreviewMode('overlays');
                          setShowBoulderMask((v) => !v);
                        }}
                        className="w-full flex items-center justify-between gap-2 px-2.5 py-2 rounded text-left hover:bg-[#132238] text-slate-100 cursor-pointer transition-colors"
                      >
                        <span className="flex items-center gap-2">
                          <span className="w-2 h-2 rounded-full bg-cyan-400" />
                          <span>Boulder Mask</span>
                        </span>
                        {showBoulderMask && <Check className="w-3.5 h-3.5 text-cyan-300" />}
                      </button>

                      <button
                        role="menuitemcheckbox"
                        aria-checked={showShadowMask}
                        onClick={() => {
                          setPreviewMode('overlays');
                          setShowShadowMask((v) => !v);
                        }}
                        className="w-full flex items-center justify-between gap-2 px-2.5 py-2 rounded text-left hover:bg-[#132238] text-slate-100 cursor-pointer transition-colors"
                      >
                        <span className="flex items-center gap-2">
                          <span className="w-2 h-2 rounded-full bg-sky-400" />
                          <span>Shadow Mask</span>
                        </span>
                        {showShadowMask && <Check className="w-3.5 h-3.5 text-sky-300" />}
                      </button>

                      <button
                        role="menuitemcheckbox"
                        aria-checked={showDlHeatmap}
                        onClick={() => {
                          setPreviewMode('overlays');
                          setShowDlHeatmap((v) => !v);
                        }}
                        className="w-full flex items-center justify-between gap-2 px-2.5 py-2 rounded text-left hover:bg-[#132238] text-slate-100 cursor-pointer transition-colors"
                      >
                        <span className="flex items-center gap-2">
                          <span className="w-2 h-2 rounded-full bg-violet-400" />
                          <span>ML Heatmap</span>
                        </span>
                        {showDlHeatmap && <Check className="w-3.5 h-3.5 text-violet-300" />}
                      </button>
                    </div>
                  )}
                </div>

                <button
                  onClick={onToggleOptimalZones}
                  className={`px-2.5 py-1 text-[11px] font-semibold rounded border cursor-pointer whitespace-nowrap transition-colors ${
                    showOptimalZones
                      ? 'bg-purple-600/30 border-purple-400/80 text-purple-100'
                      : 'bg-[#132238] border-[#263549] text-slate-300 hover:text-white'
                  }`}
                >
                  Purple Pads ({optimalLanding.optimalZones.length})
                </button>

                {previewMode === '3d' && (
                  <>
                    <button
                      onClick={() =>
                        setSurfaceShading((m) => (m === 'shaded' ? 'natural' : 'shaded'))
                      }
                      className={`px-2 py-1 text-[11px] rounded border cursor-pointer whitespace-nowrap ${
                        surfaceShading === 'shaded'
                          ? 'bg-emerald-500/15 border-emerald-400/50 text-emerald-200'
                          : 'bg-[#132238] border-[#263549] text-slate-300 hover:text-white'
                      }`}
                    >
                      {surfaceShading === 'shaded' ? 'Shaded' : 'Original'}
                    </button>
                    <button
                      onClick={() => setShowMorphedGrid((g) => !g)}
                      className={`flex items-center gap-1 px-2 py-1 text-[11px] rounded border cursor-pointer whitespace-nowrap ${
                        showMorphedGrid
                          ? 'bg-sky-500/20 border-sky-400/60 text-sky-200'
                          : 'bg-[#132238] border-[#263549] text-slate-300 hover:text-white'
                      }`}
                    >
                      <Grid3x3 className="w-3 h-3" />
                      <span>Grid</span>
                    </button>
                    <button
                      onClick={() => {
                        setSelectedBoulder(null);
                        setSelectedCell(null);
                        setCameraPreset('orbital');
                        setCameraTrigger((n) => n + 1);
                      }}
                      className="px-2 py-1 text-[11px] rounded bg-[#132238] border border-[#263549] text-slate-200 hover:text-white cursor-pointer whitespace-nowrap"
                    >
                      Top-Down
                    </button>
                    <button
                      onClick={() => {
                        setSelectedBoulder(null);
                        setSelectedCell(null);
                        setCameraPreset('lander-focus');
                        setCameraTrigger((n) => n + 1);
                      }}
                      className="flex items-center gap-1 px-2 py-1 text-[11px] rounded bg-purple-600/25 border border-purple-400/60 text-purple-100 hover:bg-purple-600/35 cursor-pointer whitespace-nowrap"
                    >
                      <Crosshair className="w-3 h-3" />
                      <span>Focus Lander</span>
                    </button>
                  </>
                )}
              </div>
            </div>

            {previewMode === '3d' ? (
              <div className="flex-1 relative min-h-[470px]">
                <LunarTerrainCanvas
                  site={site}
                  imageAnalysis={imageAnalysis}
                  boulders={boulders}
                  cells={cells}
                  visMode={surfaceShading === 'shaded' ? 'hazard-classification' : 'natural'}
                  sunElevationDeg={sunElevationDeg}
                  sunAzimuthDeg={sunAzimuthDeg}
                  showGridOverlay={showMorphedGrid}
                  selectedBoulderId={activeBoulder?.id ?? null}
                  selectedCellId={activeCell?.cellId ?? null}
                  cameraPreset={cameraPreset}
                  cameraPresetTrigger={cameraTrigger}
                  primaryRoute={primaryRoute}
                  alternativeRoute={null}
                  optimalLanding={optimalLanding}
                  showOptimalZones={showOptimalZones}
                  showLander={true}
                  roverProgress={0}
                  roverPlaying={false}
                  roverSpeed={1}
                  onSelectBoulder={(b) => {
                    setSelectedBoulder(b);
                    setSelectedCell(null);
                  }}
                  onSelectCell={(c) => {
                    setSelectedCell(c);
                    setSelectedBoulder(null);
                  }}
                  heightClassName="w-full h-full min-h-[470px]"
                />

                {activeBoulder && (
                  <div className="absolute top-3 right-3 w-64 bg-[#0B1526]/95 border border-sky-400/60 rounded-md p-3.5 text-xs space-y-2 shadow-lg">
                    <div className="flex items-center justify-between border-b border-slate-700 pb-2">
                      <div>
                        <div className="text-[10px] text-sky-300 font-semibold uppercase tracking-wider">
                          Boulder Inspection
                        </div>
                        <div className="font-mono-tabular text-white font-semibold">
                          {activeBoulder.id}
                        </div>
                      </div>
                      <button
                        onClick={() => setSelectedBoulder(null)}
                        className="text-slate-400 hover:text-white p-1 cursor-pointer"
                        aria-label="Close inspector"
                      >
                        <X className="w-3.5 h-3.5" />
                      </button>
                    </div>
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="text-slate-400">
                        Status ({formatThresholdCm(roverThresholdM)} limit)
                      </span>
                      <span
                        className={`font-mono-tabular font-semibold ${
                          activeBoulder.hazardClass === 'UNSAFE'
                            ? 'text-rose-300'
                            : activeBoulder.hazardClass === 'CAUTION'
                            ? 'text-amber-300'
                            : 'text-emerald-300'
                        }`}
                      >
                        {hazardLabel(activeBoulder.hazardClass)}
                      </span>
                    </div>
                    <div className="space-y-1 font-mono-tabular text-[11px] pt-1.5 border-t border-slate-800">
                      <div className="flex justify-between">
                        <span className="text-slate-400">Shadow length</span>
                        <span className="text-slate-100">
                          {activeBoulder.shadowLengthM.toFixed(2)} m
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">Height estimate</span>
                        <span className="text-sky-300 font-semibold">
                          {formatThresholdDisplay(activeBoulder.heightM)}
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">Diameter</span>
                        <span className="text-slate-100">{activeBoulder.diameterM.toFixed(2)} m</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">Confidence</span>
                        <span className="text-slate-100">
                          {Math.round(activeBoulder.confidence * 100)}%
                        </span>
                      </div>
                    </div>
                  </div>
                )}

                {!activeBoulder && activeCell && (
                  <div
                    className={`absolute top-3 right-3 w-64 bg-[#0B1526]/95 border rounded-md p-3.5 text-xs space-y-2 shadow-lg ${
                      activeCellPurplePad ? 'border-purple-400/75' : 'border-sky-400/60'
                    }`}
                  >
                    <div className="flex items-center justify-between border-b border-slate-700 pb-2">
                      <div>
                        <div
                          className={`text-[10px] font-semibold uppercase tracking-wider ${
                            activeCellPurplePad ? 'text-purple-300' : 'text-sky-300'
                          }`}
                        >
                          {activeCellPurplePad ? 'Purple Optimal Lander Pad' : 'Cell Inspection'}
                        </div>
                        <div className="font-mono-tabular text-white font-semibold">
                          {activeCell.cellId} · [{activeCell.row}, {activeCell.col}]
                        </div>
                      </div>
                      <button
                        onClick={() => setSelectedCell(null)}
                        className="text-slate-400 hover:text-white p-1 cursor-pointer"
                        aria-label="Close cell inspector"
                      >
                        <X className="w-3.5 h-3.5" />
                      </button>
                    </div>
                    {activeCellPurplePad ? (
                      <>
                        <div className="space-y-1 font-mono-tabular text-[11px]">
                          <div className="flex justify-between">
                            <span className="text-slate-400">Boulder clearance</span>
                            <span className="text-emerald-300">
                              {activeCellPurplePad.nearestBoulderM.toFixed(1)} m
                            </span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-slate-400">Crater clearance</span>
                            <span className="text-emerald-300">
                              {activeCellPurplePad.nearestCraterM.toFixed(1)} m
                            </span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-slate-400">Egress ramp</span>
                            <span className="text-slate-100">
                              {activeCellPurplePad.compassLabel}
                            </span>
                          </div>
                        </div>
                        <button
                          onClick={() => onSelectLanderPad([activeCell.row, activeCell.col])}
                          className="w-full py-1.5 bg-purple-600 hover:bg-purple-500 text-white font-semibold text-[11px] rounded cursor-pointer transition-colors"
                        >
                          Place Lander Here
                        </button>
                      </>
                    ) : (
                      <div className="space-y-1.5">
                        <div className="space-y-1 font-mono-tabular text-[11px]">
                          <div className="flex justify-between">
                            <span className="text-slate-400">Status</span>
                            <span
                              className={
                                activeCell.hazardClass === 'UNSAFE'
                                  ? 'text-rose-300 font-semibold'
                                  : activeCell.hazardClass === 'CAUTION'
                                  ? 'text-amber-300 font-semibold'
                                  : 'text-emerald-300 font-semibold'
                              }
                            >
                              {hazardLabel(activeCell.hazardClass)}
                            </span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-slate-400">Boulder Ø max</span>
                            <span className="text-slate-100">
                              {(activeCell.maxObservedDiameterM * 100).toFixed(0)} cm
                            </span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-slate-400">Crater Ø max</span>
                            <span className="text-slate-100">
                              {activeCell.maxCraterDiameterM.toFixed(2)} m
                            </span>
                          </div>
                          <div className="flex justify-between">
                            <span className="text-slate-400">Local slope</span>
                            <span className="text-slate-100">{activeCell.slopeDeg.toFixed(1)}°</span>
                          </div>
                        </div>
                        <p className="text-[11px] text-slate-300 leading-snug pt-1 border-t border-slate-800">
                          {activeCell.rationale}
                        </p>
                      </div>
                    )}
                  </div>
                )}

                <div className="pointer-events-none absolute bottom-3 left-3 bg-[#0B1526]/92 border border-[#263549] rounded px-3 py-1.5 text-[11px] text-slate-200">
                  Chandrayaan-3: Safe (&lt;20 cm boulder, &lt;0.6 m crater, &lt;5° slope) · Warning (20–25 cm, 0.6–1.2 m, 5°–10°) · Dangerous (above)
                </div>
              </div>
            ) : (
              /* Real Photometric Segmentation Overlays View */
              <div className="flex-1 p-4 flex flex-col justify-between gap-3 bg-[#070D17]">
                {imageAnalysis ? (
                  <>
                    <div className="flex-1 flex items-center justify-center bg-[#04080F] border border-[#1E2B3E] rounded overflow-hidden p-3 min-h-[360px]">
                      <div className="relative inline-block">
                        <img
                          src={imageAnalysis.imageUrl}
                          alt={`Source orbital strip ${imageAnalysis.imageLabel}`}
                          className="block max-h-[420px] max-w-full w-auto h-auto"
                        />
                        {showBoulderMask && (
                          <img
                            src={imageAnalysis.boulderMaskDataUrl}
                            alt="Segmented bright boulder highlight mask"
                            className="pointer-events-none absolute inset-0 w-full h-full object-contain"
                          />
                        )}
                        {showShadowMask && (
                          <img
                            src={imageAnalysis.shadowMaskDataUrl}
                            alt="Segmented cast shadow mask"
                            className="pointer-events-none absolute inset-0 w-full h-full object-contain"
                          />
                        )}
                        {showDlHeatmap && imageAnalysis.mlSummary?.heatmapDataUrl && (
                          <img
                            src={imageAnalysis.mlSummary.heatmapDataUrl}
                            alt="TensorFlow.js neural hazard probability heatmap"
                            className="pointer-events-none absolute inset-0 w-full h-full object-contain opacity-85"
                          />
                        )}
                      </div>
                    </div>
                    <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono-tabular">
                      <div className="flex items-center gap-3 text-slate-300">
                        <span className={showBoulderMask ? 'text-cyan-300' : 'text-slate-500'}>
                          ● Boulder Mask {showBoulderMask ? 'ON' : 'OFF'}
                        </span>
                        <span className={showShadowMask ? 'text-sky-300' : 'text-slate-500'}>
                          ● Shadow Mask {showShadowMask ? 'ON' : 'OFF'}
                        </span>
                        <span className={showDlHeatmap ? 'text-violet-300' : 'text-slate-500'}>
                          ● ML Heatmap {showDlHeatmap ? 'ON' : 'OFF'}
                        </span>
                      </div>
                      <span className="text-slate-400">
                        {imageAnalysis.width} × {imageAnalysis.height} px · Sun az{' '}
                        {imageAnalysis.estimatedSunAzimuthDeg}° ·{' '}
                        {imageAnalysis.gsdMetersPerPixel.toFixed(2)} m/px
                      </span>
                    </div>
                  </>
                ) : (
                  <div className="flex-1 flex flex-col items-center justify-center text-center p-8 text-xs text-slate-400 space-y-2">
                    <Layers className="w-6 h-6 text-slate-500" />
                    <p className="text-slate-200 font-medium">
                      Segmentation overlays require an orbital lunar image.
                    </p>
                    <p className="max-w-sm">
                      Select a supplied orbital strip or upload Moon images / a .zip folder to
                      toggle bright-highlight boulder masks and cast-shadow overlays.
                    </p>
                  </div>
                )}
              </div>
            )}
          </div>
        </PanelCard>
      </div>

      {/* Compact Launch Cards for Dedicated Lander & Rover Sections */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <button
          onClick={() => onNavigate('lander')}
          className="text-left bg-white hover:bg-[#F5F3FF]/60 border border-[#DDD6FE] rounded-md p-4 flex items-center justify-between gap-4 transition-colors cursor-pointer"
        >
          <div className="flex items-center gap-3 min-w-0">
            <div className="w-9 h-9 rounded-md bg-[#F5F3FF] border border-[#DDD6FE] flex items-center justify-center shrink-0">
              <ShieldCheck className="w-4 h-4 text-[#7C3AED]" />
            </div>
            <div className="min-w-0">
              <div className="text-xs font-semibold text-[#0B1526]">
                Lander Planner · {optimalLanding.optimalZones.length} Purple Pads
              </div>
              <div className="text-[11px] text-[#64748B] truncate">
                Strict {gateLabel} gate · Pad [{optimalLanding.primary.landerCell[0]},
                {optimalLanding.primary.landerCell[1]}] · {optimalLanding.primary.compassLabel}
              </div>
            </div>
          </div>
          <ArrowRight className="w-4 h-4 text-[#7C3AED] shrink-0" />
        </button>

        <button
          onClick={() => onNavigate('rover-simulator')}
          className="text-left bg-white hover:bg-[#F0F9FF]/70 border border-[#BAE6FD] rounded-md p-4 flex items-center justify-between gap-4 transition-colors cursor-pointer"
        >
          <div className="flex items-center gap-3 min-w-0">
            <div className="w-9 h-9 rounded-md bg-[#F0F9FF] border border-[#BAE6FD] flex items-center justify-center shrink-0">
              <Navigation className="w-4 h-4 text-[#0284C7]" />
            </div>
            <div className="min-w-0">
              <div className="text-xs font-semibold text-[#0B1526]">
                Rover Simulator · D* Lite Pathing
              </div>
              <div className="text-[11px] text-[#64748B] truncate">
                Simulate rover traversal directly on your uploaded or zipped Moon images
              </div>
            </div>
          </div>
          <ArrowRight className="w-4 h-4 text-[#0284C7] shrink-0" />
        </button>
      </div>

      {/* Trained TensorFlow.js ML & Deep Learning Panel */}
      <MlModelPanel
        detectorMode={detectorMode}
        onChangeDetectorMode={onChangeDetectorMode}
        activeArtifact={activeMlArtifact}
        mlSummary={imageAnalysis?.mlSummary ?? null}
        isTraining={isTrainingMl}
        trainingProgress={mlTrainProgress}
        trainingError={mlTrainError}
        onFineTune={onFineTuneMl}
        onResetModel={onResetMlModel}
        onExportModel={onExportMlModel}
        onImportModel={onImportMlModel}
      />

      {/* Real Detected Hazards Table */}
      <PanelCard className="p-5 space-y-4">
        <SectionHeading
          eyebrow={
            detectorMode === 'photometric'
              ? 'Photometric Detection Output'
              : `Hybrid ${detectorMode === 'hybrid-cnn' ? 'TF.js CNN' : 'TF.js MLP'} + Photometric Output`
          }
          title={`Detected Boulders & Craters (${detectionRows.length})`}
          description="Select any boulder row to highlight and inspect its geometry directly in the 3D viewport above."
          action={
            <div className="flex items-center gap-1 p-1 bg-[#EEF2F7] border border-[#DCE3EC] rounded-md text-[11px]">
              {(['all', 'boulders', 'craters'] as const).map((f) => (
                <button
                  key={f}
                  onClick={() => setDetectionFilter(f)}
                  className={`px-2.5 py-1 rounded font-medium capitalize cursor-pointer transition-colors ${
                    detectionFilter === f
                      ? 'bg-white text-[#0B1526] border border-[#DCE3EC] shadow-xs'
                      : 'text-[#475569] hover:text-[#0B1526]'
                  }`}
                >
                  {f}
                </button>
              ))}
            </div>
          }
        />

        <div className="overflow-x-auto border border-[#DCE3EC] rounded-md max-h-[280px] overflow-y-auto">
          <table className="w-full text-left border-collapse text-xs">
            <thead className="bg-[#F8FAFC] border-b border-[#DCE3EC] sticky top-0 text-[11px] font-medium text-[#64748B]">
              <tr>
                <th className="py-2.5 px-3.5">ID</th>
                <th className="py-2.5 px-3.5">Feature</th>
                <th className="py-2.5 px-3.5">Height / Depth</th>
                <th className="py-2.5 px-3.5">Diameter</th>
                <th className="py-2.5 px-3.5">Shadow</th>
                <th className="py-2.5 px-3.5">Confidence</th>
                <th className="py-2.5 px-3.5">ML Prediction</th>
                <th className="py-2.5 px-3.5 text-right">Classification</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2E8F0] font-mono-tabular">
              {detectionRows.length > 0 ? (
                detectionRows.slice(0, 60).map((row) => {
                  const isSelected = activeBoulder && row.id === activeBoulder.id;
                  return (
                    <tr
                      key={row.key}
                      onClick={() => {
                        if (row.sourceRef) {
                          setSelectedBoulder(row.sourceRef);
                          setSelectedCell(null);
                          setPreviewMode('3d');
                        }
                      }}
                      className={`transition-colors ${
                        row.sourceRef ? 'cursor-pointer hover:bg-[#F0F9FF]' : ''
                      } ${isSelected ? 'bg-[#E0F2FE]' : 'bg-white'}`}
                    >
                      <td className="py-2 px-3.5 font-medium text-[#0B1526]">{row.id}</td>
                      <td className="py-2 px-3.5 font-sans text-[#475569]">{row.type}</td>
                      <td className="py-2 px-3.5 text-[#0B1526]">
                        {formatThresholdDisplay(row.reliefM)}
                      </td>
                      <td className="py-2 px-3.5 text-[#334155]">{row.diameterM.toFixed(2)} m</td>
                      <td className="py-2 px-3.5 text-[#64748B]">
                        {row.shadowM !== null ? `${row.shadowM.toFixed(2)} m` : '—'}
                      </td>
                      <td className="py-2 px-3.5 text-[#334155]">
                        {row.confidencePct !== null ? `${row.confidencePct}%` : '—'}
                      </td>
                      <td className="py-2 px-3.5 text-[11px] font-mono">
                        {row.mlLabel ? (
                          <span
                            className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 border ${
                              row.mlLabel === 'boulder'
                                ? 'bg-sky-50 border-sky-200 text-sky-800'
                                : row.mlLabel === 'crater'
                                  ? 'bg-violet-50 border-violet-200 text-violet-800'
                                  : 'bg-slate-50 border-slate-200 text-slate-600'
                            }`}
                          >
                            {row.mlLabel}
                            {row.mlProbPct !== null ? ` ${row.mlProbPct}%` : ''}
                          </span>
                        ) : (
                          <span className="text-slate-400">—</span>
                        )}
                      </td>
                      <td className="py-2 px-3.5 text-right">
                        <StatusBadge tone={hazardTone(row.hazardClass)}>
                          {hazardLabel(row.hazardClass)}
                        </StatusBadge>
                      </td>
                    </tr>
                  );
                })
              ) : (
                <tr>
                  <td colSpan={8} className="py-8 text-center font-sans text-[#64748B]">
                    No features detected for the active filter.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </PanelCard>

      {/* Lower Row: Hazard Distribution & Mission Log */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <PanelCard className="lg:col-span-6 p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="font-display text-base font-semibold text-[#0B1526]">
              Site Hazard Distribution ({stats.totalCells} cells)
            </h2>
          </div>

          <div className="h-3.5 w-full flex overflow-hidden rounded bg-[#EEF2F7] border border-[#DCE3EC]">
            <div style={{ width: `${pctNoHazard}%` }} className="bg-[#10B981]" />
            <div style={{ width: `${pctCaution}%` }} className="bg-[#F59E0B]" />
            <div style={{ width: `${pctUnsafe}%` }} className="bg-[#EF4444]" />
            <div style={{ width: `${pctNoData}%` }} className="bg-[#94A3B8]" />
          </div>

          <div className="grid grid-cols-2 gap-3 text-xs">
            <div className="bg-[#F8FAFC] border border-[#DCE3EC] rounded-md p-3 flex justify-between items-center">
              <span className="text-[#047857] font-medium">Safe</span>
              <span className="font-mono-tabular text-[#0B1526] font-semibold">
                {stats.noHazardCount} ({((stats.noHazardCount / totalValid) * 100).toFixed(0)}%)
              </span>
            </div>
            <div className="bg-[#F8FAFC] border border-[#DCE3EC] rounded-md p-3 flex justify-between items-center">
              <span className="text-[#B45309] font-medium">Warning</span>
              <span className="font-mono-tabular text-[#0B1526] font-semibold">
                {stats.cautionCount} ({((stats.cautionCount / totalValid) * 100).toFixed(0)}%)
              </span>
            </div>
            <div className="bg-[#F8FAFC] border border-[#DCE3EC] rounded-md p-3 flex justify-between items-center">
              <span className="text-[#B91C1C] font-medium">Dangerous</span>
              <span className="font-mono-tabular text-[#0B1526] font-semibold">
                {stats.unsafeCount} ({((stats.unsafeCount / totalValid) * 100).toFixed(0)}%)
              </span>
            </div>
            <div className="bg-[#F8FAFC] border border-[#DCE3EC] rounded-md p-3 flex justify-between items-center">
              <span className="text-[#475569] font-medium">No Data (Shadow)</span>
              <span className="font-mono-tabular text-[#0B1526] font-semibold">
                {stats.noDataCount}
              </span>
            </div>
          </div>

          <p className="text-[11px] text-[#64748B] leading-relaxed border-t border-[#E2E8F0] pt-3">
            Chandrayaan-3 criteria: Safe (&lt;20 cm boulder Ø, &lt;0.6 m crater Ø, &lt;5° slope) ·
            Warning (20–25 cm, 0.6–1.2 m, 5°–10°) · Dangerous (above). Purple pads also require an
            open rover egress runway.
          </p>
        </PanelCard>

        <PanelCard className="lg:col-span-6 p-5 flex flex-col">
          <div className="flex items-center justify-between mb-3">
            <h2 className="font-display text-base font-semibold text-[#0B1526]">
              Recent Analytical Events
            </h2>
            <span className="font-mono-tabular text-[11px] text-[#64748B]">
              {events.length} logged
            </span>
          </div>
          <div className="flex-1 space-y-2 overflow-y-auto max-h-[250px] pr-1">
            {events.map((ev) => (
              <div
                key={ev.id}
                className={`border rounded-md px-3 py-2.5 text-xs space-y-1 ${
                  ev.severity === 'warning'
                    ? 'bg-[#FEF2F2] border-[#FECACA]'
                    : 'bg-[#F8FAFC] border-[#DCE3EC]'
                }`}
              >
                <div className="flex items-center justify-between text-[11px]">
                  <span
                    className={`font-semibold ${
                      ev.severity === 'warning' ? 'text-[#B91C1C]' : 'text-[#0369A1]'
                    }`}
                  >
                    {ev.module}
                  </span>
                  <span className="font-mono-tabular text-[#64748B]">{ev.timestamp}</span>
                </div>
                <p className="text-[#334155] leading-snug">{ev.message}</p>
              </div>
            ))}
          </div>
        </PanelCard>
      </div>
    </div>
  );
}
