import {
  Crosshair,
  Flag,
  FolderArchive,
  Loader2,
  MapPin,
  Navigation,
  Pause,
  Play,
  RotateCcw,
} from 'lucide-react';
import { useState } from 'react';
import {
  BoulderRecord,
  HazardCell,
  ImageAnalysisResult,
  ImagerySourceId,
  LunarSiteConfig,
  ModuleId,
  OptimalLandingSolution,
  RouteProfileMode,
  RoverRouteResult,
} from '../../types/lunar';
import { SUPPLIED_LUNAR_SAMPLES } from '../../engine/imageAnalyzer';
import {
  CHANDRAYAAN_3_CRITERIA,
  formatHazardClassLabel,
} from '../../engine/hazardEngine';
import {
  MIN_OPEN_COMPONENT_CELLS,
  formatThresholdCm,
  formatThresholdDisplay,
} from '../../engine/landingOptimizer';
import { CELL_SIZE_M, GRID_DIM, TERRAIN_SIZE_M } from '../../engine/lunarTerrain';
import { CameraPresetId, LunarTerrainCanvas } from '../three/LunarTerrainCanvas';
import { MetricTile, PanelCard, SectionHeading, StatusBadge } from '../ui/DesignSystem';
import type { UploadedStripItem } from './MissionControlView';

interface RoverSimulatorViewProps {
  site: LunarSiteConfig;
  imageAnalysis?: ImageAnalysisResult | null;
  imagerySource: ImagerySourceId;
  onChangeImagerySource: (src: ImagerySourceId) => void;
  suppliedSampleId: string;
  onSelectSuppliedSample: (sampleId: string) => void;
  uploadedStrips: UploadedStripItem[];
  activeUploadedStripId: string | null;
  onSelectUploadedStrip: (id: string) => void;
  onUploadImages: (files: FileList) => void;
  isExtractingZip: boolean;
  isAnalyzing: boolean;
  boulders: BoulderRecord[];
  cells: HazardCell[];
  sunElevationDeg: number;
  sunAzimuthDeg: number;
  roverThresholdM: number;
  onChangeRoverThreshold: (val: number) => void;
  optimalLanding: OptimalLandingSolution;
  showOptimalZones: boolean;
  onToggleOptimalZones: () => void;
  landerAnchoredToStart: boolean;
  onSnapStartToLander: () => void;
  startCell: [number, number];
  goalCell: [number, number];
  onChangeStartCell: (cell: [number, number]) => void;
  onChangeGoalCell: (cell: [number, number]) => void;
  routeProfile: RouteProfileMode;
  onChangeRouteProfile: (mode: RouteProfileMode) => void;
  primaryRoute: RoverRouteResult;
  alternativeRoute: RoverRouteResult;
  roverProgress: number;
  roverPlaying: boolean;
  roverSpeed: number;
  onSetRoverPlaying: (playing: boolean) => void;
  onSetRoverProgress: (p: number) => void;
  onSetRoverSpeed: (s: number) => void;
  onNavigate: (module: ModuleId) => void;
}

export function RoverSimulatorView({
  site,
  imageAnalysis = null,
  imagerySource,
  onChangeImagerySource,
  suppliedSampleId,
  onSelectSuppliedSample,
  uploadedStrips,
  activeUploadedStripId,
  onSelectUploadedStrip,
  onUploadImages,
  isExtractingZip,
  isAnalyzing,
  boulders,
  cells,
  sunElevationDeg,
  sunAzimuthDeg,
  roverThresholdM,
  onChangeRoverThreshold,
  optimalLanding,
  showOptimalZones,
  onToggleOptimalZones,
  startCell,
  goalCell,
  onChangeStartCell,
  onChangeGoalCell,
  routeProfile,
  onChangeRouteProfile,
  primaryRoute,
  alternativeRoute,
  roverProgress,
  roverPlaying,
  roverSpeed,
  onSetRoverPlaying,
  onSetRoverProgress,
  onSetRoverSpeed,
}: RoverSimulatorViewProps) {
  const [pickMode, setPickMode] = useState<'inspect' | 'set-start' | 'set-goal'>('inspect');
  const [cameraPreset, setCameraPreset] = useState<CameraPresetId>('oblique');
  const [cameraTrigger, setCameraTrigger] = useState(0);

  const handleCellSelect = (cell: HazardCell | null) => {
    if (!cell) return;
    if (pickMode === 'set-start') {
      onChangeStartCell([cell.row, cell.col]);
      onSetRoverPlaying(false);
      onSetRoverProgress(0);
      setPickMode('inspect');
    } else if (pickMode === 'set-goal') {
      onChangeGoalCell([cell.row, cell.col]);
      onSetRoverPlaying(false);
      onSetRoverProgress(0);
      setPickMode('inspect');
    }
  };

  const currentWaypointIdx = Math.min(
    Math.max(0, primaryRoute.waypoints.length - 1),
    Math.floor(roverProgress * Math.max(0, primaryRoute.waypoints.length - 1))
  );
  const currentWp = primaryRoute.waypoints[currentWaypointIdx];
  const traveledDistance = (primaryRoute.distanceM * roverProgress).toFixed(1);

  const routeBadgeTone =
    primaryRoute.relativeRiskLabel === 'LOW RELATIVE RISK'
      ? 'safe'
      : primaryRoute.relativeRiskLabel === 'MODERATE RELATIVE RISK'
      ? 'caution'
      : 'unsafe';

  return (
    <div className="max-w-[1440px] mx-auto px-5 sm:px-8 py-7 space-y-6">
      {/* Real Moon Imagery / ZIP Dataset Switcher inside Rover Sim */}
      <PanelCard className="px-4 py-3 flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2 min-w-0">
          <span className="text-xs font-semibold text-[#0B1526] whitespace-nowrap">
            Active Terrain Image:
          </span>
          <div className="flex flex-wrap items-center gap-1 p-1 bg-[#EEF2F7] border border-[#DCE3EC] rounded-md">
            {SUPPLIED_LUNAR_SAMPLES.map((sample) => {
              const isActive = imagerySource === 'SUPPLIED' && suppliedSampleId === sample.id;
              return (
                <button
                  key={sample.id}
                  onClick={() => onSelectSuppliedSample(sample.id)}
                  className={`px-2 py-1 text-[11px] font-medium rounded cursor-pointer whitespace-nowrap transition-colors ${
                    isActive
                      ? 'bg-white text-[#0B1526] border border-[#DCE3EC] shadow-xs'
                      : 'text-[#475569] hover:text-[#0B1526]'
                  }`}
                >
                  {sample.title.replace('Supplied Orbital ', '')}
                </button>
              );
            })}
            <button
              onClick={() => onChangeImagerySource('OHRC')}
              className={`px-2 py-1 text-[11px] font-medium rounded cursor-pointer whitespace-nowrap transition-colors ${
                imagerySource === 'OHRC'
                  ? 'bg-white text-[#0B1526] border border-[#DCE3EC] shadow-xs'
                  : 'text-[#475569] hover:text-[#0B1526]'
              }`}
            >
              OHRC
            </button>
          </div>

          {uploadedStrips.length > 0 && (
            <select
              aria-label="Choose uploaded Moon image for simulation"
              value={imagerySource === 'CUSTOM' && activeUploadedStripId ? activeUploadedStripId : ''}
              onChange={(e) => {
                if (e.target.value) onSelectUploadedStrip(e.target.value);
              }}
              className="text-xs font-mono-tabular bg-[#F0F9FF] border border-[#7DD3FC] text-[#0B1526] rounded-md px-2.5 py-1.5 max-w-[240px] cursor-pointer"
            >
              <option value="" disabled>
                Uploaded images ({uploadedStrips.length})
              </option>
              {uploadedStrips.map((strip) => (
                <option key={strip.id} value={strip.id}>
                  {strip.fileName}
                </option>
              ))}
            </select>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {(isAnalyzing || isExtractingZip) && (
            <StatusBadge tone="info" className="gap-1.5 py-1">
              <Loader2 className="w-3 h-3 animate-spin" />
              {isExtractingZip ? 'Unzipping' : 'Analyzing'}
            </StatusBadge>
          )}
          <StatusBadge tone={primaryRoute.reachable ? routeBadgeTone : 'unsafe'}>
            {primaryRoute.reachable ? primaryRoute.relativeRiskLabel : 'ROUTE UNREACHABLE'}
          </StatusBadge>
          <label className="inline-flex items-center gap-1.5 px-3 py-1.5 bg-[#0B1526] hover:bg-[#132238] text-white text-xs font-semibold rounded-md cursor-pointer whitespace-nowrap transition-colors">
            <FolderArchive className="w-3.5 h-3.5 text-sky-300" />
            <span>Upload Images / ZIP</span>
          <input
            type="file"
            accept="image/*,.tif,.tiff,.zip,application/zip"
            multiple
            aria-label="Upload lunar images or zip folder in rover simulator"
            onChange={(e) => {
              if (e.target.files && e.target.files.length > 0) {
                onUploadImages(e.target.files);
                e.target.value = '';
              }
            }}
            className="sr-only"
          />
          </label>
        </div>
      </PanelCard>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* Left Control & Route Profile Column */}
        <PanelCard className="lg:col-span-4 p-5 space-y-5 flex flex-col justify-between">
          <div className="space-y-5">
            {/* Start / Destination Picker */}
            <div className="space-y-2.5">
              <div className="text-xs font-semibold text-[#0B1526]">
                Route Endpoints (24 × 24 Grid)
              </div>
              <div className="grid grid-cols-2 gap-2.5">
                <button
                  onClick={() => setPickMode(pickMode === 'set-start' ? 'inspect' : 'set-start')}
                  className={`flex items-center justify-between px-3 py-2.5 border rounded-md text-xs cursor-pointer transition-colors ${
                    pickMode === 'set-start'
                      ? 'bg-[#ECFDF5] border-[#10B981] text-[#065F46]'
                      : 'bg-[#F8FAFC] border-[#DCE3EC] text-[#0B1526] hover:border-[#94A3B8]'
                  }`}
                >
                  <span className="flex items-center gap-1.5 font-medium">
                    <MapPin className="w-3.5 h-3.5 text-[#059669]" />
                    Start
                  </span>
                  <span className="font-mono-tabular text-[11px] text-[#475569]">
                    [{startCell[0]},{startCell[1]}]
                  </span>
                </button>

                <button
                  onClick={() => setPickMode(pickMode === 'set-goal' ? 'inspect' : 'set-goal')}
                  className={`flex items-center justify-between px-3 py-2.5 border rounded-md text-xs cursor-pointer transition-colors ${
                    pickMode === 'set-goal'
                      ? 'bg-[#F0F9FF] border-[#0284C7] text-[#0369A1]'
                      : 'bg-[#F8FAFC] border-[#DCE3EC] text-[#0B1526] hover:border-[#94A3B8]'
                  }`}
                >
                  <span className="flex items-center gap-1.5 font-medium">
                    <Flag className="w-3.5 h-3.5 text-[#0284C7]" />
                    Goal
                  </span>
                  <span className="font-mono-tabular text-[11px] text-[#475569]">
                    [{goalCell[0]},{goalCell[1]}]
                  </span>
                </button>
              </div>
              {pickMode !== 'inspect' && (
                <div className="text-[11px] text-[#0369A1] font-medium">
                  Click any cell on the 3D terrain to place the{' '}
                  {pickMode === 'set-start' ? 'starting point' : 'destination'}.
                </div>
              )}
            </div>

            {/* Rover Parameters & Routing Profile */}
            <div className="space-y-4 pt-4 border-t border-[#E2E8F0]">
              <div className="space-y-1.5">
                <div className="flex justify-between items-center text-xs gap-2">
                  <span className="font-medium text-[#334155]">Boulder Ø Threshold</span>
                  <div className="flex items-center gap-1.5">
                    <span className="font-mono-tabular font-semibold text-[#B45309]">
                      {formatThresholdDisplay(roverThresholdM)}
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
                  max={0.6}
                  step={0.01}
                  value={roverThresholdM}
                  onChange={(e) => onChangeRoverThreshold(Number(e.target.value))}
                  aria-label="Boulder diameter threshold"
                  className="w-full accent-[#0284C7] cursor-pointer"
                />
              </div>

              <div className="space-y-1.5">
                <div className="text-xs font-medium text-[#334155]">
                  D* Lite Cost Weighting Mode
                </div>
                <div className="grid grid-cols-3 gap-1.5">
                  {(
                    [
                      ['safety-first', 'Safety-First'],
                      ['balanced', 'Balanced'],
                      ['shortest', 'Shortest'],
                    ] as [RouteProfileMode, string][]
                  ).map(([id, label]) => (
                    <button
                      key={id}
                      onClick={() => onChangeRouteProfile(id)}
                      className={`py-2 px-2 text-xs font-medium border rounded-md cursor-pointer transition-colors whitespace-nowrap ${
                        routeProfile === id
                          ? 'bg-[#F0F9FF] border-[#0284C7] text-[#0369A1]'
                          : 'bg-[#F8FAFC] border-[#DCE3EC] text-[#475569] hover:text-[#0B1526]'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Primary Route Telemetry */}
            <div className="border-t border-[#E2E8F0] pt-4 space-y-3">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-[#0B1526]">{primaryRoute.label}</span>
                <span className="font-mono-tabular text-[11px] text-[#64748B]">
                  {primaryRoute.waypoints.length} waypoints
                </span>
              </div>

              <div className="grid grid-cols-3 gap-2.5">
                <MetricTile label="Distance" value={`${primaryRoute.distanceM} m`} accent="navy" />
                <MetricTile
                  label="Hazard Cost"
                  value={primaryRoute.accumulatedHazardCost.toFixed(2)}
                  accent="blue"
                />
                <MetricTile
                  label="Warn / Dang"
                  value={`${primaryRoute.cautionCellsCount} / ${primaryRoute.unsafeCellsCount}`}
                  accent={primaryRoute.unsafeCellsCount > 0 ? 'danger' : 'safe'}
                />
              </div>

              <p className="text-xs text-[#475569] leading-relaxed">{primaryRoute.rationale}</p>

              {alternativeRoute.reachable && (
                <div className="border border-[#DCE3EC] bg-[#F8FAFC] rounded-md px-3 py-2.5 flex items-center justify-between text-[11px]">
                  <span className="text-[#475569] font-medium truncate pr-2">
                    Alt: {alternativeRoute.label}
                  </span>
                  <span className="font-mono-tabular text-[#334155] shrink-0">
                    {alternativeRoute.distanceM} m · cost{' '}
                    {alternativeRoute.accumulatedHazardCost.toFixed(2)}
                  </span>
                </div>
              )}
            </div>
          </div>
        </PanelCard>

        {/* Right Dark Technical 3D Rover Viewport & Playback Bar */}
        <PanelCard tone="dark" className="lg:col-span-8 flex flex-col min-h-[600px] overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 border-b border-[#1E2B3E] bg-[#0F172A]">
            <div className="text-xs text-slate-200 font-medium">
              {imageAnalysis ? imageAnalysis.imageLabel : site.name} · D* Lite Corridor
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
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
              <button
                onClick={() => {
                  setCameraPreset('lander-focus');
                  setCameraTrigger((n) => n + 1);
                }}
                className="flex items-center gap-1 px-2.5 py-1 text-[11px] rounded bg-purple-600/25 border border-purple-400/60 text-purple-100 hover:bg-purple-600/35 cursor-pointer whitespace-nowrap"
              >
                <Crosshair className="w-3 h-3 text-purple-200" />
                <span>Focus Lander</span>
              </button>
              <button
                onClick={() => {
                  setCameraPreset('rover-chase');
                  setCameraTrigger((n) => n + 1);
                }}
                className="flex items-center gap-1 px-2.5 py-1 text-[11px] rounded bg-[#132238] border border-[#263549] text-slate-200 hover:text-white cursor-pointer whitespace-nowrap"
              >
                <Crosshair className="w-3 h-3 text-sky-400" />
                <span>Focus Rover</span>
              </button>
              <button
                onClick={() => {
                  setCameraPreset('orbital');
                  setCameraTrigger((n) => n + 1);
                }}
                className="px-2.5 py-1 text-[11px] rounded bg-[#132238] border border-[#263549] text-slate-200 hover:text-white cursor-pointer whitespace-nowrap"
              >
                Top-Down
              </button>
            </div>
          </div>

          <div className="flex-1 relative min-h-[470px]">
            <LunarTerrainCanvas
              site={site}
              imageAnalysis={imageAnalysis}
              boulders={boulders}
              cells={cells}
              visMode="hazard-classification"
              showRover={true}
              optimalLanding={optimalLanding}
              showOptimalZones={showOptimalZones}
              showLander={true}
              sunElevationDeg={sunElevationDeg}
              sunAzimuthDeg={sunAzimuthDeg}
              showGridOverlay={true}
              selectedBoulderId={null}
              selectedCellId={null}
              cameraPreset={cameraPreset}
              cameraPresetTrigger={cameraTrigger}
              primaryRoute={primaryRoute}
              alternativeRoute={alternativeRoute}
              roverProgress={roverProgress}
              roverPlaying={roverPlaying}
              roverSpeed={roverSpeed}
              onSelectBoulder={() => {}}
              onSelectCell={handleCellSelect}
              onRoverProgressChange={onSetRoverProgress}
              onRoverReachGoal={() => onSetRoverPlaying(false)}
              heightClassName="w-full h-full min-h-[470px]"
            />

            <div className="pointer-events-none absolute top-3 left-3 bg-[#0B1526]/92 border border-[#263549] rounded px-3 py-2 text-xs font-mono-tabular flex flex-wrap items-center gap-4">
              <div>
                <span className="text-slate-400 mr-1.5">Traversed:</span>
                <span className="text-sky-300 font-semibold">
                  {traveledDistance} / {primaryRoute.distanceM} m
                </span>
              </div>
              {currentWp && (
                <div>
                  <span className="text-slate-400 mr-1.5">Cell Risk:</span>
                  <span
                    className={
                      currentWp.hazardClass === 'UNSAFE'
                        ? 'text-rose-300'
                        : currentWp.hazardClass === 'CAUTION'
                        ? 'text-amber-300'
                        : 'text-emerald-300'
                    }
                  >
                    {(currentWp.cellRisk * 100).toFixed(1)}% ({formatHazardClassLabel(currentWp.hazardClass)})
                  </span>
                </div>
              )}
            </div>
          </div>

          <div className="px-4 py-3 border-t border-[#1E2B3E] bg-[#0F172A] flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-2">
              <button
                onClick={() => {
                  if (roverProgress >= 0.99) onSetRoverProgress(0);
                  onSetRoverPlaying(!roverPlaying);
                }}
                disabled={!primaryRoute.reachable}
                className="flex items-center gap-1.5 px-4 py-1.5 bg-[#0284C7] hover:bg-[#0369A1] disabled:opacity-50 text-white font-semibold text-xs rounded cursor-pointer whitespace-nowrap transition-colors"
              >
                {roverPlaying ? (
                  <>
                    <Pause className="w-3.5 h-3.5" />
                    <span>Pause</span>
                  </>
                ) : (
                  <>
                    <Play className="w-3.5 h-3.5" />
                    <span>
                      {roverProgress > 0 && roverProgress < 0.99 ? 'Resume' : 'Traverse'}
                    </span>
                  </>
                )}
              </button>

              <button
                onClick={() => {
                  onSetRoverPlaying(false);
                  onSetRoverProgress(0);
                }}
                className="flex items-center gap-1 px-3 py-1.5 bg-[#132238] hover:bg-[#1E3352] border border-[#263549] text-xs text-slate-200 rounded cursor-pointer whitespace-nowrap transition-colors"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Reset</span>
              </button>
            </div>

            <div className="flex-1 min-w-[180px] flex items-center gap-3">
              <input
                type="range"
                min={0}
                max={1}
                step={0.005}
                value={roverProgress}
                onChange={(e) => {
                  onSetRoverPlaying(false);
                  onSetRoverProgress(Number(e.target.value));
                }}
                aria-label="Rover route progress"
                className="w-full accent-[#38BDF8] cursor-pointer"
              />
              <span className="font-mono-tabular text-xs text-slate-200 w-10 text-right">
                {(roverProgress * 100).toFixed(0)}%
              </span>
            </div>

            <div className="flex items-center gap-1">
              {[1, 2, 4].map((spd) => (
                <button
                  key={spd}
                  onClick={() => onSetRoverSpeed(spd)}
                  className={`px-2.5 py-1 text-xs font-mono-tabular rounded border cursor-pointer transition-colors ${
                    roverSpeed === spd
                      ? 'bg-[#0284C7]/25 border-[#38BDF8] text-sky-200'
                      : 'bg-transparent border-[#263549] text-slate-400 hover:text-white'
                  }`}
                >
                  {spd}×
                </button>
              ))}
            </div>
          </div>
        </PanelCard>
      </div>

      {/* Dedicated Rover Mobility & Grid Profile Specs Card */}
      <PanelCard className="p-5 space-y-4">
        <SectionHeading
          eyebrow="Traversal Grid Specifications"
          title="Rover Mobility & Grid Profile"
          description="D* Lite planning grid and minimum open egress corridor requirements applied to the active Moon image."
          action={
            <StatusBadge tone="info">
              <Navigation className="w-3 h-3 mr-1" />
              D* Lite Ready
            </StatusBadge>
          }
        />
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
          <MetricTile
            label="Patch Coverage"
            value={`${TERRAIN_SIZE_M} × ${TERRAIN_SIZE_M} m`}
            sublabel="Operational area"
          />
          <MetricTile
            label="Grid Resolution"
            value={`${GRID_DIM} × ${GRID_DIM}`}
            sublabel={`${CELL_SIZE_M} m per cell`}
          />
          <MetricTile
            label="Min Open Space"
            value={`${MIN_OPEN_COMPONENT_CELLS} cells`}
            sublabel="Connected egress zone"
          />
          <MetricTile
            label="Active Threshold"
            value={formatThresholdCm(roverThresholdM)}
            sublabel="Mobility hazard limit"
            accent="blue"
          />
        </div>
      </PanelCard>
    </div>
  );
}
