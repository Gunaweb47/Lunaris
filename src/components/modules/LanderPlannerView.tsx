import {
  ArrowRight,
  Compass,
  Crosshair,
  Grid3x3,
  Navigation,
  ShieldCheck,
  X,
} from 'lucide-react';
import { useState } from 'react';
import {
  BoulderRecord,
  HazardCell,
  ImageAnalysisResult,
  LunarSiteConfig,
  ModuleId,
  OptimalLandingSolution,
  RoverRouteResult,
} from '../../types/lunar';
import {
  LANDER_CLEARANCE_LIMIT_M,
  LANDER_FOOTPRINT_RADIUS_M,
  MAX_FOOTPAD_TILT_DEG,
  MAX_LANDER_SLOPE_DEG,
  formatThresholdCm,
} from '../../engine/landingOptimizer';
import { CameraPresetId, LunarTerrainCanvas } from '../three/LunarTerrainCanvas';
import { MetricTile, PanelCard, SectionHeading, StatusBadge } from '../ui/DesignSystem';

interface LanderPlannerViewProps {
  site: LunarSiteConfig;
  imageAnalysis?: ImageAnalysisResult | null;
  boulders: BoulderRecord[];
  cells: HazardCell[];
  sunElevationDeg: number;
  sunAzimuthDeg: number;
  optimalLanding: OptimalLandingSolution;
  showOptimalZones: boolean;
  onToggleOptimalZones: () => void;
  onSelectLanderPad: (cell: [number, number]) => void;
  landerAnchoredToStart: boolean;
  onSnapStartToLander: () => void;
  primaryRoute: RoverRouteResult | null;
  onNavigate: (module: ModuleId) => void;
}

export function LanderPlannerView({
  site,
  imageAnalysis = null,
  boulders,
  cells,
  sunElevationDeg,
  sunAzimuthDeg,
  optimalLanding,
  showOptimalZones,
  onToggleOptimalZones,
  onSelectLanderPad,
  landerAnchoredToStart,
  onSnapStartToLander,
  primaryRoute,
  onNavigate,
}: LanderPlannerViewProps) {
  const [cameraPreset, setCameraPreset] = useState<CameraPresetId>('lander-focus');
  const [cameraTrigger, setCameraTrigger] = useState(0);
  const [showGrid, setShowGrid] = useState(true);
  const [surfaceShading, setSurfaceShading] = useState<'shaded' | 'natural'>('shaded');
  const [selectedCell, setSelectedCell] = useState<HazardCell | null>(null);

  const lander = optimalLanding.primary;
  const rampDirX = Math.sin((lander.orientationDeg * Math.PI) / 180);
  const rampDirY = -Math.cos((lander.orientationDeg * Math.PI) / 180);

  const activeCell = selectedCell
    ? cells.find((c) => c.cellId === selectedCell.cellId) ?? null
    : null;
  const activeCellPurplePad = activeCell
    ? optimalLanding.optimalZones.find(
        (z) => z.landerCell[0] === activeCell.row && z.landerCell[1] === activeCell.col
      ) ?? null
    : null;

  const clearanceLabel = formatThresholdCm(LANDER_CLEARANCE_LIMIT_M);

  return (
    <div className="max-w-[1440px] mx-auto px-5 sm:px-8 py-7 space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#DCE3EC] pb-5">
        <div className="space-y-1">
          <div className="font-mono-tabular text-[11px] uppercase tracking-[0.14em] text-[#7C3AED] font-medium">
            Touchdown Site Verification
          </div>
          <h1 className="font-display text-2xl sm:text-3xl font-semibold tracking-tight text-[#0B1526]">
            Lander Touchdown Planner
          </h1>
          <p className="text-sm text-[#475569]">
            Every purple pad meets Chandrayaan-3 limits (≤ 25 cm boulder Ø, ≤ 1.2 m crater Ø,
            ≤ 10° slope) with verified rover egress space, prioritizing &lt;5° SAFE pads.
          </p>
        </div>

        <button
          onClick={() => {
            onSnapStartToLander();
            onNavigate('rover-simulator');
          }}
          className="flex items-center gap-2 px-4 py-2 bg-[#7C3AED] hover:bg-[#6D28D9] text-white text-xs font-semibold rounded-md transition-colors cursor-pointer whitespace-nowrap"
        >
          <Navigation className="w-3.5 h-3.5" />
          <span>{landerAnchoredToStart ? 'Launch Rover from Ramp' : 'Snap Rover & Simulate'}</span>
          <ArrowRight className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Main Split: Lander Controls & Dedicated 3D Lander Viewport */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        {/* Left Control Column */}
        <PanelCard tone="purple" className="lg:col-span-4 p-5 flex flex-col justify-between gap-5">
          <div className="space-y-5">
            {/* Egress Heading Compass */}
            <div className="flex items-center gap-4 bg-[#F8FAFC] border border-[#DCE3EC] rounded-md p-4">
              <svg viewBox="0 0 80 80" className="w-16 h-16 shrink-0">
                <circle cx="40" cy="40" r="34" fill="#FFFFFF" stroke="#CBD5E1" strokeWidth="1" />
                <circle
                  cx="40"
                  cy="40"
                  r="24"
                  fill="none"
                  stroke="#C4B5FD"
                  strokeDasharray="2 3"
                  strokeWidth="1"
                />
                <text x="40" y="12" textAnchor="middle" fill="#64748B" fontSize="7" fontFamily="monospace">
                  N
                </text>
                <text x="69" y="42.5" textAnchor="middle" fill="#64748B" fontSize="7" fontFamily="monospace">
                  E
                </text>
                <text x="40" y="74" textAnchor="middle" fill="#64748B" fontSize="7" fontFamily="monospace">
                  S
                </text>
                <text x="11" y="42.5" textAnchor="middle" fill="#64748B" fontSize="7" fontFamily="monospace">
                  W
                </text>
                <polygon
                  points="35,32 45,32 48,35 48,45 45,48 35,48 32,45 32,35"
                  fill="#F5F3FF"
                  stroke="#7C3AED"
                  strokeWidth="1.4"
                />
                <line
                  x1="40"
                  y1="40"
                  x2={40 + rampDirX * 26}
                  y2={40 + rampDirY * 26}
                  stroke="#059669"
                  strokeWidth="2.4"
                  strokeLinecap="round"
                />
                <circle cx={40 + rampDirX * 26} cy={40 + rampDirY * 26} r="3" fill="#0284C7" />
              </svg>
              <div className="space-y-1 min-w-0">
                <div className="text-[11px] font-medium text-[#64748B]">Active Pad &amp; Ramp</div>
                <div className="font-mono-tabular text-lg font-semibold text-[#6D28D9]">
                  {lander.compassLabel}
                </div>
                <div className="font-mono-tabular text-[11px] text-[#475569]">
                  Pad [{lander.landerCell[0]}, {lander.landerCell[1]}] → Exit [{lander.egressCell[0]},{' '}
                  {lander.egressCell[1]}]
                </div>
              </div>
            </div>

            {/* Chandrayaan-3 Safety Metrics */}
            <div className="grid grid-cols-2 gap-2.5">
              <MetricTile
                label="Purple Optimal"
                value={`${optimalLanding.optimalZones.length} / ${optimalLanding.exclusionStats.totalInteriorCells}`}
                sublabel={`${clearanceLabel} safe zone`}
                accent="purple"
                className="bg-[#F5F3FF] border-[#DDD6FE]"
              />
              <MetricTile
                label="Rock / Crater"
                value={`${lander.nearestBoulderM.toFixed(1)}/${lander.nearestCraterM.toFixed(1)}m`}
                sublabel={`Excl: ${optimalLanding.exclusionStats.excludedByBoulder} rock · ${optimalLanding.exclusionStats.excludedByCrater} crat`}
                accent="safe"
              />
              <MetricTile
                label="Slope / Leg Tilt"
                value={`${lander.slopeDeg.toFixed(1)}°`}
                sublabel={`Tilt ${lander.footpadTiltDeg.toFixed(1)}°`}
                accent="blue"
              />
              <MetricTile
                label="Runway Space"
                value={`${lander.reachableAreaPct}%`}
                sublabel={
                  lander.pathToGoalReachable
                    ? `Goal OK (${lander.runwayClearCells}-cell ramp)`
                    : `Open (${lander.runwayClearCells}-cell ramp)`
                }
                accent={lander.pathToGoalReachable ? 'safe' : 'amber'}
              />
            </div>

            {/* Active Pad Rationale */}
            <p className="text-xs text-[#475569] leading-relaxed bg-[#F8FAFC] border border-[#DCE3EC] rounded-md p-3">
              {lander.rationale}
            </p>

            {/* Backup Purple Pads */}
            <div className="space-y-2 pt-3 border-t border-[#E2E8F0]">
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-[#6D28D9]">Switch Purple Landing Pad</span>
                <span className="text-[11px] text-[#64748B]">Click pad or 3D cell</span>
              </div>
              {optimalLanding.alternatives.length > 0 ? (
                <div className="space-y-1.5">
                  {optimalLanding.alternatives.map((alt, idx) => (
                    <button
                      key={`lander-alt-${alt.landerCell[0]}-${alt.landerCell[1]}`}
                      onClick={() => {
                        onSelectLanderPad(alt.landerCell);
                        setCameraPreset('lander-focus');
                        setCameraTrigger((n) => n + 1);
                      }}
                      className="w-full flex items-center justify-between px-3 py-2 bg-[#F8FAFC] hover:bg-[#F5F3FF] border border-[#DCE3EC] hover:border-[#C4B5FD] rounded-md text-xs font-mono-tabular text-[#334155] hover:text-[#6D28D9] cursor-pointer transition-colors"
                    >
                      <span>
                        #{idx + 2} [{alt.landerCell[0]},{alt.landerCell[1]}] · {alt.compassLabel}
                      </span>
                      <span className="font-semibold">{alt.slopeDeg.toFixed(1)}° slope</span>
                    </button>
                  ))}
                </div>
              ) : (
                <div className="text-xs text-[#64748B] bg-[#F8FAFC] border border-[#DCE3EC] rounded-md px-3 py-2.5">
                  No spatially distinct secondary pad met the {clearanceLabel} gate.
                </div>
              )}
            </div>
          </div>

          <div className="pt-3 border-t border-[#E2E8F0] flex items-center justify-between text-[11px] text-[#64748B]">
            <span>Active site: {site.shortName}</span>
            <button
              onClick={() => onNavigate('mission-control')}
              className="text-[#0284C7] hover:text-[#0369A1] font-medium cursor-pointer"
            >
              Change Moon image →
            </button>
          </div>
        </PanelCard>

        {/* Right 3D Lander Terrain Viewport */}
        <PanelCard tone="dark" className="lg:col-span-8 flex flex-col min-h-[560px] overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 border-b border-[#1E2B3E] bg-[#0F172A]">
            <div className="flex items-center gap-2 text-xs text-slate-200 font-medium whitespace-nowrap">
              <Compass className="w-3.5 h-3.5 text-purple-300" />
              <span>3D Touchdown Envelope</span>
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
                onClick={() => setSurfaceShading((m) => (m === 'shaded' ? 'natural' : 'shaded'))}
                className={`px-2 py-1 text-[11px] rounded border cursor-pointer whitespace-nowrap ${
                  surfaceShading === 'shaded'
                    ? 'bg-emerald-500/15 border-emerald-400/50 text-emerald-200'
                    : 'bg-[#132238] border-[#263549] text-slate-300 hover:text-white'
                }`}
              >
                {surfaceShading === 'shaded' ? 'Shaded' : 'Original'}
              </button>
              <button
                onClick={() => setShowGrid((g) => !g)}
                className={`flex items-center gap-1 px-2 py-1 text-[11px] rounded border cursor-pointer whitespace-nowrap ${
                  showGrid
                    ? 'bg-sky-500/20 border-sky-400/60 text-sky-200'
                    : 'bg-[#132238] border-[#263549] text-slate-300 hover:text-white'
                }`}
              >
                <Grid3x3 className="w-3 h-3" />
                <span>Grid</span>
              </button>
              <button
                onClick={() => {
                  setCameraPreset('orbital');
                  setCameraTrigger((n) => n + 1);
                }}
                className="px-2 py-1 text-[11px] rounded bg-[#132238] border border-[#263549] text-slate-200 hover:text-white cursor-pointer whitespace-nowrap"
              >
                Top-Down
              </button>
              <button
                onClick={() => {
                  setCameraPreset('lander-focus');
                  setCameraTrigger((n) => n + 1);
                }}
                className="flex items-center gap-1 px-2.5 py-1 text-[11px] rounded bg-purple-600/25 border border-purple-400/60 text-purple-100 hover:bg-purple-600/35 cursor-pointer whitespace-nowrap"
              >
                <Crosshair className="w-3 h-3" />
                <span>Focus Lander</span>
              </button>
            </div>
          </div>

          <div className="flex-1 relative min-h-[490px]">
            <LunarTerrainCanvas
              site={site}
              imageAnalysis={imageAnalysis}
              boulders={boulders}
              cells={cells}
              visMode={surfaceShading === 'shaded' ? 'hazard-classification' : 'natural'}
              sunElevationDeg={sunElevationDeg}
              sunAzimuthDeg={sunAzimuthDeg}
              showGridOverlay={showGrid}
              selectedBoulderId={null}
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
              onSelectBoulder={() => {}}
              onSelectCell={setSelectedCell}
              heightClassName="w-full h-full min-h-[490px]"
            />

            {/* Clickable Cell / Purple Pad Inspector */}
            {activeCell && (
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
                      {activeCellPurplePad ? 'Purple Optimal Pad' : 'Grid Cell'}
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
                        <span className="text-slate-100">{activeCellPurplePad.compassLabel}</span>
                      </div>
                    </div>
                    <button
                      onClick={() => {
                        onSelectLanderPad([activeCell.row, activeCell.col]);
                        setCameraPreset('lander-focus');
                        setCameraTrigger((n) => n + 1);
                      }}
                      className="w-full py-1.5 bg-purple-600 hover:bg-purple-500 text-white font-semibold text-[11px] rounded cursor-pointer transition-colors"
                    >
                      Place Lander Here
                    </button>
                  </>
                ) : (
                  <p className="text-[11px] text-slate-300 leading-snug">{activeCell.rationale}</p>
                )}
              </div>
            )}

            <div className="pointer-events-none absolute bottom-3 left-3 bg-[#0B1526]/92 border border-[#263549] rounded px-3 py-1.5 text-[11px] text-slate-200">
              Click any purple zone to relocate the lander · Chandrayaan-3: ≤25 cm boulder Ø, ≤1.2 m crater Ø, ≤10° slope
            </div>
          </div>
        </PanelCard>
      </div>

      {/* Lander Envelope Constraints Card */}
      <PanelCard className="p-5 space-y-4">
        <SectionHeading
          eyebrow="Chandrayaan-3 Safety Envelope"
          title="Lander Envelope Constraints"
          description="Safe: <20 cm boulder Ø, <0.6 m crater Ø, <5° slope · Warning: 20–25 cm, 0.6–1.2 m, 5°–10° · Dangerous: above."
          action={
            <StatusBadge tone="optimal">
              <ShieldCheck className="w-3 h-3 mr-1" />
              Active {clearanceLabel} Safe Gate
            </StatusBadge>
          }
        />
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
          <MetricTile
            label="Boulder Ø Safe / Warn"
            value="<20 / ≤25 cm"
            sublabel=">25 cm Dangerous"
            accent="purple"
          />
          <MetricTile
            label="Crater Ø Safe / Warn"
            value="<0.6 / ≤1.2 m"
            sublabel=">1.2 m Dangerous"
          />
          <MetricTile
            label="Slope Safe / Warn"
            value={`<5° / ≤${MAX_LANDER_SLOPE_DEG}°`}
            sublabel={`>${MAX_LANDER_SLOPE_DEG}° Dangerous`}
          />
          <MetricTile
            label="Footpad / Tilt"
            value={`${LANDER_FOOTPRINT_RADIUS_M.toFixed(2)} m · ${MAX_FOOTPAD_TILT_DEG}°`}
            sublabel="Max differential tilt"
          />
        </div>
      </PanelCard>
    </div>
  );
}
