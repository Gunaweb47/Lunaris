import { Check, Download, Loader2, X } from 'lucide-react';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { HomeScreen } from './components/home/HomeScreen';
import { LanderPlannerView } from './components/modules/LanderPlannerView';
import {
  MissionControlView,
  type UploadedStripItem,
} from './components/modules/MissionControlView';
import { RoverSimulatorView } from './components/modules/RoverSimulatorView';
import { downloadStandaloneHtml } from './engine/downloadStandalone';
import {
  CHANDRAYAAN_3_CRITERIA,
  evaluateHazardField,
  getSourceSpecs,
} from './engine/hazardEngine';
import {
  SUPPLIED_LUNAR_SAMPLES,
  analyzeLunarOrbitalImage,
} from './engine/imageAnalyzer';
import {
  LANDER_CLEARANCE_LIMIT_M,
  computeOptimalLandingSite,
  formatThresholdCm,
} from './engine/landingOptimizer';
import {
  exportActiveModelToTfjs,
  fineTuneModelOnImages,
  getActiveModelArtifact,
  importCustomTfjsModel,
  resetModelToPretrained,
} from './engine/ml/lunarMlEngine';
import type {
  DetectorMode,
  MlModelKind,
  TrainedModelArtifact,
  TrainingEpochMetric,
} from './engine/ml/lunarMlTypes';
import { LUNAR_SITES, generateSiteBoulders } from './engine/lunarTerrain';
import { generateRoverRoutes } from './engine/pathfinding';
import {
  SUPPORTED_IMAGE_RE,
  ZIP_FILE_RE,
  extractImagesFromZip,
} from './engine/zipDataset';
import {
  AnalyticalEvent,
  ImageAnalysisResult,
  ImagerySourceId,
  LunarSiteConfig,
  ModuleId,
  RouteProfileMode,
} from './types/lunar';

const NAV_ITEMS: { id: ModuleId; label: string }[] = [
  { id: 'home', label: 'Home' },
  { id: 'mission-control', label: 'Mission Control' },
];

function nowTimestamp(): string {
  const d = new Date();
  return d.toTimeString().slice(0, 8);
}

function getInitialModule(): ModuleId {
  if (typeof window === 'undefined') return 'home';
  const params = new URLSearchParams(window.location.search);
  if (params.get('autostart') === '1') return 'mission-control';
  if (params.get('view') === 'lander') return 'lander';
  if (params.get('view') === 'rover') return 'rover-simulator';
  return 'home';
}

export default function App() {
  const [activeModule, setActiveModule] = useState<ModuleId>(getInitialModule);
  const [siteId, setSiteId] = useState<LunarSiteConfig['id']>('chandrayaan-3');
  const [imagerySource, setImagerySource] = useState<ImagerySourceId>('SUPPLIED');
  const [roverThresholdM, setRoverThresholdM] = useState<number>(LANDER_CLEARANCE_LIMIT_M);
  const [sunElevationDeg, setSunElevationDeg] = useState<number>(22);
  const [sunAzimuthDeg, setSunAzimuthDeg] = useState<number>(270);
  const [suppliedGsdM] = useState<number>(0.25);
  const [suppliedSampleId, setSuppliedSampleId] = useState<string>(SUPPLIED_LUNAR_SAMPLES[0].id);
  const [uploadedStrips, setUploadedStrips] = useState<UploadedStripItem[]>([]);
  const [activeUploadedStripId, setActiveUploadedStripId] = useState<string | null>(null);
  const [imageAnalysis, setImageAnalysis] = useState<ImageAnalysisResult | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [isExtractingZip, setIsExtractingZip] = useState<boolean>(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [showOptimalZones, setShowOptimalZones] = useState<boolean>(true);
  const [customLanderCell, setCustomLanderCell] = useState<[number, number] | null>(null);
  const [detectorMode, setDetectorMode] = useState<DetectorMode>('hybrid-cnn');
  const [mlModelVersion, setMlModelVersion] = useState<number>(0);
  const [isTrainingMl, setIsTrainingMl] = useState<boolean>(false);
  const [mlTrainProgress, setMlTrainProgress] = useState<{
    current: number;
    total: number;
    lastMetric: TrainingEpochMetric | null;
  }>({ current: 0, total: 0, lastMetric: null });
  const [mlTrainError, setMlTrainError] = useState<string | null>(null);

  const [startCell, setStartCell] = useState<[number, number]>(
    LUNAR_SITES['chandrayaan-3'].defaultStartCell
  );
  const [landerAnchoredToStart, setLanderAnchoredToStart] = useState<boolean>(true);
  const [goalCell, setGoalCell] = useState<[number, number]>(
    LUNAR_SITES['chandrayaan-3'].defaultGoalCell
  );
  const [routeProfile, setRouteProfile] = useState<RouteProfileMode>('safety-first');
  const [roverProgress, setRoverProgress] = useState<number>(0);
  const [roverPlaying, setRoverPlaying] = useState<boolean>(false);
  const [roverSpeed, setRoverSpeed] = useState<number>(1);

  const [downloadState, setDownloadState] = useState<'idle' | 'loading' | 'done' | 'error'>('idle');
  const [downloadError, setDownloadError] = useState<string | null>(null);

  const uploadedUrlsRef = useRef<Set<string>>(new Set());
  const downloadResetTimerRef = useRef<number | null>(null);

  // Clean up object URLs and download feedback timers on unmount
  useEffect(() => {
    const urls = uploadedUrlsRef.current;
    return () => {
      urls.forEach((u) => URL.revokeObjectURL(u));
      urls.clear();
      if (downloadResetTimerRef.current !== null) {
        window.clearTimeout(downloadResetTimerRef.current);
      }
    };
  }, []);

  // Expose active app view state on body for automated verification
  useEffect(() => {
    document.body.dataset.view = activeModule;
  }, [activeModule]);

  const [events, setEvents] = useState<AnalyticalEvent[]>([
    {
      id: 'ev-init-1',
      timestamp: '00:00:01',
      module: 'Terrain Analysis',
      message:
        'Ingested supplied lunar orbital image (image_978ea049.png) for photometric DEM relief & cast-shadow extraction.',
      severity: 'info',
    },
    {
      id: 'ev-init-2',
      timestamp: '00:00:02',
      module: 'Chandrayaan-3 Rules',
      message:
        'Safe: boulder Ø < 20 cm, crater Ø < 0.6 m, slope < 5° · Warning: 20–25 cm, 0.6–1.2 m, 5°–10° · Dangerous: above.',
      severity: 'info',
    },
  ]);

  const logEvent = useCallback(
    (module: string, message: string, severity: AnalyticalEvent['severity'] = 'info') => {
      setEvents((prev) => [
        {
          id: `ev-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          timestamp: nowTimestamp(),
          module,
          message,
          severity,
        },
        ...prev.slice(0, 24),
      ]);
    },
    []
  );

  const site = LUNAR_SITES[siteId];
  const sourceSpecs = getSourceSpecs(imagerySource);
  const isImageDriven = imagerySource === 'SUPPLIED' || imagerySource === 'CUSTOM';

  const activeSuppliedSample = useMemo(
    () =>
      SUPPLIED_LUNAR_SAMPLES.find((s) => s.id === suppliedSampleId) ?? SUPPLIED_LUNAR_SAMPLES[0],
    [suppliedSampleId]
  );

  const activeUploadedStrip = useMemo(
    () => uploadedStrips.find((u) => u.id === activeUploadedStripId) ?? null,
    [uploadedStrips, activeUploadedStripId]
  );

  // Debounced image analysis with full error reporting and cancellation
  useEffect(() => {
    if (!isImageDriven) {
      setIsAnalyzing(false);
      setAnalysisError(null);
      return;
    }
    const targetUrl =
      imagerySource === 'CUSTOM' && activeUploadedStrip
        ? activeUploadedStrip.url
        : activeSuppliedSample.url;
    const targetLabel =
      imagerySource === 'CUSTOM' && activeUploadedStrip
        ? activeUploadedStrip.fileName
        : activeSuppliedSample.fileLabel;

    let cancelled = false;
    setIsAnalyzing(true);
    setAnalysisError(null);

    const timer = window.setTimeout(() => {
      analyzeLunarOrbitalImage(
        targetUrl,
        targetLabel,
        site,
        suppliedGsdM,
        sunElevationDeg,
        roverThresholdM,
        detectorMode
      )
        .then((res) => {
          if (cancelled) return;
          setImageAnalysis(res);
          setIsAnalyzing(false);
          setAnalysisError(null);
          setSunAzimuthDeg(res.estimatedSunAzimuthDeg);
          if (imagerySource === 'CUSTOM' && activeUploadedStrip) {
            setUploadedStrips((prev) =>
              prev.map((item) =>
                item.id === activeUploadedStrip.id
                  ? {
                      ...item,
                      dimensions: `${res.width}×${res.height}`,
                      boulderCount: res.boulders.length,
                      craterCount: res.craters.length,
                    }
                  : item
              )
            );
          }
          logEvent(
            'Terrain Analysis',
            `Analyzed ${targetLabel} (${res.width}×${res.height} px) at ${formatThresholdCm(
              roverThresholdM
            )} threshold: ${res.boulders.length} boulders, ${res.craters.length} craters.`,
            'info'
          );
        })
        .catch((err) => {
          if (cancelled) return;
          const msg =
            err instanceof Error
              ? err.message
              : `Could not analyze orbital image "${targetLabel}".`;
          setIsAnalyzing(false);
          setAnalysisError(msg);
          logEvent('Upload Error', msg, 'warning');
        });
    }, 80);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [
    isImageDriven,
    imagerySource,
    activeSuppliedSample,
    activeUploadedStrip,
    site,
    suppliedGsdM,
    sunElevationDeg,
    roverThresholdM,
    detectorMode,
    mlModelVersion,
    logEvent,
  ]);

  const activeMlKind: MlModelKind = detectorMode === 'hybrid-mlp' ? 'mlp' : 'cnn';
  const activeMlArtifact: TrainedModelArtifact = useMemo(
    () => getActiveModelArtifact(activeMlKind),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [activeMlKind, mlModelVersion]
  );

  const handleFineTuneMl = useCallback(
    async (kind: MlModelKind) => {
      setIsTrainingMl(true);
      setMlTrainError(null);
      setMlTrainProgress({ current: 0, total: 8, lastMetric: null });
      try {
        const sources =
          imagerySource === 'CUSTOM' && uploadedStrips.length > 0
            ? uploadedStrips.map((s) => ({ url: s.url, label: s.fileName }))
            : SUPPLIED_LUNAR_SAMPLES.map((s) => ({ url: s.url, label: s.fileLabel }));
        const artifact = await fineTuneModelOnImages({
          kind,
          imageUrls: sources,
          epochs: 8,
          fineTuneFromCurrent: true,
          onEpoch: (metric, total) => {
            setMlTrainProgress({ current: metric.epoch, total, lastMetric: metric });
          },
        });
        setMlModelVersion((v) => v + 1);
        logEvent(
          'ML Training',
          `Fine-tuned ${artifact.displayName}: val_acc ${(artifact.finalValAcc * 100).toFixed(
            1
          )}%, val_loss ${artifact.finalValLoss.toFixed(4)} (${artifact.trainSamples} train / ${
            artifact.valSamples
          } val patches).`,
          'info'
        );
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Model fine-tuning failed.';
        setMlTrainError(msg);
        logEvent('ML Training Error', msg, 'warning');
      } finally {
        setIsTrainingMl(false);
      }
    },
    [imagerySource, uploadedStrips, logEvent]
  );

  const handleResetMlModel = useCallback(
    (kind: MlModelKind) => {
      const artifact = resetModelToPretrained(kind);
      setMlTrainError(null);
      setMlModelVersion((v) => v + 1);
      logEvent(
        'ML Model',
        `Reset ${kind.toUpperCase()} weights to bundled pretrained artifact (${(
          artifact.finalValAcc * 100
        ).toFixed(1)}% val acc).`,
        'info'
      );
    },
    [logEvent]
  );

  const handleExportMlModel = useCallback(
    async (kind: MlModelKind) => {
      try {
        await exportActiveModelToTfjs(kind);
        logEvent('ML Export', `Exported TensorFlow.js ${kind.toUpperCase()} model files.`, 'info');
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Model export failed.';
        setMlTrainError(msg);
      }
    },
    [logEvent]
  );

  const handleImportMlModel = useCallback(
    async (kind: MlModelKind, files: FileList) => {
      setMlTrainError(null);
      try {
        const artifact = await importCustomTfjsModel(kind, files);
        setMlModelVersion((v) => v + 1);
        logEvent(
          'ML Import',
          `Loaded external TF.js model "${artifact.modelId}" (${artifact.paramCount.toLocaleString()} params).`,
          'info'
        );
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Model import failed.';
        setMlTrainError(msg);
        logEvent('ML Import Error', msg, 'warning');
      }
    },
    [logEvent]
  );

  const activeImageAnalysis = isImageDriven ? imageAnalysis : null;

  const rawBoulders = useMemo(() => {
    if (isImageDriven && activeImageAnalysis) {
      return activeImageAnalysis.boulders;
    }
    return generateSiteBoulders(siteId, sunElevationDeg, sourceSpecs.detectionLimitM);
  }, [isImageDriven, activeImageAnalysis, siteId, sunElevationDeg, sourceSpecs.detectionLimitM]);

  const hazardEvaluation = useMemo(
    () =>
      evaluateHazardField(
        siteId,
        rawBoulders,
        roverThresholdM,
        imagerySource,
        sunElevationDeg,
        activeImageAnalysis
      ),
    [siteId, rawBoulders, roverThresholdM, imagerySource, sunElevationDeg, activeImageAnalysis]
  );

  // Purple optimum landing zones enforce Chandrayaan-3 limits (≤25 cm boulder Ø, ≤1.2 m crater Ø, ≤10° slope)
  const computedOptimalLanding = useMemo(
    () =>
      computeOptimalLandingSite(
        siteId,
        hazardEvaluation.cells,
        hazardEvaluation.annotatedBoulders,
        goalCell,
        activeImageAnalysis,
        CHANDRAYAAN_3_CRITERIA.boulderSafeMaxM
      ),
    [
      siteId,
      hazardEvaluation.cells,
      hazardEvaluation.annotatedBoulders,
      goalCell,
      activeImageAnalysis,
    ]
  );

  // Allow user to relocate the lander onto any other qualifying purple optimal pad
  const optimalLanding = useMemo(() => {
    if (!customLanderCell) return computedOptimalLanding;
    const match = computedOptimalLanding.optimalZones.find(
      (z) =>
        z.landerCell[0] === customLanderCell[0] &&
        z.landerCell[1] === customLanderCell[1]
    );
    if (!match) return computedOptimalLanding;
    return {
      ...computedOptimalLanding,
      primary: match,
    };
  }, [computedOptimalLanding, customLanderCell]);

  const effectiveStartCell = landerAnchoredToStart
    ? optimalLanding.primary.egressCell
    : startCell;

  const { primary: primaryRoute, alternative: alternativeRoute } = useMemo(() => {
    return generateRoverRoutes(
      siteId,
      hazardEvaluation.cells,
      effectiveStartCell,
      goalCell,
      routeProfile,
      activeImageAnalysis
    );
  }, [
    siteId,
    hazardEvaluation.cells,
    effectiveStartCell,
    goalCell,
    routeProfile,
    activeImageAnalysis,
  ]);

  const handleSelectSite = useCallback(
    (nextSiteId: LunarSiteConfig['id']) => {
      const nextSite = LUNAR_SITES[nextSiteId];
      setSiteId(nextSiteId);
      setSunElevationDeg(nextSite.defaultSunElevationDeg);
      setSunAzimuthDeg(nextSite.defaultSunAzimuthDeg);
      setStartCell(nextSite.defaultStartCell);
      setCustomLanderCell(null);
      setLanderAnchoredToStart(true);
      setGoalCell(nextSite.defaultGoalCell);
      setRoverPlaying(false);
      setRoverProgress(0);
      logEvent('Mission Control', `Switched active region to ${nextSite.name}.`, 'info');
    },
    [logEvent]
  );

  const handleSelectLanderPad = useCallback(
    (cell: [number, number]) => {
      const match = computedOptimalLanding.optimalZones.find(
        (z) => z.landerCell[0] === cell[0] && z.landerCell[1] === cell[1]
      );
      if (!match) return;
      setCustomLanderCell(cell);
      setLanderAnchoredToStart(true);
      setStartCell(match.egressCell);
      setRoverPlaying(false);
      setRoverProgress(0);
      logEvent(
        'Lander Zones',
        `Placed lander on purple optimal pad [${cell[0]}, ${cell[1]}] with ${match.compassLabel} egress ramp.`,
        'info'
      );
    },
    [computedOptimalLanding.optimalZones, logEvent]
  );

  const handleSnapStartToLander = useCallback(() => {
    setLanderAnchoredToStart(true);
    setStartCell(optimalLanding.primary.egressCell);
    setRoverPlaying(false);
    setRoverProgress(0);
    logEvent(
      'Lander Egress',
      `Anchored rover start to purple pad [${optimalLanding.primary.landerCell[0]}, ${optimalLanding.primary.landerCell[1]}] egress ramp (${optimalLanding.primary.compassLabel}).`,
      'info'
    );
  }, [optimalLanding, logEvent]);

  const handleChangeImagerySource = useCallback(
    (src: ImagerySourceId) => {
      setCustomLanderCell(null);
      setImagerySource(src);
      logEvent('Terrain Analysis', `Calibrated pixel detection limit to ${src} sensor profile.`, 'info');
    },
    [logEvent]
  );

  const handleSelectSuppliedSample = useCallback((sampleId: string) => {
    setCustomLanderCell(null);
    setSuppliedSampleId(sampleId);
    setImagerySource('SUPPLIED');
  }, []);

  const handleUploadImages = useCallback(
    async (files: FileList) => {
      const fileArray = Array.from(files);
      const added: UploadedStripItem[] = [];
      const rejected: string[] = [];
      const hasZip = fileArray.some(
        (f) => f.type === 'application/zip' || f.type === 'application/x-zip-compressed' || ZIP_FILE_RE.test(f.name)
      );

      if (hasZip) setIsExtractingZip(true);

      try {
        for (let i = 0; i < fileArray.length; i++) {
          const f = fileArray[i];
          const isZip =
            f.type === 'application/zip' ||
            f.type === 'application/x-zip-compressed' ||
            ZIP_FILE_RE.test(f.name);

          if (isZip) {
            try {
              const extracted = await extractImagesFromZip(f);
              if (extracted.files.length === 0) {
                rejected.push(`${f.name} (no supported images inside ZIP)`);
                continue;
              }
              extracted.files.forEach((imgFile, idx) => {
                const url = URL.createObjectURL(imgFile);
                uploadedUrlsRef.current.add(url);
                added.push({
                  id: `up-${Date.now()}-${i}-${idx}-${Math.random().toString(36).slice(2, 5)}`,
                  url,
                  fileName: imgFile.name,
                  sourceZip: extracted.zipName,
                  sizeLabel:
                    imgFile.size > 1024 * 1024
                      ? `${(imgFile.size / (1024 * 1024)).toFixed(1)} MB`
                      : `${Math.max(1, Math.round(imgFile.size / 1024))} KB`,
                });
              });
              if (extracted.skippedCount > 0) {
                rejected.push(`${extracted.skippedCount} non-image file(s) in ${extracted.zipName}`);
              }
            } catch {
              rejected.push(`${f.name} (could not open ZIP archive)`);
            }
            continue;
          }

          const looksValid = f.type.startsWith('image/') || SUPPORTED_IMAGE_RE.test(f.name);
          if (!looksValid) {
            rejected.push(`${f.name} (unsupported file type)`);
            continue;
          }
          if (f.size === 0) {
            rejected.push(`${f.name} (empty file)`);
            continue;
          }
          const url = URL.createObjectURL(f);
          uploadedUrlsRef.current.add(url);
          added.push({
            id: `up-${Date.now()}-${i}-${Math.random().toString(36).slice(2, 5)}`,
            url,
            fileName: f.name,
            sizeLabel:
              f.size > 1024 * 1024
                ? `${(f.size / (1024 * 1024)).toFixed(1)} MB`
                : `${Math.max(1, Math.round(f.size / 1024))} KB`,
          });
        }
      } finally {
        if (hasZip) setIsExtractingZip(false);
      }

      if (rejected.length > 0) {
        const errMsg = `Skipped ${rejected.join(', ')}. Upload PNG, JPG, WEBP, BMP, GeoTIFF, or a .zip folder of Moon images.`;
        setAnalysisError(errMsg);
        logEvent('Upload Error', errMsg, 'warning');
      }

      if (added.length > 0) {
        setCustomLanderCell(null);
        setUploadedStrips((prev) => [...added, ...prev]);
        setActiveUploadedStripId(added[0].id);
        setImagerySource('CUSTOM');
        logEvent(
          'Dataset Upload',
          `Added ${added.length} lunar image(s)${hasZip ? ' (extracted from ZIP)' : ''}; analyzing ${added[0].fileName}.`,
          'info'
        );
      }
    },
    [logEvent]
  );

  const handleRemoveUploadedStrip = useCallback(
    (id: string) => {
      const target = uploadedStrips.find((u) => u.id === id);
      if (target) {
        URL.revokeObjectURL(target.url);
        uploadedUrlsRef.current.delete(target.url);
      }
      const next = uploadedStrips.filter((u) => u.id !== id);
      setUploadedStrips(next);
      if (activeUploadedStripId === id) {
        if (next.length > 0) {
          setActiveUploadedStripId(next[0].id);
        } else {
          setActiveUploadedStripId(null);
          setImagerySource('SUPPLIED');
        }
      }
      logEvent('Dataset Upload', 'Removed image from local dataset queue.', 'info');
    },
    [uploadedStrips, activeUploadedStripId, logEvent]
  );

  const handleSelectUploadedStrip = useCallback((id: string) => {
    setCustomLanderCell(null);
    setActiveUploadedStripId(id);
    setImagerySource('CUSTOM');
  }, []);

  const handleChangeThreshold = useCallback((val: number) => {
    setRoverThresholdM(val);
  }, []);

  const handleDownloadHtml = useCallback(async () => {
    if (downloadState === 'loading') return;
    if (downloadResetTimerRef.current !== null) {
      window.clearTimeout(downloadResetTimerRef.current);
      downloadResetTimerRef.current = null;
    }
    setDownloadError(null);
    setDownloadState('loading');
    try {
      await downloadStandaloneHtml('LUNARIS.html');
      setDownloadState('done');
      downloadResetTimerRef.current = window.setTimeout(() => {
        setDownloadState('idle');
        downloadResetTimerRef.current = null;
      }, 2500);
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : 'Could not download standalone LUNARIS.html.';
      setDownloadError(msg);
      setDownloadState('error');
    }
  }, [downloadState]);

  if (activeModule === 'home') {
    return (
      <HomeScreen
        onNavigate={setActiveModule}
        optimalZoneCount={optimalLanding.optimalZones.length}
        boulderCount={hazardEvaluation.annotatedBoulders.length}
        craterCount={activeImageAnalysis?.craters.length ?? site.craters.length}
        onDownloadHtml={handleDownloadHtml}
        downloadState={downloadState}
        downloadError={downloadError}
        onDismissDownloadError={() => {
          setDownloadError(null);
          if (downloadState === 'error') setDownloadState('idle');
        }}
      />
    );
  }

  return (
    <div className="min-h-screen flex flex-col bg-[#F6F8FB] text-[#0B1526]">
      {/* Clean Light-First Aerospace Top Navigation Bar */}
      <header className="h-14 border-b border-[#DCE3EC] bg-white px-5 sm:px-8 flex items-center justify-between gap-6 shrink-0 sticky top-0 z-30">
        <button
          onClick={() => setActiveModule('home')}
          className="font-display text-base font-bold tracking-[0.12em] text-[#0B1526] whitespace-nowrap shrink-0 cursor-pointer hover:text-[#0284C7] transition-colors"
        >
          LUNARIS
        </button>

        <nav className="hidden md:flex items-center gap-7 h-full">
          {NAV_ITEMS.map((item) => {
            const active = activeModule === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveModule(item.id)}
                className={`h-full flex items-center text-[13px] font-medium border-b-2 transition-colors whitespace-nowrap shrink-0 cursor-pointer px-1 ${
                  active
                    ? 'border-[#0284C7] text-[#0B1526]'
                    : 'border-transparent text-[#64748B] hover:text-[#0B1526]'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="shrink-0 flex items-center gap-2.5">
          {!__LUNARIS_STANDALONE__ && (
            <button
              type="button"
              onClick={handleDownloadHtml}
              disabled={downloadState === 'loading'}
              className={`inline-flex items-center gap-1.5 px-3 py-1 rounded border text-[11px] font-semibold transition-colors whitespace-nowrap cursor-pointer disabled:opacity-70 disabled:cursor-wait ${
                downloadState === 'done'
                  ? 'border-[#86EFAC] bg-[#F0FDF4] text-[#15803D]'
                  : downloadState === 'error'
                  ? 'border-[#FCA5A5] bg-[#FEF2F2] text-[#B91C1C]'
                  : 'border-[#CBD5E1] bg-white hover:bg-[#F8FAFC] hover:border-[#0284C7] text-[#0B1526]'
              }`}
              title="Download standalone single-file LUNARIS.html"
            >
              {downloadState === 'loading' ? (
                <>
                  <Loader2 className="w-3.5 h-3.5 text-[#0284C7] animate-spin" />
                  <span>Preparing…</span>
                </>
              ) : downloadState === 'done' ? (
                <>
                  <Check className="w-3.5 h-3.5 text-[#15803D]" />
                  <span>Saved</span>
                </>
              ) : (
                <>
                  <Download className="w-3.5 h-3.5 text-[#0284C7]" />
                  <span>Download HTML</span>
                </>
              )}
            </button>
          )}
          <div className="hidden sm:block font-mono-tabular text-[11px] font-medium text-[#6D28D9] border border-[#DDD6FE] bg-[#F5F3FF] px-3 py-1 rounded whitespace-nowrap">
            {optimalLanding.optimalZones.length} Purple Pads · Chandrayaan-3 Rules
          </div>
        </div>
      </header>

      {/* Mobile Nav Strip */}
      <nav className="flex md:hidden items-center gap-5 px-5 py-2.5 border-b border-[#DCE3EC] bg-white overflow-x-auto">
        {NAV_ITEMS.map((item) => (
          <button
            key={item.id}
            onClick={() => setActiveModule(item.id)}
            className={`text-xs font-medium whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
              activeModule === item.id ? 'text-[#0284C7]' : 'text-[#64748B]'
            }`}
          >
            {item.label}
          </button>
        ))}
      </nav>

      {downloadError && (
        <div
          role="alert"
          className="border-b border-[#FECACA] bg-[#FEF2F2] px-5 sm:px-8 py-2 text-xs text-[#991B1B]"
        >
          <div className="max-w-[1440px] mx-auto flex items-center justify-between gap-3">
            <span>{downloadError}</span>
            <button
              type="button"
              onClick={() => {
                setDownloadError(null);
                if (downloadState === 'error') setDownloadState('idle');
              }}
              className="p-0.5 rounded hover:bg-[#FEE2E2] text-[#991B1B] cursor-pointer"
              aria-label="Dismiss download error"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      )}

      {/* Active Functional Module */}
      <main key={activeModule} className="flex-1 animate-lunaris-enter">
        {activeModule === 'mission-control' && (
          <MissionControlView
            site={site}
            imageAnalysis={activeImageAnalysis}
            isAnalyzing={isAnalyzing}
            isExtractingZip={isExtractingZip}
            analysisError={analysisError}
            onDismissError={() => setAnalysisError(null)}
            onSelectSite={handleSelectSite}
            imagerySource={imagerySource}
            onChangeImagerySource={handleChangeImagerySource}
            suppliedSampleId={suppliedSampleId}
            onSelectSuppliedSample={handleSelectSuppliedSample}
            uploadedStrips={uploadedStrips}
            activeUploadedStripId={activeUploadedStripId}
            onSelectUploadedStrip={handleSelectUploadedStrip}
            onRemoveUploadedStrip={handleRemoveUploadedStrip}
            onUploadImages={handleUploadImages}
            roverThresholdM={roverThresholdM}
            onChangeRoverThreshold={handleChangeThreshold}
            sunElevationDeg={sunElevationDeg}
            onChangeSunElevation={setSunElevationDeg}
            sunAzimuthDeg={sunAzimuthDeg}
            boulders={hazardEvaluation.annotatedBoulders}
            cells={hazardEvaluation.cells}
            stats={hazardEvaluation.stats}
            optimalLanding={optimalLanding}
            showOptimalZones={showOptimalZones}
            onToggleOptimalZones={() => setShowOptimalZones((v) => !v)}
            onSelectLanderPad={handleSelectLanderPad}
            primaryRoute={primaryRoute}
            events={events}
            onNavigate={setActiveModule}
            detectorMode={detectorMode}
            onChangeDetectorMode={setDetectorMode}
            activeMlArtifact={activeMlArtifact}
            isTrainingMl={isTrainingMl}
            mlTrainProgress={mlTrainProgress}
            mlTrainError={mlTrainError}
            onFineTuneMl={handleFineTuneMl}
            onResetMlModel={handleResetMlModel}
            onExportMlModel={handleExportMlModel}
            onImportMlModel={handleImportMlModel}
          />
        )}

        {activeModule === 'lander' && (
          <LanderPlannerView
            site={site}
            imageAnalysis={activeImageAnalysis}
            boulders={hazardEvaluation.annotatedBoulders}
            cells={hazardEvaluation.cells}
            sunElevationDeg={sunElevationDeg}
            sunAzimuthDeg={sunAzimuthDeg}
            optimalLanding={optimalLanding}
            showOptimalZones={showOptimalZones}
            onToggleOptimalZones={() => setShowOptimalZones((v) => !v)}
            onSelectLanderPad={handleSelectLanderPad}
            landerAnchoredToStart={landerAnchoredToStart}
            onSnapStartToLander={handleSnapStartToLander}
            primaryRoute={primaryRoute}
            onNavigate={setActiveModule}
          />
        )}

        {activeModule === 'rover-simulator' && (
          <RoverSimulatorView
            site={site}
            imageAnalysis={activeImageAnalysis}
            imagerySource={imagerySource}
            onChangeImagerySource={handleChangeImagerySource}
            suppliedSampleId={suppliedSampleId}
            onSelectSuppliedSample={handleSelectSuppliedSample}
            uploadedStrips={uploadedStrips}
            activeUploadedStripId={activeUploadedStripId}
            onSelectUploadedStrip={handleSelectUploadedStrip}
            onUploadImages={handleUploadImages}
            isExtractingZip={isExtractingZip}
            isAnalyzing={isAnalyzing}
            boulders={hazardEvaluation.annotatedBoulders}
            cells={hazardEvaluation.cells}
            sunElevationDeg={sunElevationDeg}
            sunAzimuthDeg={sunAzimuthDeg}
            roverThresholdM={roverThresholdM}
            onChangeRoverThreshold={handleChangeThreshold}
            optimalLanding={optimalLanding}
            showOptimalZones={showOptimalZones}
            onToggleOptimalZones={() => setShowOptimalZones((v) => !v)}
            landerAnchoredToStart={landerAnchoredToStart}
            onSnapStartToLander={handleSnapStartToLander}
            startCell={effectiveStartCell}
            goalCell={goalCell}
            onChangeStartCell={(cell) => {
              setLanderAnchoredToStart(false);
              setStartCell(cell);
              logEvent('Rover Sim', `Relocated start cell to [${cell[0]}, ${cell[1]}].`, 'info');
            }}
            onChangeGoalCell={(cell) => {
              setGoalCell(cell);
              logEvent('Rover Sim', `Relocated goal cell to [${cell[0]}, ${cell[1]}].`, 'info');
            }}
            routeProfile={routeProfile}
            onChangeRouteProfile={(p) => {
              setRouteProfile(p);
              logEvent('Rover Sim', `Switched D* Lite weighting to ${p}.`, 'info');
            }}
            primaryRoute={primaryRoute}
            alternativeRoute={alternativeRoute}
            roverProgress={roverProgress}
            roverPlaying={roverPlaying}
            roverSpeed={roverSpeed}
            onSetRoverPlaying={setRoverPlaying}
            onSetRoverProgress={setRoverProgress}
            onSetRoverSpeed={setRoverSpeed}
            onNavigate={setActiveModule}
          />
        )}
      </main>
    </div>
  );
}
