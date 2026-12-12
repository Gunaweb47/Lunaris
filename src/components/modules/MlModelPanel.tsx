import {
  Activity,
  BrainCircuit,
  Download,
  Loader2,
  RotateCcw,
  Sparkles,
  Upload,
} from 'lucide-react';
import { useRef, useState } from 'react';
import type {
  DetectorMode,
  ImageMlSummary,
  MlModelKind,
  TrainedModelArtifact,
  TrainingEpochMetric,
} from '../../engine/ml/lunarMlTypes';
import { PanelCard, SectionHeading, StatusBadge } from '../ui/DesignSystem';

interface MlModelPanelProps {
  detectorMode: DetectorMode;
  onChangeDetectorMode: (mode: DetectorMode) => void;
  activeArtifact: TrainedModelArtifact;
  mlSummary: ImageMlSummary | null;
  isTraining: boolean;
  trainingProgress: { current: number; total: number; lastMetric: TrainingEpochMetric | null };
  trainingError: string | null;
  onFineTune: (kind: MlModelKind) => void;
  onResetModel: (kind: MlModelKind) => void;
  onExportModel: (kind: MlModelKind) => void;
  onImportModel: (kind: MlModelKind, files: FileList) => void;
}

function EpochCurveSvg({ history }: { history: TrainingEpochMetric[] }) {
  if (history.length < 2) {
    return (
      <div className="h-[108px] flex items-center justify-center rounded-md border border-dashed border-slate-200 bg-slate-50 text-[11px] text-slate-500">
        No epoch history recorded (external imported weights).
      </div>
    );
  }

  const W = 280;
  const H = 104;
  const padL = 28;
  const padR = 8;
  const padT = 8;
  const padB = 18;
  const innerW = W - padL - padR;
  const innerH = H - padT - padB;

  const xOf = (i: number) => padL + (i / (history.length - 1)) * innerW;
  const yAccOf = (acc: number) => padT + (1 - Math.max(0, Math.min(1, acc))) * innerH;

  const trainPath = history
    .map((m, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yAccOf(m.acc).toFixed(1)}`)
    .join(' ');
  const valPath = history
    .map((m, i) => `${i === 0 ? 'M' : 'L'}${xOf(i).toFixed(1)},${yAccOf(m.valAcc).toFixed(1)}`)
    .join(' ');

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-[108px] rounded-md border border-slate-200 bg-white">
      {[0.25, 0.5, 0.75, 1.0].map((v) => (
        <g key={v}>
          <line
            x1={padL}
            y1={yAccOf(v)}
            x2={W - padR}
            y2={yAccOf(v)}
            stroke="#e2e8f0"
            strokeWidth="1"
            strokeDasharray={v === 1 ? undefined : '2 3'}
          />
          <text
            x={padL - 4}
            y={yAccOf(v) + 3}
            textAnchor="end"
            fontSize="8"
            fill="#64748b"
            fontFamily="JetBrains Mono, monospace"
          >
            {Math.round(v * 100)}%
          </text>
        </g>
      ))}
      <path d={trainPath} fill="none" stroke="#94a3b8" strokeWidth="1.6" />
      <path d={valPath} fill="none" stroke="#0284c7" strokeWidth="2.1" />
      <text
        x={padL}
        y={H - 4}
        fontSize="8"
        fill="#64748b"
        fontFamily="JetBrains Mono, monospace"
      >
        Ep 1
      </text>
      <text
        x={W - padR}
        y={H - 4}
        textAnchor="end"
        fontSize="8"
        fill="#64748b"
        fontFamily="JetBrains Mono, monospace"
      >
        Ep {history[history.length - 1].epoch}
      </text>
    </svg>
  );
}

export function MlModelPanel({
  detectorMode,
  onChangeDetectorMode,
  activeArtifact,
  mlSummary,
  isTraining,
  trainingProgress,
  trainingError,
  onFineTune,
  onResetModel,
  onExportModel,
  onImportModel,
}: MlModelPanelProps) {
  const [showDiagnostics, setShowDiagnostics] = useState(true);
  const importInputRef = useRef<HTMLInputElement>(null);
  const activeKind: MlModelKind = detectorMode === 'hybrid-mlp' ? 'mlp' : 'cnn';

  const modeOptions: { id: DetectorMode; label: string; sub: string }[] = [
    { id: 'hybrid-cnn', label: 'CNN (DL)', sub: '2D ConvNet · 16×16×3' },
    { id: 'hybrid-mlp', label: 'MLP (ML)', sub: '8-Feature Neural Net' },
    { id: 'photometric', label: 'Classic CV', sub: 'Geometric Only' },
  ];

  const classes = ['Regolith', 'Boulder', 'Crater'];
  const progressPct =
    trainingProgress.total > 0
      ? Math.round((trainingProgress.current / trainingProgress.total) * 100)
      : 0;

  return (
    <section className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <SectionHeading
          eyebrow="Trained ML & Deep Learning Inference"
          title="Neural Terrain Detection Engine"
          description="Live TensorFlow.js classification running locally in your browser alongside Chandrayaan-3 geometric hazard rules."
        />
        <div className="flex flex-wrap items-center gap-2">
          <StatusBadge tone={detectorMode === 'photometric' ? 'neutral' : 'info'} className="gap-1.5">
            <BrainCircuit className="w-3 h-3 shrink-0" />
            <span>
              {detectorMode === 'photometric'
                ? 'Classic CV Active'
                : activeArtifact.kind === 'cnn'
                  ? 'TF.js CNN Active'
                  : 'TF.js MLP Active'}
            </span>
          </StatusBadge>
          {detectorMode !== 'photometric' && activeArtifact.finalValAcc > 0 && (
            <StatusBadge tone="safe">
              Val Acc {(activeArtifact.finalValAcc * 100).toFixed(1)}%
            </StatusBadge>
          )}
        </div>
      </div>

      <PanelCard className="p-5 space-y-5">
        {/* Top Row: Detector Switcher + Model Actions */}
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div className="grid grid-cols-3 gap-2 w-full lg:w-auto lg:min-w-[440px]">
            {modeOptions.map((opt) => {
              const active = detectorMode === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => onChangeDetectorMode(opt.id)}
                  disabled={isTraining}
                  className={`rounded-md border px-3 py-2 text-left transition ${
                    active
                      ? 'border-sky-600 bg-sky-50/70 text-slate-900 shadow-[inset_0_0_0_1px_rgba(2,132,199,0.2)]'
                      : 'border-slate-200 bg-white text-slate-700 hover:border-slate-300 hover:bg-slate-50'
                  } disabled:opacity-60`}
                >
                  <div className="text-[12px] font-semibold leading-tight">{opt.label}</div>
                  <div className="mt-0.5 text-[10px] font-mono text-slate-500 truncate">
                    {opt.sub}
                  </div>
                </button>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={isTraining}
              onClick={() => onFineTune(activeKind)}
              className="inline-flex items-center gap-1.5 rounded-md bg-slate-900 px-3 py-2 text-[12px] font-medium text-white hover:bg-slate-800 transition disabled:opacity-60"
            >
              {isTraining ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Sparkles className="w-3.5 h-3.5" />
              )}
              {isTraining
                ? `Training ${progressPct}%`
                : `Fine-Tune ${activeKind.toUpperCase()} on Image`}
            </button>

            <button
              type="button"
              disabled={isTraining}
              onClick={() => onExportModel(activeKind)}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 py-2 text-[12px] font-medium text-slate-700 hover:bg-slate-50 transition disabled:opacity-60"
              title="Download active TensorFlow.js model.json + weights.bin"
            >
              <Download className="w-3.5 h-3.5 text-slate-500" />
              Export TF.js
            </button>

            <button
              type="button"
              disabled={isTraining}
              onClick={() => importInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 py-2 text-[12px] font-medium text-slate-700 hover:bg-slate-50 transition disabled:opacity-60"
              title="Import your own Python/Colab Keras-to-TF.js model (model.json + .bin)"
            >
              <Upload className="w-3.5 h-3.5 text-slate-500" />
              Import Model
            </button>
            <input
              ref={importInputRef}
              type="file"
              multiple
              accept=".json,.bin"
              className="hidden"
              onChange={(e) => {
                if (e.target.files && e.target.files.length > 0) {
                  onImportModel(activeKind, e.target.files);
                }
                e.target.value = '';
              }}
            />

            <button
              type="button"
              disabled={isTraining}
              onClick={() => onResetModel(activeKind)}
              className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-white px-2.5 py-2 text-[12px] font-medium text-slate-600 hover:bg-slate-50 transition disabled:opacity-60"
              title="Reset weights back to bundled pretrained artifact"
            >
              <RotateCcw className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* Live Training Progress Bar */}
        {isTraining && (
          <div className="rounded-md border border-sky-200 bg-sky-50/60 px-3.5 py-2.5 space-y-1.5">
            <div className="flex items-center justify-between text-[11px] font-mono text-sky-900">
              <span>
                Running {activeKind === 'cnn' ? 'Conv2D' : 'MLP'} backpropagation (Epoch{' '}
                {trainingProgress.current}/{trainingProgress.total})
              </span>
              <span>
                {trainingProgress.lastMetric
                  ? `loss ${trainingProgress.lastMetric.loss.toFixed(3)} · val_acc ${(
                      trainingProgress.lastMetric.valAcc * 100
                    ).toFixed(1)}%`
                  : 'Extracting patches...'}
              </span>
            </div>
            <div className="h-1.5 w-full rounded-full bg-sky-100 overflow-hidden">
              <div
                className="h-full bg-sky-600 transition-all duration-200"
                style={{ width: `${Math.max(4, progressPct)}%` }}
              />
            </div>
          </div>
        )}

        {trainingError && (
          <div className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-[12px] text-red-700">
            {trainingError}
          </div>
        )}

        {/* Live Inference Metrics Row */}
        {detectorMode !== 'photometric' && mlSummary && (
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <div className="rounded-md border border-slate-200 bg-slate-50/70 px-3 py-2.5">
              <div className="text-[10px] font-mono uppercase tracking-wide text-slate-500">
                ML-Verified Boulders
              </div>
              <div className="mt-1 flex items-baseline gap-1.5">
                <span className="text-[16px] font-mono font-semibold text-slate-900">
                  {mlSummary.verifiedBoulders}/{mlSummary.evaluatedBoulders}
                </span>
                <span className="text-[11px] font-mono text-sky-700">
                  {(mlSummary.meanBoulderConfidence * 100).toFixed(0)}% avg P
                </span>
              </div>
            </div>
            <div className="rounded-md border border-slate-200 bg-slate-50/70 px-3 py-2.5">
              <div className="text-[10px] font-mono uppercase tracking-wide text-slate-500">
                ML-Verified Craters
              </div>
              <div className="mt-1 flex items-baseline gap-1.5">
                <span className="text-[16px] font-mono font-semibold text-slate-900">
                  {mlSummary.verifiedCraters}/{mlSummary.evaluatedCraters}
                </span>
                <span className="text-[11px] font-mono text-violet-700">
                  {(mlSummary.meanCraterConfidence * 100).toFixed(0)}% avg P
                </span>
              </div>
            </div>
            <div className="rounded-md border border-slate-200 bg-slate-50/70 px-3 py-2.5">
              <div className="text-[10px] font-mono uppercase tracking-wide text-slate-500">
                Heatmap Active Tiles
              </div>
              <div className="mt-1 flex items-baseline gap-1.5">
                <span className="text-[16px] font-mono font-semibold text-slate-900">
                  {mlSummary.highProbTiles}/{mlSummary.gridCols * mlSummary.gridRows}
                </span>
                <span className="text-[11px] font-mono text-slate-500">P ≥ 55%</span>
              </div>
            </div>
            <div className="rounded-md border border-slate-200 bg-slate-50/70 px-3 py-2.5">
              <div className="text-[10px] font-mono uppercase tracking-wide text-slate-500">
                Inference Latency
              </div>
              <div className="mt-1 flex items-baseline gap-1.5">
                <span className="text-[16px] font-mono font-semibold text-slate-900">
                  {mlSummary.inferenceMs.toFixed(0)} ms
                </span>
                <span className="text-[11px] font-mono text-slate-500">in-browser</span>
              </div>
            </div>
          </div>
        )}

        {/* Diagnostics Toggle */}
        <div className="border-t border-slate-100 pt-3">
          <button
            type="button"
            onClick={() => setShowDiagnostics((v) => !v)}
            className="inline-flex items-center gap-1.5 text-[11px] font-mono uppercase tracking-wider text-slate-500 hover:text-slate-800 transition"
          >
            <Activity className="w-3.5 h-3.5" />
            {showDiagnostics ? 'Hide' : 'Show'} Architecture, Training Curve & Confusion Matrix
          </button>

          {showDiagnostics && (
            <div className="mt-3 grid grid-cols-1 lg:grid-cols-12 gap-4">
              {/* Architecture & Specs */}
              <div className="lg:col-span-4 rounded-md border border-slate-200 bg-slate-50/50 p-3 space-y-2.5">
                <div>
                  <div className="text-[11px] font-semibold text-slate-900">
                    {activeArtifact.displayName}
                  </div>
                  <div className="text-[10px] font-mono text-slate-500">
                    {activeArtifact.framework} · {activeArtifact.paramCount.toLocaleString()} params
                  </div>
                </div>
                <div className="rounded border border-slate-200 bg-white px-2.5 py-2 font-mono text-[10px] leading-relaxed text-slate-700 break-words">
                  {activeArtifact.architectureSummary}
                </div>
                <div className="grid grid-cols-2 gap-2 text-[10px] font-mono">
                  <div className="rounded border border-slate-200 bg-white px-2 py-1.5">
                    <div className="text-slate-400">Train / Val</div>
                    <div className="text-slate-800 font-semibold">
                      {activeArtifact.trainSamples} / {activeArtifact.valSamples}
                    </div>
                  </div>
                  <div className="rounded border border-slate-200 bg-white px-2 py-1.5">
                    <div className="text-slate-400">Val Loss</div>
                    <div className="text-slate-800 font-semibold">
                      {activeArtifact.finalValLoss.toFixed(4)}
                    </div>
                  </div>
                </div>
                <p className="text-[10px] leading-relaxed text-slate-500">
                  {activeArtifact.labelMethodNote}
                </p>
              </div>

              {/* Training / Validation Accuracy Curve */}
              <div className="lg:col-span-4 space-y-2">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="font-semibold text-slate-800">Accuracy Curve</span>
                  <div className="flex items-center gap-3 text-[10px] font-mono text-slate-500">
                    <span className="inline-flex items-center gap-1">
                      <span className="w-2.5 h-0.5 bg-slate-400 inline-block" /> Train
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <span className="w-2.5 h-0.5 bg-sky-600 inline-block" /> Val
                    </span>
                  </div>
                </div>
                <EpochCurveSvg history={activeArtifact.epochHistory} />
                <div className="grid grid-cols-3 gap-1.5 text-[10px] font-mono">
                  {activeArtifact.classMetrics.map((m) => (
                    <div
                      key={m.label}
                      className="rounded border border-slate-200 bg-slate-50/70 px-2 py-1 text-center"
                    >
                      <div className="capitalize text-slate-500">{m.label}</div>
                      <div className="font-semibold text-slate-900">
                        F1 {(m.f1 * 100).toFixed(0)}%
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* 3x3 Confusion Matrix */}
              <div className="lg:col-span-4 space-y-2">
                <div className="flex items-center justify-between text-[11px]">
                  <span className="font-semibold text-slate-800">
                    Held-Out Confusion Matrix
                  </span>
                  <span className="text-[10px] font-mono text-slate-500">
                    rows=actual · cols=pred
                  </span>
                </div>
                <div className="overflow-x-auto rounded-md border border-slate-200 bg-white">
                  <table className="w-full text-[10px] font-mono border-collapse">
                    <thead>
                      <tr className="bg-slate-50 border-b border-slate-200 text-slate-500">
                        <th className="py-1.5 px-2 text-left font-medium">Actual \ Pred</th>
                        {classes.map((c) => (
                          <th key={c} className="py-1.5 px-2 text-center font-medium">
                            {c.slice(0, 3)}
                          </th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {activeArtifact.confusionMatrix.map((row, ri) => {
                        const rowSum = row.reduce((a, b) => a + b, 0) || 1;
                        return (
                          <tr key={classes[ri]} className="border-b last:border-b-0 border-slate-100">
                            <td className="py-2 px-2 font-medium text-slate-700">{classes[ri]}</td>
                            {row.map((val, ci) => {
                              const diag = ri === ci;
                              const ratio = val / rowSum;
                              return (
                                <td
                                  key={ci}
                                  className="py-2 px-2 text-center font-semibold"
                                  style={{
                                    backgroundColor: diag
                                      ? `rgba(2, 132, 199, ${0.12 + ratio * 0.28})`
                                      : val > 0
                                        ? `rgba(239, 68, 68, ${0.08 + ratio * 0.28})`
                                        : 'transparent',
                                    color: diag ? '#0c4a6e' : val > 0 ? '#991b1b' : '#94a3b8',
                                  }}
                                >
                                  {val}
                                </td>
                              );
                            })}
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
                <div className="text-[10px] font-mono text-slate-500 truncate">
                  Source: {activeArtifact.trainingSource}
                </div>
              </div>
            </div>
          )}
        </div>
      </PanelCard>
    </section>
  );
}
