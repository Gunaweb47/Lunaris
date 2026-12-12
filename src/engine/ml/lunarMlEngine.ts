import * as tf from '@tensorflow/tfjs';
import {
  CNN_CHANNELS,
  ImageMlSummary,
  ML_CLASSES,
  MlClassLabel,
  MlModelKind,
  MlPrediction,
  PATCH_SIZE,
  TABULAR_FEATURE_COUNT,
  TrainedModelArtifact,
  TrainingEpochMetric,
} from './lunarMlTypes';
import { hydrateModelFromArtifact, trainLunarModel } from './modelBuilder';
import {
  computeImageFeatureFields,
  extractCnnPatch,
  extractTabularFromCnnPatch,
  extractWeakLabelSamplesFromFields,
  stratifiedTrainValSplit,
} from './patchFeatures';
import { PRETRAINED_CNN_ARTIFACT, PRETRAINED_MLP_ARTIFACT } from './pretrainedWeights';

interface ActiveModelEntry {
  model: tf.LayersModel;
  artifact: TrainedModelArtifact;
  isCustomImported: boolean;
}

const activeModels: Partial<Record<MlModelKind, ActiveModelEntry>> = {};

function ensureEntry(kind: MlModelKind): ActiveModelEntry {
  const existing = activeModels[kind];
  if (existing) return existing;
  const artifact = kind === 'cnn' ? PRETRAINED_CNN_ARTIFACT : PRETRAINED_MLP_ARTIFACT;
  const model = hydrateModelFromArtifact(artifact);
  const entry: ActiveModelEntry = { model, artifact, isCustomImported: false };
  activeModels[kind] = entry;
  return entry;
}

export function getActiveModelArtifact(kind: MlModelKind): TrainedModelArtifact {
  return ensureEntry(kind).artifact;
}

export function resetModelToPretrained(kind: MlModelKind): TrainedModelArtifact {
  const existing = activeModels[kind];
  if (existing) {
    existing.model.dispose();
    delete activeModels[kind];
  }
  return ensureEntry(kind).artifact;
}

function predictionFromProbs(probs: ArrayLike<number>, modelId: string): MlPrediction {
  const pReg = Math.max(0, Math.min(1, Number(probs[0] ?? 0)));
  const pBld = Math.max(0, Math.min(1, Number(probs[1] ?? 0)));
  const pCrt = Math.max(0, Math.min(1, Number(probs[2] ?? 0)));
  const vals = [pReg, pBld, pCrt];
  let bestIdx = 0;
  if (vals[1] > vals[bestIdx]) bestIdx = 1;
  if (vals[2] > vals[bestIdx]) bestIdx = 2;
  return {
    predictedClass: ML_CLASSES[bestIdx],
    confidence: Number(vals[bestIdx].toFixed(4)),
    probabilities: {
      regolith: Number(pReg.toFixed(4)),
      boulder: Number(pBld.toFixed(4)),
      crater: Number(pCrt.toFixed(4)),
    },
    modelId,
  };
}

export interface MlCandidateQuery {
  cxPx: number;
  cyPx: number;
  windowPx: number;
}

/**
 * Runs genuine batched TensorFlow.js inference (`model.predict`) on every candidate
 * region in an image (boulders and craters) and returns calibrated class probabilities.
 */
export async function predictCandidatesWithMl(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  queries: MlCandidateQuery[],
  kind: MlModelKind
): Promise<{ predictions: MlPrediction[]; inferenceMs: number; artifact: TrainedModelArtifact }> {
  const entry = ensureEntry(kind);
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  if (queries.length === 0) {
    return { predictions: [], inferenceMs: 0, artifact: entry.artifact };
  }

  const fields = computeImageFeatureFields(rgba, width, height);
  const n = queries.length;

  let inputTensor: tf.Tensor;
  if (kind === 'cnn') {
    const per = PATCH_SIZE * PATCH_SIZE * CNN_CHANNELS;
    const xData = new Float32Array(n * per);
    for (let i = 0; i < n; i++) {
      const patch = extractCnnPatch(fields, queries[i].cxPx, queries[i].cyPx, queries[i].windowPx);
      xData.set(patch, i * per);
    }
    inputTensor = tf.tensor4d(xData, [n, PATCH_SIZE, PATCH_SIZE, CNN_CHANNELS], 'float32');
  } else {
    const xData = new Float32Array(n * TABULAR_FEATURE_COUNT);
    for (let i = 0; i < n; i++) {
      const patch = extractCnnPatch(fields, queries[i].cxPx, queries[i].cyPx, queries[i].windowPx);
      const feat = extractTabularFromCnnPatch(patch);
      xData.set(feat, i * TABULAR_FEATURE_COUNT);
    }
    inputTensor = tf.tensor2d(xData, [n, TABULAR_FEATURE_COUNT], 'float32');
  }

  const outTensor = entry.model.predict(inputTensor) as tf.Tensor;
  const probsData = await outTensor.data();
  inputTensor.dispose();
  outTensor.dispose();

  const predictions: MlPrediction[] = [];
  for (let i = 0; i < n; i++) {
    predictions.push(
      predictionFromProbs(
        [probsData[i * 3], probsData[i * 3 + 1], probsData[i * 3 + 2]],
        entry.artifact.modelId
      )
    );
  }

  const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  return {
    predictions,
    inferenceMs: Number((t1 - t0).toFixed(1)),
    artifact: entry.artifact,
  };
}

/**
 * Runs a real sliding-window CNN/MLP forward pass across a coarse tile grid
 * covering the uploaded lunar image and produces a transparent RGBA probability heatmap.
 * - Amber/Red tint = high P(boulder)
 * - Violet/Cyan tint = high P(crater)
 * - Transparent = high P(regolith) safe background
 */
export async function generateMlProbabilityHeatmap(
  rgba: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  kind: MlModelKind,
  gridCols: number = 22,
  gridRows: number = 14
): Promise<{ heatmapDataUrl: string | null; highProbTiles: number; inferenceMs: number }> {
  if (typeof document === 'undefined') {
    return { heatmapDataUrl: null, highProbTiles: 0, inferenceMs: 0 };
  }

  const entry = ensureEntry(kind);
  const t0 = performance.now();
  const fields = computeImageFeatureFields(rgba, width, height);
  const total = gridCols * gridRows;
  const winPx = Math.max(14, Math.min(28, Math.round(Math.min(width, height) * 0.095)));

  let inputTensor: tf.Tensor;
  if (kind === 'cnn') {
    const per = PATCH_SIZE * PATCH_SIZE * CNN_CHANNELS;
    const xData = new Float32Array(total * per);
    let idx = 0;
    for (let r = 0; r < gridRows; r++) {
      const cy = ((r + 0.5) / gridRows) * height;
      for (let c = 0; c < gridCols; c++) {
        const cx = ((c + 0.5) / gridCols) * width;
        const patch = extractCnnPatch(fields, cx, cy, winPx);
        xData.set(patch, idx * per);
        idx++;
      }
    }
    inputTensor = tf.tensor4d(xData, [total, PATCH_SIZE, PATCH_SIZE, CNN_CHANNELS], 'float32');
  } else {
    const xData = new Float32Array(total * TABULAR_FEATURE_COUNT);
    let idx = 0;
    for (let r = 0; r < gridRows; r++) {
      const cy = ((r + 0.5) / gridRows) * height;
      for (let c = 0; c < gridCols; c++) {
        const cx = ((c + 0.5) / gridCols) * width;
        const patch = extractCnnPatch(fields, cx, cy, winPx);
        xData.set(extractTabularFromCnnPatch(patch), idx * TABULAR_FEATURE_COUNT);
        idx++;
      }
    }
    inputTensor = tf.tensor2d(xData, [total, TABULAR_FEATURE_COUNT], 'float32');
  }

  const outTensor = entry.model.predict(inputTensor) as tf.Tensor;
  const probsData = await outTensor.data();
  inputTensor.dispose();
  outTensor.dispose();

  const canvas = document.createElement('canvas');
  canvas.width = gridCols;
  canvas.height = gridRows;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    return { heatmapDataUrl: null, highProbTiles: 0, inferenceMs: 0 };
  }

  const imgData = ctx.createImageData(gridCols, gridRows);
  let highProbTiles = 0;
  for (let i = 0; i < total; i++) {
    const pBld = probsData[i * 3 + 1];
    const pCrt = probsData[i * 3 + 2];
    const maxHazard = Math.max(pBld, pCrt);
    if (maxHazard >= 0.55) highProbTiles++;

    const pxOff = i * 4;
    if (maxHazard < 0.35) {
      imgData.data[pxOff] = 0;
      imgData.data[pxOff + 1] = 0;
      imgData.data[pxOff + 2] = 0;
      imgData.data[pxOff + 3] = 0;
    } else if (pBld >= pCrt) {
      // Red/orange boulder activation
      imgData.data[pxOff] = 239;
      imgData.data[pxOff + 1] = Math.round(92 + (1 - pBld) * 110);
      imgData.data[pxOff + 2] = 48;
      imgData.data[pxOff + 3] = Math.round(Math.min(205, (pBld - 0.2) * 235));
    } else {
      // Violet/blue crater activation
      imgData.data[pxOff] = 139;
      imgData.data[pxOff + 1] = 92;
      imgData.data[pxOff + 2] = 246;
      imgData.data[pxOff + 3] = Math.round(Math.min(195, (pCrt - 0.2) * 225));
    }
  }
  ctx.putImageData(imgData, 0, 0);

  // Upscale smoothly for crisp visual overlay in Mission Control
  const outCanvas = document.createElement('canvas');
  outCanvas.width = Math.min(640, width);
  outCanvas.height = Math.min(420, height);
  const octx = outCanvas.getContext('2d');
  if (octx) {
    octx.imageSmoothingEnabled = true;
    octx.drawImage(canvas, 0, 0, outCanvas.width, outCanvas.height);
  }

  const t1 = performance.now();
  return {
    heatmapDataUrl: outCanvas.toDataURL('image/png'),
    highProbTiles,
    inferenceMs: Number((t1 - t0).toFixed(1)),
  };
}

/**
 * Fine-tunes the active CNN or MLP model live in the browser using real patches
 * extracted from the provided image URL(s) (uploaded Moon imagery or bundled strips).
 */
export async function fineTuneModelOnImages(params: {
  kind: MlModelKind;
  imageUrls: { url: string; label: string }[];
  epochs?: number;
  fineTuneFromCurrent?: boolean;
  onEpoch?: (metric: TrainingEpochMetric, totalEpochs: number) => void;
}): Promise<TrainedModelArtifact> {
  const { kind, imageUrls, epochs = 8, fineTuneFromCurrent = true, onEpoch } = params;
  if (imageUrls.length === 0) {
    throw new Error('Provide at least one lunar image to fine-tune the model.');
  }

  const allSamples = [];
  const usedLabels: string[] = [];
  for (let i = 0; i < imageUrls.length; i++) {
    const item = imageUrls[i];
    const img = await loadHtmlImage(item.url);
    const maxDim = 420;
    const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
    const w = Math.max(64, Math.round(img.width * scale));
    const h = Math.max(64, Math.round(img.height * scale));
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext('2d');
    if (!ctx) continue;
    ctx.drawImage(img, 0, 0, w, h);
    const data = ctx.getImageData(0, 0, w, h).data;
    const fields = computeImageFeatureFields(data, w, h);
    const samples = extractWeakLabelSamplesFromFields(fields, 55, 500 + i * 97);
    if (samples.length > 0) {
      allSamples.push(...samples);
      usedLabels.push(item.label);
    }
  }

  if (allSamples.length < 18) {
    throw new Error(
      'Not enough distinct crater/boulder/regolith patches were extracted from the active image(s).'
    );
  }

  const { train, val } = stratifiedTrainValSplit(allSamples, 0.25, Date.now() & 0xffff);
  const currentEntry = activeModels[kind];

  const { model, artifact } = await trainLunarModel({
    kind,
    trainSamples: train,
    valSamples: val,
    epochs,
    batchSize: 32,
    learningRate: kind === 'cnn' ? 0.0015 : 0.005,
    baseArtifact: fineTuneFromCurrent && currentEntry && !currentEntry.isCustomImported ? currentEntry.artifact : undefined,
    modelId: `${kind === 'cnn' ? 'lunar-cnn' : 'lunar-mlp'}-ft-${Date.now().toString(36).slice(-4)}`,
    displayName:
      kind === 'cnn'
        ? 'LunarHazardNet CNN (Browser Fine-Tuned)'
        : 'Photometric MLP (Browser Fine-Tuned)',
    trainingSource: `Live browser ${fineTuneFromCurrent ? 'fine-tuning' : 'training'} on: ${usedLabels.join(', ')}`,
    labelMethodNote:
      'Self-supervised weak-label patches extracted live from your uploaded Moon image(s) with rotation/flip augmentation.',
    onEpoch,
  });

  if (currentEntry) {
    currentEntry.model.dispose();
  }
  activeModels[kind] = { model, artifact, isCustomImported: false };
  return artifact;
}

/**
 * Exports the currently active TensorFlow.js model as standard `model.json` + `weights.bin` files.
 */
export async function exportActiveModelToTfjs(kind: MlModelKind): Promise<void> {
  const entry = ensureEntry(kind);
  await entry.model.save(`downloads://${entry.artifact.modelId}`);
}

/**
 * Imports a user-trained TensorFlow.js / Keras LayersModel (model.json + .bin weight shard(s)).
 * Compatible with models trained in Python (TensorFlow/Keras/PyTorch→ONNX→TF.js) and converted
 * via `tensorflowjs_converter`.
 */
export async function importCustomTfjsModel(
  kind: MlModelKind,
  files: FileList
): Promise<TrainedModelArtifact> {
  const fileArr = Array.from(files);
  const jsonFile = fileArr.find((f) => f.name.endsWith('.json'));
  const binFiles = fileArr.filter((f) => !f.name.endsWith('.json'));
  if (!jsonFile || binFiles.length === 0) {
    throw new Error('Select both a model.json file and its weight shard (.bin) file(s).');
  }

  const loaded = await tf.loadLayersModel(tf.io.browserFiles([jsonFile, ...binFiles]));
  const inShape = loaded.inputs[0]?.shape ?? [];
  const outShape = loaded.outputs[0]?.shape ?? [];
  const lastOut = outShape[outShape.length - 1];
  if (lastOut !== 3) {
    loaded.dispose();
    throw new Error(
      `Imported model output must have 3 classes [regolith, boulder, crater], got ${String(lastOut)}.`
    );
  }

  const old = activeModels[kind];
  if (old) old.model.dispose();

  const artifact: TrainedModelArtifact = {
    modelId: jsonFile.name.replace(/\.json$/i, ''),
    displayName: `Imported TF.js Model (${jsonFile.name})`,
    kind,
    architectureSummary: `External TF.js LayersModel · input ${JSON.stringify(inShape)} → output ${JSON.stringify(outShape)}`,
    framework: `TensorFlow.js v${tf.version.tfjs} (Custom Import)`,
    classes: [...ML_CLASSES] as MlClassLabel[],
    inputShape: inShape.slice(1).map((v) => v ?? 0),
    paramCount: loaded.countParams(),
    epochs: 0,
    trainedAt: new Date().toISOString(),
    trainingSource: `Imported externally from ${jsonFile.name}`,
    labelMethodNote:
      'External user-provided TensorFlow.js weights. Ensure inputs match [16,16,3] patches (CNN) or [8] features (MLP).',
    trainSamples: 0,
    valSamples: 0,
    classDistribution: { regolith: 0, boulder: 0, crater: 0 },
    finalTrainAcc: 0,
    finalValAcc: 0,
    finalTrainLoss: 0,
    finalValLoss: 0,
    epochHistory: [],
    confusionMatrix: [
      [0, 0, 0],
      [0, 0, 0],
      [0, 0, 0],
    ],
    classMetrics: ML_CLASSES.map((label) => ({
      label,
      precision: 0,
      recall: 0,
      f1: 0,
      support: 0,
    })),
    weightSpecs: [],
    weightDataBase64: '',
  };

  activeModels[kind] = { model: loaded, artifact, isCustomImported: true };
  return artifact;
}

function loadHtmlImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error(`Failed to decode lunar image for ML training.`));
    img.src = url;
  });
}

export function buildEmptyMlSummary(
  kind: MlModelKind,
  detectorMode: ImageMlSummary['detectorMode']
): ImageMlSummary {
  const artifact = getActiveModelArtifact(kind);
  return {
    modelId: artifact.modelId,
    modelName: artifact.displayName,
    modelKind: kind,
    detectorMode,
    inferenceMs: 0,
    evaluatedBoulders: 0,
    verifiedBoulders: 0,
    evaluatedCraters: 0,
    verifiedCraters: 0,
    meanBoulderConfidence: 0,
    meanCraterConfidence: 0,
    heatmapDataUrl: null,
    gridCols: 0,
    gridRows: 0,
    highProbTiles: 0,
  };
}
