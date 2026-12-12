import * as tf from '@tensorflow/tfjs';
import {
  CNN_CHANNELS,
  ClassScoreMetric,
  ExtractedPatchSample,
  ML_CLASSES,
  MlClassLabel,
  MlModelKind,
  PATCH_SIZE,
  TABULAR_FEATURE_COUNT,
  TrainedModelArtifact,
  TrainingEpochMetric,
  WeightTensorSpec,
} from './lunarMlTypes';

function bytesToBase64(bytes: Uint8Array): string {
  // Works cleanly in both browser and Node without relying on a specific runtime global
  if (typeof Buffer !== 'undefined') {
    return Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength).toString('base64');
  }
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

function base64ToFloat32Array(base64: string): Float32Array {
  let bytes: Uint8Array;
  if (typeof Buffer !== 'undefined') {
    const buf = Buffer.from(base64, 'base64');
    bytes = new Uint8Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
  } else {
    const binary = atob(base64);
    bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
      bytes[i] = binary.charCodeAt(i);
    }
  }
  return new Float32Array(bytes.buffer);
}

/**
 * Builds the 2D Convolutional Neural Network (Deep Learning) for lunar surface patch classification.
 * Input: [16, 16, 3] = [normalized luminance, signed local contrast, Sobel gradient magnitude]
 * Output: 3-class softmax [regolith, boulder, crater]
 */
export function buildLunarCnnModel(learningRate: number = 0.0025): tf.Sequential {
  const model = tf.sequential({ name: 'lunar_cnn_v1' });
  model.add(
    tf.layers.conv2d({
      inputShape: [PATCH_SIZE, PATCH_SIZE, CNN_CHANNELS],
      filters: 8,
      kernelSize: 3,
      padding: 'same',
      activation: 'relu',
      kernelInitializer: 'heNormal',
      name: 'conv_block_1',
    })
  );
  model.add(tf.layers.maxPooling2d({ poolSize: [2, 2], name: 'pool_1' }));
  model.add(
    tf.layers.conv2d({
      filters: 16,
      kernelSize: 3,
      padding: 'same',
      activation: 'relu',
      kernelInitializer: 'heNormal',
      name: 'conv_block_2',
    })
  );
  model.add(tf.layers.maxPooling2d({ poolSize: [2, 2], name: 'pool_2' }));
  model.add(tf.layers.flatten({ name: 'flatten' }));
  model.add(tf.layers.dense({ units: 24, activation: 'relu', name: 'fc_hidden' }));
  model.add(tf.layers.dropout({ rate: 0.2, name: 'dropout' }));
  model.add(tf.layers.dense({ units: 3, activation: 'softmax', name: 'class_probs' }));

  model.compile({
    optimizer: tf.train.adam(learningRate),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  });
  return model;
}

/**
 * Builds the lightweight Multi-Layer Perceptron (classical neural feature classifier)
 * trained on 8 handcrafted photometric features per patch.
 */
export function buildLunarMlpModel(learningRate: number = 0.008): tf.Sequential {
  const model = tf.sequential({ name: 'lunar_mlp_v1' });
  model.add(
    tf.layers.dense({
      inputShape: [TABULAR_FEATURE_COUNT],
      units: 16,
      activation: 'relu',
      kernelInitializer: 'heNormal',
      name: 'mlp_hidden_1',
    })
  );
  model.add(
    tf.layers.dense({
      units: 10,
      activation: 'relu',
      name: 'mlp_hidden_2',
    })
  );
  model.add(tf.layers.dense({ units: 3, activation: 'softmax', name: 'mlp_output' }));

  model.compile({
    optimizer: tf.train.adam(learningRate),
    loss: 'categoricalCrossentropy',
    metrics: ['accuracy'],
  });
  return model;
}

export function buildModelByKind(kind: MlModelKind, learningRate?: number): tf.Sequential {
  return kind === 'cnn'
    ? buildLunarCnnModel(learningRate ?? 0.0025)
    : buildLunarMlpModel(learningRate ?? 0.008);
}

export function serializeModelWeights(model: tf.LayersModel): {
  weightSpecs: WeightTensorSpec[];
  weightDataBase64: string;
} {
  const weights = model.getWeights();
  const weightSpecs: WeightTensorSpec[] = [];
  let totalLen = 0;
  const arrays: Float32Array[] = [];

  for (let i = 0; i < weights.length; i++) {
    const t = weights[i];
    const data = t.dataSync() as Float32Array;
    const copy = new Float32Array(data);
    weightSpecs.push({
      name: model.weights[i]?.name ?? `weight_${i}`,
      shape: [...t.shape],
      offset: totalLen,
      length: copy.length,
    });
    arrays.push(copy);
    totalLen += copy.length;
  }

  const packed = new Float32Array(totalLen);
  let cursor = 0;
  for (const arr of arrays) {
    packed.set(arr, cursor);
    cursor += arr.length;
  }

  const bytes = new Uint8Array(packed.buffer, packed.byteOffset, packed.byteLength);
  return {
    weightSpecs,
    weightDataBase64: bytesToBase64(bytes),
  };
}

export function hydrateModelFromArtifact(artifact: TrainedModelArtifact): tf.Sequential {
  const model = buildModelByKind(artifact.kind);
  const packed = base64ToFloat32Array(artifact.weightDataBase64);
  const tensors = artifact.weightSpecs.map((spec) =>
    tf.tensor(packed.subarray(spec.offset, spec.offset + spec.length), spec.shape, 'float32')
  );
  model.setWeights(tensors);
  tensors.forEach((t) => t.dispose());
  return model;
}

export function samplesToTensors(
  samples: ExtractedPatchSample[],
  kind: MlModelKind
): { xs: tf.Tensor; ys: tf.Tensor2D } {
  const n = samples.length;
  const labelData = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    labelData[i * 3 + samples[i].labelIndex] = 1;
  }
  const ys = tf.tensor2d(labelData, [n, 3], 'float32');

  if (kind === 'cnn') {
    const per = PATCH_SIZE * PATCH_SIZE * CNN_CHANNELS;
    const xData = new Float32Array(n * per);
    for (let i = 0; i < n; i++) {
      xData.set(samples[i].cnnPatch, i * per);
    }
    const xs = tf.tensor4d(xData, [n, PATCH_SIZE, PATCH_SIZE, CNN_CHANNELS], 'float32');
    return { xs, ys };
  } else {
    const xData = new Float32Array(n * TABULAR_FEATURE_COUNT);
    for (let i = 0; i < n; i++) {
      xData.set(samples[i].tabularFeatures, i * TABULAR_FEATURE_COUNT);
    }
    const xs = tf.tensor2d(xData, [n, TABULAR_FEATURE_COUNT], 'float32');
    return { xs, ys };
  }
}

export function computeConfusionAndClassMetrics(
  yTrue: number[],
  yPred: number[]
): { confusionMatrix: number[][]; classMetrics: ClassScoreMetric[]; accuracy: number } {
  const cm: number[][] = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  let correct = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const a = yTrue[i];
    const p = yPred[i];
    cm[a][p] += 1;
    if (a === p) correct += 1;
  }

  const classMetrics: ClassScoreMetric[] = ML_CLASSES.map((label, c) => {
    const tp = cm[c][c];
    let fp = 0;
    let fn = 0;
    let support = 0;
    for (let r = 0; r < 3; r++) {
      support += cm[c][r];
      if (r !== c) {
        fp += cm[r][c];
        fn += cm[c][r];
      }
    }
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    return {
      label,
      precision: Number(precision.toFixed(4)),
      recall: Number(recall.toFixed(4)),
      f1: Number(f1.toFixed(4)),
      support,
    };
  });

  return {
    confusionMatrix: cm,
    classMetrics,
    accuracy: yTrue.length > 0 ? Number((correct / yTrue.length).toFixed(4)) : 0,
  };
}

export async function trainLunarModel(params: {
  kind: MlModelKind;
  trainSamples: ExtractedPatchSample[];
  valSamples: ExtractedPatchSample[];
  epochs: number;
  batchSize?: number;
  learningRate?: number;
  trainingSource: string;
  labelMethodNote: string;
  modelId?: string;
  displayName?: string;
  baseArtifact?: TrainedModelArtifact;
  onEpoch?: (metric: TrainingEpochMetric, totalEpochs: number) => void;
}): Promise<{ model: tf.Sequential; artifact: TrainedModelArtifact }> {
  const {
    kind,
    trainSamples,
    valSamples,
    epochs,
    batchSize = 24,
    learningRate,
    trainingSource,
    labelMethodNote,
    baseArtifact,
    onEpoch,
  } = params;

  const model = baseArtifact
    ? hydrateModelFromArtifact(baseArtifact)
    : buildModelByKind(kind, learningRate);

  if (baseArtifact) {
    model.compile({
      optimizer: tf.train.adam(learningRate ?? (kind === 'cnn' ? 0.0012 : 0.004)),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy'],
    });
  }

  const { xs: xTrain, ys: yTrain } = samplesToTensors(trainSamples, kind);
  const { xs: xVal, ys: yVal } = samplesToTensors(valSamples, kind);

  const epochHistory: TrainingEpochMetric[] = [];

  await model.fit(xTrain, yTrain, {
    epochs,
    batchSize: Math.min(batchSize, Math.max(8, trainSamples.length)),
    shuffle: true,
    validationData: [xVal, yVal],
    verbose: 0,
    callbacks: {
      onEpochEnd: async (epochIdx, logs) => {
        const m: TrainingEpochMetric = {
          epoch: epochIdx + 1,
          loss: Number((logs?.loss ?? 0).toFixed(4)),
          acc: Number(((logs?.acc ?? logs?.accuracy ?? 0) as number).toFixed(4)),
          valLoss: Number((logs?.val_loss ?? 0).toFixed(4)),
          valAcc: Number(((logs?.val_acc ?? logs?.val_accuracy ?? 0) as number).toFixed(4)),
        };
        epochHistory.push(m);
        if (onEpoch) onEpoch(m, epochs);
        if (typeof window !== 'undefined') {
          await tf.nextFrame();
        }
      },
    },
  });

  // Compute held-out validation predictions and confusion matrix
  const valPredTensor = model.predict(xVal) as tf.Tensor2D;
  const valPredData = await valPredTensor.data();
  valPredTensor.dispose();

  const yTrue = valSamples.map((s) => s.labelIndex);
  const yPred: number[] = [];
  for (let i = 0; i < valSamples.length; i++) {
    let bestC = 0;
    let bestP = -1;
    for (let c = 0; c < 3; c++) {
      const p = valPredData[i * 3 + c];
      if (p > bestP) {
        bestP = p;
        bestC = c;
      }
    }
    yPred.push(bestC);
  }

  const { confusionMatrix, classMetrics, accuracy } = computeConfusionAndClassMetrics(yTrue, yPred);
  const last = epochHistory[epochHistory.length - 1] ?? {
    epoch: epochs,
    loss: 0,
    acc: 0,
    valLoss: 0,
    valAcc: accuracy,
  };

  const classDistribution: Record<MlClassLabel, number> = {
    regolith: 0,
    boulder: 0,
    crater: 0,
  };
  for (const s of trainSamples) classDistribution[s.label]++;
  for (const s of valSamples) classDistribution[s.label]++;

  const { weightSpecs, weightDataBase64 } = serializeModelWeights(model);

  xTrain.dispose();
  yTrain.dispose();
  xVal.dispose();
  yVal.dispose();

  const artifact: TrainedModelArtifact = {
    modelId: params.modelId ?? (kind === 'cnn' ? 'lunar-cnn-v1' : 'lunar-mlp-v1'),
    displayName:
      params.displayName ??
      (kind === 'cnn'
        ? 'LunarHazardNet CNN (TensorFlow.js)'
        : 'Photometric MLP Classifier (TensorFlow.js)'),
    kind,
    architectureSummary:
      kind === 'cnn'
        ? 'Input(16×16×3) → Conv2D(8,3×3,ReLU) → MaxPool(2) → Conv2D(16,3×3,ReLU) → MaxPool(2) → Flatten → Dense(24,ReLU) → Dropout(0.2) → Softmax(3)'
        : 'Input(8 features) → Dense(16,ReLU) → Dense(10,ReLU) → Softmax(3)',
    framework: `TensorFlow.js v${tf.version.tfjs}`,
    classes: [...ML_CLASSES],
    inputShape: kind === 'cnn' ? [PATCH_SIZE, PATCH_SIZE, CNN_CHANNELS] : [TABULAR_FEATURE_COUNT],
    paramCount: model.countParams(),
    epochs,
    trainedAt: new Date().toISOString(),
    trainingSource,
    labelMethodNote,
    trainSamples: trainSamples.length,
    valSamples: valSamples.length,
    classDistribution,
    finalTrainAcc: last.acc,
    finalValAcc: accuracy,
    finalTrainLoss: last.loss,
    finalValLoss: last.valLoss,
    epochHistory,
    confusionMatrix,
    classMetrics,
    weightSpecs,
    weightDataBase64,
  };

  return { model, artifact };
}
