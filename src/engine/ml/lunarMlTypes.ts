export type MlClassLabel = 'regolith' | 'boulder' | 'crater';

export type MlModelKind = 'cnn' | 'mlp';

export type DetectorMode = 'hybrid-cnn' | 'hybrid-mlp' | 'photometric';

export const ML_CLASSES: readonly MlClassLabel[] = ['regolith', 'boulder', 'crater'] as const;

export const PATCH_SIZE = 16;
export const CNN_CHANNELS = 3; // [normLum, localContrast, gradMag]
export const TABULAR_FEATURE_COUNT = 8;

export interface WeightTensorSpec {
  name: string;
  shape: number[];
  offset: number; // float32 element offset
  length: number; // float32 element count
}

export interface TrainingEpochMetric {
  epoch: number;
  loss: number;
  acc: number;
  valLoss: number;
  valAcc: number;
}

export interface ClassScoreMetric {
  label: MlClassLabel;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface TrainedModelArtifact {
  modelId: string;
  displayName: string;
  kind: MlModelKind;
  architectureSummary: string;
  framework: string;
  classes: MlClassLabel[];
  inputShape: number[];
  paramCount: number;
  epochs: number;
  trainedAt: string;
  trainingSource: string;
  labelMethodNote: string;
  trainSamples: number;
  valSamples: number;
  classDistribution: Record<MlClassLabel, number>;
  finalTrainAcc: number;
  finalValAcc: number;
  finalTrainLoss: number;
  finalValLoss: number;
  epochHistory: TrainingEpochMetric[];
  confusionMatrix: number[][]; // [actual][predicted] 3x3
  classMetrics: ClassScoreMetric[];
  weightSpecs: WeightTensorSpec[];
  weightDataBase64: string;
}

export interface MlPrediction {
  predictedClass: MlClassLabel;
  confidence: number; // 0..1 max probability
  probabilities: Record<MlClassLabel, number>;
  modelId: string;
}

export interface ImageMlSummary {
  modelId: string;
  modelName: string;
  modelKind: MlModelKind;
  detectorMode: DetectorMode;
  inferenceMs: number;
  evaluatedBoulders: number;
  verifiedBoulders: number;
  evaluatedCraters: number;
  verifiedCraters: number;
  meanBoulderConfidence: number;
  meanCraterConfidence: number;
  heatmapDataUrl: string | null;
  gridCols: number;
  gridRows: number;
  highProbTiles: number;
}

export interface ExtractedPatchSample {
  labelIndex: number; // 0=regolith, 1=boulder, 2=crater
  label: MlClassLabel;
  cnnPatch: Float32Array; // PATCH_SIZE * PATCH_SIZE * CNN_CHANNELS
  tabularFeatures: Float32Array; // TABULAR_FEATURE_COUNT
}
