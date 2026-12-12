import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import { PNG } from 'pngjs';
import * as tf from '@tensorflow/tfjs';
import {
  getActiveModelArtifact,
  predictCandidatesWithMl,
} from './lunarMlEngine';
import { hydrateModelFromArtifact } from './modelBuilder';
import {
  CNN_CHANNELS,
  PATCH_SIZE,
  TABULAR_FEATURE_COUNT,
} from './lunarMlTypes';
import {
  computeImageFeatureFields,
  extractCnnPatch,
  extractTabularFromCnnPatch,
} from './patchFeatures';
import { PRETRAINED_CNN_ARTIFACT, PRETRAINED_MLP_ARTIFACT } from './pretrainedWeights';

test('pretrained CNN and MLP artifacts hydrate cleanly with real trained weights', async () => {
  await tf.setBackend('cpu');
  await tf.ready();

  const cnn = hydrateModelFromArtifact(PRETRAINED_CNN_ARTIFACT);
  assert.equal(cnn.countParams(), PRETRAINED_CNN_ARTIFACT.paramCount);
  assert.ok(PRETRAINED_CNN_ARTIFACT.paramCount > 5000, 'CNN must have >5k parameters');
  assert.ok(PRETRAINED_CNN_ARTIFACT.finalValAcc >= 0.9, 'CNN held-out val acc should be >= 90%');
  assert.equal(PRETRAINED_CNN_ARTIFACT.confusionMatrix.length, 3);
  cnn.dispose();

  const mlp = hydrateModelFromArtifact(PRETRAINED_MLP_ARTIFACT);
  assert.equal(mlp.countParams(), PRETRAINED_MLP_ARTIFACT.paramCount);
  assert.ok(PRETRAINED_MLP_ARTIFACT.paramCount > 100, 'MLP must have >100 parameters');
  assert.ok(PRETRAINED_MLP_ARTIFACT.finalValAcc >= 0.9, 'MLP held-out val acc should be >= 90%');
  mlp.dispose();
});

test('patch and tabular feature extractors yield finite exact shapes', () => {
  const png = PNG.sync.read(fs.readFileSync('src/assets/lunar/strip_main.png'));
  const rgba = new Uint8Array(png.data.buffer, png.data.byteOffset, png.data.byteLength);
  const fields = computeImageFeatureFields(rgba, png.width, png.height);
  const patch = extractCnnPatch(fields, png.width / 2, png.height / 2, 18);
  assert.equal(patch.length, PATCH_SIZE * PATCH_SIZE * CNN_CHANNELS);
  for (const v of patch) {
    assert.ok(Number.isFinite(v), 'CNN patch value must be finite');
  }
  const tab = extractTabularFromCnnPatch(patch);
  assert.equal(tab.length, TABULAR_FEATURE_COUNT);
  for (const v of tab) {
    assert.ok(Number.isFinite(v), 'Tabular feature value must be finite');
  }
});

test('live TensorFlow.js inference produces valid softmax probabilities for CNN and MLP', async () => {
  await tf.setBackend('cpu');
  await tf.ready();

  const png = PNG.sync.read(fs.readFileSync('src/assets/lunar/strip_main.png'));
  const rgba = new Uint8Array(png.data.buffer, png.data.byteOffset, png.data.byteLength);
  const queries = [
    { cxPx: png.width * 0.25, cyPx: png.height * 0.35, windowPx: 18 },
    { cxPx: png.width * 0.55, cyPx: png.height * 0.5, windowPx: 24 },
    { cxPx: png.width * 0.78, cyPx: png.height * 0.7, windowPx: 18 },
  ];

  for (const kind of ['cnn', 'mlp'] as const) {
    const res = await predictCandidatesWithMl(rgba, png.width, png.height, queries, kind);
    assert.equal(res.predictions.length, 3);
    assert.equal(res.artifact.modelId, getActiveModelArtifact(kind).modelId);
    for (const p of res.predictions) {
      const sum = p.probabilities.regolith + p.probabilities.boulder + p.probabilities.crater;
      assert.ok(Math.abs(sum - 1) < 0.02, `Softmax probs should sum to ~1, got ${sum}`);
      assert.ok(['regolith', 'boulder', 'crater'].includes(p.predictedClass));
      assert.ok(p.confidence >= 0.3 && p.confidence <= 1);
    }
  }
});
