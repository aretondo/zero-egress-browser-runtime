import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const RankingEngine = require('../static/js/ranking.js');

const SAMPLE_ENTRIES = [
  {
    filename: 'a_xeon_1.json',
    mtimeEpoch: 100,
    datasetPreset: 'tiers',
    suiteMode: 'full',
    deviceLabel: 'Win_28c_RTX5050',
    deviceClass: 'desktop',
    browserName: 'Chrome',
    gpuRenderer: 'NVIDIA RTX 5050',
    tiers: {
      thorax_2d: { wasm: { status: 'supported', meanMs: 630.4, casesCount: 10 } },
      skin_2d: { wasm: { status: 'supported', meanMs: 403.1, parityMatch: 10, parityTotal: 10, casesCount: 10 } },
      neuro_3d: { wasm: { status: 'supported', meanMs: 13740.5, parityMatch: 10, parityTotal: 10, casesCount: 10 } },
    },
  },
  {
    filename: 'b_xeon_2.json',
    mtimeEpoch: 200,
    datasetPreset: 'tiers',
    suiteMode: 'full',
    deviceLabel: 'Win_28c_RTX5050',
    deviceClass: 'desktop',
    browserName: 'Chrome',
    gpuRenderer: 'NVIDIA RTX 5050',
    tiers: {
      thorax_2d: { wasm: { status: 'supported', meanMs: 598.1, casesCount: 10 } },
      skin_2d: { wasm: { status: 'supported', meanMs: 373.9, parityMatch: 10, parityTotal: 10, casesCount: 10 } },
      neuro_3d: { wasm: { status: 'supported', meanMs: 13084.0, parityMatch: 10, parityTotal: 10, casesCount: 10 } },
    },
  },
  {
    filename: 'c_iphone17.json',
    mtimeEpoch: 300,
    datasetPreset: 'tiers',
    suiteMode: 'full',
    deviceLabel: 'iPhone17Pro',
    deviceClass: 'mobile',
    browserName: 'Chrome',
    gpuRenderer: 'Apple GPU',
    tiers: {
      thorax_2d: { wasm: { status: 'supported', meanMs: 383.6, casesCount: 10 } },
      skin_2d: { wasm: { status: 'supported', meanMs: 203.1, parityMatch: 10, parityTotal: 10, casesCount: 10 } },
      neuro_3d: { wasm: { status: 'supported', meanMs: 5324.6, parityMatch: 10, parityTotal: 10, casesCount: 10 } },
    },
  },
  {
    filename: 'd_iphone13_2d.json',
    mtimeEpoch: 250,
    datasetPreset: 'tiers',
    suiteMode: '2d_only',
    deviceLabel: 'iPhone_4c_AppleGPU',
    deviceClass: 'mobile',
    browserName: 'Safari',
    gpuRenderer: 'Apple GPU',
    tiers: {
      thorax_2d: { wasm: { status: 'supported', meanMs: 738.4, casesCount: 10 } },
      skin_2d: { wasm: { status: 'supported', meanMs: 358.8, parityMatch: 10, parityTotal: 10, casesCount: 10 } },
      neuro_3d: { wasm: { status: 'missing' } },
    },
  },
  {
    filename: 'e_amd_webgl_drift.json',
    mtimeEpoch: 150,
    datasetPreset: 'tiers',
    suiteMode: 'full',
    deviceLabel: 'Win_16c_AMDRadeon',
    deviceClass: 'desktop',
    browserName: 'Edge',
    gpuRenderer: 'AMD Radeon',
    tiers: {
      thorax_2d: { wasm: { status: 'supported', meanMs: 412.6, casesCount: 10 } },
      skin_2d: {
        wasm: { status: 'supported', meanMs: 226.7, parityMatch: 10, parityTotal: 10, casesCount: 10 },
        webgl: { status: 'supported', meanMs: 149.4, parityMatch: 3, parityTotal: 10, casesCount: 10 },
      },
      neuro_3d: { wasm: { status: 'supported', meanMs: 8451.8, parityMatch: 10, parityTotal: 10, casesCount: 10 } },
    },
  },
];

test('RankingEngine ordena Neuro 3D deduplicando melhor run por (Dispositivo+Navegador)', () => {
  const ranked = RankingEngine.filterAndRankEntries(SAMPLE_ENTRIES, {
    examType: 'neuro_3d',
    tier: 'wasm',
    dataset: 'tiers',
    dedupe: 'best_per_device_browser',
  });
  assert.equal(ranked.length, 3);
  assert.equal(ranked[0].deviceLabel, 'iPhone17Pro');
  assert.equal(ranked[0].primaryMetric.meanMs, 5324.6);
  assert.equal(ranked[1].deviceLabel, 'Win_16c_AMDRadeon');
  assert.equal(ranked[2].deviceLabel, 'Win_28c_RTX5050');
  assert.equal(ranked[2].primaryMetric.meanMs, 13084.0);
  assert.equal(ranked[2].runCountInGroup, 2);
});

test('RankingEngine filtra por classe de dispositivo, exame 2D e paridade 100%', () => {
  const mobileThorax = RankingEngine.filterAndRankEntries(SAMPLE_ENTRIES, {
    examType: 'thorax_2d',
    deviceClass: 'mobile',
    dedupe: 'all',
  });
  assert.equal(mobileThorax.length, 2);
  assert.equal(mobileThorax[0].deviceLabel, 'iPhone17Pro');
  assert.equal(mobileThorax[1].deviceLabel, 'iPhone_4c_AppleGPU');

  const webglParityOnly = RankingEngine.filterAndRankEntries(SAMPLE_ENTRIES, {
    examType: 'skin_2d',
    tier: 'webgl',
    parityOnly: true,
    dedupe: 'all',
  });
  assert.equal(webglParityOnly.length, 0);

  const composite = RankingEngine.filterAndRankEntries(SAMPLE_ENTRIES, {
    examType: 'composite',
    tier: 'wasm',
    dedupe: 'best_per_device_browser',
  });
  assert.equal(composite[0].deviceLabel, 'iPhone17Pro');
  assert.equal(composite[0].primaryMetric.meanMs, 5911.3);

  const stats = RankingEngine.computeSummaryStats(composite);
  assert.equal(stats.count, 3);
  assert.equal(stats.leader.deviceLabel, 'iPhone17Pro');
  assert.equal(stats.parityVerifiedCount, 3);
});
