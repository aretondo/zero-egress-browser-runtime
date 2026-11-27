/**
 * Testes Unitários JavaScript (Node built-in `node --test`).
 * Cobre BenchmarkUtils (estatística, checksum FNV-1a 32-bit, contagem de voxels,
 * detecção de dispositivo/GPU, governança OTA) e módulos puros de domínio (Morphology3D, NiftiExporter, FhirRndsBuilder).
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const JS_DIR = path.resolve(__dirname, '..', 'static', 'js');

const require = createRequire(import.meta.url);
const utils = require(path.join(JS_DIR, 'benchmark-utils.js'));

function loadBrowserClassInVm(fileName, exportName) {
  const code = fs.readFileSync(path.join(JS_DIR, fileName), 'utf-8');
  const sandbox = {
    window: {},
    crypto: globalThis.crypto,
    console,
    Math,
    Date,
    Array,
    Uint8Array,
    Int32Array,
    Float32Array,
    DataView,
    ArrayBuffer,
    TextEncoder
  };
  sandbox.self = sandbox.window;
  vm.runInNewContext(code, sandbox, { filename: fileName });
  return sandbox.window[exportName];
}

// ---------------------------------------------------------------------------
// 1. BenchmarkUtils (Estatística, FNV-1a, Governança & Labels)
// ---------------------------------------------------------------------------

test('stats() calcula média, mediana (par e ímpar), DP amostral, min e max corretamente', () => {
  const odd = utils.stats([10, 30, 20]);
  assert.equal(odd.runs, 3);
  assert.equal(odd.mean_ms, 20);
  assert.equal(odd.median_ms, 20);
  assert.equal(odd.min_ms, 10);
  assert.equal(odd.max_ms, 30);
  assert.equal(odd.std_ms, 10);

  const even = utils.stats([10, 20, 30, 40]);
  assert.equal(even.median_ms, 25);

  const single = utils.stats([42.5]);
  assert.equal(single.std_ms, 0);

  assert.throws(() => utils.stats([]));
});

test('fnv1a32Hex() normaliza valores > 0 para binário 1 e distingue máscaras diferentes', () => {
  const a = new Uint8Array([0, 1, 0, 1, 0]);
  const b = new Uint8Array([0, 255, 0, 7, 0]); // quaisquer valores > 0 devem produzir o mesmo hash binário
  const c = new Uint8Array([0, 1, 1, 1, 0]);

  const ha = utils.fnv1a32Hex(a);
  const hb = utils.fnv1a32Hex(b);
  const hc = utils.fnv1a32Hex(c);

  assert.equal(ha.length, 8);
  assert.equal(ha, hb);
  assert.notEqual(ha, hc);
});

test('countPositiveVoxels() conta corretamente voxels > 0', () => {
  const mask = new Uint8Array([0, 1, 2, 0, 1, 0]);
  assert.equal(utils.countPositiveVoxels(mask), 3);
});

test('extractShortGpuTag() e suggestDefaultDeviceLabel() evitam fallback genérico', () => {
  const nvidia = utils.extractShortGpuTag('ANGLE (NVIDIA, NVIDIA GeForce RTX 5050 (0x00002D83) Direct3D11 vs_5_0)');
  assert.equal(nvidia, 'RTX5050');

  const mali = utils.extractShortGpuTag('ANGLE (ARM, Mali-G610 MC3, OpenGL ES 3.2)');
  assert.equal(mali, 'Mali-G610MC3');

  const localLabel = utils.suggestDefaultDeviceLabel({
    hostname: 'XEON',
    isLocal: true,
    cores: 28,
    webglRenderer: 'ANGLE (NVIDIA, NVIDIA GeForce RTX 5050 Direct3D11)'
  });
  assert.equal(localLabel, 'XEON_28c_RTX5050');

  const mobileLabel = utils.suggestDefaultDeviceLabel({
    hostname: 'XEON',
    isLocal: false,
    clientDevice: 'Moto Edge 40',
    cores: 8,
    webglRenderer: 'ANGLE (ARM, Mali-G610 MC3, OpenGL ES 3.2)',
    userAgent: 'Mozilla/5.0 (Linux; Android 14)',
    platform: 'Linux armv81'
  });
  assert.equal(mobileLabel, 'Moto_Edge_40');
});

test('extractModelGovernance() preenche flags OTA e SHA-256 com defaults seguros', () => {
  const gov = utils.extractModelGovernance({
    cacheHit: true,
    otaUpdated: false,
    modelIoMs: 120.5,
    sha256VerifyMs: 45.2,
    modelSha256: 'abc',
    serverExpectedSha256: 'abc',
    sha256Verified: true,
    compileMs: 500,
    modelBytes: 1024
  }, 620);
  assert.equal(gov.cache_hit, true);
  assert.equal(gov.sha256_verified, true);
  assert.equal(gov.session_compile_ms, 500);

  const emptyGov = utils.extractModelGovernance(null, 999);
  assert.equal(emptyGov.cache_hit, false);
  assert.equal(emptyGov.sha256_verified, false);
  assert.equal(emptyGov.session_compile_ms, 999);
});

test('BENCHMARK_CONFIG aponta estritamente para os exames e séries canônicas', () => {
  const cfg = utils.BENCHMARK_CONFIG;
  assert.equal(cfg.pipelines2d.length, 2);
  assert.equal(cfg.pipelines2d[0].examFile, 'rx_14bf8de766.jpg');
  assert.equal(cfg.pipelines2d[1].examFile, 'dermato_clinica.jpg');
  assert.ok(cfg.series57Id.startsWith('Series_280d3431'));
  assert.ok(cfg.series567Id.startsWith('Series_eb7338c3'));
  assert.equal(cfg.suiteModes.FULL, 'full');
  assert.equal(cfg.suiteModes.ONLY_2D, '2d_only');
});

test('normalizeSuiteMode() e buildReportFilename() respeitam 2d_only vs 567slices e sanitizam nome', () => {
  assert.equal(utils.normalizeSuiteMode('2d'), '2d_only');
  assert.equal(utils.normalizeSuiteMode('2d_only'), '2d_only');
  assert.equal(utils.normalizeSuiteMode('FULL'), 'full');
  assert.equal(utils.normalizeSuiteMode('unexpected'), 'full');

  const ts = '2026-11-18T22:10:05.123Z';
  assert.equal(
    utils.buildReportFilename({ deviceLabel: 'Moto E7 / Android', suiteMode: '2d_only', is567Series: true, timestampIso: ts }),
    'browser_Moto_E7_Android_2d_only_2026-11-18T22-10-05.json'
  );
  assert.equal(
    utils.buildReportFilename({ deviceLabel: 'Win_8c_Intel', suiteMode: 'full', is567Series: true, timestampIso: ts }),
    'browser_Win_8c_Intel_567slices_2026-11-18T22-10-05.json'
  );
  assert.equal(
    utils.buildReportFilename({ deviceLabel: 'XEON', suiteMode: 'full', is567Series: false, timestampIso: ts }),
    'browser_XEON_2026-11-18T22-10-05.json'
  );
  assert.equal(
    utils.buildReportFilename({ deviceLabel: 'XEON', suiteMode: 'full', datasetPreset: 'public', is567Series: false, timestampIso: ts }),
    'browser_XEON_public_2026-11-18T22-10-05.json'
  );
  assert.equal(
    utils.buildReportFilename({ deviceLabel: 'Moto E7', suiteMode: '2d_only', datasetPreset: 'public', is567Series: false, timestampIso: ts }),
    'browser_Moto_E7_public_2d_only_2026-11-18T22-10-05.json'
  );

  assert.equal(utils.normalizeDatasetPreset('PUBLIC'), 'public');
  assert.equal(utils.normalizeDatasetPreset('cohort30'), 'cohort30');
  assert.equal(utils.normalizeDatasetPreset('public_cohort_30'), 'cohort30');
  assert.equal(utils.normalizeDatasetPreset('tiers'), 'tiers');
  assert.equal(utils.normalizeDatasetPreset('all_tiers'), 'tiers');
  assert.equal(utils.normalizeDatasetPreset('other'), 'canonical');
  assert.equal(
    utils.buildReportFilename({ deviceLabel: 'XEON', suiteMode: 'full', datasetPreset: 'cohort30', is567Series: false, timestampIso: ts }),
    'browser_XEON_cohort30_2026-11-18T22-10-05.json'
  );
  assert.equal(
    utils.buildReportFilename({ deviceLabel: 'XEON', suiteMode: 'full', datasetPreset: 'tiers', is567Series: false, timestampIso: ts }),
    'browser_XEON_tiers_2026-11-18T22-10-05.json'
  );
  assert.equal(
    utils.buildReportFilename({ deviceLabel: 'Moto E7', suiteMode: '2d_only', datasetPreset: 'tiers', is567Series: false, timestampIso: ts }),
    'browser_Moto_E7_tiers_2d_only_2026-11-18T22-10-05.json'
  );
  const cStats = utils.summarizeCohort([10, 12, 14, 16, 18, 20, 22, 24, 26, 28]);
  assert.equal(cStats.runs, 10);
  assert.equal(cStats.mean_ms, 19);
  assert.ok(cStats.ci95_low_ms < cStats.mean_ms && cStats.ci95_high_ms > cStats.mean_ms);
  const pubPipes = utils.getPipelines2dForPreset('public');
  assert.equal(pubPipes[0].examFile, 'MCUCXR_0001_0.png');
  assert.equal(pubPipes[1].examFile, 'ISIC_0024211.jpg');
});

test('DicomLoader.readDicomHeaderPrefix decodifica Implicit VR Little Endian e SQ indefinida (TCIA)', async (t) => {
  const dcmPath = path.resolve(
    __dirname,
    '..',
    'example_exams',
    'TC_Cranio',
    'Series_TCIA_AntiPD1_HeadCT_42f',
    '00000001.dcm'
  );
  if (!fs.existsSync(dcmPath)) {
    t.skip('Public TCIA DICOM slice not provisioned locally; see static/example_exams/README.md');
    return;
  }
  const sandbox = {
    window: {},
    console,
    Math,
    Date,
    Array,
    Map,
    Set,
    Object,
    Number,
    String,
    Error,
    Uint8Array,
    DataView,
    ArrayBuffer,
    parseInt,
    parseFloat
  };
  sandbox.self = sandbox.window;
  const loaderCode = fs.readFileSync(path.join(JS_DIR, 'dicom-loader.js'), 'utf-8');
  vm.runInNewContext(loaderCode, sandbox, { filename: 'dicom-loader.js' });
  const DicomLoader = sandbox.window.DicomLoader;
  const loader = new DicomLoader();

  const rawBuf = fs.readFileSync(dcmPath);
  const mockFile = {
    name: '00000001.dcm',
    slice(start, end) {
      const sub = rawBuf.subarray(start, end);
      return {
        async arrayBuffer() {
          return sub.buffer.slice(sub.byteOffset, sub.byteOffset + sub.byteLength);
        }
      };
    }
  };

  const meta = await loader.readDicomHeaderPrefix(mockFile);
  assert.ok(meta);
  assert.equal(meta.transferSyntaxUID, '1.2.840.10008.1.2');
  assert.equal(meta.pixelRepresentation, 0);
  assert.equal(meta.rescaleIntercept, -1024);
  assert.equal(meta.rescaleSlope, 1);
  assert.equal(meta.rows, 512);
  assert.equal(meta.cols, 512);
  assert.equal(meta.z, -155.4);
  assert.equal(meta.instanceNumber, 9);
});

// ---------------------------------------------------------------------------
// 2. Módulos de Domínio (Morphology3D, NiftiExporter, FhirRndsBuilder)
// ---------------------------------------------------------------------------

test('Morphology3D garante invariante de contenção ventricular dentro do cérebro', () => {
  const Morphology3D = loadBrowserClassInVm('morphology-3d.js', 'Morphology3D');
  const S = 16;
  const brain = new Uint8Array(S * S * S);
  const ventr = new Uint8Array(S * S * S);

  for (let z = 4; z <= 11; z++) {
    for (let y = 4; y <= 11; y++) {
      for (let x = 4; x <= 11; x++) {
        brain[z * S * S + y * S + x] = 1;
        if (z >= 6 && z <= 9 && y >= 6 && y <= 9 && x >= 6 && x <= 9) {
          ventr[z * S * S + y * S + x] = 1;
        }
      }
    }
  }

  // Ruído isolado fora do parênquima deve ser filtrado pelo maior componente conexo
  brain[0] = 1;
  ventr[1] = 1;

  const out = Morphology3D.postProcessBrainAndVentricles(brain, ventr, S);
  assert.ok(out.brainVoxelCount >= 500);
  assert.ok(out.ventricleVoxelCount >= 64);
  assert.equal(out.brainMask[0], 0);
  assert.equal(out.ventricleMask[1], 0);
  for (let i = 0; i < S * S * S; i++) {
    if (out.ventricleMask[i] === 1) {
      assert.equal(out.brainMask[i], 1);
    }
  }
});

test('NiftiExporter gera header NIfTI-1 válido de 352 bytes + payload exato', () => {
  const NiftiExporter = loadBrowserClassInVm('nifti-exporter.js', 'NiftiExporter');
  const S = 8;
  const total = S * S * S;
  const brain = new Uint8Array(total).fill(1);
  const ventr = new Uint8Array(total);
  ventr[0] = 1;

  const buf = NiftiExporter.buildSegmentationNiftiBuffer({
    brainMask: brain,
    ventricleMask: ventr,
    roiMask: null,
    size: S,
    voxelSpacing: [1.0, 1.0, 1.0]
  });

  assert.equal(buf.byteLength, 352 + total);
  const view = new DataView(buf);
  assert.equal(view.getInt32(0, true), 348); // sizeof_hdr padrão NIfTI-1
  assert.equal(String.fromCharCode(...new Uint8Array(buf, 344, 4)), 'n+1\0');
  const payload = new Uint8Array(buf, 352);
  assert.equal(payload[0], 2); // ventrículo sobrepõe cérebro com label 2
  assert.equal(payload[1], 1); // parênquima com label 1
});

test('FhirRndsBuilder constrói Bundles FHIR R4 Modelos 1 e 2 válidos', () => {
  const FhirRndsBuilder = loadBrowserClassInVm('fhir-rnds-builder.js', 'FhirRndsBuilder');
  const fhir = new FhirRndsBuilder();

  const m1 = fhir.buildModel1ImagingStudy({ id: 'test-study', modality: 'CR' });
  assert.equal(m1.resourceType, 'Bundle');
  assert.equal(m1.type, 'transaction');
  assert.ok(m1.entry.some(e => e.resource.resourceType === 'ImagingStudy'));
  assert.ok(m1.entry.some(e => e.resource.resourceType === 'DiagnosticReport'));

  const m2 = fhir.buildModel2AiObservation(
    {
      type: '2D_CLASSIFICATION_HEATMAP',
      tbScore: 0.2893,
      findings: [{ name: 'Tuberculose', radlexCode: 'RID3456', probability: 0.2893, detected: false }]
    },
    { id: 'test-study', modality: 'CR' },
    { model_name: 'LuAna', version: '2.0.0' },
    { executionProvider: 'wasm', inferenceMs: 500 }
  );
  assert.equal(m2.resourceType, 'Bundle');
  assert.ok(m2.entry.some(e => e.resource.resourceType === 'Device'));
  assert.ok(m2.entry.some(e => e.resource.resourceType === 'Observation'));
  assert.ok(m2.entry.some(e => e.resource.resourceType === 'Provenance'));
});

test('DicomVolumeBuilder.resizeSliceTo256 preserva matriz retangular (612x512 -> 256x256)', () => {
  const DicomVolumeBuilder = loadBrowserClassInVm('dicom-volume-builder.js', 'DicomVolumeBuilder');
  const srcRows = 612, srcCols = 512;
  const src = new Float32Array(srcRows * srcCols);
  // Preenche apenas as linhas finais (>512) para validar ausencia de truncamento
  for (let y = 550; y < srcRows; y++) {
    for (let x = 0; x < srcCols; x++) {
      src[y * srcCols + x] = 200.0;
    }
  }
  const dst = new Float32Array(256 * 256);
  DicomVolumeBuilder.resizeSliceTo256(src, srcRows, srcCols, dst, 0);
  assert.ok(dst[255 * 256 + 128] > 190.0);
  assert.equal(dst[10 * 256 + 128], 0.0);
});

test('UniversalEdgeEngine.loadModel({ forceProvider }) falha explicitamente sem fallback silencioso', async () => {
  const code = fs.readFileSync(path.join(JS_DIR, 'universal-edge-engine.js'), 'utf-8');
  const dummyBuf = new Uint8Array(64).buffer;
  const sandbox = {
    window: {},
    console: { log() {}, warn() {}, error() {} },
    TextDecoder,
    TextEncoder,
    Uint8Array,
    Float32Array,
    Math,
    performance: { now: () => 10 },
    navigator: { hardwareConcurrency: 4 },
    crossOriginIsolated: true,
    ort: {
      env: { wasm: {} },
      InferenceSession: {
        async create(_buf, opts) {
          if (opts.executionProviders[0] === 'webgl') {
            throw new Error("cannot resolve operator 'ReduceSum'");
          }
          return { inputNames: ['x'], outputNames: ['y'] };
        }
      }
    }
  };
  sandbox.self = sandbox.window;
  vm.runInNewContext(`${code}\nwindow.UniversalEdgeEngine = UniversalEdgeEngine;`, sandbox);
  const Engine = sandbox.window.UniversalEdgeEngine;
  const eng = new Engine();
  eng.fetchServerModelMetadata = async () => null;
  eng.getModelFromCache = async () => dummyBuf;

  await assert.rejects(
    () => eng.loadModel('/static/models/torax_cxr_selfcontained.onnx', () => {}, { forceProvider: 'webgl' }),
    /ReduceSum/
  );
  const resWasm = await eng.loadModel('/static/models/torax_cxr_selfcontained.onnx', () => {}, { forceProvider: 'wasm' });
  assert.match(resWasm.provider, /Tier 3.*Forçado/);
});

test('detectBrowserEngine() e buildReportFilename() distinguem Chrome, Edge, Firefox e Safari', () => {
  const ff = utils.detectBrowserEngine('Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:136.0) Gecko/20100101 Firefox/136.0');
  assert.equal(ff.name, 'Firefox');
  assert.equal(ff.engine, 'Gecko');
  assert.equal(ff.tag, 'firefox');

  const edge = utils.detectBrowserEngine('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/157.0.0.0 Safari/537.36 Edg/157.0.0.0');
  assert.equal(edge.name, 'Edge');
  assert.equal(edge.engine, 'Blink');
  assert.equal(edge.tag, 'edge');

  const chrome = utils.detectBrowserEngine('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/157.0.0.0 Safari/537.36');
  assert.equal(chrome.tag, 'chrome');

  const safari = utils.detectBrowserEngine('Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/605.1.15 Version/17.4 Safari/605.1.15');
  assert.equal(safari.name, 'Safari');
  assert.equal(safari.engine, 'WebKit');
  assert.equal(safari.tag, 'safari');

  const ts = '2026-11-21T10-00-00.000Z';
  assert.equal(
    utils.buildReportFilename({ deviceLabel: 'XEON_28c_RTX5050', browserTag: 'firefox', datasetPreset: 'tiers', suiteMode: 'full', timestampIso: ts }),
    'browser_XEON_28c_RTX5050_firefox_tiers_2026-11-21T10-00-00.json'
  );
  assert.equal(
    utils.buildReportFilename({ deviceLabel: 'XEON_28c_RTX5050', browserTag: 'chrome', datasetPreset: 'tiers', suiteMode: 'full', timestampIso: ts }),
    'browser_XEON_28c_RTX5050_tiers_2026-11-21T10-00-00.json'
  );
});

test('UniversalEdgeEngine usa politica padrao wasm-first e permite gpu-first legado', async () => {
  const code = fs.readFileSync(path.join(JS_DIR, 'universal-edge-engine.js'), 'utf-8');
  const dummyBuf = new Uint8Array(64).buffer;
  const calledProviders = [];
  const sandbox = {
    window: {},
    console: { log() {}, warn() {}, error() {} },
    TextDecoder,
    TextEncoder,
    Uint8Array,
    Float32Array,
    Math,
    performance: { now: () => 10 },
    navigator: { hardwareConcurrency: 4, gpu: {} },
    crossOriginIsolated: true,
    ort: {
      env: { wasm: {} },
      InferenceSession: {
        async create(_buf, opts) {
          const ep = opts.executionProviders[0];
          calledProviders.push(ep);
          if (ep === 'webgpu') throw new Error('backend not found');
          return { inputNames: ['x'], outputNames: ['y'] };
        }
      }
    }
  };
  sandbox.self = sandbox.window;
  vm.runInNewContext(`${code}\nwindow.UniversalEdgeEngine = UniversalEdgeEngine;`, sandbox);
  const Engine = sandbox.window.UniversalEdgeEngine;

  const engDefault = new Engine();
  engDefault.fetchServerModelMetadata = async () => null;
  engDefault.getModelFromCache = async () => dummyBuf;
  const resDefault = await engDefault.loadModel('/static/models/melanoma_clinical_selfcontained.onnx');
  assert.equal(calledProviders[0], 'wasm');
  assert.match(resDefault.provider, /WASM SIMD FP32/);

  calledProviders.length = 0;
  const engLegacy = new Engine({ routingPolicy: 'gpu-first' });
  engLegacy.fetchServerModelMetadata = async () => null;
  engLegacy.getModelFromCache = async () => dummyBuf;
  const resLegacy = await engLegacy.loadModel('/static/models/melanoma_clinical_selfcontained.onnx');
  assert.deepEqual(calledProviders, ['webgpu', 'webgl']);
  assert.match(resLegacy.provider, /WebGL 2\.0/);
});
