/**
 * BenchmarkUtils - Funções puras de estatística, paridade numérica e governança (UMD: Browser + Node.js).
 * Zero dependências externas e zero acesso ao DOM para permitir testes unitários nativos (`node --test`).
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.BenchmarkUtils = factory();
  }
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  const BENCHMARK_CONFIG = Object.freeze({
    runs2d: 5,
    runs3d: 2,
    fpsFrames: 30,
    suiteModes: Object.freeze({
      FULL: 'full',
      ONLY_2D: '2d_only'
    }),
    datasetPresets: Object.freeze({
      CANONICAL: 'canonical',
      PUBLIC: 'public',
      COHORT30: 'cohort30',
      TIERS: 'tiers'
    }),
    series57Id: 'Series_280d3431-7404fb38-0571ceba-d8eb14de-24ec440e',
    series567Id: 'Series_eb7338c3-26df2a5f-d55e09aa-c134e714-0a547fae',
    seriesPublic42Id: 'Series_TCIA_AntiPD1_HeadCT_42f',
    publicExams2d: Object.freeze({
      thorax_luana_2d: Object.freeze({
        examFile: 'MCUCXR_0001_0.png',
        examUrl: '/static/example_exams/MCUCXR_0001_0.png'
      }),
      skin_melanoma_2d: Object.freeze({
        examFile: 'ISIC_0024211.jpg',
        examUrl: '/static/example_exams/ISIC_0024211.jpg'
      })
    }),
    defaultVoxelVolCm3: 0.000563,
    defaultVoxelSpacing: Object.freeze([0.926, 0.926, 0.656]),
    pipelines2d: Object.freeze([
      Object.freeze({
        key: 'thorax_luana_2d',
        stepLabel: '1/3 Carregando Tórax 2D',
        title: 'Tórax 2D (LuAna DenseNet-169)',
        modelFile: 'torax_cxr_selfcontained.onnx',
        modelUrl: '/static/models/torax_cxr_selfcontained.onnx',
        examFile: 'rx_14bf8de766.jpg',
        examUrl: '/static/example_exams/rx_14bf8de766.jpg',
        runs: 5,
        tensorOptions: Object.freeze({}),
        fhirContext: Object.freeze({ id: 'bench-cxr', modality: 'CR' }),
        hasPostprocess: true
      }),
      Object.freeze({
        key: 'skin_melanoma_2d',
        stepLabel: '2/3 Carregando Dermatologia 2D',
        title: 'Dermato 2D (EfficientNet-B4)',
        modelFile: 'melanoma_clinical_selfcontained.onnx',
        modelUrl: '/static/models/melanoma_clinical_selfcontained.onnx',
        examFile: 'dermato_clinica.jpg',
        examUrl: '/static/example_exams/dermato_clinica.jpg',
        runs: 5,
        tensorOptions: Object.freeze({
          targetWidth: 380,
          targetHeight: 380,
          normalization: 'imagenet',
          layout: 'NHWC'
        }),
        fhirContext: Object.freeze({ id: 'bench-skin', modality: 'XC', bodyPart: 'SKIN' }),
        hasPostprocess: false
      })
    ]),
    neuroModelFile: 'neuro_ct_selfcontained.onnx',
    neuroModelUrl: '/static/models/neuro_ct_selfcontained.onnx'
  });

  /**
   * Estatísticas descritivas (média, mediana, desvio-padrão amostral, min e max).
   */
  function stats(arr) {
    if (!Array.isArray(arr) || arr.length === 0) {
      throw new Error('stats() requer um array numérico não vazio.');
    }
    const n = arr.length;
    const sorted = [...arr].sort((a, b) => a - b);
    const mean = arr.reduce((a, b) => a + b, 0) / n;
    const mid = Math.floor(n / 2);
    const median = n % 2 !== 0 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
    const variance = n > 1 ? arr.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1) : 0;
    return {
      runs: n,
      runs_ms: arr.map(v => Number(v.toFixed(2))),
      mean_ms: Number(mean.toFixed(2)),
      median_ms: Number(median.toFixed(2)),
      std_ms: Number(Math.sqrt(variance).toFixed(2)),
      min_ms: Number(sorted[0].toFixed(2)),
      max_ms: Number(sorted[n - 1].toFixed(2))
    };
  }

  /**
   * Checksum determinístico FNV-1a 32 bits sobre máscara binária (0 vs >0) para auditar Dice = 1.0000.
   */
  function fnv1a32Hex(mask) {
    let hash = 0x811c9dc5;
    for (let i = 0; i < mask.length; i++) {
      hash ^= mask[i] ? 1 : 0;
      hash = Math.imul(hash, 0x01000193);
    }
    return (hash >>> 0).toString(16).padStart(8, '0');
  }

  /**
   * Contagem exata de voxels ativos (> 0) na máscara volumétrica.
   */
  function countPositiveVoxels(mask) {
    let count = 0;
    for (let i = 0; i < mask.length; i++) {
      if (mask[i]) count++;
    }
    return count;
  }

  function extractShortGpuTag(renderer) {
    if (!renderer || typeof renderer !== 'string') return 'NoWebGL';
    const angleMatch = renderer.match(/ANGLE \([^,]+,\s*([^,(]+)/);
    let gpu = angleMatch ? angleMatch[1].trim() : renderer;
    gpu = gpu
      .replace(/NVIDIA GeForce /i, '')
      .replace(/Intel\(R\) /i, '')
      .replace(/Direct3D.*$/i, '')
      .replace(/OpenGL.*$/i, '')
      .replace(/\s+/g, '')
      .slice(0, 24);
    return gpu || 'GPU';
  }

  function suggestDefaultDeviceLabel({ hostname, isLocal, clientDevice, cores, webglRenderer, userAgent, platform }) {
    const gpuTag = extractShortGpuTag(webglRenderer);
    const threadTag = cores || '?';
    if (isLocal) {
      return `${hostname || 'LocalHost'}_${threadTag}c_${gpuTag}`;
    }
    const ua = userAgent || '';
    const osTag = /Android/i.test(ua)
      ? (clientDevice && clientDevice !== 'Android Device' ? clientDevice : `Android_${gpuTag}`)
      : /Windows/i.test(ua)
        ? `Win_${threadTag}c_${gpuTag}`
        : `${platform || 'Client'}_${threadTag}c_${gpuTag}`;
    return osTag.replace(/\s+/g, '_');
  }

  function extractModelGovernance(loadTel, totalLoadMs) {
    const t = loadTel || {};
    return {
      cache_hit: Boolean(t.cacheHit),
      ota_updated: Boolean(t.otaUpdated),
      model_io_ms: t.modelIoMs ?? null,
      sha256_verify_ms: t.sha256VerifyMs ?? null,
      model_sha256: t.modelSha256 ?? null,
      server_expected_sha256: t.serverExpectedSha256 ?? null,
      sha256_verified: Boolean(t.sha256Verified),
      session_compile_ms: t.compileMs ?? totalLoadMs,
      model_bytes: t.modelBytes ?? null
    };
  }

  function normalizeSuiteMode(rawMode) {
    const val = String(rawMode || '').trim().toLowerCase();
    if (val === '2d' || val === BENCHMARK_CONFIG.suiteModes.ONLY_2D) {
      return BENCHMARK_CONFIG.suiteModes.ONLY_2D;
    }
    return BENCHMARK_CONFIG.suiteModes.FULL;
  }

  function normalizeDatasetPreset(rawPreset) {
    const val = String(rawPreset || '').trim().toLowerCase();
    if (val === BENCHMARK_CONFIG.datasetPresets.TIERS || val === 'all_tiers') {
      return BENCHMARK_CONFIG.datasetPresets.TIERS;
    }
    if (val === BENCHMARK_CONFIG.datasetPresets.COHORT30 || val === 'public_cohort_30') {
      return BENCHMARK_CONFIG.datasetPresets.COHORT30;
    }
    if (val === BENCHMARK_CONFIG.datasetPresets.PUBLIC) {
      return BENCHMARK_CONFIG.datasetPresets.PUBLIC;
    }
    return BENCHMARK_CONFIG.datasetPresets.CANONICAL;
  }

  /**
   * Resumo descritivo com intervalo de confiança 95% (t de Student bilateral) para coortes N>=2.
   */
  function summarizeCohort(arr) {
    const base = stats(arr);
    const n = base.runs;
    // Valores críticos t_{0.975, df} pré-computados para df=1..14 (N=2..15)
    const tTable = {
      1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706,
      6: 2.4469, 7: 2.3646, 8: 2.3060, 9: 2.2622, 10: 2.2281,
      11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448
    };
    const tCrit = n > 1 ? (tTable[n - 1] || 1.96) : 0;
    const se = n > 1 ? base.std_ms / Math.sqrt(n) : 0;
    const half = Number((tCrit * se).toFixed(2));
    return {
      ...base,
      ci95_half_ms: half,
      ci95_low_ms: Number((base.mean_ms - half).toFixed(2)),
      ci95_high_ms: Number((base.mean_ms + half).toFixed(2))
    };
  }

  function getPipelines2dForPreset(rawPreset) {
    if (normalizeDatasetPreset(rawPreset) !== BENCHMARK_CONFIG.datasetPresets.PUBLIC) {
      return BENCHMARK_CONFIG.pipelines2d;
    }
    return BENCHMARK_CONFIG.pipelines2d.map((spec) => {
      const pub = BENCHMARK_CONFIG.publicExams2d[spec.key];
      return pub ? { ...spec, examFile: pub.examFile, examUrl: pub.examUrl } : spec;
    });
  }

  function detectBrowserEngine(userAgent) {
    const ua = String(userAgent || '');
    const edgeMatch = ua.match(/(?:Edg|EdgA|EdgiOS)\/([\d.]+)/);
    if (edgeMatch) {
      return { name: 'Edge', version: edgeMatch[1], engine: 'Blink', tag: 'edge' };
    }
    const ffMatch = ua.match(/(?:Firefox|FxiOS)\/([\d.]+)/);
    if (ffMatch) {
      return { name: 'Firefox', version: ffMatch[1], engine: 'Gecko', tag: 'firefox' };
    }
    const chromeMatch = ua.match(/(?:Chrome|CriOS|Chromium)\/([\d.]+)/);
    if (chromeMatch && !/OPR\//.test(ua)) {
      return { name: 'Chrome', version: chromeMatch[1], engine: 'Blink', tag: 'chrome' };
    }
    const safariMatch = ua.match(/Version\/([\d.]+).*Safari\//);
    if (safariMatch || (/Safari\//.test(ua) && !/Chrome|Chromium|Edg|Android/i.test(ua))) {
      return { name: 'Safari', version: safariMatch ? safariMatch[1] : '', engine: 'WebKit', tag: 'safari' };
    }
    return { name: 'Unknown', version: '', engine: 'Unknown', tag: 'browser' };
  }

  function buildReportFilename({ deviceLabel, clientDevice, hostname, browserTag, suiteMode, datasetPreset, is567Series, timestampIso }) {
    const rawLabel = deviceLabel || clientDevice || hostname || 'unknown';
    const safeHost = String(rawLabel).replace(/[^a-zA-Z0-9._-]+/g, '_').replace(/^_+|_+$/g, '') || 'unknown';
    const normBrowser = String(browserTag || '').trim().toLowerCase().replace(/[^a-z0-9_-]+/g, '');
    const engineTag = (normBrowser && normBrowser !== 'chrome') ? `_${normBrowser}` : '';
    const mode = normalizeSuiteMode(suiteMode);
    const preset = normalizeDatasetPreset(datasetPreset);
    const presetTag = preset === BENCHMARK_CONFIG.datasetPresets.TIERS
      ? '_tiers'
      : (preset === BENCHMARK_CONFIG.datasetPresets.COHORT30
        ? '_cohort30'
        : (preset === BENCHMARK_CONFIG.datasetPresets.PUBLIC ? '_public' : ''));
    const scopeTag = mode === BENCHMARK_CONFIG.suiteModes.ONLY_2D
      ? '_2d_only'
      : ((preset === BENCHMARK_CONFIG.datasetPresets.COHORT30 || preset === BENCHMARK_CONFIG.datasetPresets.TIERS || !is567Series) ? '' : '_567slices');
    const tsTag = (timestampIso || new Date().toISOString()).replace(/[:.]/g, '-').slice(0, 19);
    return `browser_${safeHost}${engineTag}${presetTag}${scopeTag}_${tsTag}.json`;
  }

  return {
    BENCHMARK_CONFIG,
    stats,
    summarizeCohort,
    fnv1a32Hex,
    countPositiveVoxels,
    extractShortGpuTag,
    suggestDefaultDeviceLabel,
    detectBrowserEngine,
    extractModelGovernance,
    normalizeSuiteMode,
    normalizeDatasetPreset,
    getPipelines2dForPreset,
    buildReportFilename
  };
}));
