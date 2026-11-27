/**
 * BenchmarkRunner - Orquestração modular da Suíte de Benchmark In-Browser (MIDL 2027).
 * Responsabilidade Única (SRP): coordena coleta de ambiente, pipelines 2D parametrizados (DRY),
 * pipeline 3D volumétrico + Slicer WebGL, paridade numérica, FHIR WebCrypto SHA-256 e salvamento.
 */
(function (root) {
  'use strict';

  const U = root.BenchmarkUtils;

  function readHeapMB() {
    if (typeof performance !== 'undefined' && performance.memory) {
      return {
        used_js_heap_mb: Number((performance.memory.usedJSHeapSize / 1048576).toFixed(2)),
        total_js_heap_mb: Number((performance.memory.totalJSHeapSize / 1048576).toFixed(2)),
        limit_js_heap_mb: Number((performance.memory.jsHeapSizeLimit / 1048576).toFixed(2))
      };
    }
    return null;
  }

  function getWebGLInfo() {
    try {
      const c = document.createElement('canvas');
      const gl = c.getContext('webgl2') || c.getContext('webgl');
      if (!gl) return { supported: false };
      const dbg = gl.getExtension('WEBGL_debug_renderer_info');
      return {
        supported: true,
        version: gl.getParameter(gl.VERSION),
        vendor: dbg ? gl.getParameter(dbg.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR),
        renderer: dbg ? gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER)
      };
    } catch (e) {
      return { supported: false, error: e.message };
    }
  }

  function isLocalServerAccess() {
    const h = window.location.hostname;
    return h === '127.0.0.1' || h === 'localhost' || h === '::1';
  }

  async function getClientDeviceDescription(webglInfo) {
    const ua = navigator.userAgent;
    if (/Android/i.test(ua)) {
      try {
        if (navigator.userAgentData && typeof navigator.userAgentData.getHighEntropyValues === 'function') {
          const hi = await navigator.userAgentData.getHighEntropyValues(['model']);
          if (hi && hi.model && hi.model.trim() && hi.model.trim() !== 'K') {
            return hi.model.trim();
          }
        }
      } catch (_) {}
      const match = ua.match(/Android[^;]+; ([^;)]+)/);
      const parsed = match ? match[1].replace(/Build\/.*/, '').trim() : '';
      if (parsed && parsed !== 'K') return parsed;
      const renderer = (webglInfo && webglInfo.renderer) ? webglInfo.renderer : '';
      const gpuMatch = renderer.match(/ANGLE \([^,]+,\s*([^,)]+)/);
      if (gpuMatch && gpuMatch[1]) {
        return `Android (${gpuMatch[1].trim()})`;
      }
      return 'Android Device';
    }
    if (/iPhone|iPad|iPod/i.test(ua)) return 'Apple iOS Device';
    return 'Desktop PC / Workstation';
  }

  async function clearEngine(engine) {
    if (engine && engine.session && typeof engine.session.release === 'function') {
      try { await engine.session.release(); } catch (_) {}
    }
    if (engine) {
      engine.session = null;
      engine.isInitialized = false;
    }
  }

  async function preloadExamsAsObjectUrls(urls) {
    const t0 = performance.now();
    let totalBytes = 0;
    const objectUrls = await Promise.all(
      urls.map(async (url) => {
        const resp = await fetch(url);
        if (!resp.ok) throw new Error(`HTTP ${resp.status} ao baixar exame ${url}`);
        const blob = await resp.blob();
        totalBytes += blob.size;
        return URL.createObjectURL(blob);
      })
    );
    return {
      objectUrls,
      totalBytes,
      downloadMs: Number((performance.now() - t0).toFixed(2)),
      revokeAll: () => objectUrls.forEach(u => { try { URL.revokeObjectURL(u); } catch (_) {} })
    };
  }

  async function measureFhirBuildAndWebCryptoHash(buildFn) {
    const t0 = performance.now();
    const { m1Obj, m2Obj } = buildFn();
    const m1Str = JSON.stringify(m1Obj);
    const m2Str = JSON.stringify(m2Obj);
    const combinedPayload = `${m1Str}\n${m2Str}`;
    let payloadSha256 = null;
    if (typeof crypto !== 'undefined' && crypto.subtle && typeof crypto.subtle.digest === 'function') {
      const bytes = new TextEncoder().encode(combinedPayload);
      const digest = await crypto.subtle.digest('SHA-256', bytes);
      payloadSha256 = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, '0')).join('');
    }
    return {
      combined_bytes: m1Str.length + m2Str.length,
      build_and_webcrypto_sha256_ms: Number((performance.now() - t0).toFixed(2)),
      bundle_sha256: payloadSha256
    };
  }

  function buildSyntheticPhantomVolume256() {
    const S = 256, S2 = S * S;
    const vol = new Float32Array(S * S * S);
    for (let z = 48; z <= 204; z++) {
      const dz = (z - 126) / 68;
      const dz2 = dz * dz;
      if (dz2 > 1.0) continue;
      const zOff = z * S2;
      for (let y = 28; y <= 224; y++) {
        const dy = (y - 126) / 88;
        const dy2 = dy * dy;
        if (dz2 + dy2 > 1.0) continue;
        const rowOff = zOff + y * S;
        for (let x = 44; x <= 212; x++) {
          const dx = (x - 128) / 72;
          if (dx * dx + dy2 + dz2 <= 1.0) {
            const inVentr = (Math.abs(x - 128) > 4 && Math.abs(x - 128) < 22 && Math.abs(y - 122) < 34 && Math.abs(z - 130) < 18);
            vol[rowOff + x] = inVentr ? 32.0 : 145.0;
          }
        }
      }
    }
    return vol;
  }

  async function measure3DFps(renderer3d, frames = U.BENCHMARK_CONFIG.fpsFrames) {
    if (!renderer3d || !renderer3d.gl) return null;
    const t0 = performance.now();
    for (let i = 0; i < frames; i++) {
      renderer3d.yaw += 0.08;
      renderer3d.render();
    }
    renderer3d.gl.finish();
    const elapsedMs = performance.now() - t0;
    return {
      frames,
      total_ms: Number(elapsedMs.toFixed(2)),
      avg_frame_ms: Number((elapsedMs / frames).toFixed(2)),
      fps: Number(((frames * 1000) / Math.max(1, elapsedMs)).toFixed(1))
    };
  }

  /**
   * Pipeline 2D parametrizado único (DRY): executa Tórax 2D e Dermato 2D com a mesma rotina auditável.
   */
  async function run2DBenchmarkPipeline({ spec, stepIndex, totalSteps, viewer2d, fhir, log }) {
    log(`${stepIndex}/${totalSteps} Carregando ${spec.title} (${spec.modelFile})...`);
    const engine = new UniversalEdgeEngine();
    const tLoad0 = performance.now();
    const loadRes = await engine.loadModel(spec.modelUrl);
    const totalLoadMs = Number((performance.now() - tLoad0).toFixed(2));
    const gov = U.extractModelGovernance(loadRes.loadTelemetry, totalLoadMs);
    log(`    Provider: ${engine.activeProvider} | Modelo (${gov.cache_hit ? 'IndexedDB' : 'Wi-Fi/HTTP'}, SHA-256 ${gov.sha256_verified ? 'OK' : 'N/D'}): ${gov.model_io_ms} ms | Compile: ${gov.session_compile_ms} ms`);

    const preload = await preloadExamsAsObjectUrls([spec.examUrl]);
    log(`    Exame ${spec.examFile} baixado (${(preload.totalBytes / 1024).toFixed(1)} KB em ${preload.downloadMs} ms); executando warmup + ${spec.runs} rodadas...`);

    const preTimes = [];
    const inferTimes = [];
    const postTimes = [];
    let lastRes = null;

    try {
      await viewer2d.loadImage(preload.objectUrls[0]);
      await engine.runInference(viewer2d.getNormalizedTensorData(spec.tensorOptions));

      for (let r = 0; r < spec.runs; r++) {
        const tp0 = performance.now();
        const tensor = viewer2d.getNormalizedTensorData(spec.tensorOptions);
        const tp = performance.now() - tp0;
        const res = await engine.runInference(tensor, { externalPreprocessMs: tp });
        preTimes.push(tp);
        inferTimes.push(res.telemetry.inferenceMs);
        if (spec.hasPostprocess) postTimes.push(res.telemetry.postprocessMs);
        lastRes = res;
      }
    } finally {
      preload.revokeAll();
    }

    const fhirTel = await measureFhirBuildAndWebCryptoHash(() => ({
      m1Obj: fhir.buildModel1ImagingStudy(spec.fhirContext),
      m2Obj: fhir.buildModel2AiObservation(lastRes, spec.fhirContext, engine.metadata, lastRes.telemetry)
    }));

    const parity = spec.key === 'thorax_luana_2d'
      ? {
          probabilities: lastRes && Array.isArray(lastRes.rawProbabilities) ? lastRes.rawProbabilities : [],
          tb_score: lastRes ? lastRes.tbScore : null
        }
      : {
          probabilities: lastRes && Array.isArray(lastRes.rawProbabilities) ? lastRes.rawProbabilities : [],
          top_class: lastRes && lastRes.topFinding ? lastRes.topFinding.key : null
        };

    const result = {
      model: spec.modelFile,
      exam_file: spec.examFile,
      active_provider: engine.activeProvider,
      model_governance: gov,
      model_cache_hit: gov.cache_hit,
      model_io_ms: gov.model_io_ms,
      session_compile_ms: gov.session_compile_ms,
      model_bytes: gov.model_bytes,
      load_compile_ms: totalLoadMs,
      exam_download_ms: preload.downloadMs,
      exam_bytes: preload.totalBytes,
      preprocess: U.stats(preTimes),
      inference: U.stats(inferTimes),
      numerical_parity: parity,
      fhir_telemetry: fhirTel,
      fhir_combined_bytes: fhirTel.combined_bytes,
      heap_after: readHeapMB()
    };

    if (spec.hasPostprocess) {
      result.postprocess = U.stats(postTimes);
      result.tb_score = lastRes ? lastRes.tbScore : null;
    }

    log(`    ${spec.title} média inferência (${spec.runs} runs): ${result.inference.mean_ms} ms (± ${result.inference.std_ms} ms) | FHIR+SHA256: ${fhirTel.build_and_webcrypto_sha256_ms} ms`);
    await clearEngine(engine);
    return result;
  }

  /**
   * Pipeline 3D volumétrico completo + Slicer WebGL + NIfTI-1 + FHIR.
   */
  async function run3DBenchmarkPipeline({ renderer3d, fhir, selectedSeriesId, userSelectedDicomFiles, log }) {
    const cfg = U.BENCHMARK_CONFIG;
    log(`3/3 Carregando Neuro 3D (${cfg.neuroModelFile})...`);
    const engine = new UniversalEdgeEngine();
    const tLoad0 = performance.now();
    const loadRes = await engine.loadModel(cfg.neuroModelUrl);
    const totalLoadMs = Number((performance.now() - tLoad0).toFixed(2));
    const gov = U.extractModelGovernance(loadRes.loadTelemetry, totalLoadMs);
    log(`    Provider: ${engine.activeProvider} | Modelo (${gov.cache_hit ? 'IndexedDB' : 'Wi-Fi/HTTP'}, SHA-256 ${gov.sha256_verified ? 'OK' : 'N/D'}): ${gov.model_io_ms} ms | Compile: ${gov.session_compile_ms} ms`);

    const is567Series = selectedSeriesId.startsWith('Series_eb7338c3');
    const isPublic42Series = selectedSeriesId === cfg.seriesPublic42Id;
    let neuroInputMode = is567Series
      ? 'demo_dicom_567'
      : (isPublic42Series ? 'public_tcia_dicom_42' : 'demo_dicom_57');
    let volumeData = null;
    let voxelVolCm3 = cfg.defaultVoxelVolCm3;
    let voxelSpacing = [...cfg.defaultVoxelSpacing];
    let dicomDownloadMs = 0;
    let dicomTotalBytes = 0;
    let dicomParseMs = 0;
    let volumeBuildMs = 0;
    let sliceCount = is567Series ? 567 : (isPublic42Series ? 42 : 57);
    let totalFilesScanned = sliceCount;

    const loader = new DicomLoader();
    let volRes = null;

    if (userSelectedDicomFiles && userSelectedDicomFiles.length > 0) {
      neuroInputMode = 'user_selected_dicom';
      totalFilesScanned = userSelectedDicomFiles.length;
      const tp0 = performance.now();
      const parsed = await loader.parseUserFiles(userSelectedDicomFiles);
      dicomParseMs = Number((performance.now() - tp0).toFixed(2));
      const chosen = (parsed && parsed.series && parsed.series[0]) ? parsed.series[0] : null;
      if (chosen) {
        const tv0 = performance.now();
        volRes = await loader.getSeriesVolume3D(chosen.series_id);
        volumeBuildMs = Number((performance.now() - tv0).toFixed(2));
      }
    } else {
      try {
        const td0 = performance.now();
        volRes = await loader.loadDemoSeriesFromServer(selectedSeriesId, () => {}, { bypassCache: true });
        const ioTel = (volRes && volRes.ioTelemetry) ? volRes.ioTelemetry : null;
        if (ioTel) {
          dicomDownloadMs = ioTel.downloadMs;
          dicomTotalBytes = ioTel.totalBytesDownloaded;
          dicomParseMs = ioTel.parseMs;
          volumeBuildMs = ioTel.volumeBuildMs;
          totalFilesScanned = ioTel.sliceCount || sliceCount;
        } else {
          volumeBuildMs = Number((performance.now() - td0).toFixed(2));
        }
      } catch (err) {
        neuroInputMode = 'synthetic_phantom_256';
        log(`    Aviso: Série DICOM demo não encontrada no disco (${err.message}). Usando phantom sintético 256³.`);
      }
    }

    if (volRes && volRes.volume) {
      sliceCount = volRes.originalSlices || sliceCount;
      volumeData = volRes.volume;
      voxelVolCm3 = volRes.voxelVolumeCm3 || 0.001;
      const ps = volRes.pixelSpacing || [0.463, 0.463];
      const dx = ps[1] * 2;
      const dy = ps[0] * 2;
      const dz = Math.max(0.2, (voxelVolCm3 * 1000) / (dx * dy));
      voxelSpacing = [dx, dy, dz];
      log(`    DICOM (${sliceCount} fatias): download=${dicomDownloadMs} ms (${(dicomTotalBytes / 1048576).toFixed(1)} MB) | parse=${dicomParseMs} ms | build 256³ (CPU local)=${volumeBuildMs} ms`);
    } else {
      const tb0 = performance.now();
      volumeData = buildSyntheticPhantomVolume256();
      volumeBuildMs = Number((performance.now() - tb0).toFixed(2));
    }

    log(`    Executando warmup + ${cfg.runs3d} rodadas cronometradas de DeepCTE3D 256³ (aguarde ~8-45s)...`);
    await new Promise(r => setTimeout(r, 40));
    await engine.runInference(volumeData, { voxelVolumeCm3: voxelVolCm3 });

    const infer3dTimes = [];
    const post3dTimes = [];
    let lastNeuroRes = null;
    for (let r = 0; r < cfg.runs3d; r++) {
      const res = await engine.runInference(volumeData, { voxelVolumeCm3: voxelVolCm3 });
      infer3dTimes.push(res.telemetry.inferenceMs);
      post3dTimes.push(res.telemetry.postprocessMs);
      lastNeuroRes = res;
      log(`      Rodada ${r + 1}/${cfg.runs3d}: infer=${res.telemetry.inferenceMs} ms | pós/morph=${res.telemetry.postprocessMs} ms`);
    }

    const brainVoxels = U.countPositiveVoxels(lastNeuroRes.brainMask);
    const ventrVoxels = U.countPositiveVoxels(lastNeuroRes.ventricleMask);
    const brainMaskFnv = U.fnv1a32Hex(lastNeuroRes.brainMask);
    const ventrMaskFnv = U.fnv1a32Hex(lastNeuroRes.ventricleMask);

    const tm0 = performance.now();
    renderer3d.updateMasks(lastNeuroRes.brainMask, lastNeuroRes.ventricleMask, null);
    const meshPlusUploadMs = Number((performance.now() - tm0).toFixed(2));
    const fpsStats = await measure3DFps(renderer3d, cfg.fpsFrames);

    const tn0 = performance.now();
    const niiBuf = NiftiExporter.buildSegmentationNiftiBuffer({
      brainMask: lastNeuroRes.brainMask,
      ventricleMask: lastNeuroRes.ventricleMask,
      roiMask: null,
      extraSegments: [],
      size: 256,
      voxelSpacing
    });
    const niftiMs = Number((performance.now() - tn0).toFixed(2));

    const ctFhirTel = await measureFhirBuildAndWebCryptoHash(() => ({
      m1Obj: fhir.buildModel1ImagingStudy({ id: 'bench-ct', modality: 'CT' }),
      m2Obj: fhir.buildModel2AiObservation(lastNeuroRes, { id: 'bench-ct', modality: 'CT' }, engine.metadata, lastNeuroRes.telemetry)
    }));

    const result = {
      model: cfg.neuroModelFile,
      series_id: userSelectedDicomFiles && userSelectedDicomFiles.length > 0 ? 'user_selected' : selectedSeriesId,
      input_mode: neuroInputMode,
      slice_count: sliceCount,
      total_files_scanned: totalFilesScanned,
      active_provider: engine.activeProvider,
      model_governance: gov,
      model_cache_hit: gov.cache_hit,
      model_io_ms: gov.model_io_ms,
      session_compile_ms: gov.session_compile_ms,
      model_bytes: gov.model_bytes,
      load_compile_ms: totalLoadMs,
      dicom_download_ms: dicomDownloadMs,
      dicom_total_bytes: dicomTotalBytes,
      dicom_parse_ms: dicomParseMs,
      volume_build_ms: volumeBuildMs,
      inference: U.stats(infer3dTimes),
      morphology_postprocess: U.stats(post3dTimes),
      volumetry: {
        brain_cm3: lastNeuroRes.brainVolumeCm3,
        ventricle_cm3: lastNeuroRes.ventricleVolumeCm3,
        vic_percent: lastNeuroRes.vicPercent
      },
      numerical_parity: {
        brain_voxels: brainVoxels,
        ventricle_voxels: ventrVoxels,
        brain_mask_fnv1a: brainMaskFnv,
        ventricle_mask_fnv1a: ventrMaskFnv,
        brain_cm3: lastNeuroRes.brainVolumeCm3,
        ventricle_cm3: lastNeuroRes.ventricleVolumeCm3,
        vic_percent: lastNeuroRes.vicPercent
      },
      slicer_3d_studio_webgl: {
        mesh_extract_and_gpu_upload_ms: meshPlusUploadMs,
        mesh_stats: renderer3d.meshStats,
        webgl_render_30f: fpsStats
      },
      nifti_export: {
        time_ms: niftiMs,
        bytes_total: niiBuf.byteLength
      },
      fhir_telemetry: ctFhirTel,
      fhir_combined_bytes: ctFhirTel.combined_bytes,
      heap_after: readHeapMB()
    };

    log(`    Neuro 3D paridade: voxels=${brainVoxels}/${ventrVoxels} (FNV-1a=${brainMaskFnv}/${ventrMaskFnv}) | FHIR+SHA256=${ctFhirTel.build_and_webcrypto_sha256_ms} ms`);
    await clearEngine(engine);
    return { result, is567Series };
  }

  class BenchmarkSuiteController {
    constructor(dom) {
      this.dom = dom;
      this.userSelectedDicomFiles = null;
      this.userEditedDeviceLabel = false;
      this.lastReport = null;
      this.lastFilename = 'browser_benchmark.json';
    }

    getSuiteMode() {
      const raw = this.dom.suiteModeSelect ? this.dom.suiteModeSelect.value : U.BENCHMARK_CONFIG.suiteModes.FULL;
      return U.normalizeSuiteMode(raw);
    }

    getDatasetPreset() {
      const raw = this.dom.datasetPresetSelect
        ? this.dom.datasetPresetSelect.value
        : U.BENCHMARK_CONFIG.datasetPresets.CANONICAL;
      return U.normalizeDatasetPreset(raw);
    }

    log(msg) {
      const ts = new Date().toLocaleTimeString();
      this.dom.logEl.textContent += `\n[${ts}] ${msg}`;
      this.dom.logEl.scrollTop = this.dom.logEl.scrollHeight;
    }

    clearLog(msg) {
      const ts = new Date().toLocaleTimeString();
      this.dom.logEl.textContent = `[${ts}] ${msg}`;
    }

    async collectEnvironment() {
      let hostInfo = {};
      try {
        const r = await fetch('/api/host-info', { credentials: 'same-origin' });
        if (r.ok) hostInfo = await r.json();
      } catch (_) {}

      const webglInfo = getWebGLInfo();
      const clientDev = await getClientDeviceDescription(webglInfo);
      const browserInfo = U.detectBrowserEngine(navigator.userAgent);
      const isLocal = isLocalServerAccess() && !Boolean(hostInfo.public_only);
      const suggestedLabel = U.suggestDefaultDeviceLabel({
        hostname: hostInfo.hostname,
        isLocal,
        clientDevice: clientDev,
        cores: navigator.hardwareConcurrency,
        webglRenderer: webglInfo.renderer,
        userAgent: navigator.userAgent,
        platform: navigator.platform
      });

      if (!this.userEditedDeviceLabel) {
        this.dom.deviceLabelInput.value = suggestedLabel;
      }
      const activeDeviceLabel = this.dom.deviceLabelInput.value.trim() || suggestedLabel;
      const suiteMode = this.getSuiteMode();
      const datasetPreset = this.getDatasetPreset();

      if (!window.crossOriginIsolated) {
        if (browserInfo.tag === 'firefox' || browserInfo.tag === 'safari') {
          const httpsOrigin = `https://${window.location.hostname}:8443`;
          this.dom.originCodeText.textContent = httpsOrigin;
          const bannerDiv = this.dom.flagsBanner.querySelector('div');
          if (bannerDiv) {
            bannerDiv.innerHTML = `⚠️ <strong>Multi-core WASM e WebCrypto desativados no ${browserInfo.name} via HTTP LAN:</strong> inicie o servidor com <code>python run_poc.py --https</code> e acesse <code id="originCodeText">${httpsOrigin}/benchmark.html</code> aceitando o certificado local.`;
          }
        } else {
          this.dom.originCodeText.textContent = window.location.origin;
        }
        this.dom.flagsBanner.style.display = 'flex';
      } else {
        this.dom.flagsBanner.style.display = 'none';
      }

      const env = {
        timestamp_iso: new Date().toISOString(),
        device_label: activeDeviceLabel,
        suite_mode: suiteMode,
        dataset_preset: datasetPreset,
        access_origin: window.location.origin,
        is_lan_client: !isLocal,
        host: hostInfo,
        browser: {
          client_device: clientDev,
          browser_name: browserInfo.name,
          browser_version: browserInfo.version,
          browser_engine: browserInfo.engine,
          browser_tag: browserInfo.tag,
          user_agent: navigator.userAgent,
          platform: navigator.platform,
          hardware_concurrency: navigator.hardwareConcurrency || null,
          device_memory_gb: navigator.deviceMemory || null,
          cross_origin_isolated: Boolean(window.crossOriginIsolated),
          is_secure_context: Boolean(window.isSecureContext),
          webgpu_available: Boolean(navigator.gpu),
          webgl: webglInfo,
          ort_wasm_num_threads: (typeof ort !== 'undefined' && ort.env && ort.env.wasm)
            ? (window.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1)
            : null
        }
      };

      const isMobile = clientDev !== 'Desktop PC / Workstation';
      const gpuLabel = U.extractShortGpuTag(webglInfo.renderer);
      const cards = [
        ['Equipamento / Navegador', `${activeDeviceLabel} (${browserInfo.name} ${browserInfo.version} • ${browserInfo.engine} • ${navigator.hardwareConcurrency || '?'}T)`, isMobile || env.is_lan_client ? 'ok' : ''],
        ['Servidor de Exames (LAN)', `${hostInfo.hostname || '?'} (${window.location.host})`, ''],
        ['crossOriginIsolated (Multi-core WASM)', env.browser.cross_origin_isolated ? 'TRUE (SharedArrayBuffer OK)' : 'FALSE (Single-thread fallback)', env.browser.cross_origin_isolated ? 'ok' : 'bad'],
        ['GPU Web (WebGPU / WebGL)', `WebGPU: ${env.browser.webgpu_available ? 'Sim' : 'Não'} | ${webglInfo.renderer || gpuLabel}`, env.browser.webgl.supported ? 'ok' : 'warn']
      ];
      this.dom.envGrid.innerHTML = cards.map(([k, v, cls]) => `<div class="kv"><div class="k">${k}</div><div class="v ${cls}">${v}</div></div>`).join('');
      return env;
    }

    async runCohort30Suite(report, env) {
      const manifestResp = await fetch('/static/cohort30-manifest.json', { cache: 'no-store' });
      if (!manifestResp.ok) {
        throw new Error(`HTTP ${manifestResp.status} ao carregar /static/cohort30-manifest.json`);
      }
      const manifest = await manifestResp.json();
      const cxrCases = Array.isArray(manifest.cxr_cases) ? manifest.cxr_cases : [];
      const skinCases = Array.isArray(manifest.skin_cases) ? manifest.skin_cases : [];
      const ctCases = Array.isArray(manifest.ct_cases) ? manifest.ct_cases : [];
      const cfg = U.BENCHMARK_CONFIG;
      const includeNeuro = env.suite_mode !== cfg.suiteModes.ONLY_2D;

      const viewer2d = new CornerstoneLite('bench2dCanvas');
      const renderer3d = new Slicer3DRenderer('bench3dCanvas');
      const fhir = new FhirRndsBuilder();

      const cohort = {
        cohort_id: manifest.cohort_id || 'open_cohort_30',
        counts: { cxr: cxrCases.length, skin: skinCases.length, neuro: includeNeuro ? ctCases.length : 0 },
        thorax_2d: null,
        skin_2d: null,
        neuro_3d: null
      };

      // 1/3 Thorax 2D (N=10 NLM Montgomery CXR)
      if (cxrCases.length > 0) {
        const cxrSpec = cfg.pipelines2d[0];
        this.log(`1/3 Carregando Tórax 2D (${cxrSpec.modelFile}) para coorte N=${cxrCases.length}...`);
        const engine = new UniversalEdgeEngine();
        const tLoad0 = performance.now();
        const loadRes = await engine.loadModel(cxrSpec.modelUrl);
        const totalLoadMs = Number((performance.now() - tLoad0).toFixed(2));
        const gov = U.extractModelGovernance(loadRes.loadTelemetry, totalLoadMs);
        this.log(`    Provider: ${engine.activeProvider} | Cache=${gov.cache_hit ? 'IndexedDB' : 'HTTP'} | SHA-256=${gov.sha256_verified ? 'OK' : 'N/D'}`);

        const inferTimes = [];
        const prepTimes = [];
        const casesOut = [];
        for (let i = 0; i < cxrCases.length; i++) {
          const item = cxrCases[i];
          const preload = await preloadExamsAsObjectUrls([item.exam_url]);
          try {
            await viewer2d.loadImage(preload.objectUrls[0]);
            if (i === 0) {
              await engine.runInference(viewer2d.getNormalizedTensorData(cxrSpec.tensorOptions));
            }
            const tp0 = performance.now();
            const tensor = viewer2d.getNormalizedTensorData(cxrSpec.tensorOptions);
            const tp = Number((performance.now() - tp0).toFixed(2));
            const res = await engine.runInference(tensor, { externalPreprocessMs: tp });
            const fhirTel = await measureFhirBuildAndWebCryptoHash(() => ({
              m1Obj: fhir.buildModel1ImagingStudy({ id: `c30-cxr-${i}`, modality: 'CR' }),
              m2Obj: fhir.buildModel2AiObservation(res, { id: `c30-cxr-${i}`, modality: 'CR' }, engine.metadata, res.telemetry)
            }));
            prepTimes.push(tp);
            inferTimes.push(res.telemetry.inferenceMs);
            casesOut.push({
              id: item.id,
              exam_file: item.exam_file,
              ground_truth: item.ground_truth || null,
              file_bytes: preload.totalBytes,
              preprocess_ms: tp,
              inference_ms: res.telemetry.inferenceMs,
              postprocess_ms: res.telemetry.postprocessMs,
              probabilities: Array.isArray(res.rawProbabilities) ? res.rawProbabilities : [],
              tb_score: res.tbScore ?? null,
              fhir_bytes: fhirTel.combined_bytes,
              fhir_ms: fhirTel.build_and_webcrypto_sha256_ms
            });
            this.log(`    [CXR ${i + 1}/${cxrCases.length}] ${item.exam_file}: infer=${res.telemetry.inferenceMs} ms | TB=${res.tbScore}`);
          } finally {
            preload.revokeAll();
          }
        }
        cohort.thorax_2d = {
          model: cxrSpec.modelFile,
          active_provider: engine.activeProvider,
          model_governance: gov,
          preprocess: U.summarizeCohort(prepTimes),
          inference: U.summarizeCohort(inferTimes),
          cases: casesOut,
          heap_after: readHeapMB()
        };
        await clearEngine(engine);
      }

      // 2/3 Skin 2D (N=10 ISIC Clinical Macro CC-0)
      if (skinCases.length > 0) {
        const skinSpec = cfg.pipelines2d[1];
        this.log(`2/3 Carregando Dermato 2D (${skinSpec.modelFile}) para coorte N=${skinCases.length}...`);
        const engine = new UniversalEdgeEngine();
        const tLoad0 = performance.now();
        const loadRes = await engine.loadModel(skinSpec.modelUrl);
        const totalLoadMs = Number((performance.now() - tLoad0).toFixed(2));
        const gov = U.extractModelGovernance(loadRes.loadTelemetry, totalLoadMs);
        this.log(`    Provider: ${engine.activeProvider} | Cache=${gov.cache_hit ? 'IndexedDB' : 'HTTP'} | SHA-256=${gov.sha256_verified ? 'OK' : 'N/D'}`);

        const inferTimes = [];
        const prepTimes = [];
        const casesOut = [];
        for (let i = 0; i < skinCases.length; i++) {
          const item = skinCases[i];
          const preload = await preloadExamsAsObjectUrls([item.exam_url]);
          try {
            await viewer2d.loadImage(preload.objectUrls[0]);
            if (i === 0) {
              await engine.runInference(viewer2d.getNormalizedTensorData(skinSpec.tensorOptions));
            }
            const tp0 = performance.now();
            const tensor = viewer2d.getNormalizedTensorData(skinSpec.tensorOptions);
            const tp = Number((performance.now() - tp0).toFixed(2));
            const res = await engine.runInference(tensor, { externalPreprocessMs: tp });
            const topClass = res && res.topFinding ? res.topFinding.key : null;
            const fhirTel = await measureFhirBuildAndWebCryptoHash(() => ({
              m1Obj: fhir.buildModel1ImagingStudy({ id: `c30-skin-${i}`, modality: 'XC', bodyPart: 'SKIN' }),
              m2Obj: fhir.buildModel2AiObservation(res, { id: `c30-skin-${i}`, modality: 'XC', bodyPart: 'SKIN' }, engine.metadata, res.telemetry)
            }));
            prepTimes.push(tp);
            inferTimes.push(res.telemetry.inferenceMs);
            casesOut.push({
              id: item.id,
              exam_file: item.exam_file,
              ground_truth: item.ground_truth || null,
              image_type: item.image_type || null,
              file_bytes: preload.totalBytes,
              preprocess_ms: tp,
              inference_ms: res.telemetry.inferenceMs,
              probabilities: Array.isArray(res.rawProbabilities) ? res.rawProbabilities : [],
              top_class: topClass,
              fhir_bytes: fhirTel.combined_bytes,
              fhir_ms: fhirTel.build_and_webcrypto_sha256_ms
            });
            this.log(`    [SKIN ${i + 1}/${skinCases.length}] ${item.exam_file}: infer=${res.telemetry.inferenceMs} ms | top=${topClass}`);
          } finally {
            preload.revokeAll();
          }
        }
        cohort.skin_2d = {
          model: skinSpec.modelFile,
          active_provider: engine.activeProvider,
          model_governance: gov,
          preprocess: U.summarizeCohort(prepTimes),
          inference: U.summarizeCohort(inferTimes),
          cases: casesOut,
          heap_after: readHeapMB()
        };
        await clearEngine(engine);
      }

      // 3/3 Neuro 3D (N=10 TCIA Head CT Series)
      if (includeNeuro && ctCases.length > 0) {
        this.log(`3/3 Carregando Neuro 3D (${cfg.neuroModelFile}) para coorte N=${ctCases.length} TCs...`);
        const engine = new UniversalEdgeEngine();
        const tLoad0 = performance.now();
        const loadRes = await engine.loadModel(cfg.neuroModelUrl);
        const totalLoadMs = Number((performance.now() - tLoad0).toFixed(2));
        const gov = U.extractModelGovernance(loadRes.loadTelemetry, totalLoadMs);
        this.log(`    Provider: ${engine.activeProvider} | Cache=${gov.cache_hit ? 'IndexedDB' : 'HTTP'} | SHA-256=${gov.sha256_verified ? 'OK' : 'N/D'}`);

        const loader = new DicomLoader();
        const inferTimes = [];
        const morphTimes = [];
        const casesOut = [];
        for (let i = 0; i < ctCases.length; i++) {
          const item = ctCases[i];
          const volRes = await loader.loadDemoSeriesFromServer(item.series_folder, () => {}, { bypassCache: true });
          const ioTel = (volRes && volRes.ioTelemetry) ? volRes.ioTelemetry : {};
          const voxelVolCm3 = volRes.voxelVolumeCm3 || cfg.defaultVoxelVolCm3;
          const ps = volRes.pixelSpacing || [0.463, 0.463];
          const dx = ps[1] * 2;
          const dy = ps[0] * 2;
          const dz = Math.max(0.2, (voxelVolCm3 * 1000) / (dx * dy));
          const voxelSpacing = [dx, dy, dz];

          if (i === 0) {
            await engine.runInference(volRes.volume, { voxelVolumeCm3: voxelVolCm3 });
          }
          const res = await engine.runInference(volRes.volume, { voxelVolumeCm3: voxelVolCm3 });
          const brainVoxels = U.countPositiveVoxels(res.brainMask);
          const ventrVoxels = U.countPositiveVoxels(res.ventricleMask);
          const brainFnv = U.fnv1a32Hex(res.brainMask);
          const ventrFnv = U.fnv1a32Hex(res.ventricleMask);

          const tm0 = performance.now();
          renderer3d.updateMasks(res.brainMask, res.ventricleMask, null);
          const meshMs = Number((performance.now() - tm0).toFixed(2));

          const tn0 = performance.now();
          const niiBuf = NiftiExporter.buildSegmentationNiftiBuffer({
            brainMask: res.brainMask,
            ventricleMask: res.ventricleMask,
            roiMask: null,
            extraSegments: [],
            size: 256,
            voxelSpacing
          });
          const niftiMs = Number((performance.now() - tn0).toFixed(2));

          const fhirTel = await measureFhirBuildAndWebCryptoHash(() => ({
            m1Obj: fhir.buildModel1ImagingStudy({ id: `c30-ct-${i}`, modality: 'CT' }),
            m2Obj: fhir.buildModel2AiObservation(res, { id: `c30-ct-${i}`, modality: 'CT' }, engine.metadata, res.telemetry)
          }));

          inferTimes.push(res.telemetry.inferenceMs);
          morphTimes.push(res.telemetry.postprocessMs);
          casesOut.push({
            id: item.id,
            series_folder: item.series_folder,
            collection: item.collection || null,
            series_uid: item.series_uid || null,
            slice_count: volRes.originalSlices || item.slice_count,
            dicom_total_bytes: ioTel.totalBytesDownloaded || null,
            volume_build_ms: ioTel.volumeBuildMs || null,
            inference_ms: res.telemetry.inferenceMs,
            postprocess_ms: res.telemetry.postprocessMs,
            mesh_ms: meshMs,
            unpaired_edges: renderer3d.meshStats ? renderer3d.meshStats.unpairedEdges : null,
            brain_tris: renderer3d.meshStats ? renderer3d.meshStats.brainTris : null,
            ventr_tris: renderer3d.meshStats ? renderer3d.meshStats.ventrTris : null,
            nifti_ms: niftiMs,
            nifti_bytes: niiBuf.byteLength,
            brain_voxels: brainVoxels,
            ventricle_voxels: ventrVoxels,
            brain_mask_fnv1a: brainFnv,
            ventricle_mask_fnv1a: ventrFnv,
            brain_cm3: res.brainVolumeCm3,
            ventricle_cm3: res.ventricleVolumeCm3,
            vic_percent: res.vicPercent,
            fhir_bytes: fhirTel.combined_bytes,
            fhir_ms: fhirTel.build_and_webcrypto_sha256_ms
          });
          loader.volumeCache.clear();
          this.log(`    [CT ${i + 1}/${ctCases.length}] ${item.series_folder} (${volRes.originalSlices}f): infer=${res.telemetry.inferenceMs} ms | FNV=${brainFnv}/${ventrFnv} | VIC=${res.vicPercent}%`);
        }
        cohort.neuro_3d = {
          model: cfg.neuroModelFile,
          active_provider: engine.activeProvider,
          model_governance: gov,
          inference: U.summarizeCohort(inferTimes),
          morphology_postprocess: U.summarizeCohort(morphTimes),
          cases: casesOut,
          heap_after: readHeapMB()
        };
        await clearEngine(engine);
      } else {
        cohort.neuro_3d = {
          skipped: true,
          reason: '2d_only_mode',
          model: cfg.neuroModelFile,
          active_provider: 'Pulado (Modo Somente 2D)'
        };
      }

      report.cohort30 = cohort;
    }

    async runAllTiersSuite(report, env) {
      const cfg = U.BENCHMARK_CONFIG;
      // Executa WASM SIMD FP32 antes do WebGL 2.0 para garantir baseline estável caso o driver GPU falhe/OOM
      const tiers = ['webgpu', 'wasm', 'webgl'];
      const includeNeuro = env.suite_mode !== cfg.suiteModes.ONLY_2D;
      const urlParams = new URLSearchParams(window.location.search);
      const skipWebglParam = String(urlParams.get('skip_webgl') || '').trim().toLowerCase();
      const skipTargets = skipWebglParam ? skipWebglParam.split(',').map(s => s.trim()) : [];
      const shouldSkipWebgl = (mod) => (
        skipTargets.includes('1') || skipTargets.includes('true') || skipTargets.includes('all') || skipTargets.includes(mod)
      );
      const CRASH_GUARD_KEY = 'rnds_tiers_webgl_crash_guard_v1';
      let priorCrashStep = null;
      try {
        const rawGuard = window.localStorage && window.localStorage.getItem(CRASH_GUARD_KEY);
        if (rawGuard) {
          const parsedGuard = JSON.parse(rawGuard);
          if (parsedGuard && parsedGuard.step) {
            priorCrashStep = parsedGuard.step;
          }
          window.localStorage.removeItem(CRASH_GUARD_KEY);
        }
      } catch (_) {}

      const mResp = await fetch('/static/cohort30-manifest.json', { cache: 'no-store' });
      if (!mResp.ok) {
        throw new Error(`HTTP ${mResp.status} ao carregar /static/cohort30-manifest.json`);
      }
      const manifest = await mResp.json();
      const cxrCases = Array.isArray(manifest.cxr_cases) ? manifest.cxr_cases : [];
      const skinCases = Array.isArray(manifest.skin_cases) ? manifest.skin_cases : [];
      const ctCases = Array.isArray(manifest.ct_cases) ? manifest.ct_cases : [];

      const viewer2d = new CornerstoneLite('bench2dCanvas');
      const cxrSpec = cfg.pipelines2d[0];
      const skinSpec = cfg.pipelines2d[1];

      const tiersReport = {
        tiers_tested: tiers,
        cohort_counts: { cxr: cxrCases.length, skin: skinCases.length, neuro: includeNeuro ? ctCases.length : 0 },
        thorax_2d: {},
        skin_2d: {},
        neuro_3d: includeNeuro ? {} : { skipped: true, reason: '2d_only_mode' }
      };

      // 1/3 Thorax 2D (N=10 NLM Montgomery CXRs) across WebGPU / WebGL / WASM
      this.log(`1/3 Testando Tórax 2D (N=${cxrCases.length} NLM) em todos os Tiers (WebGPU, WebGL, WASM)...`);
      const cxrPreload = await preloadExamsAsObjectUrls(cxrCases.map(c => c.exam_url));
      const cxrTensors = [];
      try {
        for (let i = 0; i < cxrCases.length; i++) {
          await viewer2d.loadImage(cxrPreload.objectUrls[i]);
          cxrTensors.push(viewer2d.getNormalizedTensorData(cxrSpec.tensorOptions));
        }
      } finally {
        cxrPreload.revokeAll();
      }

      for (const tier of tiers) {
        if (tier === 'webgl' && (shouldSkipWebgl('thorax') || priorCrashStep === 'thorax_2d.webgl')) {
          tiersReport.thorax_2d[tier] = {
            status: 'unsupported',
            error: priorCrashStep === 'thorax_2d.webgl'
              ? 'Browser tab OOM/crash on previous WebGL run (auto-skipped)'
              : 'Skipped via skip_webgl parameter (WebGL OOM/crash protection)'
          };
          this.log(`    [Thorax WEBGL] UNSUPPORTED: ${tiersReport.thorax_2d[tier].error}`);
          continue;
        }
        const engine = new UniversalEdgeEngine();
        try {
          if (tier === 'webgl' && window.localStorage) {
            try { window.localStorage.setItem(CRASH_GUARD_KEY, JSON.stringify({ step: 'thorax_2d.webgl', ts: Date.now() })); } catch (_) {}
          }
          const tL0 = performance.now();
          const loadRes = await engine.loadModel(cxrSpec.modelUrl, () => {}, { forceProvider: tier });
          const compileMs = Number((performance.now() - tL0).toFixed(2));
          await engine.runInference(new Float32Array(cxrTensors[0]));
          const times = [];
          const casesOut = [];
          for (let i = 0; i < cxrCases.length; i++) {
            const res = await engine.runInference(new Float32Array(cxrTensors[i]));
            times.push(res.telemetry.inferenceMs);
            casesOut.push({
              id: cxrCases[i].id,
              exam_file: cxrCases[i].exam_file,
              ground_truth: cxrCases[i].ground_truth || null,
              inference_ms: res.telemetry.inferenceMs,
              probabilities: Array.isArray(res.rawProbabilities) ? res.rawProbabilities : [],
              tb_score: res.tbScore ?? null
            });
          }
          tiersReport.thorax_2d[tier] = {
            status: 'supported',
            active_provider: loadRes.provider,
            compile_ms: compileMs,
            inference: U.summarizeCohort(times),
            cases: casesOut,
            heap_after: readHeapMB()
          };
          this.log(`    [Thorax ${tier.toUpperCase()}] OK (N=${cxrCases.length}): mean=${tiersReport.thorax_2d[tier].inference.mean_ms} ms (±${tiersReport.thorax_2d[tier].inference.std_ms})`);
        } catch (err) {
          tiersReport.thorax_2d[tier] = { status: 'unsupported', error: String(err && err.message ? err.message : err) };
          this.log(`    [Thorax ${tier.toUpperCase()}] UNSUPPORTED: ${tiersReport.thorax_2d[tier].error}`);
        } finally {
          if (tier === 'webgl' && window.localStorage) {
            try { window.localStorage.removeItem(CRASH_GUARD_KEY); } catch (_) {}
          }
          await clearEngine(engine);
        }
      }
      // Libera os 10 tensores 2D de Torax (~31 MB) antes de alocar Dermato (crucial no Edge Mobile 4 GB)
      cxrTensors.length = 0;
      await new Promise(r => setTimeout(r, 40));

      // 2/3 Skin 2D (N=10 ISIC Clinical Macro) across WebGPU / WebGL / WASM
      this.log(`2/3 Testando Dermato 2D (N=${skinCases.length} ISIC) em todos os Tiers...`);
      const skinPreload = await preloadExamsAsObjectUrls(skinCases.map(c => c.exam_url));
      const skinTensors = [];
      try {
        for (let i = 0; i < skinCases.length; i++) {
          await viewer2d.loadImage(skinPreload.objectUrls[i]);
          skinTensors.push(viewer2d.getNormalizedTensorData(skinSpec.tensorOptions));
        }
      } finally {
        skinPreload.revokeAll();
      }

      for (const tier of tiers) {
        if (tier === 'webgl' && (shouldSkipWebgl('skin') || priorCrashStep === 'skin_2d.webgl')) {
          tiersReport.skin_2d[tier] = {
            status: 'unsupported',
            error: priorCrashStep === 'skin_2d.webgl'
              ? 'Browser tab OOM/crash on previous Skin WebGL run (auto-skipped)'
              : 'Skipped via skip_webgl parameter (WebGL OOM/crash protection)'
          };
          this.log(`    [Skin WEBGL] UNSUPPORTED: ${tiersReport.skin_2d[tier].error}`);
          continue;
        }
        const engine = new UniversalEdgeEngine();
        try {
          if (tier === 'webgl' && window.localStorage) {
            try { window.localStorage.setItem(CRASH_GUARD_KEY, JSON.stringify({ step: 'skin_2d.webgl', ts: Date.now() })); } catch (_) {}
          }
          const tL0 = performance.now();
          const loadRes = await engine.loadModel(skinSpec.modelUrl, () => {}, { forceProvider: tier });
          const compileMs = Number((performance.now() - tL0).toFixed(2));
          await engine.runInference(new Float32Array(skinTensors[0]));
          const times = [];
          const casesOut = [];
          for (let i = 0; i < skinCases.length; i++) {
            const res = await engine.runInference(new Float32Array(skinTensors[i]));
            times.push(res.telemetry.inferenceMs);
            casesOut.push({
              id: skinCases[i].id,
              exam_file: skinCases[i].exam_file,
              ground_truth: skinCases[i].ground_truth || null,
              inference_ms: res.telemetry.inferenceMs,
              probabilities: Array.isArray(res.rawProbabilities) ? res.rawProbabilities : [],
              top_class: res && res.topFinding ? res.topFinding.key : null
            });
          }
          tiersReport.skin_2d[tier] = {
            status: 'supported',
            active_provider: loadRes.provider,
            compile_ms: compileMs,
            inference: U.summarizeCohort(times),
            cases: casesOut,
            heap_after: readHeapMB()
          };
          this.log(`    [Skin ${tier.toUpperCase()}] OK (N=${skinCases.length}): mean=${tiersReport.skin_2d[tier].inference.mean_ms} ms (±${tiersReport.skin_2d[tier].inference.std_ms})`);
        } catch (err) {
          tiersReport.skin_2d[tier] = { status: 'unsupported', error: String(err && err.message ? err.message : err) };
          this.log(`    [Skin ${tier.toUpperCase()}] UNSUPPORTED: ${tiersReport.skin_2d[tier].error}`);
        } finally {
          if (tier === 'webgl' && window.localStorage) {
            try { window.localStorage.removeItem(CRASH_GUARD_KEY); } catch (_) {}
          }
          await clearEngine(engine);
        }
      }
      // Libera tensores 2D de Dermato (~17 MB) antes da reconstrucao 3D
      skinTensors.length = 0;
      await new Promise(r => setTimeout(r, 40));

      // 3/3 Neuro 3D (N=10 TCIA Head CTs) across WebGPU / WebGL / WASM (skipped if 2d_only)
      if (includeNeuro) {
        this.log(`3/3 Testando Neuro 3D (N=${ctCases.length} TCIA) em todos os Tiers...`);
        const loader = new DicomLoader();
        for (const tier of tiers) {
          const engine = new UniversalEdgeEngine();
          try {
            const tL0 = performance.now();
            const loadRes = await engine.loadModel(cfg.neuroModelUrl, () => {}, { forceProvider: tier });
            const compileMs = Number((performance.now() - tL0).toFixed(2));
            const times = [];
            const casesOut = [];
            for (let i = 0; i < ctCases.length; i++) {
              const item = ctCases[i];
              let volRes = await loader.loadDemoSeriesFromServer(item.series_folder, () => {}, { bypassCache: true });
              // Libera blobs DICOM brutos antes da inferencia 3D
              loader.currentStudy = null;
              loader.selectedSeries = null;
              loader.volumeCache.clear();
              const voxelVolCm3 = volRes.voxelVolumeCm3 || cfg.defaultVoxelVolCm3;
              if (i === 0) {
                await engine.runInference(volRes.volume, { voxelVolumeCm3: voxelVolCm3 });
              }
              const res = await engine.runInference(volRes.volume, { voxelVolumeCm3: voxelVolCm3 });
              const sliceCount = volRes.originalSlices || item.slice_count;
              volRes = null;
              times.push(res.telemetry.inferenceMs);
              casesOut.push({
                id: item.id,
                series_folder: item.series_folder,
                slice_count: sliceCount,
                inference_ms: res.telemetry.inferenceMs,
                brain_voxels: U.countPositiveVoxels(res.brainMask),
                ventricle_voxels: U.countPositiveVoxels(res.ventricleMask),
                brain_mask_fnv1a: U.fnv1a32Hex(res.brainMask),
                ventricle_mask_fnv1a: U.fnv1a32Hex(res.ventricleMask),
                brain_cm3: res.brainVolumeCm3,
                ventricle_cm3: res.ventricleVolumeCm3,
                vic_percent: res.vicPercent
              });
              this.log(`      [Neuro ${tier.toUpperCase()} ${i + 1}/${ctCases.length}] ${item.id}: ${res.telemetry.inferenceMs} ms | FNV=${casesOut[i].brain_mask_fnv1a} | VIC=${res.vicPercent}%`);
              await new Promise(r => setTimeout(r, 50));
            }
            tiersReport.neuro_3d[tier] = {
              status: 'supported',
              active_provider: loadRes.provider,
              compile_ms: compileMs,
              inference: U.summarizeCohort(times),
              cases: casesOut,
              heap_after: readHeapMB()
            };
            this.log(`    [Neuro ${tier.toUpperCase()}] OK (N=${ctCases.length}): mean=${tiersReport.neuro_3d[tier].inference.mean_ms} ms (±${tiersReport.neuro_3d[tier].inference.std_ms})`);
          } catch (err) {
            tiersReport.neuro_3d[tier] = { status: 'unsupported', error: String(err && err.message ? err.message : err) };
            this.log(`    [Neuro ${tier.toUpperCase()}] UNSUPPORTED: ${tiersReport.neuro_3d[tier].error}`);
          } finally {
            await clearEngine(engine);
            loader.volumeCache.clear();
          }
        }
      } else {
        this.log('⏭️ Neuro 3D pulado na matriz de Tiers (Modo Somente 2D).');
      }

      report.tiers_matrix = tiersReport;
    }

    async runSuite() {
      this.dom.btnRun.disabled = true;
      this.dom.btnDownload.disabled = true;
      this.clearLog('Iniciando suíte de benchmark in-browser...');

      let wakeLock = null;
      try {
        if ('wakeLock' in navigator) {
          wakeLock = await navigator.wakeLock.request('screen');
        }
      } catch (_) {}

      const env = await this.collectEnvironment();
      const report = {
        environment: env,
        heap_initial: readHeapMB(),
        benchmarks: {}
      };

      try {
        let is567Series = false;
        if (env.dataset_preset === U.BENCHMARK_CONFIG.datasetPresets.TIERS) {
          await this.runAllTiersSuite(report, env);
        } else if (env.dataset_preset === U.BENCHMARK_CONFIG.datasetPresets.COHORT30) {
          await this.runCohort30Suite(report, env);
        } else {
          const viewer2d = new CornerstoneLite('bench2dCanvas');
          const renderer3d = new Slicer3DRenderer('bench3dCanvas');
          const fhir = new FhirRndsBuilder();
          const logFn = (m) => this.log(m);
          const includeNeuro = env.suite_mode !== U.BENCHMARK_CONFIG.suiteModes.ONLY_2D;
          const pipelines2d = U.getPipelines2dForPreset(env.dataset_preset);
          const totalSteps = includeNeuro ? pipelines2d.length + 1 : pipelines2d.length;

          for (let i = 0; i < pipelines2d.length; i++) {
            const spec = pipelines2d[i];
            report.benchmarks[spec.key] = await run2DBenchmarkPipeline({
              spec,
              stepIndex: i + 1,
              totalSteps,
              viewer2d,
              fhir,
              log: logFn
            });
          }

          if (includeNeuro) {
            const selectedSeriesId = this.dom.ctSeriesSelect
              ? this.dom.ctSeriesSelect.value
              : U.BENCHMARK_CONFIG.series57Id;

            const neuroRun = await run3DBenchmarkPipeline({
              renderer3d,
              fhir,
              selectedSeriesId,
              userSelectedDicomFiles: this.userSelectedDicomFiles,
              log: logFn
            });
            report.benchmarks.neuro_deepcte3d_3d = neuroRun.result;
            is567Series = neuroRun.is567Series;
          } else {
            report.benchmarks.neuro_deepcte3d_3d = {
              skipped: true,
              reason: '2d_only_mode',
              model: U.BENCHMARK_CONFIG.neuroModelFile,
              active_provider: 'Pulado (Modo Somente 2D)'
            };
            this.log('⏭️ Neuro 3D + Slicer WebGL pulados (escopo Somente 2D selecionado).');
          }
        }

        this.lastFilename = U.buildReportFilename({
          deviceLabel: env.device_label,
          clientDevice: env.browser.client_device,
          hostname: env.host.hostname,
          browserTag: env.browser.browser_tag,
          suiteMode: env.suite_mode,
          datasetPreset: env.dataset_preset,
          is567Series
        });
        this.lastReport = report;

        let savedMsg = 'Não salvo no servidor (use Baixar JSON).';
        try {
          const saveResp = await fetch('/api/save-benchmark', {
            method: 'POST',
            credentials: 'same-origin',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ filename: this.lastFilename, results: report })
          });
          const saveData = await saveResp.json();
          if (saveResp.ok && saveData.ok) {
            savedMsg = `Salvo automaticamente no servidor em: ${saveData.path}`;
            this.log(`✅ ${savedMsg}`);
          } else {
            const errDetail = saveData && saveData.error ? saveData.error : `HTTP ${saveResp.status}`;
            savedMsg = `Falha ao salvar no servidor (${errDetail}). Use Baixar JSON.`;
            this.log(`⚠️ ${savedMsg}`);
          }
        } catch (saveErr) {
          this.log(`⚠️ Não foi possível salvar via API (${saveErr.message}). Use o botão "Baixar JSON".`);
        }

        if (report.tiers_matrix) {
          this.renderTiersSummaryTable(report, savedMsg);
        } else if (report.cohort30) {
          this.renderCohort30SummaryTable(report, savedMsg);
        } else {
          this.renderSummaryTable(report, savedMsg);
        }
        this.dom.btnDownload.disabled = false;
      } catch (err) {
        this.log(`❌ ERRO durante o benchmark: ${err.message}`);
        console.error(err);
      } finally {
        if (wakeLock) {
          try { await wakeLock.release(); } catch (_) {}
        }
        this.dom.btnRun.disabled = false;
      }
    }

    renderTiersSummaryTable(report, savedMsg) {
      const m = report.tiers_matrix;
      const fmtCell = (obj) => {
        if (!obj) return '<span class="warn">N/D</span>';
        if (obj.status !== 'supported') {
          return `<span class="bad">Falhou</span><br><small style="color:#94a3b8">${String(obj.error || '').slice(0, 55)}</small>`;
        }
        return `<span class="ok"><strong>${obj.inference.mean_ms} ms</strong></span><br><small>±${obj.inference.std_ms} ms (compile ${obj.compile_ms} ms)</small>`;
      };
      const n3Row = m.neuro_3d && m.neuro_3d.skipped
        ? '<tr><td>Neuro 3D (10x TCIA)</td><td colspan="3" class="warn">Pulado (Modo Somente 2D)</td></tr>'
        : `<tr><td>Neuro 3D (10x TCIA)</td><td>${fmtCell(m.neuro_3d.webgpu)}</td><td>${fmtCell(m.neuro_3d.webgl)}</td><td>${fmtCell(m.neuro_3d.wasm)}</td></tr>`;
      this.dom.summaryEl.innerHTML = `
        <div style="margin-bottom:10px; color:#10b981; font-weight:600;">${savedMsg}</div>
        <table>
          <thead>
            <tr>
              <th>Modelo / Escopo</th>
              <th>Tier 1: WebGPU</th>
              <th>Tier 2: WebGL 2.0</th>
              <th>Tier 3: WASM SIMD</th>
            </tr>
          </thead>
          <tbody>
            <tr><td>Tórax 2D (10x NLM)</td><td>${fmtCell(m.thorax_2d.webgpu)}</td><td>${fmtCell(m.thorax_2d.webgl)}</td><td>${fmtCell(m.thorax_2d.wasm)}</td></tr>
            <tr><td>Dermato 2D (10x ISIC)</td><td>${fmtCell(m.skin_2d.webgpu)}</td><td>${fmtCell(m.skin_2d.webgl)}</td><td>${fmtCell(m.skin_2d.wasm)}</td></tr>
            ${n3Row}
          </tbody>
        </table>
      `;
    }

    renderCohort30SummaryTable(report, savedMsg) {
      const c = report.cohort30;
      const fmtRow = (title, obj) => {
        if (!obj || obj.skipped) {
          return `<tr><td>${title}</td><td colspan="4" class="warn">Pulado (Modo Somente 2D)</td></tr>`;
        }
        const inf = obj.inference;
        return `
          <tr>
            <td>${title} (N=${inf.runs})</td>
            <td>${obj.active_provider}</td>
            <td>${inf.mean_ms} ± ${inf.std_ms} ms<br>IC 95%: [${inf.ci95_low_ms}, ${inf.ci95_high_ms}]</td>
            <td>[${inf.min_ms}, ${inf.max_ms}] ms</td>
            <td>Heap: ${obj.heap_after ? obj.heap_after.used_js_heap_mb + ' MB' : 'N/D'}</td>
          </tr>`;
      };
      this.dom.summaryEl.innerHTML = `
        <div style="margin-bottom:10px; color:#10b981; font-weight:600;">${savedMsg}</div>
        <table>
          <thead>
            <tr>
              <th>Coorte Benchmark 2</th>
              <th>Acelerador</th>
              <th>Média ± DP &amp; IC 95%</th>
              <th>Amplitude [Min, Max]</th>
              <th>Memória JS</th>
            </tr>
          </thead>
          <tbody>
            ${fmtRow('Tórax 2D NLM', c.thorax_2d)}
            ${fmtRow('Dermato 2D ISIC', c.skin_2d)}
            ${fmtRow('Neuro 3D TCIA', c.neuro_3d)}
          </tbody>
        </table>
      `;
    }

    renderSummaryTable(report, savedMsg) {
      const b = report.benchmarks;
      const neuro = b.neuro_deepcte3d_3d;
      const hasNeuro = Boolean(neuro && !neuro.skipped);
      const np3d = hasNeuro ? (neuro.numerical_parity || {}) : {};
      const neuroRows = hasNeuro
        ? `
            <tr>
              <td>Neuro 3D (DeepCTE3D ${neuro.slice_count}f)</td>
              <td>${neuro.active_provider}</td>
              <td>Modelo (${neuro.model_cache_hit ? 'IndexedDB' : 'Wi-Fi'}): ${neuro.model_io_ms} ms<br>SHA-256: ${neuro.model_governance.sha256_verified ? 'OK' : 'N/D'} (${neuro.model_governance.sha256_verify_ms} ms)<br>DICOMs: ${neuro.dicom_download_ms} ms</td>
              <td>Compile: ${neuro.session_compile_ms} ms | Parse: ${neuro.dicom_parse_ms} ms<br>Build 256³: ${neuro.volume_build_ms} ms | Infer: <strong>${neuro.inference.mean_ms} ms</strong></td>
              <td>FNV-1a: <code>${np3d.brain_mask_fnv1a}/${np3d.ventricle_mask_fnv1a}</code><br>Morph: ${neuro.morphology_postprocess.mean_ms} ms | VIC: ${neuro.volumetry.vic_percent}%<br>FHIR (${neuro.fhir_combined_bytes} B): ${neuro.fhir_telemetry.build_and_webcrypto_sha256_ms} ms</td>
            </tr>
            <tr>
              <td>3D Slicer Web Studio (WebGL + NIfTI)</td>
              <td>WebGL (${neuro.slicer_3d_studio_webgl.webgl_render_30f ? neuro.slicer_3d_studio_webgl.webgl_render_30f.fps + ' FPS' : 'N/D'})</td>
              <td>— (100% em RAM local)</td>
              <td>Malha+GPU: <strong>${neuro.slicer_3d_studio_webgl.mesh_extract_and_gpu_upload_ms} ms</strong></td>
              <td>NIfTI-1: ${neuro.nifti_export.time_ms} ms | Tris: ${neuro.slicer_3d_studio_webgl.mesh_stats.brainTris}/${neuro.slicer_3d_studio_webgl.mesh_stats.ventrTris}</td>
            </tr>`
        : `
            <tr>
              <td>Neuro 3D (DeepCTE3D 256³) + Slicer WebGL</td>
              <td class="warn">${neuro ? neuro.active_provider : 'Pulado (Modo Somente 2D)'}</td>
              <td>— (não baixado)</td>
              <td>— (poupado para dispositivos low-RAM)</td>
              <td>Modo <code>2d_only</code> registrado no JSON</td>
            </tr>`;

      this.dom.summaryEl.innerHTML = `
        <div style="margin-bottom:10px; color:#10b981; font-weight:600;">${savedMsg}</div>
        <table>
          <thead>
            <tr>
              <th>Pipeline / Modelo</th>
              <th>Acelerador Real</th>
              <th>I/O &amp; Governança OTA</th>
              <th>Compute Local (Compile / Build / Infer)</th>
              <th>Paridade &amp; FHIR</th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <td>Tórax 2D (LuAna DenseNet-169)</td>
              <td>${b.thorax_luana_2d.active_provider}</td>
              <td>Modelo (${b.thorax_luana_2d.model_cache_hit ? 'IndexedDB' : 'Wi-Fi'}): ${b.thorax_luana_2d.model_io_ms} ms<br>SHA-256: ${b.thorax_luana_2d.model_governance.sha256_verified ? 'OK' : 'N/D'} (${b.thorax_luana_2d.model_governance.sha256_verify_ms} ms)<br>Exame: ${b.thorax_luana_2d.exam_download_ms} ms</td>
              <td>Compile: ${b.thorax_luana_2d.session_compile_ms} ms<br>Infer (5x): <strong>${b.thorax_luana_2d.inference.mean_ms} ms</strong> (±${b.thorax_luana_2d.inference.std_ms})</td>
              <td>TB=${b.thorax_luana_2d.tb_score}<br>FHIR (${b.thorax_luana_2d.fhir_combined_bytes} B): ${b.thorax_luana_2d.fhir_telemetry.build_and_webcrypto_sha256_ms} ms</td>
            </tr>
            <tr>
              <td>Dermato 2D (EfficientNet-B4)</td>
              <td>${b.skin_melanoma_2d.active_provider}</td>
              <td>Modelo (${b.skin_melanoma_2d.model_cache_hit ? 'IndexedDB' : 'Wi-Fi'}): ${b.skin_melanoma_2d.model_io_ms} ms<br>SHA-256: ${b.skin_melanoma_2d.model_governance.sha256_verified ? 'OK' : 'N/D'} (${b.skin_melanoma_2d.model_governance.sha256_verify_ms} ms)<br>Exame: ${b.skin_melanoma_2d.exam_download_ms} ms</td>
              <td>Compile: ${b.skin_melanoma_2d.session_compile_ms} ms<br>Infer (5x): <strong>${b.skin_melanoma_2d.inference.mean_ms} ms</strong> (±${b.skin_melanoma_2d.inference.std_ms})</td>
              <td>Top=${b.skin_melanoma_2d.numerical_parity.top_class}<br>FHIR (${b.skin_melanoma_2d.fhir_combined_bytes} B): ${b.skin_melanoma_2d.fhir_telemetry.build_and_webcrypto_sha256_ms} ms</td>
            </tr>
            ${neuroRows}
          </tbody>
        </table>
      `;
    }
  }

  root.BenchmarkSuiteController = BenchmarkSuiteController;
}(typeof self !== 'undefined' ? self : this));
