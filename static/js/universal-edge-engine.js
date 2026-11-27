/**
 * UniversalEdgeEngine - Motor Universal de Execução Neural Client-Side (ONNX Runtime Web)
 * PROADI-SUS / BCIM / PROADI-SUS (2027-2029) - Hospital Israelita Albert Einstein
 * 
 * Características:
 * 1. Desacoplamento Total: Lê classes, códigos RadLex/LOINC e thresholds diretamente do ONNX (metadata_props).
 * 2. Roteamento Precision-Aware de Hardware:
 *    - Padrão clínico ('wasm-first'): IEEE-754 CPU WASM SIMD FP32 multi-core (evita deriva FP16 em GPUs móveis/legadas).
 *    - Modo legado opcional ('gpu-first'): Cascata Tri-Tier (WebGPU -> WebGL 2.0 -> WASM SIMD) para reprodução dos Benchmarks 1–2.
 *    - Modelos 3D (Neuro/TC): Direto em WASM SIMD Multi-Core (restrição técnica de Conv3D).
 * 3. Cache Persistente em IndexedDB ('RndsUniversalEdgeCache') para operação 100% offline.
 * 4. Telemetria Granular (Preprocessamento, Forward Pass, Pós-processamento e Total).
 */

class UniversalEdgeEngine {
  constructor(options = {}) {
    this.session = null;
    this.modelPath = null;
    this.metadata = {};
    this.activeProvider = null;
    this.dimensionality = '2D';
    this.routingPolicy = (options && String(options.routingPolicy || '').toLowerCase() === 'gpu-first')
      ? 'gpu-first'
      : 'wasm-first';
    this.isInitialized = false;
    this.lastLoadTelemetry = null;
    this.dbName = 'RndsUniversalEdgeCache';
    this.storeName = 'compiled_models';
    
    // Configura caminhos dos arquivos WASM locais (URL absoluta é necessária para Blob Proxy Worker)
    if (typeof ort !== 'undefined' && ort.env) {
      const origin = (typeof window !== 'undefined' && window.location && window.location.origin && window.location.origin !== 'null')
        ? window.location.origin
        : '';
      ort.env.wasm.wasmPaths = origin ? `${origin}/static/js/` : '/static/js/';
      const isIsolated = typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated;
      ort.env.wasm.numThreads = isIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
      // Proxy em Web Worker evita travar a main thread da UI (popup "Aguardando página" no Chrome em CPUs modestas)
      ort.env.wasm.proxy = true;
    }
  }

  // --- 1. Gestão de Cache Offline em IndexedDB ---
  async openDatabase() {
    return new Promise((resolve, reject) => {
      const request = indexedDB.open(this.dbName, 1);
      request.onupgradeneeded = (event) => {
        const db = event.target.result;
        if (!db.objectStoreNames.contains(this.storeName)) {
          db.createObjectStore(this.storeName);
        }
      };
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
  }

  async getModelFromCache(key) {
    try {
      const db = await this.openDatabase();
      return new Promise((resolve) => {
        const tx = db.transaction(this.storeName, 'readonly');
        const store = tx.objectStore(this.storeName);
        const req = store.get(key);
        req.onsuccess = () => resolve(req.result || null);
        req.onerror = () => resolve(null);
      });
    } catch (e) {
      console.warn('[UniversalEngine] Falha ao ler IndexedDB:', e);
      return null;
    }
  }

  async saveModelToCache(key, arrayBuffer) {
    try {
      const db = await this.openDatabase();
      return new Promise((resolve, reject) => {
        const tx = db.transaction(this.storeName, 'readwrite');
        const store = tx.objectStore(this.storeName);
        const req = store.put(arrayBuffer, key);
        req.onsuccess = () => resolve(true);
        req.onerror = () => reject(req.error);
      });
    } catch (e) {
      console.warn('[UniversalEngine] Não foi possível salvar em IndexedDB:', e);
    }
  }

  // --- 2. Extração Precisa de Metadados Nativos do Buffer ONNX (Protobuf) ---
  extractMetadataFromBuffer(arrayBuffer) {
    const meta = {};
    try {
      const bytes = new Uint8Array(arrayBuffer);
      // Analisa os últimos 300 KB onde o protobuf armazena o ModelProto.metadata_props
      const tailOffset = Math.max(0, bytes.length - 300000);
      const tailBytes = bytes.slice(tailOffset);
      const textDecoder = new TextDecoder('utf-8', { fatal: false });
      const textEncoder = new TextEncoder();

      const knownKeys = [
        'model_name', 'version', 'description', 'modality', 'body_part',
        'dimensionality', 'preferred_ep', 'classes', 'radlex_codes',
        'loinc_codes', 'thresholds', 'segmentation_thresholds', 'snomed_ct_codes',
        'metric_definitions', 'institution', 'project',
        'input_tensor_name', 'input_shape', 'input_normalization', 'output_probabilities_name'
      ];

      for (const key of knownKeys) {
        // Padrão Protobuf StringStringEntryProto:
        // Tag 1 (0x0A) + keyLen + keyBytes + Tag 2 (0x12)
        const keyEncoded = textEncoder.encode(key);
        const pattern = new Uint8Array(2 + keyEncoded.length);
        pattern[0] = 0x0a;
        pattern[1] = keyEncoded.length;
        pattern.set(keyEncoded, 2);

        let foundIdx = -1;
        const limit = tailBytes.length - pattern.length - 2;
        for (let i = 0; i <= limit; i++) {
          if (tailBytes[i] === pattern[0] && tailBytes[i + 1] === pattern[1]) {
            let match = true;
            for (let k = 2; k < pattern.length; k++) {
              if (tailBytes[i + k] !== pattern[k]) {
                match = false;
                break;
              }
            }
            if (match && tailBytes[i + pattern.length] === 0x12) {
              foundIdx = i;
              break;
            }
          }
        }

        if (foundIdx !== -1) {
          let pos = foundIdx + pattern.length + 1; // Pula tag 0x12
          let len = 0;
          let shift = 0;
          while (pos < tailBytes.length) {
            const b = tailBytes[pos++];
            len |= (b & 0x7f) << shift;
            if ((b & 0x80) === 0) break;
            shift += 7;
          }
          if (len > 0 && pos + len <= tailBytes.length) {
            meta[key] = textDecoder.decode(tailBytes.subarray(pos, pos + len)).trim();
          }
        }
      }
    } catch (err) {
      console.warn('[UniversalEngine] Aviso na extração de metadados binários:', err);
    }
    return meta;
  }

  // --- 2b. Governança OTA e Integridade WebCrypto SHA-256 ---
  async computeSha256Hex(arrayBuffer) {
    if (!arrayBuffer || typeof crypto === 'undefined' || !crypto.subtle || typeof crypto.subtle.digest !== 'function') {
      return null;
    }
    const hashBuffer = await crypto.subtle.digest('SHA-256', arrayBuffer);
    const bytes = new Uint8Array(hashBuffer);
    let hex = '';
    for (let i = 0; i < bytes.length; i++) {
      hex += bytes[i].toString(16).padStart(2, '0');
    }
    return hex;
  }

  async fetchServerModelMetadata(fileName) {
    try {
      const resp = await fetch(`/api/model-registry?model=${encodeURIComponent(fileName)}`, { cache: 'no-store' });
      if (!resp.ok) return null;
      const data = await resp.json();
      return (data && data.model) ? data.model : null;
    } catch (_) {
      return null;
    }
  }

  async fetchModelBuffer(modelPath, onProgress = () => {}) {
    onProgress({ stage: 'downloading', percent: 20, message: `Baixando modelo (${modelPath})...` });
    const resp = await fetch(modelPath, { cache: 'no-store' });
    if (!resp.ok) throw new Error(`HTTP ${resp.status} ao carregar modelo: ${modelPath}`);

    const contentLength = resp.headers.get('content-length');
    const totalBytes = contentLength ? parseInt(contentLength, 10) : 40000000;
    let loadedBytes = 0;

    const reader = resp.body.getReader();
    const chunks = [];
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loadedBytes += value.length;
      const pct = Math.min(85, Math.round(20 + (loadedBytes / totalBytes) * 65));
      onProgress({
        stage: 'downloading',
        percent: pct,
        message: `Baixando modelo neural: ${(loadedBytes / 1024 / 1024).toFixed(1)} MB`
      });
    }

    const merged = new Uint8Array(loadedBytes);
    let offset = 0;
    for (const c of chunks) {
      merged.set(c, offset);
      offset += c.length;
    }
    return merged.buffer;
  }

  // --- 3. Inicialização e Carga Dinâmica com Roteamento por Hardware ---
  async release() {
    if (this.session) {
      try {
        if (typeof this.session.release === 'function') {
          await this.session.release();
        }
      } catch (e) {
        console.warn('[UniversalEngine] Aviso ao liberar sessão anterior:', e);
      }
      this.session = null;
      this.isInitialized = false;
    }
  }

  async loadModel(modelPath, onProgress = () => {}, options = {}) {
    if (typeof onProgress === 'object' && onProgress !== null) {
      options = onProgress;
      onProgress = () => {};
    }
    const forceProvider = options && options.forceProvider ? String(options.forceProvider).toLowerCase() : null;
    const routingPolicy = (options && options.routingPolicy)
      ? String(options.routingPolicy).toLowerCase()
      : this.routingPolicy;
    this.modelPath = modelPath;
    this.isInitialized = false;
    const fileName = modelPath.split('/').pop();
    const cacheKey = `model_${fileName}_v2`;

    onProgress({ stage: 'cache_check', percent: 10, message: 'Consultando manifesto OTA & cache IndexedDB...' });
    const tIo0 = performance.now();
    const [registryEntry, cachedBuffer] = await Promise.all([
      this.fetchServerModelMetadata(fileName),
      this.getModelFromCache(cacheKey)
    ]);
    const serverExpectedSha256 = registryEntry ? registryEntry.sha256 : null;

    let modelBuffer = cachedBuffer;
    let cacheHit = Boolean(modelBuffer);
    let otaUpdated = false;
    let sha256VerifyMs = 0;
    let modelSha256 = null;
    let sha256Verified = false;

    if (modelBuffer) {
      const tHash0 = performance.now();
      modelSha256 = await this.computeSha256Hex(modelBuffer);
      sha256VerifyMs += performance.now() - tHash0;

      if (serverExpectedSha256 && modelSha256) {
        if (modelSha256 !== serverExpectedSha256) {
          console.warn(`[UniversalEngine] OTA: atualização detectada em ${fileName} (cache=${modelSha256.slice(0, 12)}..., server=${serverExpectedSha256.slice(0, 12)}...). Rebaixando...`);
          onProgress({ stage: 'ota_update', percent: 18, message: `Atualização OTA detectada para ${fileName}...` });
          otaUpdated = true;
          cacheHit = false;
          modelBuffer = null;
        } else {
          sha256Verified = true;
        }
      }
      if (modelBuffer) {
        onProgress({ stage: 'cache_hit', percent: 85, message: 'Modelo recuperado e validado (SHA-256) do cache local!' });
      }
    }

    if (!modelBuffer) {
      modelBuffer = await this.fetchModelBuffer(modelPath, onProgress);
      const tHash1 = performance.now();
      modelSha256 = await this.computeSha256Hex(modelBuffer);
      sha256VerifyMs += performance.now() - tHash1;

      if (serverExpectedSha256 && modelSha256) {
        if (modelSha256 !== serverExpectedSha256) {
          throw new Error(`Falha de integridade SHA-256 ao baixar ${fileName}: esperado ${serverExpectedSha256.slice(0, 12)}..., obtido ${modelSha256.slice(0, 12)}...`);
        }
        sha256Verified = true;
      }

      await this.saveModelToCache(cacheKey, modelBuffer);
      onProgress({ stage: 'cache_saved', percent: 88, message: 'Modelo persistido e autenticado no navegador!' });
    }
    const modelIoMs = Number((performance.now() - tIo0).toFixed(2));
    const modelBytes = modelBuffer ? modelBuffer.byteLength : 0;

    // Extrai metadados clínicos do modelo
    this.metadata = this.extractMetadataFromBuffer(modelBuffer);
    this.dimensionality = this.metadata.dimensionality || (modelPath.includes('neuro') ? '3D' : '2D');

    // Parse de arrays de metadados para uso prático
    if (this.metadata.classes) {
      this.metadata.classList = this.metadata.classes.split(',').map(s => s.trim());
    }
    if (this.metadata.radlex_codes) {
      this.metadata.radlexList = this.metadata.radlex_codes.split(',').map(s => s.trim());
    }
    if (this.metadata.thresholds) {
      this.metadata.thresholdList = this.metadata.thresholds.split(',').map(s => parseFloat(s.trim()));
    }

    // Roteamento condicional de Execution Providers
    onProgress({ stage: 'compiling_pipeline', percent: 92, message: `Compilando grafo neural (${this.dimensionality})...` });
    const tCompile0 = performance.now();

    if (forceProvider) {
      const providerLabels = {
        webgpu: 'Tier 1 — WebGPU (Forçado)',
        webgl: 'Tier 2 — WebGL 2.0 (Forçado)',
        wasm: (typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated)
          ? 'Tier 3 — CPU WASM SIMD Multi-core (Forçado)'
          : 'Tier 3 — CPU WASM SIMD (Forçado)'
      };
      if (!providerLabels[forceProvider]) {
        throw new Error(`Execution provider forçado inválido: ${forceProvider}`);
      }
      if (forceProvider === 'webgpu' && (typeof navigator === 'undefined' || !navigator.gpu)) {
        throw new Error('WebGPU indisponível (navigator.gpu ausente)');
      }
      this.session = await ort.InferenceSession.create(modelBuffer, {
        executionProviders: [forceProvider],
        graphOptimizationLevel: 'all'
      });
      this.activeProvider = providerLabels[forceProvider];
    } else if (this.dimensionality === '3D') {
      // Modelos 3D (TC de crânio com Conv3D) exigem WASM SIMD direto
      try {
        this.session = await ort.InferenceSession.create(modelBuffer, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all'
        });
        const isIsolated = typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated;
        this.activeProvider = isIsolated ? 'CPU WASM (SIMD Multi-core)' : 'CPU WASM (SIMD)';
      } catch (err) {
        console.error('[UniversalEngine] Falha ao inicializar sessão 3D WASM:', err);
        throw err;
      }
    } else if (routingPolicy !== 'gpu-first') {
      // Política padrão clínica ('wasm-first'): IEEE-754 CPU WASM SIMD FP32 garante paridade cross-hardware
      // e evita inversões Top-1 por acumuladores WebGL FP16 em GPUs móveis/legadas (Benchmarks 2 e 3).
      let created = false;
      try {
        this.session = await ort.InferenceSession.create(modelBuffer, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all'
        });
        const isIsolated = typeof crossOriginIsolated !== 'undefined' && crossOriginIsolated;
        this.activeProvider = isIsolated
          ? 'Primary — CPU WASM SIMD FP32 (Multi-core)'
          : 'Primary — CPU WASM SIMD FP32';
        created = true;
      } catch (e) {
        console.warn('[UniversalEngine] WASM primário falhou, tentando fallback WebGL:', e);
      }
      if (!created) {
        this.session = await ort.InferenceSession.create(modelBuffer, {
          executionProviders: ['webgl'],
          graphOptimizationLevel: 'all'
        });
        this.activeProvider = 'Fallback — WebGL 2.0 (Shader GLSL)';
      }
    } else {
      // Modo legado ('gpu-first'): Cascata Tri-Tier completa (WebGPU -> WebGL 2.0 -> WASM SIMD)
      let created = false;

      // Tier 1: WebGPU
      if (navigator.gpu && !created) {
        try {
          this.session = await ort.InferenceSession.create(modelBuffer, {
            executionProviders: ['webgpu'],
            graphOptimizationLevel: 'all'
          });
          this.activeProvider = 'Tier 1 — WebGPU (Aceleração por Hardware)';
          created = true;
        } catch (e) {
          console.warn('[UniversalEngine] WebGPU indisponível, recuando para WebGL:', e);
        }
      }

      // Tier 2: WebGL 2.0
      if (!created) {
        try {
          this.session = await ort.InferenceSession.create(modelBuffer, {
            executionProviders: ['webgl'],
            graphOptimizationLevel: 'all'
          });
          this.activeProvider = 'Tier 2 — WebGL 2.0 (Shader GLSL)';
          created = true;
        } catch (e) {
          console.warn('[UniversalEngine] WebGL indisponível, recuando para WASM:', e);
        }
      }

      // Tier 3: WASM Fallback
      if (!created) {
        this.session = await ort.InferenceSession.create(modelBuffer, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all'
        });
        this.activeProvider = 'Tier 3 — WebAssembly SIMD (CPU)';
        created = true;
      }
    }

    const compileMs = Number((performance.now() - tCompile0).toFixed(2));
    this.lastLoadTelemetry = {
      cacheHit,
      otaUpdated,
      modelIoMs,
      sha256VerifyMs: Number(sha256VerifyMs.toFixed(2)),
      modelSha256,
      serverExpectedSha256,
      sha256Verified,
      compileMs,
      modelBytes
    };
    this.isInitialized = true;
    onProgress({
      stage: 'ready',
      percent: 100,
      message: `Motor pronto! Acelerador: ${this.activeProvider}`
    });

    return {
      metadata: this.metadata,
      provider: this.activeProvider,
      inputNames: this.session.inputNames,
      outputNames: this.session.outputNames,
      loadTelemetry: this.lastLoadTelemetry
    };
  }

  // --- 4. Execução de Inferência Universal ---
  async runInference(inputData, options = {}) {
    if (!this.session) throw new Error('Nenhum modelo carregado no UniversalEdgeEngine.');

    const t0 = performance.now();
    const feeds = {};
    const inputName = this.session.inputNames[0];

    // Monta o Tensor adequado conforme dimensionalidade e metadados.
    // Quando ort.env.wasm.proxy = true em sessão WASM, session.run() transfere e destaca tensor.data.buffer
    // para o Worker via postMessage; clonar preserva inputData para reuso (benchmark warmup/rodadas e MPR).
    const usesWasmProxy = Boolean(typeof ort !== 'undefined' && ort?.env?.wasm?.proxy)
      && typeof this.activeProvider === 'string'
      && !this.activeProvider.includes('WebGL')
      && !this.activeProvider.includes('WebGPU');
    const tensorData = (usesWasmProxy && inputData instanceof Float32Array)
      ? new Float32Array(inputData)
      : inputData;

    let tensor;
    if (this.dimensionality === '3D') {
      // Tensor 3D: [1, 256, 256, 256, 1]
      const shape3d = this.metadata.input_shape ? this.metadata.input_shape.split(',').map(s => parseInt(s.trim(), 10)) : [1, 256, 256, 256, 1];
      tensor = new ort.Tensor('float32', tensorData, shape3d);
    } else {
      // Tensor 2D: [1, 380, 380, 3] ou [1, 3, 512, 512]
      const shape2d = this.metadata.input_shape ? this.metadata.input_shape.split(',').map(s => parseInt(s.trim(), 10)) : [1, 3, 512, 512];
      tensor = new ort.Tensor('float32', tensorData, shape2d);
    }
    feeds[inputName] = tensor;

    const tPre = performance.now() - t0;
    const tInferStart = performance.now();

    // Forward pass
    const rawResults = await this.session.run(feeds);
    const tInfer = performance.now() - tInferStart;

    const tPostStart = performance.now();
    let parsedResults = {};

    if (this.dimensionality === '2D') {
      const isSkinModel = (this.metadata.body_part && this.metadata.body_part.toUpperCase() === 'SKIN') ||
                          (this.metadata.classes && this.metadata.classes.includes('melanoma'));

      if (isSkinModel) {
        // Modelo de Dermatologia (Melanoma / Neoplasias Cutâneas 4 Classes PROADI-SUS)
        const probTensor = rawResults[this.session.outputNames[0]];
        const probs = Array.from(probTensor.data);
        const classNames = this.metadata.classList || [
          'suspeita-melanoma', 'suspeita-pre-malignidade', 'suspeita-carcinoma', 'sem-suspeita-cancer'
        ];
        const radlexCodes = this.metadata.radlexList || ['RID38870', 'RID38871', 'RID38872', 'RID38873'];
        const thresholds = this.metadata.thresholdList || [0.50, 0.40, 0.50, 0.50];

        const friendlyLabels = {
          'suspeita-melanoma': 'Suspeita de Melanoma (Maligno)',
          'suspeita-pre-malignidade': 'Suspeita de Pré-Malignidade (Ceratose Actínica)',
          'suspeita-carcinoma': 'Suspeita de Carcinoma (CBC / CEC)',
          'sem-suspeita-cancer': 'Sem Suspeita de Câncer (Benigno)'
        };

        const findings = classNames.map((name, i) => {
          const p = probs[i] !== undefined ? probs[i] : 0.0;
          const th = thresholds[i] !== undefined ? thresholds[i] : 0.50;
          return {
            index: i,
            key: name,
            name: friendlyLabels[name] || name,
            radlexCode: radlexCodes[i] || 'RID_GENERIC',
            probability: Number(p.toFixed(4)),
            threshold: th,
            detected: p >= th,
            isMelanoma: name.includes('melanoma'),
            isCarcinoma: name.includes('carcinoma'),
            isPreMalignant: name.includes('pre-malignidade'),
            isBenign: name.includes('sem-suspeita')
          };
        });

        const sorted = [...findings].sort((a, b) => b.probability - a.probability);
        const topFinding = sorted[0];

        let urgencyLevel = 'LOW_RISK';
        let urgencyTitle = 'Baixo Risco Oncológico';
        let urgencyBadge = 'Sem Suspeita Oncológica';

        if (findings[0] && (findings[0].detected || topFinding.key === 'suspeita-melanoma')) {
          urgencyLevel = 'CRITICAL_MELANOMA';
          urgencyTitle = 'ALERTA CRÍTICO: Suspeita Elevada de Melanoma';
          urgencyBadge = 'Encaminhamento Urgente';
        } else if (findings[2] && (findings[2].detected || topFinding.key === 'suspeita-carcinoma')) {
          urgencyLevel = 'URGENT_CARCINOMA';
          urgencyTitle = 'ATENÇÃO: Suspeita de Carcinoma Cutâneo';
          urgencyBadge = 'Avaliação Presencial / Biópsia';
        } else if (findings[1] && (findings[1].detected || topFinding.key === 'suspeita-pre-malignidade')) {
          urgencyLevel = 'ATTENTION_PREMALIGNANT';
          urgencyTitle = 'ATENÇÃO: Lesão Pré-Maligna Detectada';
          urgencyBadge = 'Acompanhamento Dermatológico';
        }

        parsedResults = {
          type: '2D_SKIN_LESION_CLASSIFICATION',
          findings: findings,
          rawProbabilities: probs.map(p => Number(p.toFixed(6))),
          topFinding: topFinding,
          urgencyLevel: urgencyLevel,
          urgencyTitle: urgencyTitle,
          urgencyBadge: urgencyBadge,
          melanomaScore: findings[0] ? findings[0].probability : 0.0,
          melanomaDetected: findings[0] ? findings[0].detected : false,
          rawMaps: null
        };
      } else {
        // Modelo de Tórax:
        // Output 0: clinical_probabilities [1, 10] (9 elementares + Escore TB)
        // Output 1: maps [1, 9, 16, 16] (Heatmaps espaciais)
        const probTensor = rawResults[this.session.outputNames[0]];
        const mapTensor = rawResults[this.session.outputNames[1]];

        const probs = Array.from(probTensor.data);
        const classNames = this.metadata.classList || [
          'Atelectasia', 'Cardiomegalia', 'Alargamento Mediastino', 'Consolidação',
          'Edema Pulmonar', 'Pneumotórax', 'Opacidade Pulmonar', 'Lesão Pulmonar',
          'Derrame Pleural', 'Tuberculose (Escore Composto)'
        ];
        const radlexCodes = this.metadata.radlexList || [];
        const thresholds = this.metadata.thresholdList || [0.42, 0.48, 0.45, 0.46, 0.44, 0.35, 0.45, 0.40, 0.42, 0.40];

        const findings = classNames.map((name, i) => {
          const p = probs[i] !== undefined ? probs[i] : 0.0;
          const th = thresholds[i] !== undefined ? thresholds[i] : 0.40;
          return {
            index: i,
            name: name,
            radlexCode: radlexCodes[i] || 'RID_GENERIC',
            probability: Number(p.toFixed(4)),
            threshold: th,
            detected: p >= th,
            isTbScore: i === 9
          };
        });

        parsedResults = {
          type: '2D_CLASSIFICATION_HEATMAP',
          findings: findings,
          rawProbabilities: probs.map(p => Number(p.toFixed(6))),
          tbScore: findings[9] ? findings[9].probability : 0.0,
          tbDetected: findings[9] ? findings[9].detected : false,
          rawMaps: mapTensor ? mapTensor.data : null
        };
      }

    } else if (this.dimensionality === '3D') {
      // Modelo de Crânio (3D U-Net CTE3D):
      // Output: activation_26 [1, 256, 256, 256, 3] (Cérebro, Ventrículos, Fundo)
      const outTensor = rawResults[this.session.outputNames[0]];
      const data = outTensor.data;
      const totalVoxels = 256 * 256 * 256;
      const voxelVolumeCm3 = options.voxelVolumeCm3 || 0.001; // 1 mm³ = 0.001 cm³

      const rawBrainMask = new Uint8Array(totalVoxels);
      const rawVentricleMask = new Uint8Array(totalVoxels);

      // Limiares de ativação inicial (idênticos à produção)
      for (let i = 0; i < totalVoxels; i++) {
        const pBrain = data[i * 3 + 0];
        const pVentr = data[i * 3 + 1];
        const pBackg = data[i * 3 + 2];

        if (pVentr > 0.45 && pVentr > pBackg) {
          rawVentricleMask[i] = 1;
          rawBrainMask[i] = 1;
        } else if (pBrain > 0.35 && pBrain > pBackg) {
          rawBrainMask[i] = 1;
        }
      }

      // Libera tensores 3D pesados (~268 MB) imediatamente antes da morfologia 3D
      if (outTensor && typeof outTensor.dispose === 'function') {
        try { outTensor.dispose(); } catch (_) {}
      }
      if (tensor && typeof tensor.dispose === 'function') {
        try { tensor.dispose(); } catch (_) {}
      }

      // Aplica pós-processamento morfológico 3D de produção (SimpleITK CCL + Closing + Containment)
      let brainMask = rawBrainMask;
      let ventricleMask = rawVentricleMask;
      let brainVoxelCount = 0;
      let ventricleVoxelCount = 0;

      if (typeof Morphology3D !== 'undefined') {
        const postProcessed = Morphology3D.postProcessBrainAndVentricles(rawBrainMask, rawVentricleMask, 256);
        brainMask = postProcessed.brainMask;
        ventricleMask = postProcessed.ventricleMask;
        brainVoxelCount = postProcessed.brainVoxelCount;
        ventricleVoxelCount = postProcessed.ventricleVoxelCount;
      } else {
        for (let i = 0; i < totalVoxels; i++) {
          if (brainMask[i]) brainVoxelCount++;
          if (ventricleMask[i]) ventricleVoxelCount++;
        }
      }

      const brainVolumeCm3 = Number((brainVoxelCount * voxelVolumeCm3).toFixed(1));
      const ventricleVolumeCm3 = Number((ventricleVoxelCount * voxelVolumeCm3).toFixed(1));
      const vicPercent = brainVolumeCm3 > 0 ? Number(((ventricleVolumeCm3 / brainVolumeCm3) * 100).toFixed(2)) : 0;

      parsedResults = {
        type: '3D_VOLUMETRY_SEGMENTATION',
        brainVolumeCm3,
        ventricleVolumeCm3,
        vicPercent,
        brainMask,
        ventricleMask,
        morphologyApplied: typeof Morphology3D !== 'undefined'
      };
    }

    const tPost = performance.now() - tPostStart;
    const externalPreMs = options.externalPreprocessMs || 0;
    const totalPreprocessMs = externalPreMs + tPre;
    const totalElapsedMs = totalPreprocessMs + tInfer + tPost;

    return {
      ...parsedResults,
      telemetry: {
        preprocessMs: Math.round(totalPreprocessMs),
        inferenceMs: Math.round(tInfer),
        postprocessMs: Math.round(tPost),
        totalMs: Math.round(totalElapsedMs),
        provider: this.activeProvider,
        dimensionality: this.dimensionality
      }
    };
  }

  getModelMetadata() {
    return this.metadata;
  }
}

window.UniversalEdgeEngine = UniversalEdgeEngine;
