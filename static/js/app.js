/**
 * App - Multimodal Inference Orchestrator for Zero-Egress Browser Runtime
 * Proadi-SUS Imaging Bank • Hospital Israelita Albert Einstein — Research Prototype
 * 
 * 100% Client-Side (Zero Egress):
 * - Seleção de exames locais e reconstrução volumétrica 3D inteiramente no navegador.
 * - Inferência Multi-Tier (ONNX Runtime Web WASM SIMD / WebGL / WebGPU).
 * - Renderização multiplanar (2D Tórax e 3D Neuro MPR).
 * - Local HL7 FHIR R4 technical bundle serialization and WebCrypto SHA-256 fingerprinting.
 */

document.addEventListener('DOMContentLoaded', async () => {
  // --- 1. Instâncias Principais dos Motores e Visualizadores ---
  const engine = new UniversalEdgeEngine();
  const fhirBuilder = new FhirRndsBuilder({ cnes: 'LOCAL-SANDBOX' });
  const viewer2D = new CornerstoneLite('xrayCanvas');
  const dicomLoader = new DicomLoader();

  // Visualizadores 3D Triplanares (Axial XY, Coronal XZ, Sagital YZ) + Renderizador 3D
  const axialViewer = new SliceViewer('axialCanvas', 'axial');
  const coronalViewer = new SliceViewer('coronalCanvas', 'coronal');
  const sagittalViewer = new SliceViewer('sagittalCanvas', 'sagittal');
  const volume3dRenderer = typeof Slicer3DRenderer !== 'undefined' ? new Slicer3DRenderer('volume3dCanvas') : null;
  let currentVolume3D = null;
  let currentBrainMask = null;
  let currentVentricleMask = null;
  let currentRoiMask = null;
  let customSegments = [];
  let nextCustomSegmentId = 4;
  let activeSegmentId = 3;
  let isNeuroFullscreen = false;
  let isSegDockOpen = false;
  let currentVoxelVolumeCm3 = 0.001;
  let currentVoxelSpacing = [1.0, 1.0, 1.0];
  let undoStack = [];

  // Estado da aplicação
  let availableExams = [];
  let currentExam = null;
  let lastInferenceResult = null;
  let lastModel1Bundle = null;
  let lastModel2Bundle = null;
  let activeTabFhir = 'MODEL_2';
  let neuroPatientAge = 68;
  let neuroPatientSex = 'M';
  let neuroDemoSource = 'default';
  let activeNormCurve = 'ventricular';
  const NEURO_BASELINE_KEY = 'rnds_neuro_longitudinal_baseline_v1';

  // --- 2. Elementos do DOM ---
  const examListContainer = document.getElementById('examListContainer');
  const hardwareBadge = document.getElementById('hardwareBadge');
  const hardwareText = document.getElementById('hardwareText');
  const hardwareDot = document.getElementById('hardwareDot');
  const activeModelLabel = document.getElementById('activeModelLabel');
  const inferenceOverlay = document.getElementById('inferenceOverlay');
  const progressStatusText = document.getElementById('progressStatusText');
  const progressBarFill = document.getElementById('progressBarFill');

  const wrapper2D = document.getElementById('wrapper2D');
  const viewportContainer = document.querySelector('.viewport-container');
  const neuroViewerContainer = document.getElementById('neuroViewerContainer');
  const toolbar2D = document.getElementById('toolbar2D');
  const toolbarSkin = document.getElementById('toolbarSkin');
  const toolbar3D = document.getElementById('toolbar3D');
  const btnToggleSegDock = document.getElementById('btnToggleSegDock');
  const btnNeuroFullscreen = document.getElementById('btnNeuroFullscreen');
  const btnQuickAddSegClass = document.getElementById('btnQuickAddSegClass');
  const customMaskTogglesBar = document.getElementById('customMaskTogglesBar');

  // Controles do Dock Lateral de Segmentação / Fullscreen
  const btnCloseSegDock = document.getElementById('btnCloseSegDock');
  const dockModelStatus = document.getElementById('dockModelStatus');
  const dockSliceSlider = document.getElementById('dockSliceSlider');
  const dockSliceVal = document.getElementById('dockSliceVal');
  const dockOpacitySlider = document.getElementById('dockOpacitySlider');
  const dockOpacityVal = document.getElementById('dockOpacityVal');
  const dockBtnCrosshair = document.getElementById('dockBtnCrosshair');
  const dockBtnPaint = document.getElementById('dockBtnPaint');
  const dockBtnErase = document.getElementById('dockBtnErase');
  const dockBrushRadiusSlider = document.getElementById('dockBrushRadiusSlider');
  const dockBrushRadiusVal = document.getElementById('dockBrushRadiusVal');
  const dockChkBrush3D = document.getElementById('dockChkBrush3D');
  const dockChkThresholdHU = document.getElementById('dockChkThresholdHU');
  const btnToggleAddClassForm = document.getElementById('btnToggleAddClassForm');
  const newSegClassForm = document.getElementById('newSegClassForm');
  const inputNewSegName = document.getElementById('inputNewSegName');
  const inputNewSegColor = document.getElementById('inputNewSegColor');
  const btnCancelNewSeg = document.getElementById('btnCancelNewSeg');
  const segClassList = document.getElementById('segClassList');
  const dockBtnUndo = document.getElementById('dockBtnUndo');
  const dockBtnClearActive = document.getElementById('dockBtnClearActive');
  const dockBtnAutoRotate = document.getElementById('dockBtnAutoRotate');
  const dockBtnExportNifti = document.getElementById('dockBtnExportNifti');
  const dockMetricVic = document.getElementById('dockMetricVic');

  const tbScoreCard = document.getElementById('tbScoreCard');
  const tbScoreValue = document.getElementById('tbScoreValue');
  const tbScoreBadge = document.getElementById('tbScoreBadge');
  const skinScoreCard = document.getElementById('skinScoreCard');
  const skinScoreValue = document.getElementById('skinScoreValue');
  const skinScoreBadge = document.getElementById('skinScoreBadge');
  const skinRecommendationText = document.getElementById('skinRecommendationText');
  const findingsCardTitle = document.getElementById('findingsCardTitle');
  const findingsCardSub = document.getElementById('findingsCardSub');
  const findingsList = document.getElementById('findingsList');

  const neuroCdssSection = document.getElementById('neuroCdssSection');
  const neuroDemoSourceBadge = document.getElementById('neuroDemoSourceBadge');
  const inputNeuroAge = document.getElementById('inputNeuroAge');
  const selectNeuroSex = document.getElementById('selectNeuroSex');
  const btnNormCurveVentr = document.getElementById('btnNormCurveVentr');
  const btnNormCurveBrain = document.getElementById('btnNormCurveBrain');
  const neuroNormativeCanvas = document.getElementById('neuroNormativeCanvas');
  const neuroNormativeLegend = document.getElementById('neuroNormativeLegend');
  const neuroLongitudinalInfo = document.getElementById('neuroLongitudinalInfo');
  const btnSetNeuroBaseline = document.getElementById('btnSetNeuroBaseline');
  const btnClearNeuroBaseline = document.getElementById('btnClearNeuroBaseline');
  const neuroPreReportBox = document.getElementById('neuroPreReportBox');
  const btnCopyPreReport = document.getElementById('btnCopyPreReport');
  const neuroDemographicsModal = document.getElementById('neuroDemographicsModal');
  const modalNeuroAgeInput = document.getElementById('modalNeuroAgeInput');
  const modalNeuroSexSelect = document.getElementById('modalNeuroSexSelect');
  const btnConfirmNeuroDemo = document.getElementById('btnConfirmNeuroDemo');

  const telemetryPre = document.getElementById('telemetryPre');
  const telemetryInfer = document.getElementById('telemetryInfer');
  const telemetryPost = document.getElementById('telemetryPost');
  const telemetryTotal = document.getElementById('telemetryTotal');

  const fhirJsonViewer = document.getElementById('fhirJsonViewer');
  const btnShowModel1 = document.getElementById('btnShowModel1');
  const btnShowModel2 = document.getElementById('btnShowModel2');

  const btnTransmitRnds = document.getElementById('btnTransmitRnds');
  const receiptModal = document.getElementById('receiptModal');
  const btnCloseModal = document.getElementById('btnCloseModal');

  // Controles 2D
  const btnToggleHeatmap = document.getElementById('btnToggleHeatmap');
  const btnInvertColors = document.getElementById('btnInvertColors');
  const opacitySlider = document.getElementById('opacitySlider');
  const opacityVal = document.getElementById('opacityVal');

  // Controles 3D
  const sliceSlider = document.getElementById('sliceSlider');
  const sliceVal = document.getElementById('sliceVal');

  // Modal de Upload Especializado
  const btnOpenUploadModal = document.getElementById('btnOpenUploadModal');
  const uploadModal = document.getElementById('uploadModal');
  const btnCloseUploadModal = document.getElementById('btnCloseUploadModal');
  const btnTriggerFolderUpload = document.getElementById('btnTriggerFolderUpload');
  const btnTriggerChestUpload = document.getElementById('btnTriggerChestUpload');
  const btnTriggerSkinUpload = document.getElementById('btnTriggerSkinUpload');
  const btnTriggerDermoscopyUpload = document.getElementById('btnTriggerDermoscopyUpload');
  const inputFolderUpload = document.getElementById('inputFolderUpload');
  const inputChestUpload = document.getElementById('inputChestUpload');
  const inputSkinUpload = document.getElementById('inputSkinUpload');
  const inputDermoscopyUpload = document.getElementById('inputDermoscopyUpload');
  const uploadStatusMessage = document.getElementById('uploadStatusMessage');
  const btnPlaceholderUpload = document.getElementById('btnPlaceholderUpload');
  const emptyViewerPlaceholder = document.getElementById('emptyViewerPlaceholder');

  if (btnPlaceholderUpload && uploadModal) {
    btnPlaceholderUpload.addEventListener('click', () => {
      uploadModal.style.display = 'flex';
      if (uploadStatusMessage) uploadStatusMessage.style.display = 'none';
    });
  }

  // --- 3. Gerenciador de Exames Clínicos (Manifesto + Upload Local Zero Egress) ---
  async function loadExams() {
    try {
      const resp = await fetch('/static/exams-manifest.json');
      if (resp.ok) {
        const data = await resp.json();
        availableExams = data.exams || [];
      } else {
        availableExams = [];
      }
    } catch (e) {
      console.warn('Falha ao ler manifesto de exames:', e);
      availableExams = [];
    }
    renderExamList(availableExams);
    if (activeModelLabel) {
      activeModelLabel.innerText = availableExams.length > 0
        ? `${availableExams.length} exames prontos para análise na borda`
        : 'Aguardando envio de exame...';
    }
  }

  function renderExamList(exams) {
    examListContainer.innerHTML = '';

    if (!exams || exams.length === 0) {
      examListContainer.innerHTML = `
        <div class="empty-exams-placeholder" style="text-align: center; padding: 28px 12px; color: var(--text-muted); border: 2px dashed rgba(255,255,255,0.12); border-radius: var(--radius-md); margin-top: 10px;">
          <div style="font-size: 2rem; margin-bottom: 8px;">📂</div>
          <div style="font-weight: 600; font-size: 0.85rem; color: var(--text-primary); margin-bottom: 4px;">Nenhum exame carregado</div>
          <div style="font-size: 0.72rem; line-height: 1.4; color: var(--text-muted); margin-bottom: 14px;">
            Envie uma pasta de TC de crânio, Raio-X de tórax ou foto de lesão de pele.
          </div>
          <button class="btn-primary" style="font-size: 0.75rem; padding: 6px 12px; width: 100%; cursor: pointer;" onclick="document.getElementById('uploadModal').style.display='flex'">
            📤 Enviar Exame
          </button>
        </div>
      `;
      return;
    }

    exams.forEach(exam => {
      const card = document.createElement('div');
      card.className = `exam-card ${currentExam && currentExam.id === exam.id ? 'active' : ''}`;
      card.dataset.id = exam.id;

      let modClass = 'cr';
      let modText = `${exam.modality} • ${exam.bodyPart}`;
      if (exam.modality && exam.modality.toLowerCase() === 'ct') {
        modClass = 'ct';
      } else if (exam.subtype === 'DERMOSCOPY' || (exam.modality && exam.modality.toLowerCase() === 'dms')) {
        modClass = 'dms';
        modText = 'DMS • DERMATO';
      } else if (exam.modality && exam.modality.toLowerCase() === 'xc') {
        modClass = 'xc';
        modText = 'XC • MACRO';
      }

      card.innerHTML = `
        <div class="exam-card-header">
          <span class="exam-modality-badge ${modClass}">${modText}</span>
          ${exam.isRecommended ? '<span style="background: rgba(16, 185, 129, 0.2); color: #34d399; font-size: 0.65rem; padding: 2px 6px; border-radius: 4px; font-weight: 600;">⭐ Recomendada</span>' : ''}
          <span class="exam-meta">${exam.type}</span>
        </div>
        <div class="exam-title">${exam.title}</div>
        ${exam.recommendationReason ? `<div style="font-size: 0.68rem; color: #38bdf8; margin-top: 3px;">🎯 ${exam.recommendationReason}</div>` : ''}
        <div class="exam-meta" style="margin-top: 4px;">Algoritmo: ${exam.modelName.split(' ')[0]}</div>
      `;

      card.addEventListener('click', () => selectExam(exam));
      examListContainer.appendChild(card);
    });
  }

  // --- 4. Roteamento Clínico de Exames (Exam Router) ---
  async function selectExam(exam) {
    currentExam = exam;
    renderExamList(availableExams);

    if (emptyViewerPlaceholder) emptyViewerPlaceholder.style.display = 'none';

    activeModelLabel.innerText = `Roteando para: ${exam.modelName}`;
    btnTransmitRnds.disabled = true;

    if (exam.type === '2D') {
      if (isNeuroFullscreen) setNeuroFullscreen(false);
      if (viewportContainer) viewportContainer.classList.remove('neuro-mode');
      wrapper2D.style.display = 'flex';
      neuroViewerContainer.style.display = 'none';
      toolbar3D.style.display = 'none';
      if (btnToggleSegDock) btnToggleSegDock.style.display = 'none';
      if (btnNeuroFullscreen) btnNeuroFullscreen.style.display = 'none';
      if (neuroCdssSection) neuroCdssSection.style.display = 'none';

      const isSkin = (exam.bodyPart && exam.bodyPart.toUpperCase() === 'SKIN') ||
                     (exam.modality === 'XC') ||
                     (exam.modality === 'DMS') ||
                     (exam.recommendedModel && exam.recommendedModel.includes('melanoma'));

      if (isSkin) {
        toolbar2D.style.display = 'none';
        if (toolbarSkin) toolbarSkin.style.display = 'flex';
        tbScoreCard.style.display = 'none';
        if (skinScoreCard) skinScoreCard.style.display = 'block';

        const isDermoscopy = exam.subtype === 'DERMOSCOPY' || (exam.title && exam.title.toLowerCase().includes('dermatoscop')) || exam.modality === 'DMS';
        if (isDermoscopy) {
          if (findingsCardTitle) findingsCardTitle.innerText = '🔬 Dermatoscopia Digital (Epiluminescência)';
          if (findingsCardSub) findingsCardSub.innerText = '4 Classes Softmax (Out-of-Domain Stress Test)';
        } else {
          if (findingsCardTitle) findingsCardTitle.innerText = '📱 Foto Clínica de Pele (Smartphone Macro)';
          if (findingsCardSub) findingsCardSub.innerText = '4 Classes Softmax (EfficientNet-B4)';
        }
        await processMelanomaExam(exam);
      } else {
        toolbar2D.style.display = 'flex';
        if (toolbarSkin) toolbarSkin.style.display = 'none';
        tbScoreCard.style.display = 'block';
        if (skinScoreCard) skinScoreCard.style.display = 'none';
        if (findingsCardTitle) findingsCardTitle.innerText = '🔬 9 Patologias Torácicas';
        if (findingsCardSub) findingsCardSub.innerText = 'Ponto de Corte (Youden)';
        await processToraxExam(exam);
      }
    } else {
      if (viewportContainer) viewportContainer.classList.add('neuro-mode');
      wrapper2D.style.display = 'none';
      neuroViewerContainer.style.display = 'flex';
      toolbar2D.style.display = 'none';
      if (toolbarSkin) toolbarSkin.style.display = 'none';
      toolbar3D.style.display = 'flex';
      if (btnToggleSegDock) btnToggleSegDock.style.display = 'inline-flex';
      if (btnNeuroFullscreen) btnNeuroFullscreen.style.display = 'inline-flex';
      if (neuroCdssSection) neuroCdssSection.style.display = 'flex';
      tbScoreCard.style.display = 'none';
      if (skinScoreCard) skinScoreCard.style.display = 'none';

      if (findingsCardTitle) findingsCardTitle.innerText = '🧠 Segmentação Volumétrica de Crânio (3D)';
      if (findingsCardSub) findingsCardSub.innerText = 'Padrão Neuro-CTE3D (U-Net)';

      await processNeuroExam(exam);
    }
  }

  // --- 5. Processamento de Exame de Tórax (2D) ---
  async function processToraxExam(exam) {
    try {
      showProgress('Carregando imagem radiológica...', 15);
      await viewer2D.loadImage(exam.fileUrl);

      showProgress('Inicializando motor neural de Tórax (ONNX Tri-Tier)...', 30);
      const modelPath = `/static/models/${exam.recommendedModel}`;
      if (engine.modelPath && engine.modelPath !== modelPath) {
        await engine.release();
      }

      await engine.loadModel(modelPath, (p) => {
        showProgress(p.message, p.percent);
      });

      updateHardwareBadge(engine.activeProvider);

      showProgress('Executando inferência e gerando mapas de atenção...', 70);
      await new Promise(r => setTimeout(r, 40));

      const tPre2DStart = performance.now();
      const inputTensorData = viewer2D.getNormalizedTensorData();
      const tPre2D = performance.now() - tPre2DStart;

      const result = await engine.runInference(inputTensorData, { externalPreprocessMs: tPre2D });
      lastInferenceResult = result;

      renderToraxResults(result);

      if (result.findings && result.findings.length > 0) {
        viewer2D.generateHeatmap(result.rawMaps, 9);
      }

      generateFhirBundles(exam, result);
      btnTransmitRnds.disabled = false;
      activeModelLabel.innerText = `Pronto: ${exam.modelName}`;
    } catch (err) {
      console.error('Falha no processamento de Tórax:', err);
      activeModelLabel.innerText = `Erro: ${err.message}`;
      alert(`Erro ao processar exame: ${err.message}`);
    } finally {
      hideProgress();
    }
  }

  function renderToraxResults(result) {
    const tbVal = result.tbScore;
    tbScoreValue.innerText = `${(tbVal * 100).toFixed(1)}%`;

    if (result.tbDetected) {
      tbScoreCard.className = 'tb-score-box alert-high';
      tbScoreBadge.className = 'tb-score-badge positive';
      tbScoreBadge.innerText = 'Risco Significativo de TB Ativa';
    } else {
      tbScoreCard.className = 'tb-score-box alert-low';
      tbScoreBadge.className = 'tb-score-badge negative';
      tbScoreBadge.innerText = 'Baixo Risco de Tuberculose';
    }

    findingsList.innerHTML = '';
    result.findings.forEach(f => {
      const row = document.createElement('div');
      row.className = `finding-row ${f.isTbScore ? 'active-heatmap' : ''}`;
      row.dataset.index = f.index;

      const probPct = (f.probability * 100).toFixed(1);
      const color = f.detected ? 'var(--accent-danger)' : 'var(--text-primary)';

      row.innerHTML = `
        <div>
          <div class="finding-name" style="${f.detected ? 'color: var(--accent-danger); font-weight: 700;' : ''}">${f.name}</div>
          <div class="finding-radlex">${f.radlexCode} • Corte: ${(f.threshold * 100).toFixed(0)}%</div>
        </div>
        <div class="finding-prob" style="color: ${color};">
          ${probPct}% ${f.detected ? '⚠️' : ''}
        </div>
      `;

      row.addEventListener('click', () => {
        document.querySelectorAll('.finding-row').forEach(r => r.classList.remove('active-heatmap'));
        row.classList.add('active-heatmap');
        viewer2D.generateHeatmap(result.rawMaps, f.index);
        const sel = document.getElementById('selectHeatmapClass');
        if (sel) sel.value = f.index;
      });

      findingsList.appendChild(row);
    });

    updateTelemetry(result.telemetry);
  }

  // --- Processamento de Exame de Pele / Melanoma (2D - EfficientNet-B4) ---
  async function processMelanomaExam(exam) {
    try {
      showProgress('Carregando foto de lesão de pele...', 15);
      await viewer2D.loadImage(exam.fileUrl);
      viewer2D.clearHeatmap(); // Assegura que nenhum heatmap residual de tórax permaneça ativo

      showProgress('Inicializando motor neural de Dermatologia (ONNX Tri-Tier)...', 30);
      const modelPath = `/static/models/${exam.recommendedModel || 'melanoma_clinical_selfcontained.onnx'}`;
      if (engine.modelPath && engine.modelPath !== modelPath) {
        await engine.release();
      }

      await engine.loadModel(modelPath, (p) => {
        showProgress(p.message, p.percent);
      });

      updateHardwareBadge(engine.activeProvider);

      showProgress('Executando inferência oncodermatológica (EfficientNet-B4)...', 70);
      await new Promise(r => setTimeout(r, 40));

      const tPre2DStart = performance.now();
      // Normalização ImageNet [1, 380, 380, 3] NHWC
      const inputTensorData = viewer2D.getNormalizedTensorData({
        targetWidth: 380,
        targetHeight: 380,
        normalization: 'imagenet',
        layout: 'NHWC'
      });
      const tPre2D = performance.now() - tPre2DStart;

      const result = await engine.runInference(inputTensorData, { externalPreprocessMs: tPre2D });
      lastInferenceResult = result;

      renderMelanomaResults(result);

      generateFhirBundles(exam, result);
      btnTransmitRnds.disabled = false;
      activeModelLabel.innerText = `Pronto: ${exam.modelName}`;
    } catch (err) {
      console.error('Falha no processamento de Pele:', err);
      activeModelLabel.innerText = `Erro: ${err.message}`;
      alert(`Erro ao processar exame dermatológico: ${err.message}`);
    } finally {
      hideProgress();
    }
  }

  function renderMelanomaResults(result) {
    if (tbScoreCard) tbScoreCard.style.display = 'none';
    if (skinScoreCard) skinScoreCard.style.display = 'block';

    const topFinding = result.topFinding || result.findings[0];
    const topPct = (topFinding.probability * 100).toFixed(1);

    skinScoreValue.innerText = `${topPct}%`;

    if (result.urgencyLevel === 'CRITICAL_MELANOMA') {
      skinScoreCard.className = 'tb-score-box alert-high';
      skinScoreBadge.className = 'tb-score-badge positive';
      skinScoreBadge.innerText = '🚨 ALERTA CRÍTICO: Suspeita de Melanoma';
      skinRecommendationText.innerText = 'Prioridade Máxima (Vermelho) • Encaminhamento imediato para dermatologista / biópsia excisional.';
    } else if (result.urgencyLevel === 'URGENT_CARCINOMA') {
      skinScoreCard.className = 'tb-score-box alert-medium';
      skinScoreBadge.className = 'tb-score-badge';
      skinScoreBadge.style.backgroundColor = 'rgba(245, 158, 11, 0.2)';
      skinScoreBadge.style.color = '#f59e0b';
      skinScoreBadge.innerText = '⚠️ ATENÇÃO: Suspeita de Carcinoma';
      skinRecommendationText.innerText = 'Prioridade Média (Amarelo) • Avaliação dermatológica presencial para confirmação diagnóstica.';
    } else if (result.urgencyLevel === 'ATTENTION_PREMALIGNANT') {
      skinScoreCard.className = 'tb-score-box alert-medium';
      skinScoreBadge.className = 'tb-score-badge';
      skinScoreBadge.style.backgroundColor = 'rgba(245, 158, 11, 0.2)';
      skinScoreBadge.style.color = '#f59e0b';
      skinScoreBadge.innerText = '⚠️ ATENÇÃO: Lesão Pré-Maligna';
      skinRecommendationText.innerText = 'Acompanhamento na Atenção Primária à Saúde ou crioterapia para ceratose actínica.';
    } else {
      skinScoreCard.className = 'tb-score-box alert-low';
      skinScoreBadge.className = 'tb-score-badge negative';
      skinScoreBadge.innerText = '✅ Baixo Risco (Sem Suspeita)';
      skinRecommendationText.innerText = 'Lesão compatível com benignidade. Orientação de fotoproteção e reavaliação se houver mudança clínica.';
    }

    // Renderiza lista de 4 classes
    findingsList.innerHTML = '';
    result.findings.forEach(f => {
      const row = document.createElement('div');
      row.className = `finding-row ${f.index === topFinding.index ? 'active-heatmap' : ''}`;
      row.dataset.index = f.index;

      const probPct = (f.probability * 100).toFixed(1);
      let color = 'var(--text-primary)';
      if (f.isMelanoma && f.detected) color = 'var(--accent-danger)';
      else if ((f.isCarcinoma || f.isPreMalignant) && f.detected) color = 'var(--accent-warning)';
      else if (f.isBenign && f.detected) color = 'var(--accent-sus-green)';

      row.innerHTML = `
        <div>
          <div class="finding-name" style="${f.detected ? 'font-weight: 700; color: ' + color : ''}">${f.name}</div>
          <div class="finding-radlex">${f.radlexCode} • Limiar: ${(f.threshold * 100).toFixed(0)}%</div>
        </div>
        <div class="finding-prob" style="color: ${color};">
          ${probPct}% ${f.detected ? '⚠️' : ''}
        </div>
      `;

      findingsList.appendChild(row);
    });

    updateTelemetry(result.telemetry);
  }

  // --- 6. Processamento de Exame de Neuro (3D Triplanar + 3D Slicer Segment Editor) ---
  function countMaskVoxelsFast(mask) {
    if (!mask) return 0;
    let count = 0;
    const u32 = new Uint32Array(mask.buffer, mask.byteOffset, mask.byteLength >> 2);
    for (let u = 0; u < u32.length; u++) {
      if (u32[u] === 0) continue;
      const base = u << 2;
      if (mask[base]) count++;
      if (mask[base + 1]) count++;
      if (mask[base + 2]) count++;
      if (mask[base + 3]) count++;
    }
    return count;
  }

  function hexToRgb(hex) {
    const clean = String(hex || '#f59e0b').replace('#', '');
    if (clean.length !== 6) return [245, 158, 11];
    const num = parseInt(clean, 16);
    if (Number.isNaN(num)) return [245, 158, 11];
    return [(num >> 16) & 255, (num >> 8) & 255, num & 255];
  }

  function escapeHtmlText(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function getMaskBySegmentId(segId) {
    if (segId === 1) return currentBrainMask;
    if (segId === 2) return currentVentricleMask;
    if (segId === 3) return currentRoiMask;
    const custom = customSegments.find(s => s.id === segId);
    return custom ? custom.mask : null;
  }

  function syncCustomSegmentsToViewers(refresh3D = false) {
    axialViewer.setCustomSegments(customSegments);
    coronalViewer.setCustomSegments(customSegments);
    sagittalViewer.setCustomSegments(customSegments);
    if (refresh3D && volume3dRenderer) {
      volume3dRenderer.updateExtraSegments(customSegments);
    }
  }

  function updateUndoButtonsState() {
    const disabled = undoStack.length === 0;
    const undoBtn = document.getElementById('btnUndoMask');
    if (undoBtn) undoBtn.disabled = disabled;
    if (dockBtnUndo) dockBtnUndo.disabled = disabled;
  }

  function refreshSegmentVolumesInDock(brainVol, ventrVol, roiVol) {
    const bEl = document.getElementById('dockSegVol-1');
    const vEl = document.getElementById('dockSegVol-2');
    const rEl = document.getElementById('dockSegVol-3');
    if (bEl) bEl.innerText = `${brainVol} cm³`;
    if (vEl) vEl.innerText = `${ventrVol} cm³`;
    if (rEl) rEl.innerText = `${roiVol} cm³`;
    customSegments.forEach(seg => {
      const cEl = document.getElementById(`dockSegVol-${seg.id}`);
      if (cEl) cEl.innerText = `${seg.volumeCm3 ?? 0.0} cm³`;
    });
  }

  function recalculateLiveVolumes(refreshPanel = true) {
    if (!currentBrainMask || !currentVentricleMask) return;
    const brainVox = countMaskVoxelsFast(currentBrainMask);
    const ventrVox = countMaskVoxelsFast(currentVentricleMask);
    const roiVox = countMaskVoxelsFast(currentRoiMask);

    const brainVolumeCm3 = Number((brainVox * currentVoxelVolumeCm3).toFixed(1));
    const ventricleVolumeCm3 = Number((ventrVox * currentVoxelVolumeCm3).toFixed(1));
    const roiVolumeCm3 = Number((roiVox * currentVoxelVolumeCm3).toFixed(1));
    const vicPercent = brainVolumeCm3 > 0 ? Number(((ventricleVolumeCm3 / brainVolumeCm3) * 100).toFixed(2)) : 0;

    customSegments.forEach(seg => {
      const vox = countMaskVoxelsFast(seg.mask);
      seg.volumeCm3 = Number((vox * currentVoxelVolumeCm3).toFixed(1));
    });

    document.getElementById('metricBrainVol').innerText = `${brainVolumeCm3} cm³`;
    document.getElementById('metricVentrVol').innerText = `${ventricleVolumeCm3} cm³`;
    const roiEl = document.getElementById('metricRoiVol');
    if (roiEl) roiEl.innerText = `${roiVolumeCm3} cm³`;
    document.getElementById('metricVicRatio').innerText = `${vicPercent} %`;
    if (dockMetricVic) dockMetricVic.innerText = `${vicPercent} %`;

    refreshSegmentVolumesInDock(brainVolumeCm3, ventricleVolumeCm3, roiVolumeCm3);

    if (lastInferenceResult) {
      lastInferenceResult.brainVolumeCm3 = brainVolumeCm3;
      lastInferenceResult.ventricleVolumeCm3 = ventricleVolumeCm3;
      lastInferenceResult.roiVolumeCm3 = roiVolumeCm3;
      lastInferenceResult.vicPercent = vicPercent;
      lastInferenceResult.customSegmentsSummary = customSegments.map(s => ({
        id: s.id,
        name: s.name,
        volumeCm3: s.volumeCm3
      }));
      if (refreshPanel) {
        if (
          lastInferenceResult.type === '3D_VOLUMETRY_SEGMENTATION' &&
          typeof NeuroClinicalBiomarkers !== 'undefined'
        ) {
          lastInferenceResult.biomarkers = NeuroClinicalBiomarkers.computeMorphometricBiomarkers(
            currentBrainMask,
            currentVentricleMask,
            currentVoxelSpacing,
            currentVoxelVolumeCm3,
            256
          );
          refreshNeuroClinicalCdss(false);
        }
        renderNeuroResults(lastInferenceResult);
        if (currentExam) generateFhirBundles(currentExam, lastInferenceResult);
      }
    }
  }

  function syncCrosshair(x, y, z) {
    axialViewer.setCrosshair(x, y, z);
    coronalViewer.setCrosshair(x, y, z);
    sagittalViewer.setCrosshair(x, y, z);
    if (volume3dRenderer) volume3dRenderer.setCrosshair(x, y, z);
    const zVal = Math.max(0, Math.min(255, Math.round(z)));
    const labelText = `${zVal + 1}/256`;
    if (sliceSlider) sliceSlider.value = zVal;
    if (sliceVal) sliceVal.innerText = labelText;
    if (dockSliceSlider) dockSliceSlider.value = zVal;
    if (dockSliceVal) dockSliceVal.innerText = labelText;
  }

  function renderMprAll() {
    axialViewer.render();
    coronalViewer.render();
    sagittalViewer.render();
  }

  [axialViewer, coronalViewer, sagittalViewer].forEach((viewer) => {
    viewer.onCrosshairMove = (x, y, z) => {
      syncCrosshair(x, y, z);
    };
    viewer.onMaskLiveUpdate = () => {
      renderMprAll();
      recalculateLiveVolumes(false);
    };
    viewer.onStrokeComplete = (diff) => {
      undoStack.push(diff);
      if (undoStack.length > 30) undoStack.shift();
      updateUndoButtonsState();

      renderMprAll();
      recalculateLiveVolumes(true);
      if (volume3dRenderer) {
        if (diff.segment === 3) {
          volume3dRenderer.updateRoiOnly(currentRoiMask);
        } else if (diff.segment >= 4) {
          const customSeg = customSegments.find(s => s.id === diff.segment);
          if (customSeg) volume3dRenderer.updateExtraSegmentOnly(customSeg);
        } else {
          volume3dRenderer.updateMasks(currentBrainMask, currentVentricleMask, currentRoiMask);
        }
      }
    };
  });

  function isIOSWebKitDevice() {
    const ua = navigator.userAgent || '';
    return /iPhone|iPad|iPod/i.test(ua) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
  }

  function promptIos3dGuardModal() {
    return new Promise((resolve) => {
      const modal = document.getElementById('ios3dGuardModal');
      const btnSafe = document.getElementById('btnIosSafeMprOnly');
      const btnForce = document.getElementById('btnIosForce3dAnyway');
      if (!modal || !btnSafe || !btnForce) {
        resolve('force');
        return;
      }
      modal.style.display = 'flex';
      const cleanup = (choice) => {
        modal.style.display = 'none';
        btnSafe.removeEventListener('click', onSafe);
        btnForce.removeEventListener('click', onForce);
        resolve(choice);
      };
      const onSafe = () => cleanup('safe_mpr');
      const onForce = () => cleanup('force');
      btnSafe.addEventListener('click', onSafe);
      btnForce.addEventListener('click', onForce);
    });
  }

  async function processNeuroExam(exam) {
    try {
      // 1. Zera métricas visuais
      document.getElementById('metricBrainVol').innerText = '-- cm³';
      document.getElementById('metricVentrVol').innerText = '-- cm³';
      const roiEl = document.getElementById('metricRoiVol');
      if (roiEl) roiEl.innerText = '0.0 cm³';
      document.getElementById('metricVicRatio').innerText = '-- %';

      showProgress('Reconstruindo volume tomográfico DICOM no navegador (100% Client-Side)...', 15);

      const tPreVolumeStart = performance.now();
      // 2. Reconstrói volume 3D em Float32Array (256x256x256) diretamente no cliente
      const volResult = exam.demoSeriesFolder
        ? await dicomLoader.loadDemoSeriesFromServer(exam.demoSeriesFolder, (p) => {
            showProgress(p.message, p.percent);
          })
        : await dicomLoader.getSeriesVolume3D(exam.seriesId, (p) => {
            showProgress(p.message, p.percent);
          });
      const tPreVolume = performance.now() - tPreVolumeStart;

      currentVolume3D = volResult.volume;
      currentVoxelVolumeCm3 = volResult.voxelVolumeCm3 || 0.001;
      // Libera os blobs DICOM brutos (~378 MB em 717 cortes) logo após reconstruir o volume,
      // preservando apenas Float32Array(256³) na memória de notebooks de 4 GB
      if (exam.demoSeriesFolder) {
        dicomLoader.currentStudy = null;
        dicomLoader.selectedSeries = null;
        dicomLoader.volumeCache.clear();
      }
      const ps = volResult.pixelSpacing || [0.463, 0.463];
      const dx = ps[1] * 2;
      const dy = ps[0] * 2;
      const dz = Math.max(0.2, (currentVoxelVolumeCm3 * 1000) / (dx * dy));
      currentVoxelSpacing = [dx, dy, dz];

      currentBrainMask = null;
      currentVentricleMask = null;
      currentRoiMask = new Uint8Array(256 * 256 * 256);
      customSegments = [];
      nextCustomSegmentId = 4;
      activeSegmentId = 3;
      undoStack = [];
      updateUndoButtonsState();
      syncCustomSegmentsToViewers(true);
      renderSegmentClassControls();
      setActiveSegmentTarget(3, false);

      // Renderiza imediatamente as fatias brutas nos 3 planos ortogonais (MPR)
      axialViewer.setVolumeData(currentVolume3D, null, null, currentRoiMask);
      coronalViewer.setVolumeData(currentVolume3D, null, null, currentRoiMask);
      sagittalViewer.setVolumeData(currentVolume3D, null, null, currentRoiMask);
      syncCrosshair(128, 128, 128);

      const modelPath = `/static/models/${exam.recommendedModel}`;
      if (engine.modelPath && engine.modelPath !== modelPath) {
        await engine.release();
      }

      const urlParams = new URLSearchParams(window.location.search);
      const bypassIosGuard = urlParams.get('force3d') === '1';
      if (isIOSWebKitDevice() && !bypassIosGuard) {
        hideProgress();
        const choice = await promptIos3dGuardModal();
        if (choice === 'safe_mpr') {
          if (neuroCdssSection) neuroCdssSection.style.display = 'none';
          activeModelLabel.innerText = 'MPR 3D Local (iOS Safe Mode)';
          if (dockModelStatus) dockModelStatus.innerText = 'MPR 3D (Sem IA 3D no iOS)';
          findingsList.innerHTML = `
            <div style="padding: 12px; background: rgba(30, 41, 59, 0.8); border-radius: var(--radius-sm); border: 1px solid #f59e0b; font-size: 0.74rem; line-height: 1.45;">
              <strong style="color: #fbbf24; display: block; margin-bottom: 4px;">⚠️ Modo MPR Seguro no iOS (Apple WebKit)</strong>
              As fatias Axial, Coronal e Sagital estão ativas para navegação sem recarregamento da aba. A rede 3D U-Net (<code>[1, 16, 256³]</code>) exige <strong>&gt;2 GB</strong> de RAM contígua e excede o teto Jetsam (~1,3 GB) imposto pelo WebKit em iPhones de 4 GB (como o iPhone 13). Os exames 2D (Tórax e Pele) rodam integralmente.
            </div>
          `;
          return;
        }
      }

      // 3. Inicializa o motor ONNX WASM SIMD Multi-Core
      showProgress('Inicializando motor neural 3D (WASM SIMD Multi-Core)...', 40);

      await engine.loadModel(modelPath, (p) => {
        showProgress(p.message, p.percent);
      });

      updateHardwareBadge(engine.activeProvider);

      // 4. Executa Inferência 3D U-Net (segmentação de parênquima e ventrículos)
      showProgress('Executando inferência 3D U-Net e cálculo volumétrico...', 70);
      await new Promise(r => setTimeout(r, 60));

      const result = await engine.runInference(currentVolume3D, {
        voxelVolumeCm3: currentVoxelVolumeCm3,
        externalPreprocessMs: tPreVolume
      });
      result.roiVolumeCm3 = 0.0;
      lastInferenceResult = result;

      currentBrainMask = result.brainMask;
      currentVentricleMask = result.ventricleMask;

      // Demografia DICOM explícita (se ausente, abre modal após renderizar resultado)
      const demo = volResult.patientDemographics || null;
      const hasBothDemo = Boolean(demo && demo.hasExplicitAge && demo.hasExplicitSex);
      if (hasBothDemo) {
        neuroPatientAge = demo.age;
        neuroPatientSex = demo.sex;
        neuroDemoSource = 'dicom';
      } else {
        neuroPatientAge = (demo && demo.hasExplicitAge) ? demo.age : 68;
        neuroPatientSex = (demo && demo.hasExplicitSex) ? demo.sex : 'M';
        neuroDemoSource = 'default';
      }
      if (inputNeuroAge) inputNeuroAge.value = String(neuroPatientAge);
      if (selectNeuroSex) selectNeuroSex.value = neuroPatientSex;

      // Calcula Índice de Evans 3D, Assimetria D/E, Percentis Normativos e Pré-Laudo
      if (typeof NeuroClinicalBiomarkers !== 'undefined') {
        result.biomarkers = NeuroClinicalBiomarkers.computeMorphometricBiomarkers(
          currentBrainMask,
          currentVentricleMask,
          currentVoxelSpacing,
          currentVoxelVolumeCm3,
          256
        );
      }

      // 5. Atualiza os 3 visualizadores + Renderizador 3D com as máscaras anatômicas
      axialViewer.setVolumeData(currentVolume3D, currentBrainMask, currentVentricleMask, currentRoiMask);
      coronalViewer.setVolumeData(currentVolume3D, currentBrainMask, currentVentricleMask, currentRoiMask);
      sagittalViewer.setVolumeData(currentVolume3D, currentBrainMask, currentVentricleMask, currentRoiMask);
      if (volume3dRenderer) {
        volume3dRenderer.updateMasks(currentBrainMask, currentVentricleMask, currentRoiMask);
      }

      // 6. Atualiza painel de métricas 3D e painel direito
      renderSegmentClassControls();
      recalculateLiveVolumes(false);
      refreshNeuroClinicalCdss(false);
      renderNeuroResults(result);

      // 7. Telemetria e FHIR R4
      updateTelemetry(result.telemetry);
      generateFhirBundles(exam, result);
      btnTransmitRnds.disabled = false;
      activeModelLabel.innerText = `Pronto: ${exam.modelName}`;
      if (dockModelStatus) dockModelStatus.innerText = exam.modelName;

      if (!hasBothDemo && neuroDemographicsModal) {
        if (modalNeuroAgeInput) modalNeuroAgeInput.value = String(neuroPatientAge);
        if (modalNeuroSexSelect) modalNeuroSexSelect.value = neuroPatientSex;
        neuroDemographicsModal.style.display = 'flex';
      }

    } catch (err) {
      console.error('Falha no processamento de Neuro:', err);
      activeModelLabel.innerText = `Erro: ${err.message}`;
      alert(`Erro ao processar exame de Neuro: ${err.message}`);
    } finally {
      hideProgress();
    }
  }

  function readSavedNeuroBaseline() {
    try {
      const raw = window.localStorage && window.localStorage.getItem(NEURO_BASELINE_KEY);
      return raw ? JSON.parse(raw) : null;
    } catch (_) {
      return null;
    }
  }

  function refreshNeuroClinicalCdss(rerenderAll = true) {
    if (!lastInferenceResult || lastInferenceResult.type !== '3D_VOLUMETRY_SEGMENTATION') return;
    if (typeof NeuroClinicalBiomarkers === 'undefined') return;

    const baseline = readSavedNeuroBaseline();
    const cdss = NeuroClinicalBiomarkers.evaluateClinicalCdss({
      volumes: lastInferenceResult,
      biomarkers: lastInferenceResult.biomarkers,
      age: neuroPatientAge,
      sex: neuroPatientSex,
      normative: typeof NeuroNormative !== 'undefined' ? NeuroNormative : null,
      baseline
    });
    lastInferenceResult.clinicalCdss = cdss;

    if (neuroDemoSourceBadge) {
      if (neuroDemoSource === 'dicom') {
        neuroDemoSourceBadge.innerText = 'Tag DICOM';
        neuroDemoSourceBadge.style.color = '#34d399';
        neuroDemoSourceBadge.style.background = 'rgba(16, 185, 129, 0.16)';
      } else {
        neuroDemoSourceBadge.innerText = neuroDemoSource === 'manual' ? 'Informado' : 'Padrão (68a/M)';
        neuroDemoSourceBadge.style.color = '#38bdf8';
        neuroDemoSourceBadge.style.background = 'rgba(56, 189, 248, 0.15)';
      }
    }

    if (typeof NeuroNormative !== 'undefined' && neuroNormativeCanvas) {
      const vol = activeNormCurve === 'ventricular'
        ? lastInferenceResult.ventricleVolumeCm3
        : lastInferenceResult.brainVolumeCm3;
      NeuroNormative.renderNormativeChart(
        neuroNormativeCanvas,
        activeNormCurve,
        cdss.sex,
        cdss.age,
        vol
      );
      if (neuroNormativeLegend) {
        const pct = activeNormCurve === 'ventricular' ? cdss.ventriclePercentile : cdss.brainPercentile;
        const structLabel = activeNormCurve === 'ventricular' ? 'Ventrículos' : 'Parênquima';
        neuroNormativeLegend.innerHTML = `${structLabel}: <strong>${vol} cm³</strong> → <strong>Percentil P${pct}</strong> (${cdss.age} anos, Sexo ${cdss.sex})`;
      }
    }

    if (neuroLongitudinalInfo) {
      if (cdss.longitudinal) {
        const l = cdss.longitudinal;
        const signV = l.deltaVentrCm3 >= 0 ? '+' : '';
        const signPct = l.deltaVentrPct >= 0 ? '+' : '';
        const trendColor = l.trend === 'expansion' ? '#f87171' : (l.trend === 'reduction' ? '#38bdf8' : '#34d399');
        neuroLongitudinalInfo.innerHTML = `
          <div>Prévio: <strong>${escapeHtmlText(l.baselineExamTitle)}</strong></div>
          <div style="margin-top:3px;">Δ Ventricular: <strong style="color:${trendColor};">${signV}${l.deltaVentrCm3} cm³ (${signPct}${l.deltaVentrPct}%)</strong> • ΔVIC: <strong>${l.deltaVicPp >= 0 ? '+' : ''}${l.deltaVicPp} pp</strong></div>
          <div style="margin-top:2px; color:${trendColor}; font-weight:600;">${escapeHtmlText(l.trendLabel)}</div>
        `;
        if (btnClearNeuroBaseline) btnClearNeuroBaseline.style.display = 'inline-flex';
      } else if (baseline) {
        neuroLongitudinalInfo.innerText = `Baseline ativo: ${baseline.examTitle || 'Exame Prévio'}`;
        if (btnClearNeuroBaseline) btnClearNeuroBaseline.style.display = 'inline-flex';
      } else {
        neuroLongitudinalInfo.innerText = 'Fixe este estudo como exame prévio local (zero egress) para calcular variação volumétrica objetiva em cm³ e % na próxima TC.';
        if (btnClearNeuroBaseline) btnClearNeuroBaseline.style.display = 'none';
      }
    }

    if (neuroPreReportBox) {
      neuroPreReportBox.innerText = cdss.preReportText;
    }

    if (rerenderAll) {
      renderNeuroResults(lastInferenceResult);
      if (currentExam) generateFhirBundles(currentExam, lastInferenceResult);
    }
  }

  function renderNeuroResults(result) {
    if (!result) return;
    const isDilated = result.vicPercent > 3.5;
    const cdss = result.clinicalCdss || null;
    const ev = result.biomarkers?.evans || null;
    const asym = result.biomarkers?.asymmetry || null;
    const severityColors = {
      critical: 'var(--accent-danger)',
      high: 'var(--accent-danger)',
      moderate: '#f59e0b',
      normal: 'var(--accent-sus-green)'
    };
    const alertBorderColor = cdss ? (severityColors[cdss.severity] || 'var(--border-color)') : (isDilated ? 'var(--accent-danger)' : 'var(--border-color)');
    const alertTitleText = cdss
      ? cdss.title
      : (isDilated ? '⚠️ Alerta de Dilatação Ventricular' : '✅ Padrão Volumétrico Preservado');
    const alertBodyHtml = cdss
      ? `${escapeHtmlText(cdss.summary)}<div style="margin-top:4px; color:var(--text-primary); font-weight:600;">Conduta: ${escapeHtmlText(cdss.recommendation)}</div>`
      : (isDilated
        ? 'Razão ventricular elevada (&gt; 3.5%). Padrão compatível com dilatação ventricular / hidrocefalia comunicante. Sugerida correlação com a tríade de Hakim-Adams.'
        : 'Índice VIC dentro dos parâmetros normativos. Relação córtico-subcortical e sistema ventricular com dimensões preservadas.');

    const roiVol = result.roiVolumeCm3 !== undefined ? result.roiVolumeCm3 : 0.0;
    const customRowsHtml = customSegments.map(seg => `
      <div class="finding-row ${seg.visible ? 'active-heatmap' : ''}" id="rowCustomMask-${seg.id}" style="cursor: pointer;" title="Clique para alternar a máscara ${escapeHtmlText(seg.name)}">
        <div>
          <div class="finding-name" style="font-weight: 700; color: white; display: flex; align-items: center; gap: 6px;">
            <span class="seg-dot" style="background: ${seg.colorHex};"></span>
            ${escapeHtmlText(seg.name)} (${seg.id})
          </div>
          <div class="finding-radlex">Segment Editor • Classificação Customizada</div>
        </div>
        <div class="finding-prob" style="color: ${seg.colorHex}; font-size: 1rem; font-weight: 700;">${seg.volumeCm3 ?? 0.0} cm³</div>
      </div>
    `).join('');

    findingsList.innerHTML = `
      <div class="finding-row active-heatmap" id="rowBrainMask" style="cursor: pointer;" title="Clique para alternar a máscara de parênquima">
        <div>
          <div class="finding-name" style="font-weight: 700; color: white;">🧠 Parênquima Cerebral</div>
          <div class="finding-radlex">RID11281 • ${cdss ? `Percentil <strong>P${cdss.brainPercentile}</strong> (${cdss.age}a/${cdss.sex})` : 'Segmentação 3D U-Net'}</div>
        </div>
        <div class="finding-prob" style="color: var(--accent-sus-green); font-size: 1rem; font-weight: 700;">${result.brainVolumeCm3} cm³</div>
      </div>
      <div class="finding-row active-heatmap" id="rowVentrMask" style="cursor: pointer;" title="Clique para alternar a máscara de ventrículos">
        <div>
          <div class="finding-name" style="font-weight: 700; color: white;">💧 Sistema Ventricular</div>
          <div class="finding-radlex">RID10363 • ${cdss ? `Percentil <strong>P${cdss.ventriclePercentile}</strong> (${cdss.age}a/${cdss.sex})` : 'Dilatação Monitorada'}</div>
        </div>
        <div class="finding-prob" style="color: #f43f5e; font-size: 1rem; font-weight: 700;">${result.ventricleVolumeCm3} cm³</div>
      </div>
      <div class="finding-row ${roiVol > 0 ? 'active-heatmap' : ''}" id="rowRoiMask" style="cursor: pointer;" title="Clique para alternar a máscara de Lesão / ROI manual">
        <div>
          <div class="finding-name" style="font-weight: 700; color: white;">🎯 Lesão / ROI Manual</div>
          <div class="finding-radlex">Segment Editor • Anotação 3D (Verde)</div>
        </div>
        <div class="finding-prob" style="color: #10d787; font-size: 1rem; font-weight: 700;">${roiVol} cm³</div>
      </div>
      ${customRowsHtml}
      <div class="finding-row" id="rowVicRatio" style="cursor: pointer;" title="Clique para exibir todas as máscaras anatômicas">
        <div>
          <div class="finding-name" style="font-weight: 700; color: white;">Razão Ventrículo-Intracraniana (VIC%)</div>
          <div class="finding-radlex">RID39556 • Limiar de Referência: 3.5%</div>
        </div>
        <div class="finding-prob" style="color: ${isDilated ? 'var(--accent-danger)' : 'var(--accent-sus-green)'}; font-size: 1rem; font-weight: 700;">${result.vicPercent}% ${isDilated ? '⚠️' : '✅'}</div>
      </div>
      ${ev ? `
      <div class="finding-row" id="rowEvansIndex" style="cursor: pointer;" title="Clique para saltar o crosshair até a fatia frontal Z=${ev.frontalSliceZ + 1}">
        <div>
          <div class="finding-name" style="font-weight: 700; color: white;">📏 Índice de Evans 3D Automático</div>
          <div class="finding-radlex">Cornos ${ev.frontalHornsWidthMm} mm / Crânio ${ev.maxSkullWidthMm} mm • Corte #${ev.frontalSliceZ + 1}</div>
        </div>
        <div class="finding-prob" style="color: ${ev.isVentriculomegaly ? 'var(--accent-danger)' : 'var(--accent-sus-green)'}; font-size: 1rem; font-weight: 700;">${ev.index.toFixed(2)} ${ev.isVentriculomegaly ? '⚠️' : '✅'}</div>
      </div>
      ` : ''}
      ${asym ? `
      <div class="finding-row" id="rowVentrAsymmetry">
        <div>
          <div class="finding-name" style="font-weight: 700; color: white;">⚖️ Assimetria Ventricular D/E</div>
          <div class="finding-radlex">D: ${asym.rightVolCm3} cm³ vs. E: ${asym.leftVolCm3} cm³ (${escapeHtmlText(asym.dominantSide)})</div>
        </div>
        <div class="finding-prob" style="color: ${asym.isSignificant ? 'var(--accent-danger)' : 'var(--accent-sus-green)'}; font-size: 1rem; font-weight: 700;">${asym.asymmetryPct}% ${asym.isSignificant ? '🚨' : '✅'}</div>
      </div>
      ` : ''}
      <div style="margin-top: 10px; padding: 12px; background: rgba(30, 41, 59, 0.7); border-radius: var(--radius-sm); border: 1px solid ${alertBorderColor}; font-size: 0.75rem;">
        <strong style="color: ${alertBorderColor}; display: block; margin-bottom: 4px;">
          ${alertTitleText}
        </strong>
        <div style="margin: 0; color: var(--text-secondary); line-height: 1.45;">
          ${alertBodyHtml}
        </div>
      </div>
      <div style="margin-top: 8px; display: flex; gap: 6px; flex-wrap: wrap;">
        <span style="background: rgba(14, 165, 233, 0.15); color: #38bdf8; font-size: 0.65rem; padding: 2px 6px; border-radius: 4px; border: 1px solid rgba(14, 165, 233, 0.3);">
          ✨ MPR 4-Up + 3D Surface Client-Side
        </span>
        ${result.morphologyApplied ? `
          <span style="background: rgba(16, 185, 129, 0.15); color: #34d399; font-size: 0.65rem; padding: 2px 6px; border-radius: 4px; border: 1px solid rgba(16, 185, 129, 0.3);">
            🧬 Morfologia 3D + NIfTI-1 (.nii)
          </span>
        ` : ''}
      </div>
    `;

    document.getElementById('rowBrainMask')?.addEventListener('click', () => {
      showBrain3D = !showBrain3D;
      apply3DMaskToggles();
    });

    document.getElementById('rowVentrMask')?.addEventListener('click', () => {
      showVentr3D = !showVentr3D;
      apply3DMaskToggles();
    });

    document.getElementById('rowRoiMask')?.addEventListener('click', () => {
      showRoi3D = !showRoi3D;
      apply3DMaskToggles();
    });

    customSegments.forEach(seg => {
      document.getElementById(`rowCustomMask-${seg.id}`)?.addEventListener('click', () => {
        seg.visible = !seg.visible;
        apply3DMaskToggles();
      });
    });

    document.getElementById('rowVicRatio')?.addEventListener('click', () => {
      showBrain3D = true;
      showVentr3D = true;
      showRoi3D = true;
      customSegments.forEach(seg => { seg.visible = true; });
      apply3DMaskToggles();
    });

    document.getElementById('rowEvansIndex')?.addEventListener('click', () => {
      if (ev) {
        syncCrosshair(128, ev.frontalRowY, ev.frontalSliceZ);
        renderMprAll();
      }
    });
  }

  // --- 7. Controles de Fatias, Máscaras e Segment Editor 3D ---
  let showBrain3D = true;
  let showVentr3D = true;
  let showRoi3D = true;
  const btnMaskBrain = document.getElementById('btnMaskBrain');
  const btnMaskVentr = document.getElementById('btnMaskVentr');
  const btnMaskRoi = document.getElementById('btnMaskRoi');
  const opacitySlider3D = document.getElementById('opacitySlider3D');
  const opacityVal3D = document.getElementById('opacityVal3D');

  const btnToolCrosshair = document.getElementById('btnToolCrosshair');
  const btnToolPaint = document.getElementById('btnToolPaint');
  const btnToolErase = document.getElementById('btnToolErase');
  const selectActiveSegment = document.getElementById('selectActiveSegment');
  const brushRadiusSlider = document.getElementById('brushRadiusSlider');
  const brushRadiusVal = document.getElementById('brushRadiusVal');
  const chkBrush3D = document.getElementById('chkBrush3D');
  const chkThresholdHU = document.getElementById('chkThresholdHU');
  const btnUndoMask = document.getElementById('btnUndoMask');
  const btnClearRoi = document.getElementById('btnClearRoi');
  const btnExportNifti = document.getElementById('btnExportNifti');
  const btnAutoRotate3D = document.getElementById('btnAutoRotate3D');

  function apply3DMaskToggles() {
    axialViewer.setToggles(showBrain3D, showVentr3D, showRoi3D);
    coronalViewer.setToggles(showBrain3D, showVentr3D, showRoi3D);
    sagittalViewer.setToggles(showBrain3D, showVentr3D, showRoi3D);
    if (volume3dRenderer) volume3dRenderer.setToggles(showBrain3D, showVentr3D, showRoi3D, customSegments);
    if (btnMaskBrain) btnMaskBrain.classList.toggle('active', showBrain3D);
    if (btnMaskVentr) btnMaskVentr.classList.toggle('active', showVentr3D);
    if (btnMaskRoi) btnMaskRoi.classList.toggle('active', showRoi3D);

    document.getElementById('rowBrainMask')?.classList.toggle('active-heatmap', showBrain3D);
    document.getElementById('rowVentrMask')?.classList.toggle('active-heatmap', showVentr3D);
    document.getElementById('rowRoiMask')?.classList.toggle('active-heatmap', showRoi3D);
    customSegments.forEach(seg => {
      document.getElementById(`rowCustomMask-${seg.id}`)?.classList.toggle('active-heatmap', seg.visible);
      const chipBtn = document.getElementById(`btnMaskCustom-${seg.id}`);
      if (chipBtn) chipBtn.classList.toggle('active', seg.visible);
      const eyeBtn = document.getElementById(`dockEyeBtn-${seg.id}`);
      if (eyeBtn) eyeBtn.classList.toggle('hidden-seg', !seg.visible);
    });
    document.getElementById('dockEyeBtn-1')?.classList.toggle('hidden-seg', !showBrain3D);
    document.getElementById('dockEyeBtn-2')?.classList.toggle('hidden-seg', !showVentr3D);
    document.getElementById('dockEyeBtn-3')?.classList.toggle('hidden-seg', !showRoi3D);
  }

  function applyToolConfigToViewers(cfg) {
    axialViewer.setToolConfig(cfg);
    coronalViewer.setToolConfig(cfg);
    sagittalViewer.setToolConfig(cfg);
  }

  function setActiveEditorTool(toolName) {
    if (btnToolCrosshair) btnToolCrosshair.classList.toggle('active', toolName === 'crosshair');
    if (btnToolPaint) btnToolPaint.classList.toggle('active', toolName === 'paint');
    if (btnToolErase) btnToolErase.classList.toggle('active', toolName === 'erase');
    if (dockBtnCrosshair) dockBtnCrosshair.classList.toggle('active', toolName === 'crosshair');
    if (dockBtnPaint) dockBtnPaint.classList.toggle('active', toolName === 'paint');
    if (dockBtnErase) dockBtnErase.classList.toggle('active', toolName === 'erase');
    applyToolConfigToViewers({ tool: toolName });
  }

  function setActiveSegmentTarget(segId, autoSwitchToPaint = false) {
    activeSegmentId = segId;
    if (selectActiveSegment) selectActiveSegment.value = String(segId);
    document.querySelectorAll('.seg-class-item').forEach(el => {
      el.classList.toggle('active', Number(el.dataset.segId) === segId);
    });
    const customSeg = customSegments.find(s => s.id === segId);
    const clearLabel = customSeg ? `Limpar ${customSeg.name}` : 'Limpar Lesão/ROI (3)';
    if (btnClearRoi) btnClearRoi.title = clearLabel;
    if (dockBtnClearActive) dockBtnClearActive.title = clearLabel;

    applyToolConfigToViewers({ segment: segId });
    if (autoSwitchToPaint && axialViewer.activeTool === 'crosshair') {
      setActiveEditorTool('paint');
    }
  }

  function renderSegmentClassControls() {
    // 1. Reconstrói opções do <select id="selectActiveSegment">
    if (selectActiveSegment) {
      const currentVal = String(activeSegmentId);
      selectActiveSegment.innerHTML = `
        <option value="3">🟢 Lesão / ROI (3)</option>
        <option value="2">🟣 Ventrículos (2)</option>
        <option value="1">🔵 Parênquima (1)</option>
        ${customSegments.map(seg => `<option value="${seg.id}">◆ ${escapeHtmlText(seg.name)} (${seg.id})</option>`).join('')}
      `;
      const hasVal = ['1', '2', '3', ...customSegments.map(s => String(s.id))].includes(currentVal);
      selectActiveSegment.value = hasVal ? currentVal : '3';
    }

    // 2. Chips de visibilidade rápida na barra superior
    if (customMaskTogglesBar) {
      customMaskTogglesBar.innerHTML = '';
      customSegments.forEach(seg => {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = `tool-btn ${seg.visible ? 'active' : ''}`;
        btn.id = `btnMaskCustom-${seg.id}`;
        btn.title = `Alternar visibilidade: ${seg.name}`;
        btn.innerHTML = `<span class="seg-dot" style="background:${seg.colorHex};"></span>${escapeHtmlText(seg.name.substring(0, 10))}`;
        btn.addEventListener('click', () => {
          seg.visible = !seg.visible;
          apply3DMaskToggles();
        });
        customMaskTogglesBar.appendChild(btn);
      });
    }

    // 3. Lista interativa de classificações no Dock Lateral
    if (segClassList) {
      const builtIns = [
        { id: 1, name: 'Parênquima Cerebral', colorHex: '#0ea5e9', meta: 'ID 1 • IA', visible: showBrain3D, custom: false, vol: lastInferenceResult?.brainVolumeCm3 ?? '--' },
        { id: 2, name: 'Sistema Ventricular', colorHex: '#f43f5e', meta: 'ID 2 • IA', visible: showVentr3D, custom: false, vol: lastInferenceResult?.ventricleVolumeCm3 ?? '--' },
        { id: 3, name: 'Lesão / ROI Manual', colorHex: '#10d787', meta: 'ID 3 • ROI', visible: showRoi3D, custom: false, vol: lastInferenceResult?.roiVolumeCm3 ?? '0.0' }
      ];
      const allClasses = [
        ...builtIns,
        ...customSegments.map(s => ({
          id: s.id,
          name: s.name,
          colorHex: s.colorHex,
          meta: `ID ${s.id} • Custom`,
          visible: s.visible,
          custom: true,
          vol: s.volumeCm3 ?? 0.0
        }))
      ];

      segClassList.innerHTML = '';
      allClasses.forEach(cls => {
        const item = document.createElement('div');
        item.className = `seg-class-item ${activeSegmentId === cls.id ? 'active' : ''}`;
        item.dataset.segId = String(cls.id);
        item.title = `Selecionar "${cls.name}" para pintar/apagar`;

        item.innerHTML = `
          <span class="seg-class-swatch" style="background: ${cls.colorHex};"></span>
          <div class="seg-class-info">
            <span class="seg-class-name">${escapeHtmlText(cls.name)}</span>
            <span class="seg-class-meta">${cls.meta} • <strong id="dockSegVol-${cls.id}">${cls.vol} cm³</strong></span>
          </div>
          <button type="button" class="seg-class-btn ${cls.visible ? '' : 'hidden-seg'}" id="dockEyeBtn-${cls.id}" title="Mostrar/ocultar camada">👁</button>
          ${cls.custom ? `<button type="button" class="seg-class-btn remove-seg" data-remove-seg="${cls.id}" title="Remover classificação">✕</button>` : ''}
        `;

        item.addEventListener('click', (e) => {
          if (e.target.closest('button')) return;
          setActiveSegmentTarget(cls.id, true);
        });

        item.querySelector(`#dockEyeBtn-${cls.id}`)?.addEventListener('click', (e) => {
          e.stopPropagation();
          if (cls.id === 1) showBrain3D = !showBrain3D;
          else if (cls.id === 2) showVentr3D = !showVentr3D;
          else if (cls.id === 3) showRoi3D = !showRoi3D;
          else {
            const target = customSegments.find(s => s.id === cls.id);
            if (target) target.visible = !target.visible;
          }
          apply3DMaskToggles();
        });

        item.querySelector(`[data-remove-seg="${cls.id}"]`)?.addEventListener('click', (e) => {
          e.stopPropagation();
          removeCustomClassification(cls.id);
        });

        segClassList.appendChild(item);
      });
    }
  }

  function addCustomClassification(name, colorHex = '#f59e0b') {
    const trimmed = String(name || '').trim();
    if (!trimmed) return null;
    if (nextCustomSegmentId > 255) {
      alert('Limite máximo de 255 rótulos NIfTI atingido.');
      return null;
    }

    const seg = {
      id: nextCustomSegmentId++,
      name: trimmed,
      colorHex: colorHex || '#f59e0b',
      rgb: hexToRgb(colorHex || '#f59e0b'),
      mask: new Uint8Array(256 * 256 * 256),
      visible: true,
      volumeCm3: 0.0
    };
    customSegments.push(seg);
    syncCustomSegmentsToViewers(true);
    renderSegmentClassControls();
    setActiveSegmentTarget(seg.id, true);
    recalculateLiveVolumes(true);
    return seg;
  }

  function removeCustomClassification(segId) {
    const idx = customSegments.findIndex(s => s.id === segId);
    if (idx < 0) return;
    customSegments.splice(idx, 1);
    undoStack = undoStack.filter(d => d.segment !== segId);
    updateUndoButtonsState();
    if (activeSegmentId === segId) {
      activeSegmentId = 3;
    }
    syncCustomSegmentsToViewers(true);
    renderSegmentClassControls();
    setActiveSegmentTarget(activeSegmentId, false);
    recalculateLiveVolumes(true);
  }

  function setBrushRadius(r) {
    const clamped = Math.max(1, Math.min(20, parseInt(r, 10) || 6));
    if (brushRadiusSlider) brushRadiusSlider.value = clamped;
    if (brushRadiusVal) brushRadiusVal.innerText = `${clamped}px`;
    if (dockBrushRadiusSlider) dockBrushRadiusSlider.value = clamped;
    if (dockBrushRadiusVal) dockBrushRadiusVal.innerText = `${clamped}px`;
    applyToolConfigToViewers({ brushRadius: clamped });
  }

  function setBrush3DEnabled(enabled) {
    const val = Boolean(enabled);
    if (chkBrush3D) chkBrush3D.checked = val;
    if (dockChkBrush3D) dockChkBrush3D.checked = val;
    applyToolConfigToViewers({ brush3D: val });
  }

  function setThresholdHUEnabled(enabled) {
    const val = Boolean(enabled);
    if (chkThresholdHU) chkThresholdHU.checked = val;
    if (dockChkThresholdHU) dockChkThresholdHU.checked = val;
    applyToolConfigToViewers({ thresholdEnabled: val });
  }

  function setMaskOpacity(val) {
    const num = Math.max(0, Math.min(1, parseFloat(val) || 0.55));
    const pctText = `${Math.round(num * 100)}%`;
    axialViewer.setOpacity(num);
    coronalViewer.setOpacity(num);
    sagittalViewer.setOpacity(num);
    if (volume3dRenderer) volume3dRenderer.setOpacity(num);
    if (opacitySlider3D) opacitySlider3D.value = num;
    if (opacityVal3D) opacityVal3D.innerText = pctText;
    if (dockOpacitySlider) dockOpacitySlider.value = num;
    if (dockOpacityVal) dockOpacityVal.innerText = pctText;
  }

  function performUndo() {
    if (undoStack.length === 0) return;
    const diff = undoStack.pop();
    updateUndoButtonsState();
    const targetMask = getMaskBySegmentId(diff.segment);
    if (!targetMask) return;

    for (let i = 0; i < diff.indices.length; i++) {
      targetMask[diff.indices[i]] = diff.prevValues[i];
    }
    renderMprAll();
    recalculateLiveVolumes(true);
    if (volume3dRenderer) {
      if (diff.segment === 3) volume3dRenderer.updateRoiOnly(currentRoiMask);
      else if (diff.segment >= 4) {
        const customSeg = customSegments.find(s => s.id === diff.segment);
        if (customSeg) volume3dRenderer.updateExtraSegmentOnly(customSeg);
      } else {
        volume3dRenderer.updateMasks(currentBrainMask, currentVentricleMask, currentRoiMask);
      }
    }
  }

  function clearActiveSegmentMask() {
    if (activeSegmentId >= 4) {
      const customSeg = customSegments.find(s => s.id === activeSegmentId);
      if (!customSeg || !customSeg.mask) return;
      customSeg.mask.fill(0);
      renderMprAll();
      recalculateLiveVolumes(true);
      if (volume3dRenderer) volume3dRenderer.updateExtraSegmentOnly(customSeg);
      return;
    }
    if (!currentRoiMask) return;
    currentRoiMask.fill(0);
    renderMprAll();
    recalculateLiveVolumes(true);
    if (volume3dRenderer) volume3dRenderer.updateRoiOnly(currentRoiMask);
  }

  function exportSegmentationToNifti() {
    if (!currentBrainMask && !currentVentricleMask && !currentRoiMask && customSegments.length === 0) {
      alert('Carregue e segmente um exame 3D antes de exportar em NIfTI (.nii).');
      return;
    }
    const safeId = (currentExam && currentExam.id ? currentExam.id : 'neuro_3d').replace(/[^a-zA-Z0-9_-]/g, '_');
    const res = NiftiExporter.exportSegmentationNifti({
      brainMask: currentBrainMask,
      ventricleMask: currentVentricleMask,
      roiMask: currentRoiMask,
      extraSegments: customSegments.map(s => ({ id: s.id, mask: s.mask })),
      size: 256,
      voxelSpacing: currentVoxelSpacing,
      filename: `${safeId}_segmentacao_slicer.nii`
    });
    activeModelLabel.innerText = `Exportado NIfTI: ${res.filename} (${(res.bytesTotal / (1024 * 1024)).toFixed(1)} MB)`;
    if (dockModelStatus) dockModelStatus.innerText = `Exportado: ${res.filename}`;
  }

  function toggleAutoRotate3D() {
    if (!volume3dRenderer) return;
    const next = !volume3dRenderer.autoRotate;
    volume3dRenderer.setAutoRotate(next);
    if (btnAutoRotate3D) btnAutoRotate3D.classList.toggle('active', next);
    if (dockBtnAutoRotate) dockBtnAutoRotate.classList.toggle('active', next);
  }

  function setSegDockOpen(open) {
    isSegDockOpen = Boolean(open);
    document.body.classList.toggle('seg-dock-open', isSegDockOpen);
    if (btnToggleSegDock) btnToggleSegDock.classList.toggle('active', isSegDockOpen);
  }

  function setNeuroFullscreen(enabled) {
    isNeuroFullscreen = Boolean(enabled);
    document.body.classList.toggle('neuro-fullscreen', isNeuroFullscreen);
    if (btnNeuroFullscreen) {
      btnNeuroFullscreen.classList.toggle('active', isNeuroFullscreen);
      btnNeuroFullscreen.innerText = isNeuroFullscreen ? '✕ Sair Foco' : '⛶ Tela Cheia';
    }
    if (btnCloseSegDock) {
      btnCloseSegDock.innerText = isNeuroFullscreen ? '✕ Sair (Esc)' : '✕';
      btnCloseSegDock.title = isNeuroFullscreen ? 'Sair do Modo Tela Cheia (Esc)' : 'Fechar painel lateral';
    }
    if (dockModelStatus && activeModelLabel) {
      dockModelStatus.innerText = activeModelLabel.innerText;
    }
  }

  function openNewClassComposer() {
    if (!isNeuroFullscreen && !isSegDockOpen) {
      setSegDockOpen(true);
    }
    if (newSegClassForm) {
      newSegClassForm.style.display = 'flex';
      if (inputNewSegName) {
        inputNewSegName.value = '';
        setTimeout(() => inputNewSegName.focus(), 30);
      }
    }
  }

  if (btnToolCrosshair) btnToolCrosshair.addEventListener('click', () => setActiveEditorTool('crosshair'));
  if (btnToolPaint) btnToolPaint.addEventListener('click', () => setActiveEditorTool('paint'));
  if (btnToolErase) btnToolErase.addEventListener('click', () => setActiveEditorTool('erase'));
  if (dockBtnCrosshair) dockBtnCrosshair.addEventListener('click', () => setActiveEditorTool('crosshair'));
  if (dockBtnPaint) dockBtnPaint.addEventListener('click', () => setActiveEditorTool('paint'));
  if (dockBtnErase) dockBtnErase.addEventListener('click', () => setActiveEditorTool('erase'));

  if (selectActiveSegment) {
    selectActiveSegment.addEventListener('change', (e) => {
      const seg = parseInt(e.target.value, 10);
      setActiveSegmentTarget(seg, true);
    });
  }

  if (brushRadiusSlider) brushRadiusSlider.addEventListener('input', (e) => setBrushRadius(e.target.value));
  if (dockBrushRadiusSlider) dockBrushRadiusSlider.addEventListener('input', (e) => setBrushRadius(e.target.value));

  if (chkBrush3D) chkBrush3D.addEventListener('change', (e) => setBrush3DEnabled(e.target.checked));
  if (dockChkBrush3D) dockChkBrush3D.addEventListener('change', (e) => setBrush3DEnabled(e.target.checked));

  if (chkThresholdHU) chkThresholdHU.addEventListener('change', (e) => setThresholdHUEnabled(e.target.checked));
  if (dockChkThresholdHU) dockChkThresholdHU.addEventListener('change', (e) => setThresholdHUEnabled(e.target.checked));

  if (btnUndoMask) btnUndoMask.addEventListener('click', performUndo);
  if (dockBtnUndo) dockBtnUndo.addEventListener('click', performUndo);

  if (btnClearRoi) btnClearRoi.addEventListener('click', clearActiveSegmentMask);
  if (dockBtnClearActive) dockBtnClearActive.addEventListener('click', clearActiveSegmentMask);

  if (btnExportNifti) btnExportNifti.addEventListener('click', exportSegmentationToNifti);
  if (dockBtnExportNifti) dockBtnExportNifti.addEventListener('click', exportSegmentationToNifti);

  if (btnAutoRotate3D) btnAutoRotate3D.addEventListener('click', toggleAutoRotate3D);
  if (dockBtnAutoRotate) dockBtnAutoRotate.addEventListener('click', toggleAutoRotate3D);

  if (btnMaskBrain) {
    btnMaskBrain.addEventListener('click', () => {
      showBrain3D = !showBrain3D;
      apply3DMaskToggles();
    });
  }

  if (btnMaskVentr) {
    btnMaskVentr.addEventListener('click', () => {
      showVentr3D = !showVentr3D;
      apply3DMaskToggles();
    });
  }

  if (btnMaskRoi) {
    btnMaskRoi.addEventListener('click', () => {
      showRoi3D = !showRoi3D;
      apply3DMaskToggles();
    });
  }

  if (opacitySlider3D) opacitySlider3D.addEventListener('input', (e) => setMaskOpacity(e.target.value));
  if (dockOpacitySlider) dockOpacitySlider.addEventListener('input', (e) => setMaskOpacity(e.target.value));

  if (sliceSlider) {
    sliceSlider.addEventListener('input', (e) => {
      const val = parseInt(e.target.value, 10);
      syncCrosshair(axialViewer.crosshair.x, axialViewer.crosshair.y, val);
    });
  }
  if (dockSliceSlider) {
    dockSliceSlider.addEventListener('input', (e) => {
      const val = parseInt(e.target.value, 10);
      syncCrosshair(axialViewer.crosshair.x, axialViewer.crosshair.y, val);
    });
  }

  if (btnToggleSegDock) {
    btnToggleSegDock.addEventListener('click', () => {
      setSegDockOpen(!isSegDockOpen);
    });
  }

  if (btnNeuroFullscreen) {
    btnNeuroFullscreen.addEventListener('click', () => {
      setNeuroFullscreen(!isNeuroFullscreen);
    });
  }

  if (btnCloseSegDock) {
    btnCloseSegDock.addEventListener('click', () => {
      if (isNeuroFullscreen) setNeuroFullscreen(false);
      else setSegDockOpen(false);
    });
  }

  if (btnQuickAddSegClass) {
    btnQuickAddSegClass.addEventListener('click', openNewClassComposer);
  }

  if (btnToggleAddClassForm && newSegClassForm) {
    btnToggleAddClassForm.addEventListener('click', () => {
      const isHidden = newSegClassForm.style.display === 'none';
      if (isHidden) openNewClassComposer();
      else newSegClassForm.style.display = 'none';
    });
  }

  if (btnCancelNewSeg && newSegClassForm) {
    btnCancelNewSeg.addEventListener('click', () => {
      newSegClassForm.style.display = 'none';
    });
  }

  document.querySelectorAll('.seg-swatch-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      const col = btn.dataset.color;
      if (col && inputNewSegColor) inputNewSegColor.value = col;
    });
  });

  if (newSegClassForm) {
    newSegClassForm.addEventListener('submit', (e) => {
      e.preventDefault();
      const nameVal = inputNewSegName ? inputNewSegName.value : '';
      const colorVal = inputNewSegColor ? inputNewSegColor.value : '#f59e0b';
      const created = addCustomClassification(nameVal, colorVal);
      if (created) {
        newSegClassForm.style.display = 'none';
        if (inputNewSegName) inputNewSegName.value = '';
      }
    });
  }

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && isNeuroFullscreen) {
      setNeuroFullscreen(false);
    }
  });

  renderSegmentClassControls();

  // --- 8. Gestão do Modal de Seleção de Pasta / Arquivos (100% Client-Side) ---
  if (btnOpenUploadModal && uploadModal) {
    btnOpenUploadModal.addEventListener('click', () => {
      uploadModal.style.display = 'flex';
      if (uploadStatusMessage) uploadStatusMessage.style.display = 'none';
    });
  }

  if (btnCloseUploadModal && uploadModal) {
    btnCloseUploadModal.addEventListener('click', () => {
      uploadModal.style.display = 'none';
    });
  }

  // Seleção de Pasta no Disco — Leitura e Indexação Direta no Navegador (Zero Egress)
  async function handleLocalFolderSelected(files) {
    if (!files || files.length === 0) return;

    if (uploadStatusMessage) {
      uploadStatusMessage.style.display = 'block';
      uploadStatusMessage.style.color = 'var(--accent-sus-blue)';
      uploadStatusMessage.innerText = `⏳ Lendo e indexando ${files.length} arquivos DICOM no navegador...`;
    }

    try {
      const study = await dicomLoader.parseUserFiles(files, (p) => {
        if (uploadStatusMessage) {
          uploadStatusMessage.innerText = `⏳ ${p.message} (${p.percent}%)`;
        }
      });

      if (!study || !study.series || study.series.length === 0) {
        throw new Error('Nenhuma série tomográfica válida detectada nos arquivos selecionados.');
      }

      const patient = study.patient || { name: 'Paciente DICOM Local', cns: '700987654321001' };

      const newExams = study.series.map((s, idx) => ({
        id: `CT-HEAD-${s.series_id.replace(/^Series_/, '').substring(0, 8)}`,
        title: `🧠 TC: ${s.series_description} (${s.slice_count} fatias)`,
        modality: s.modality || 'CT',
        bodyPart: 'HEAD',
        type: '3D',
        recommendedModel: 'neuro_ct_selfcontained.onnx',
        modelName: 'Neuro DeepCTE3D (U-Net Crânio)',
        seriesId: s.series_id,
        sliceCount: s.slice_count,
        manufacturer: s.manufacturer,
        convolutionKernel: s.convolution_kernel,
        transferSyntax: s.transfer_syntax_uid,
        recommendationReason: s.recommendation_reason,
        description: `TC de crânio (${s.slice_count} cortes axiais) • ${s.manufacturer || 'Tomógrafo'} • ${s.recommendation_reason || 'Indexada no cliente'}`,
        patientName: patient.name,
        patientCns: patient.cns,
        isRecommended: s.is_recommended
      }));

      // Adiciona as novas séries à lista de exames substituindo anteriores
      availableExams = [...newExams, ...availableExams.filter(e => !e.id.startsWith('CT-HEAD-'))];
      renderExamList(availableExams);

      // Auto-seleciona a série tomográfica recomendada
      const targetExam = newExams.find(e => e.isRecommended) || newExams[0];

      if (uploadStatusMessage) {
        uploadStatusMessage.style.color = 'var(--accent-sus-green)';
        uploadStatusMessage.innerText = `✅ Sucesso! ${study.series.length} séries detectadas (${files.length} cortes)! Carregando...`;
      }

      setTimeout(() => {
        if (uploadModal) uploadModal.style.display = 'none';
        if (targetExam) selectExam(targetExam);
      }, 700);

    } catch (err) {
      console.error('Falha ao ler pasta DICOM:', err);
      if (uploadStatusMessage) {
        uploadStatusMessage.style.color = 'var(--accent-danger)';
        uploadStatusMessage.innerText = `❌ Falha ao ler pasta DICOM: ${err.message}`;
      }
    } finally {
      // Mantém os handles dos arquivos abertos no navegador para leitura subsequente das fatias
    }
  }

  // Seleção de Arquivos Soltos / Imagens no Disco (Processamento 100% Local)
  async function handleFilesUpload(fileList) {
    if (!fileList || fileList.length === 0) return;

    const files = Array.from(fileList);
    const dcmFiles = files.filter(f => f.name.toLowerCase().endsWith('.dcm') || !f.name.includes('.'));
    const imgFiles = files.filter(f => {
      const lower = f.name.toLowerCase();
      return lower.endsWith('.jpg') || lower.endsWith('.jpeg') || lower.endsWith('.png');
    });

    if (uploadStatusMessage) {
      uploadStatusMessage.style.display = 'block';
      uploadStatusMessage.style.color = 'var(--accent-sus-blue)';
      uploadStatusMessage.innerText = `⏳ Processando ${files.length} arquivo(s) localmente...`;
    }

    try {
      if (dcmFiles.length > 0) {
        await handleLocalFolderSelected(dcmFiles);
        return;
      }

      if (imgFiles.length > 0) {
        const newImgs = imgFiles.map((f, i) => {
          const objUrl = URL.createObjectURL(f);
          return {
            id: `CXR-LOCAL-${Date.now()}-${i}`,
            title: `Raio-X: ${f.name.substring(0, 20)}`,
            modality: 'CR',
            bodyPart: 'CHEST',
            type: '2D',
            recommendedModel: 'torax_cxr_selfcontained.onnx',
            modelName: 'LuAna Edge AI (DenseNet-169 PCAM)',
            fileUrl: objUrl,
            description: `Radiografia selecionada localmente (${f.name}).`,
            patientName: 'Paciente Local',
            patientCns: '700111222333444'
          };
        });

        availableExams = [...newImgs, ...availableExams];
        renderExamList(availableExams);

        if (uploadStatusMessage) {
          uploadStatusMessage.style.color = 'var(--accent-sus-green)';
          uploadStatusMessage.innerText = `✅ ${newImgs.length} imagem(ns) carregada(s) com sucesso!`;
        }

        setTimeout(() => {
          if (uploadModal) uploadModal.style.display = 'none';
          if (newImgs.length > 0) selectExam(newImgs[0]);
        }, 700);
      }
    } catch (err) {
      console.error('Erro ao ler arquivos:', err);
      if (uploadStatusMessage) {
        uploadStatusMessage.style.color = 'var(--accent-danger)';
        uploadStatusMessage.innerText = `❌ Falha ao ler arquivos: ${err.message}`;
      }
    } finally {
      // Mantém os handles dos arquivos abertos no navegador
    }
  }

  if (btnTriggerFolderUpload) {
    btnTriggerFolderUpload.addEventListener('click', () => {
      if (inputFolderUpload) inputFolderUpload.click();
    });
  }
  if (btnTriggerChestUpload) {
    btnTriggerChestUpload.addEventListener('click', () => {
      if (inputChestUpload) inputChestUpload.click();
    });
  }
  if (btnTriggerSkinUpload) {
    btnTriggerSkinUpload.addEventListener('click', () => {
      if (inputSkinUpload) inputSkinUpload.click();
    });
  }
  if (btnTriggerDermoscopyUpload) {
    btnTriggerDermoscopyUpload.addEventListener('click', () => {
      if (inputDermoscopyUpload) inputDermoscopyUpload.click();
    });
  }

  if (inputFolderUpload) {
    inputFolderUpload.addEventListener('change', (e) => handleLocalFolderSelected(e.target.files));
  }
  if (inputChestUpload) {
    inputChestUpload.addEventListener('change', (e) => handleFilesUpload(e.target.files));
  }
  if (inputSkinUpload) {
    inputSkinUpload.addEventListener('change', (e) => handleSkinUpload(e.target.files));
  }
  if (inputDermoscopyUpload) {
    inputDermoscopyUpload.addEventListener('change', (e) => handleDermoscopyUpload(e.target.files));
  }

  async function handleSkinUpload(fileList) {
    if (!fileList || fileList.length === 0) return;
    const files = Array.from(fileList);

    if (uploadStatusMessage) {
      uploadStatusMessage.style.display = 'block';
      uploadStatusMessage.style.color = '#f59e0b';
      uploadStatusMessage.innerText = `⏳ Carregando ${files.length} foto(s) clínica(s) de smartphone...`;
    }

    try {
      const newExams = files.map((f, i) => {
        const objUrl = URL.createObjectURL(f);
        return {
          id: `SKIN-MACRO-${Date.now()}-${i}`,
          title: `📱 Macro: ${f.name.substring(0, 24)}`,
          modality: 'XC',
          bodyPart: 'SKIN',
          subtype: 'MACRO',
          type: '2D',
          recommendedModel: 'melanoma_clinical_selfcontained.onnx',
          modelName: 'Melanoma Clinical (EfficientNet-B4)',
          fileUrl: objUrl,
          description: `Fotografia clínica macroscópica de smartphone (${f.name}) para triagem de lesão cutânea na APS.`,
          patientName: 'Paciente Macro Local',
          patientCns: '700444555666777'
        };
      });

      availableExams = [...newExams, ...availableExams];
      renderExamList(availableExams);

      if (uploadStatusMessage) {
        uploadStatusMessage.style.color = 'var(--accent-sus-green)';
        uploadStatusMessage.innerText = `✅ ${files.length} foto(s) macro pronta(s)!`;
      }

      setTimeout(() => {
        if (uploadModal) uploadModal.style.display = 'none';
        if (newExams[0]) selectExam(newExams[0]);
      }, 600);
    } catch (err) {
      console.error('Falha ao processar upload de foto macro:', err);
      if (uploadStatusMessage) {
        uploadStatusMessage.style.color = 'var(--accent-danger)';
        uploadStatusMessage.innerText = `❌ Falha: ${err.message}`;
      }
    }
  }

  async function handleDermoscopyUpload(fileList) {
    if (!fileList || fileList.length === 0) return;
    const files = Array.from(fileList);

    if (uploadStatusMessage) {
      uploadStatusMessage.style.display = 'block';
      uploadStatusMessage.style.color = '#d946ef';
      uploadStatusMessage.innerText = `⏳ Carregando ${files.length} imagem(ns) dermatoscópica(s)...`;
    }

    try {
      const newExams = files.map((f, i) => {
        const objUrl = URL.createObjectURL(f);
        return {
          id: `DERM-DMS-${Date.now()}-${i}`,
          title: `🔬 Dermato: ${f.name.substring(0, 24)}`,
          modality: 'DMS',
          bodyPart: 'SKIN',
          subtype: 'DERMOSCOPY',
          type: '2D',
          recommendedModel: 'melanoma_clinical_selfcontained.onnx',
          modelName: 'Melanoma Dermoscopy AI (Triaderm)',
          fileUrl: objUrl,
          description: `Imagem de dermatoscopia digital sob epiluminescência (${f.name}) para avaliação de rede pigmentar.`,
          patientName: 'Paciente Dermato Local',
          patientCns: '700888999000111'
        };
      });

      availableExams = [...newExams, ...availableExams];
      renderExamList(availableExams);

      if (uploadStatusMessage) {
        uploadStatusMessage.style.color = 'var(--accent-sus-green)';
        uploadStatusMessage.innerText = `✅ ${files.length} exame(s) de dermatoscopia pronto(s)!`;
      }

      setTimeout(() => {
        if (uploadModal) uploadModal.style.display = 'none';
        if (newExams[0]) selectExam(newExams[0]);
      }, 600);
    } catch (err) {
      console.error('Falha ao processar upload dermatoscópico:', err);
      if (uploadStatusMessage) {
        uploadStatusMessage.style.color = 'var(--accent-danger)';
        uploadStatusMessage.innerText = `❌ Falha: ${err.message}`;
      }
    }
  }

  // --- 9. Geração e Inspeção dos Bundles FHIR R4 ---
  function generateFhirBundles(exam, inferenceResult) {
    lastModel1Bundle = fhirBuilder.buildModel1ImagingStudy(exam);
    lastModel2Bundle = fhirBuilder.buildModel2AiObservation(
      inferenceResult,
      exam,
      engine.getModelMetadata(),
      inferenceResult.telemetry
    );

    updateFhirViewer();
  }

  function updateFhirViewer() {
    const bundleToDisplay = activeTabFhir === 'MODEL_2' ? lastModel2Bundle : lastModel1Bundle;
    if (bundleToDisplay) {
      fhirJsonViewer.innerText = JSON.stringify(bundleToDisplay, null, 2);
    }
  }

  btnShowModel1.addEventListener('click', () => {
    activeTabFhir = 'MODEL_1';
    btnShowModel1.classList.add('active');
    btnShowModel2.classList.remove('active');
    updateFhirViewer();
  });

  btnShowModel2.addEventListener('click', () => {
    activeTabFhir = 'MODEL_2';
    btnShowModel2.classList.add('active');
    btnShowModel1.classList.remove('active');
    updateFhirViewer();
  });

  // --- 10. Local HL7 FHIR R4 Bundle Serialization & WebCrypto SHA-256 Simulation (100% Client-Side) ---
  btnTransmitRnds.addEventListener('click', async () => {
    if (!lastModel2Bundle || !currentExam) return;

    btnTransmitRnds.disabled = true;
    btnTransmitRnds.innerHTML = `<span>⏳ Assinando & Transmitindo...</span>`;

    try {
      const payload = {
        bundle: lastModel2Bundle,
        modality: currentExam.modality,
        bodyPart: currentExam.bodyPart,
        modelName: currentExam.modelName,
        modelVersion: "2.0.0",
        patientCns: currentExam.patientCns || "700000000000001",
        cnes: "LOCAL-SANDBOX",
        hardwareProvider: engine.activeProvider || "WASM"
      };

      const receipt = await RndsGatewaySim.transmit(payload);

      if (receipt.statusCode === 201) {
        showReceiptModal(receipt);
        loadAuditHistory();
      } else {
        alert(`Erro na transmissão: ${receipt.message || 'Falha de validação'}`);
      }
    } catch (err) {
      console.error('Falha na transmissão RNDS:', err);
      alert(`Erro na transmissão: ${err.message}`);
    } finally {
      btnTransmitRnds.disabled = false;
      btnTransmitRnds.innerHTML = `<span>🚀 Assinar & Transmitir à RNDS</span><span style="font-size: 0.75rem; font-weight: normal;">(~30 KB • mTLS)</span>`;
    }
  });

  function showReceiptModal(receipt) {
    document.getElementById('receiptProtocol').innerText = receipt.protocolNumber;
    document.getElementById('receiptTxId').innerText = receipt.transactionId;
    document.getElementById('receiptCnes').innerText = receipt.cnes;
    document.getElementById('receiptSize').innerText = `${receipt.payloadSizeKb} KB`;
    document.getElementById('receiptSignature').innerText = receipt.digitalSignature;
    receiptModal.style.display = 'flex';
  }

  btnCloseModal.addEventListener('click', () => {
    receiptModal.style.display = 'none';
  });

  // --- 11. Histórico de Auditoria Local ---
  function loadAuditHistory() {
    try {
      const records = RndsGatewaySim.listTransactions(10);
      const list = document.getElementById('auditLogList');
      if (!list) return;

      if (records && records.length > 0) {
        list.innerHTML = records.map(tx => `
          <div style="background: var(--bg-surface); padding: 8px; border-radius: 4px; border: 1px solid var(--border-color);">
            <div style="display: flex; justify-content: space-between; font-weight: 600;">
              <span>${tx.modality} • ${(tx.model_name || '').split(' ')[0]}</span>
              <span style="color: var(--accent-sus-green);">HTTP 201</span>
            </div>
            <div style="color: var(--text-muted); font-size: 0.7rem;">${tx.protocol_number}</div>
            <div style="color: var(--text-muted); font-size: 0.7rem;">Tamanho: ${tx.payload_size_kb} KB • Economia: ${tx.cloud_savings_mb} MB</div>
          </div>
        `).join('');
      } else {
        list.innerHTML = '<div style="color: var(--text-muted); font-size: 0.8rem; padding: 8px;">Nenhuma transação protocolada ainda.</div>';
      }
    } catch (e) {
      console.warn('Erro ao carregar auditoria:', e);
    }
  }

  // --- 12. Controles de Visualização 2D ---
  btnToggleHeatmap.addEventListener('click', () => {
    const visible = viewer2D.toggleHeatmap();
    btnToggleHeatmap.classList.toggle('active', visible);
  });

  btnInvertColors.addEventListener('click', () => {
    const inverted = viewer2D.toggleInvert();
    btnInvertColors.classList.toggle('active', inverted);
  });

  opacitySlider.addEventListener('input', (e) => {
    const val = parseFloat(e.target.value);
    viewer2D.setOpacity(val);
    opacityVal.innerText = `${Math.round(val * 100)}%`;
  });

  const selectHeatmapClass = document.getElementById('selectHeatmapClass');
  if (selectHeatmapClass) {
    selectHeatmapClass.addEventListener('change', (e) => {
      const idx = parseInt(e.target.value, 10);
      if (lastInferenceResult && lastInferenceResult.rawMaps) {
        viewer2D.generateHeatmap(lastInferenceResult.rawMaps, idx);
      }
      document.querySelectorAll('.finding-row').forEach(r => {
        r.classList.toggle('active-heatmap', parseInt(r.dataset.index, 10) === idx);
      });
    });
  }

  // Abas do Painel Direito
  document.querySelectorAll('.tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-content').forEach(c => c.style.display = 'none');
      btn.classList.add('active');
      document.getElementById(btn.dataset.tab).style.display = 'flex';
      if (btn.dataset.tab === 'tabAudit') {
        loadAuditHistory();
      }
    });
  });

  // Filtros de Exames
  document.querySelectorAll('.filter-btn[data-filter]').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.filter-btn[data-filter]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const f = btn.dataset.filter;
      if (f === 'ALL') {
        renderExamList(availableExams);
      } else if (f === 'SKIN') {
        renderExamList(availableExams.filter(e => e.modality === 'XC' || e.bodyPart === 'SKIN'));
      } else if (f === 'CR') {
        renderExamList(availableExams.filter(e => e.modality === 'CR' || (e.type === '2D' && e.bodyPart === 'CHEST')));
      } else if (f === 'CT') {
        renderExamList(availableExams.filter(e => e.modality === 'CT' || e.type === '3D'));
      }
    });
  });

  // Helpers de Telemetria e Progresso
  function updateHardwareBadge(provider) {
    hardwareText.innerText = provider || 'WASM SIMD';
    hardwareDot.className = 'status-dot active';
  }

  function updateTelemetry(t) {
    telemetryPre.innerText = `${t.preprocessMs} ms`;
    telemetryInfer.innerText = `${t.inferenceMs} ms`;
    telemetryPost.innerText = `${t.postprocessMs} ms`;
    telemetryTotal.innerText = `${t.totalMs} ms`;
  }

  function showProgress(msg, pct) {
    inferenceOverlay.style.display = 'flex';
    progressStatusText.innerText = msg;
    progressBarFill.style.width = `${pct}%`;
  }

  function hideProgress() {
    inferenceOverlay.style.display = 'none';
  }

  // --- Inicialização de Painéis Redimensionáveis com Persistência em Cache (localStorage) ---
  function initResizablePanels() {
    const rightResizer = document.getElementById('rightResizer');
    const resultsPanel = document.getElementById('resultsPanel') || document.querySelector('.results-panel');

    if (rightResizer && resultsPanel) {
      // 1. Restaura largura salva no localStorage
      try {
        const savedWidth = localStorage.getItem('rnds_results_panel_width');
        if (savedWidth) {
          const parsed = parseInt(savedWidth, 10);
          if (parsed >= 180 && parsed <= 600) {
            resultsPanel.style.width = `${parsed}px`;
          }
        }
      } catch (e) {
        console.warn('Falha ao ler cache de largura do painel:', e);
      }

      let isDragging = false;
      let startX = 0;
      let startWidth = 0;

      rightResizer.addEventListener('mousedown', (e) => {
        isDragging = true;
        startX = e.clientX;
        startWidth = resultsPanel.getBoundingClientRect().width;
        rightResizer.classList.add('resizing');
        document.body.style.cursor = 'col-resize';
        document.body.style.userSelect = 'none';
        e.preventDefault();
      });

      document.addEventListener('mousemove', (e) => {
        if (!isDragging) return;
        const dx = e.clientX - startX;
        let newWidth = startWidth - dx; // arrastar para a esquerda aumenta a barra direita

        if (newWidth < 180) newWidth = 180;
        if (newWidth > 600) newWidth = 600;

        resultsPanel.style.width = `${newWidth}px`;
      });

      document.addEventListener('mouseup', () => {
        if (!isDragging) return;
        isDragging = false;
        rightResizer.classList.remove('resizing');
        document.body.style.cursor = '';
        document.body.style.userSelect = '';

        try {
          const finalWidth = Math.round(resultsPanel.getBoundingClientRect().width);
          localStorage.setItem('rnds_results_panel_width', finalWidth);
        } catch (e) {
          console.warn('Falha ao salvar cache de largura:', e);
        }

        window.dispatchEvent(new Event('resize'));
      });

      // Duplo clique restaura para o padrão (280px)
      rightResizer.addEventListener('dblclick', () => {
        resultsPanel.style.width = '280px';
        try {
          localStorage.setItem('rnds_results_panel_width', 280);
        } catch (e) {}
        window.dispatchEvent(new Event('resize'));
      });
    }

    // Splitter da Barra Esquerda (Exames)
    const leftResizer = document.getElementById('leftResizer');
    const sidebar = document.querySelector('.sidebar');
    if (leftResizer && sidebar) {
      try {
        const savedLeft = localStorage.getItem('rnds_sidebar_width');
        if (savedLeft) {
          const parsed = parseInt(savedLeft, 10);
          if (parsed >= 190 && parsed <= 480) {
            sidebar.style.width = `${parsed}px`;
          }
        }
      } catch (e) {}

      let isDraggingLeft = false;
      let startXLeft = 0;
      let startWidthLeft = 0;

      leftResizer.addEventListener('mousedown', (e) => {
        isDraggingLeft = true;
        startXLeft = e.clientX;
        startWidthLeft = sidebar.getBoundingClientRect().width;
        leftResizer.classList.add('resizing');
        document.body.style.cursor = 'col-resize';
        document.body.style.userSelect = 'none';
        e.preventDefault();
      });

      document.addEventListener('mousemove', (e) => {
        if (!isDraggingLeft) return;
        const dx = e.clientX - startXLeft;
        let newWidth = startWidthLeft + dx;

        if (newWidth < 190) newWidth = 190;
        if (newWidth > 480) newWidth = 480;

        sidebar.style.width = `${newWidth}px`;
      });

      document.addEventListener('mouseup', () => {
        if (!isDraggingLeft) return;
        isDraggingLeft = false;
        leftResizer.classList.remove('resizing');
        document.body.style.cursor = '';
        document.body.style.userSelect = '';

        try {
          const finalWidth = Math.round(sidebar.getBoundingClientRect().width);
          localStorage.setItem('rnds_sidebar_width', finalWidth);
        } catch (e) {}

        window.dispatchEvent(new Event('resize'));
      });

      leftResizer.addEventListener('dblclick', () => {
        sidebar.style.width = '260px';
        try {
          localStorage.setItem('rnds_sidebar_width', 260);
        } catch (e) {}
        window.dispatchEvent(new Event('resize'));
      });
    }
  }

  // --- Listeners CDSS Neuro 3D (Demografia Normativa, Seguimento DVP e Pré-Laudo) ---
  if (inputNeuroAge) {
    inputNeuroAge.addEventListener('change', () => {
      neuroPatientAge = Math.max(0, Math.min(92, parseInt(inputNeuroAge.value, 10) || 68));
      inputNeuroAge.value = String(neuroPatientAge);
      neuroDemoSource = 'manual';
      refreshNeuroClinicalCdss(true);
    });
  }

  if (selectNeuroSex) {
    selectNeuroSex.addEventListener('change', () => {
      neuroPatientSex = selectNeuroSex.value === 'F' ? 'F' : 'M';
      neuroDemoSource = 'manual';
      refreshNeuroClinicalCdss(true);
    });
  }

  if (btnConfirmNeuroDemo && neuroDemographicsModal) {
    btnConfirmNeuroDemo.addEventListener('click', () => {
      neuroPatientAge = Math.max(0, Math.min(92, parseInt(modalNeuroAgeInput?.value, 10) || 68));
      neuroPatientSex = modalNeuroSexSelect?.value === 'F' ? 'F' : 'M';
      neuroDemoSource = 'manual';
      if (inputNeuroAge) inputNeuroAge.value = String(neuroPatientAge);
      if (selectNeuroSex) selectNeuroSex.value = neuroPatientSex;
      neuroDemographicsModal.style.display = 'none';
      refreshNeuroClinicalCdss(true);
    });
  }

  if (btnNormCurveVentr && btnNormCurveBrain) {
    btnNormCurveVentr.addEventListener('click', () => {
      activeNormCurve = 'ventricular';
      btnNormCurveVentr.classList.add('active');
      btnNormCurveBrain.classList.remove('active');
      refreshNeuroClinicalCdss(false);
    });
    btnNormCurveBrain.addEventListener('click', () => {
      activeNormCurve = 'intracranial';
      btnNormCurveBrain.classList.add('active');
      btnNormCurveVentr.classList.remove('active');
      refreshNeuroClinicalCdss(false);
    });
  }

  if (btnSetNeuroBaseline) {
    btnSetNeuroBaseline.addEventListener('click', () => {
      if (!lastInferenceResult || lastInferenceResult.type !== '3D_VOLUMETRY_SEGMENTATION') return;
      const snap = {
        examId: currentExam?.id || 'local',
        examTitle: currentExam?.title || 'Estudo Prévio',
        brainVolumeCm3: lastInferenceResult.brainVolumeCm3,
        ventricleVolumeCm3: lastInferenceResult.ventricleVolumeCm3,
        vicPercent: lastInferenceResult.vicPercent,
        evansIndex: lastInferenceResult.biomarkers?.evans?.index ?? 0.0,
        timestamp: new Date().toISOString()
      };
      try {
        window.localStorage.setItem(NEURO_BASELINE_KEY, JSON.stringify(snap));
      } catch (_) {}
      refreshNeuroClinicalCdss(true);
    });
  }

  if (btnClearNeuroBaseline) {
    btnClearNeuroBaseline.addEventListener('click', () => {
      try {
        window.localStorage.removeItem(NEURO_BASELINE_KEY);
      } catch (_) {}
      refreshNeuroClinicalCdss(true);
    });
  }

  if (btnCopyPreReport && neuroPreReportBox) {
    btnCopyPreReport.addEventListener('click', async () => {
      const txt = neuroPreReportBox.innerText || '';
      if (!txt) return;
      try {
        await navigator.clipboard.writeText(txt);
        btnCopyPreReport.innerText = '✅ Copiado!';
        setTimeout(() => { btnCopyPreReport.innerText = '📋 Copiar Laudo'; }, 1800);
      } catch (_) {}
    });
  }

  // Inicializa gerenciador de painéis redimensionáveis e exames
  initResizablePanels();
  loadExams();
  loadAuditHistory();
});
