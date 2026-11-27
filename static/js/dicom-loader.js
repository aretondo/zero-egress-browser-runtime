/**
 * DicomLoader - Gerenciador e Parser de Séries DICOM 100% Client-Side para o Neuro Edge AI
 * Hospital Israelita Albert Einstein • PROADI-SUS • BCIM / PROADI-SUS (2027-2029)
 * 
 * Executa inteiramente no navegador do cliente (Zero Egress):
 * - Varredura de pastas locais via File System / webkitdirectory.
 * - Leitura e agrupamento de cabeçalhos DICOM reais (UIDs, espessura, pixel spacing, slope/intercept).
 * - Integração direta com o DicomVolumeBuilder para reconstrução volumétrica 3D local.
 */

class DicomLoader {
  constructor() {
    this.currentStudy = null;
    this.selectedSeries = null;
    this.onStudyLoadedCallbacks = [];
    this.onSeriesSelectedCallbacks = [];
    
    // Cache em memória de volumes 3D reconstruídos (Float32Array)
    this.volumeCache = new Map();
  }

  onStudyLoaded(cb) {
    this.onStudyLoadedCallbacks.push(cb);
  }

  onSeriesSelected(cb) {
    this.onSeriesSelectedCallbacks.push(cb);
  }

  /**
   * Processa arquivos DICOM selecionados pelo usuário via input de pasta (webkitdirectory)
   * ou seleção múltipla de arquivos. Agrupa fatias por série tomográfica.
   */
  async parseUserFiles(fileList, onProgress = () => {}) {
    const files = Array.from(fileList).filter(f => {
      const lower = f.name.toLowerCase();
      if (lower === 'thumbs.db' || lower === '.ds_store' || lower === 'desktop.ini') return false;
      return lower.endsWith('.dcm') || !lower.includes('.');
    });

    if (files.length === 0) {
      throw new Error('Nenhum arquivo DICOM (.dcm) válido encontrado na seleção.');
    }

    onProgress({ percent: 10, message: `Lendo cabeçalhos de ${files.length} arquivos DICOM...` });

    const seriesMap = new Map();
    let patientInfo = null;
    let explicitAge = null;
    let explicitSex = null;
    let explicitName = null;

    // Amostra e agrupa fatias por Série
    for (let i = 0; i < files.length; i++) {
      const file = files[i];
      try {
        const header = await this.readDicomHeaderPrefix(file);

        if (header) {
          if (explicitAge === null && Number.isFinite(header.patientAge)) explicitAge = header.patientAge;
          if (explicitSex === null && (header.patientSex === 'M' || header.patientSex === 'F')) explicitSex = header.patientSex;
          if (!explicitName && header.patientName) explicitName = header.patientName;
        }

        if (!patientInfo && header && header.patientName) {
          patientInfo = {
            name: header.patientName,
            age: header.patientAge || 40,
            gender: header.patientSex || 'M',
            cns: header.patientId || '701.2345.6789.0011',
            study_date: header.studyDate || new Date().toISOString().split('T')[0]
          };
        }

        // Identifica a pasta da série a partir do caminho relativo
        const relPath = file.webkitRelativePath || file.name || '';
        const pathParts = relPath.replace(/\\/g, '/').split('/').filter(Boolean);
        const seriesFolder = pathParts.find(p => p.startsWith('Series_')) || 
                             (pathParts.length >= 2 ? pathParts[pathParts.length - 2] : '');

        // O identificador único da série: prefere seriesFolder se começar com Series_, ou UID do cabeçalho
        const sid = seriesFolder || (header && header.seriesInstanceUID ? `Series_${header.seriesInstanceUID}` : 'Series_Principal');
        
        // Resolução prioritária da descrição médica da série
        let desc = (header && header.seriesDescription) ? header.seriesDescription.trim() : '';
        if (!desc && DicomLoader.KNOWN_SERIES_DESCRIPTIONS && DicomLoader.KNOWN_SERIES_DESCRIPTIONS[sid]) {
          desc = DicomLoader.KNOWN_SERIES_DESCRIPTIONS[sid];
        }
        if (!desc && header && header.protocolName) {
          desc = header.protocolName.trim();
        }
        if (!desc) {
          desc = seriesFolder ? seriesFolder.replace(/^Series_/, 'Série ') : `Série ${seriesMap.size + 1}`;
        }

        if (!seriesMap.has(sid)) {
          seriesMap.set(sid, {
            series_id: sid,
            series_description: desc,
            modality: (header && header.modality) || 'CT',
            slice_thickness: (header && header.sliceThickness) || 0.5,
            pixel_spacing: (header && header.pixelSpacing) || [0.463, 0.463],
            rescale_slope: header && header.rescaleSlope !== undefined ? header.rescaleSlope : 1.0,
            rescale_intercept: header && header.rescaleIntercept !== undefined ? header.rescaleIntercept : 0.0,
            pixel_representation: header && header.pixelRepresentation !== undefined ? header.pixelRepresentation : 1,
            dimensions: `${(header && header.rows) || 512}x${(header && header.cols) || 512}`,
            rows: (header && header.rows) || 512,
            cols: (header && header.cols) || 512,
            window_center: (header && header.windowCenter) || 36,
            window_width: (header && header.windowWidth) || 70,
            manufacturer: (header && header.manufacturer) || 'Desconhecido',
            convolution_kernel: (header && header.convolutionKernel) || '',
            transfer_syntax_uid: (header && header.transferSyntaxUID) || '1.2.840.10008.1.2.1',
            image_orientation_patient: (header && header.imageOrientationPatient) || null,
            image_position_patient: (header && header.imagePositionPatient) || null,
            files: []
          });
        } else {
          // Atualiza a descrição clínica e metadados se a série foi criada provisoriamente
          const existing = seriesMap.get(sid);
          if (header && header.seriesDescription && header.seriesDescription.trim() &&
              (existing.series_description.startsWith('Series_') || existing.series_description.startsWith('Série '))) {
            existing.series_description = header.seriesDescription.trim();
          }
          if (header && header.manufacturer && existing.manufacturer === 'Desconhecido') {
            existing.manufacturer = header.manufacturer;
          }
          if (header && header.convolutionKernel && !existing.convolution_kernel) {
            existing.convolution_kernel = header.convolutionKernel;
          }
          if (header && header.transferSyntaxUID && !existing.transfer_syntax_uid) {
            existing.transfer_syntax_uid = header.transferSyntaxUID;
          }
          if (header && header.imageOrientationPatient && !existing.image_orientation_patient) {
            existing.image_orientation_patient = header.imageOrientationPatient;
          }
        }

        seriesMap.get(sid).files.push({
          file: file,
          instanceNumber: (header && header.instanceNumber) || i,
          z: (header && header.z) || 0.0
        });
      } catch (err) {
        // Ignora fatias ilegíveis
      }

      if (i % 30 === 0) {
        const pct = Math.min(85, Math.round(10 + (i / files.length) * 75));
        onProgress({ percent: pct, message: `Indexando séries: ${i} de ${files.length} fatias...` });
      }
    }

    const seriesList = [];
    for (const [sid, item] of seriesMap.entries()) {
      item.files.sort((a, b) => (a.z !== b.z ? a.z - b.z : a.instanceNumber - b.instanceNumber));
      item.slice_count = item.files.length;
      
      // Avaliação heurística multi-fabricante idêntica ao select_series.py de produção
      const evalResult = DicomLoader.evaluateSeriesSelection(item);
      item.is_recommended = evalResult.isRecommended;
      item.selection_score = evalResult.score;
      item.recommendation_reason = evalResult.reason;

      seriesList.push(item);
    }

    // Se nenhuma série tiver recomendação explícita, seleciona a de maior pontuação
    if (!seriesList.some(s => s.is_recommended) && seriesList.length > 0) {
      seriesList.sort((a, b) => (b.selection_score - a.selection_score) || (b.slice_count - a.slice_count));
      seriesList[0].is_recommended = true;
      seriesList[0].recommendation_reason = 'Melhor candidato entre as séries disponíveis';
    }

    seriesList.sort((a, b) => (b.is_recommended - a.is_recommended) || (b.selection_score - a.selection_score) || (b.slice_count - a.slice_count));

    this.currentStudy = {
      patient: patientInfo || { name: 'Paciente DICOM Local', age: explicitAge ?? 68, gender: explicitSex ?? 'M', cns: '701.2345.6789.0011' },
      demographics: {
        age: explicitAge,
        sex: explicitSex,
        hasExplicitAge: explicitAge !== null,
        hasExplicitSex: explicitSex !== null,
        patientName: explicitName || null
      },
      series: seriesList,
      total_series: seriesList.length
    };

    const recommended = seriesList.find(s => s.is_recommended) || seriesList[0];
    if (recommended) {
      this.selectSeries(recommended.series_id);
    }

    onProgress({ percent: 100, message: `Estudo indexado com sucesso (${seriesList.length} séries detectadas)!` });
    this.onStudyLoadedCallbacks.forEach(cb => cb(this.currentStudy));
    return this.currentStudy;
  }

  /**
   * Avaliador de Séries Tomográficas por Fabricante (Port oficial do select_series.py do Einstein)
   */
  static evaluateSeriesSelection(item) {
    const m = (item.manufacturer || '').toUpperCase();
    const desc = (item.series_description || '').toLowerCase();
    const kernel = (item.convolution_kernel || '').toUpperCase();
    const count = item.slice_count || 0;

    if (count < 20) {
      return { isRecommended: false, score: -20, reason: 'Volume insuficiente (< 20 fatias)' };
    }

    // Descarte prioritário de séries inadequadas para segmentação encefálica
    if (desc.includes('scout') || desc.includes('localizer') || desc.includes('topogram')) {
      return { isRecommended: false, score: -100, reason: 'Série de Localização (Scout/Topogram descartado)' };
    }
    if (desc.includes('osso') || desc.includes('bone')) {
      return { isRecommended: false, score: -60, reason: 'Filtro Ósseo (Inadequado para partes moles/parênquima)' };
    }
    if (desc.includes('key_images') || desc.includes('summary')) {
      return { isRecommended: false, score: -80, reason: 'Série de resumo/key images' };
    }

    // 1. GE Healthcare (Regras de Produção select_series.py)
    if (m.includes('GE') || m.includes('GENERAL ELECTRIC')) {
      if ((kernel.includes('STND') || kernel.includes('STD') || kernel.includes('STANDARD')) && !desc.includes('scout')) {
        return { isRecommended: true, score: 100, reason: 'GE [Condição 01]: Kernel STND / Partes Moles' };
      }
      if (desc.includes('mole') && desc.includes('vol') && kernel.includes('SOFT')) {
        return { isRecommended: true, score: 95, reason: 'GE [Condição 02]: Volumétrico Partes Moles / Kernel SOFT' };
      }
    }

    // 2. Toshiba / Canon Medical Systems
    if (m.includes('TOSHIBA') || m.includes('CANON')) {
      if (kernel.includes('FC2')) {
        return { isRecommended: true, score: 100, reason: 'Toshiba/Canon [Condição 04]: Kernel FC2 Crânio' };
      }
      if (desc.includes('vol') && !desc.includes('osso') && !desc.includes('bone')) {
        if (desc.includes('cont') && desc.includes('sem') && !desc.includes('com')) {
          return { isRecommended: true, score: 90, reason: 'Toshiba/Canon [Condição 05]: Volumétrico Sem Contraste' };
        }
        if (!desc.includes('fase') && !desc.includes('ce') && !desc.includes('tardio')) {
          return { isRecommended: true, score: 85, reason: 'Toshiba/Canon [Condição 06]: Volumétrico Nativo' };
        }
      }
    }

    // 3. Siemens Healthineers
    if (m.includes('SIEMENS')) {
      if ((desc.includes('m') || desc.includes('mole')) && desc.includes('vol')) {
        if (kernel.includes('H20') || kernel.includes('J30') || kernel.includes('H30')) {
          return { isRecommended: true, score: 100, reason: `Siemens [Condição 08]: Kernel ${kernel} / Partes Moles` };
        }
      }
    }

    // 4. Philips Healthcare
    if (m.includes('PHILIPS')) {
      if (kernel.includes('UB') || kernel.includes('B')) {
        return { isRecommended: true, score: 100, reason: `Philips [Condição 10]: Kernel ${kernel} Cerebro` };
      }
    }

    // 5. Fallback Heurístico Robusto Ponderado
    let score = 0;
    const matches = [];
    if (desc.includes('volume') || desc.includes('vol')) { score += 35; matches.push('volumétrico'); }
    if (desc.includes('axial') || desc.includes('ax')) { score += 25; matches.push('axial'); }
    if (desc.includes('partes moles') || desc.includes('soft') || desc.includes('brain')) { score += 30; matches.push('partes moles'); }
    if (count >= 50) { score += 15; }

    const isRecommended = score >= 50 && count >= 30;
    return {
      isRecommended,
      score,
      reason: isRecommended ? `Heurística Geral: ${matches.join(', ')}` : 'Série secundária ou espessura grossa'
    };
  }

  /**
   * Lê os primeiros 16 KB do arquivo DICOM para extrair metadados essenciais de geometria e calibração
   */
  async readDicomHeaderPrefix(file) {
    const buffer = await file.slice(0, 16384).arrayBuffer();
    const view = new DataView(buffer);

    // Valida 'DICM' no offset 128
    if (buffer.byteLength < 132) return null;
    const magic = String.fromCharCode(view.getUint8(128), view.getUint8(129), view.getUint8(130), view.getUint8(131));
    if (magic !== 'DICM') return null;

    const meta = {
      transferSyntaxUID: '1.2.840.10008.1.2.1',
      manufacturer: 'Desconhecido',
      convolutionKernel: null,
      bodyPartExamined: 'HEAD',
      seriesInstanceUID: null,
      seriesDescription: null,
      modality: 'CT',
      instanceNumber: 1,
      patientName: null,
      patientAge: null,
      patientSex: null,
      patientId: null,
      studyDate: null,
      sliceThickness: 0.5,
      pixelSpacing: [0.463, 0.463],
      rows: 512,
      cols: 512,
      windowCenter: 36,
      windowWidth: 70,
      rescaleIntercept: 0.0,
      rescaleSlope: 1.0,
      pixelRepresentation: 1,
      bitsAllocated: 16,
      z: 0.0,
      imageOrientationPatient: null,
      imagePositionPatient: null
    };

    let offset = 132;
    while (offset < buffer.byteLength - 8) {
      const group = view.getUint16(offset, true);
      const element = view.getUint16(offset + 2, true);
      if (group === 0x7FE0 && element === 0x0010) break;
      offset += 4;

      // No padrão DICOM Part 10, o grupo 0x0002 é sempre Explicit VR Little Endian;
      // os grupos seguintes seguem a TransferSyntaxUID (1.2.840.10008.1.2 = Implicit VR).
      const isExplicitVR = (group === 0x0002) || (meta.transferSyntaxUID !== '1.2.840.10008.1.2');
      let length = 0;

      if (isExplicitVR) {
        const vr1 = String.fromCharCode(view.getUint8(offset));
        const vr2 = String.fromCharCode(view.getUint8(offset + 1));
        const vr = vr1 + vr2;
        if (['OB', 'OW', 'OF', 'SQ', 'UT', 'UN'].includes(vr)) {
          offset += 4;
          length = view.getUint32(offset, true);
          offset += 4;
        } else if (/^[A-Z]{2}$/.test(vr)) {
          offset += 2;
          length = view.getUint16(offset, true);
          offset += 2;
        } else {
          length = view.getUint32(offset, true);
          offset += 4;
        }
      } else {
        length = view.getUint32(offset, true);
        offset += 4;
      }

      if (length === 0xFFFFFFFF) {
        let delimPos = -1;
        for (let s = offset; s <= buffer.byteLength - 8; s++) {
          if (
            view.getUint8(s) === 0xFE &&
            view.getUint8(s + 1) === 0xFF &&
            view.getUint8(s + 2) === 0xDD &&
            view.getUint8(s + 3) === 0xE0 &&
            view.getUint32(s + 4, true) === 0
          ) {
            delimPos = s;
            break;
          }
        }
        if (delimPos !== -1) {
          offset = delimPos + 8;
          continue;
        }
        break;
      }

      if (offset + length > buffer.byteLength) {
        break;
      }

      // Pula sequências longas sem abortar o parser de tags
      if (length > 512) {
        offset += length;
        continue;
      }

      const bytes = new Uint8Array(buffer, offset, length);
      const strVal = String.fromCharCode(...bytes).replace(/\0/g, '').trim();

      // Mapeamento das tags DICOM oficiais
      if (group === 0x0002 && element === 0x0010) meta.transferSyntaxUID = strVal;
      if (group === 0x0008 && element === 0x0060) meta.modality = strVal;
      if (group === 0x0008 && element === 0x0070) meta.manufacturer = strVal;
      if (group === 0x0008 && element === 0x103E) meta.seriesDescription = strVal;
      if (group === 0x0008 && element === 0x0020) meta.studyDate = strVal;
      if (group === 0x0010 && element === 0x0010) meta.patientName = strVal.replace(/\^+/g, ' ');
      if (group === 0x0010 && element === 0x0020) meta.patientId = strVal;
      if (group === 0x0010 && element === 0x1010) {
        const mAge = strVal.match(/(\d+)\s*([YMWD])?/i);
        if (mAge) {
          const val = parseInt(mAge[1], 10);
          const unit = (mAge[2] || 'Y').toUpperCase();
          if (val > 0) {
            if (unit === 'Y') meta.patientAge = val;
            else if (unit === 'M') meta.patientAge = Math.round(val / 12);
            else meta.patientAge = 0;
          }
        }
      }
      if (group === 0x0010 && element === 0x0040) {
        const sx = strVal.toUpperCase();
        if (sx === 'M' || sx === 'F') meta.patientSex = sx;
      }
      if (group === 0x0018 && element === 0x0015) meta.bodyPartExamined = strVal;
      if (group === 0x0018 && element === 0x1210) meta.convolutionKernel = strVal;
      if (group === 0x0018 && element === 0x1030) meta.protocolName = strVal;
      if (group === 0x0018 && element === 0x0050) meta.sliceThickness = parseFloat(strVal) || 0.5;
      if (group === 0x0020 && element === 0x000E) meta.seriesInstanceUID = strVal;
      if (group === 0x0020 && element === 0x0013) meta.instanceNumber = parseInt(strVal, 10) || 1;
      if (group === 0x0020 && element === 0x0037) {
        const parts = strVal.split('\\');
        if (parts.length >= 6) meta.imageOrientationPatient = parts.map(parseFloat);
      }
      if (group === 0x0020 && element === 0x0032) {
        const parts = strVal.split('\\');
        if (parts.length >= 3) {
          meta.z = parseFloat(parts[2]) || 0.0;
          meta.imagePositionPatient = parts.map(parseFloat);
        }
      }
      if (group === 0x0028 && element === 0x0010) meta.rows = length === 2 ? view.getUint16(offset, true) : (parseInt(strVal, 10) || 512);
      if (group === 0x0028 && element === 0x0011) meta.cols = length === 2 ? view.getUint16(offset, true) : (parseInt(strVal, 10) || 512);
      if (group === 0x0028 && element === 0x0030) {
        const parts = strVal.split('\\');
        if (parts.length >= 2) meta.pixelSpacing = [parseFloat(parts[0]) || 0.463, parseFloat(parts[1]) || 0.463];
      }
      if (group === 0x0028 && element === 0x0100) meta.bitsAllocated = length === 2 ? view.getUint16(offset, true) : (parseInt(strVal, 10) || 16);
      if (group === 0x0028 && element === 0x0103) meta.pixelRepresentation = length === 2 ? view.getUint16(offset, true) : (parseInt(strVal, 10) || 1);
      if (group === 0x0028 && element === 0x1050) meta.windowCenter = parseFloat(strVal) || 36;
      if (group === 0x0028 && element === 0x1051) meta.windowWidth = parseFloat(strVal) || 70;
      if (group === 0x0028 && element === 0x1052) meta.rescaleIntercept = parseFloat(strVal) || 0.0;
      if (group === 0x0028 && element === 0x1053) meta.rescaleSlope = parseFloat(strVal) || 1.0;

      offset += length;
    }

    return meta;
  }

  selectSeries(seriesId) {
    if (!this.currentStudy) return;
    const series = this.currentStudy.series.find(s => s.series_id === seriesId);
    if (!series) return;

    this.selectedSeries = series;
    this.onSeriesSelectedCallbacks.forEach(cb => cb(this.selectedSeries));
  }

  /**
   * Obtém o volume tridimensional real [256, 256, 256] Float32 via DicomVolumeBuilder (100% no cliente)
   */
  async getSeriesVolume3D(seriesId = null, onProgress = () => {}) {
    const sid = seriesId || (this.selectedSeries ? this.selectedSeries.series_id : null);
    if (!sid) {
      throw new Error('Nenhuma série DICOM selecionada para reconstrução 3D.');
    }

    if (this.volumeCache.has(sid)) {
      return this.volumeCache.get(sid);
    }

    const series = this.currentStudy ? this.currentStudy.series.find(s => s.series_id === sid) : this.selectedSeries;
    if (!series || !series.files || series.files.length === 0) {
      throw new Error(`Série ${sid} não possui fatias em memória. Selecione a pasta do exame novamente.`);
    }

    // Executa a reconstrução volumétrica matemática no cliente
    const volResult = await DicomVolumeBuilder.build(series, onProgress);
    if (this.currentStudy && this.currentStudy.demographics) {
      volResult.patientDemographics = { ...this.currentStudy.demographics };
    }

    // Mantém no máximo 1 volume 3D em cache (67 MB por Float32Array) para evitar pressão de RAM
    if (!this.volumeCache.has(sid) && this.volumeCache.size >= 1) {
      this.volumeCache.clear();
    }
    this.volumeCache.set(sid, volResult);
    return volResult;
  }

  /**
   * Carrega em 1 clique uma série DICOM de demonstração hospedada pelo launcher local (/api/list-demo-series)
   * Todo o parsing e reconstrução volumétrica 3D continuam 100% client-side no navegador.
   */
  async loadDemoSeriesFromServer(seriesFolder, onProgress = () => {}, options = {}) {
    if (!seriesFolder) {
      throw new Error('Série de demonstração não informada.');
    }

    if (!options.bypassCache && this.volumeCache.has(seriesFolder)) {
      return this.volumeCache.get(seriesFolder);
    }

    const tDl0 = performance.now();
    onProgress({ percent: 5, message: `Listando fatias DICOM (${seriesFolder})...` });
    const listResp = await fetch(`/api/list-demo-series?series=${encodeURIComponent(seriesFolder)}`);
    if (!listResp.ok) {
      throw new Error(`Falha ao listar série demo (HTTP ${listResp.status})`);
    }
    const listData = await listResp.json();
    const urls = listData.files || [];
    if (urls.length === 0) {
      throw new Error(`Nenhum arquivo DICOM encontrado na série demo ${seriesFolder}.`);
    }

    const files = new Array(urls.length);
    const batchSize = 6;
    let loaded = 0;
    let totalBytesDownloaded = 0;

    const fetchSliceWithRetry = async (fileUrl, retries = 2) => {
      let lastErr = null;
      for (let attempt = 0; attempt <= retries; attempt++) {
        try {
          const resp = await fetch(fileUrl);
          if (resp.ok) return await resp.blob();
          lastErr = new Error(`Erro HTTP ${resp.status} ao baixar ${fileUrl}`);
          if (resp.status < 500 && resp.status !== 429) throw lastErr;
        } catch (err) {
          lastErr = err;
        }
        if (attempt < retries) {
          await new Promise(r => setTimeout(r, 350 * (attempt + 1)));
        }
      }
      throw lastErr;
    };

    for (let start = 0; start < urls.length; start += batchSize) {
      const sliceUrls = urls.slice(start, start + batchSize);
      const batchFiles = await Promise.all(
        sliceUrls.map(async (fileUrl) => {
          const blob = await fetchSliceWithRetry(fileUrl);
          totalBytesDownloaded += blob.size;
          const fileName = fileUrl.split('/').pop() || 'slice.dcm';
          const f = new File([blob], fileName, { type: 'application/dicom' });
          try {
            Object.defineProperty(f, 'webkitRelativePath', {
              value: `${seriesFolder}/${fileName}`,
              configurable: true,
            });
          } catch (_e) {}
          return f;
        })
      );
      for (let j = 0; j < batchFiles.length; j++) {
        files[start + j] = batchFiles[j];
      }
      loaded += batchFiles.length;
      const pct = Math.min(25, Math.round(5 + (loaded / urls.length) * 20));
      onProgress({ percent: pct, message: `Carregando cortes DICOM demo (${loaded}/${urls.length})...` });
    }
    const downloadMs = Number((performance.now() - tDl0).toFixed(2));

    const tParse0 = performance.now();
    await this.parseUserFiles(files, (p) => {
      const scaledPct = Math.min(70, Math.round(25 + (p.percent || 0) * 0.45));
      onProgress({ percent: scaledPct, message: p.message });
    });
    const parseMs = Number((performance.now() - tParse0).toFixed(2));

    if (options.bypassCache) {
      this.volumeCache.delete(seriesFolder);
    }
    const tBuild0 = performance.now();
    const volResult = await this.getSeriesVolume3D(seriesFolder, (p) => {
      const scaledPct = Math.min(95, Math.round(70 + (p.percent || 0) * 0.25));
      onProgress({ percent: scaledPct, message: p.message });
    });
    const volumeBuildMs = Number((performance.now() - tBuild0).toFixed(2));

    if (volResult) {
      volResult.ioTelemetry = {
        downloadMs,
        parseMs,
        volumeBuildMs,
        totalBytesDownloaded,
        sliceCount: urls.length
      };
    }
    return volResult;
  }
}

DicomLoader.KNOWN_SERIES_DESCRIPTIONS = {
  'Series_eb7338c3-26df2a5f-d55e09aa-c134e714-0a547fae': '0.5x0.3 Volume Partes Moles',
  'Series_fa056616-8944d7aa-cf1c795c-0dbad5e5-bb36b23b': '05.x0.3 Volume Osso',
  'Series_280d3431-7404fb38-0571ceba-d8eb14de-24ec440e': '3x3 Partes Moles',
  'Series_TCIA_AntiPD1_HeadCT_42f': 'TCIA Public Brain CT (42f, CC BY 3.0)',
  'Series_TCIA_CPTAC_CM_Head_717f': 'TCIA CPTAC-CM Head 0.5mm (717f, CC BY 3.0)',
  'Series_185e5e97-1373829c-05926be4-6b4a134f-5f8308ce': 'Axial ST Axial ST.1',
  'Series_fec8909d-d240b258-b2fd6569-3a197dc9-3b3db281': 'Axial FP Axial FP.1',
  'Series_df90afa1-a10de4be-1e5e6e6b-7601d8fe-ed338973': 'KEY_IMAGES',
  'Series_902611d6-e1e8bb7a-d61a5a59-314ebebf-35c5b3e1': 'SUMMARY'
};

window.DicomLoader = DicomLoader;
