/**
 * DicomVolumeBuilder - Reconstrutor e Normalizador Volumétrico 3D 100% Client-Side
 * Hospital Israelita Albert Einstein • PROADI-SUS • BCIM / PROADI-SUS (2027-2029)
 * 
 * Executa inteiramente no navegador (Zero Egress):
 * 1. Leitura direta de bytes de PixelData em arquivos DICOM não comprimidos (Little Endian).
 * 2. Conversão para Hounsfield Units (HU) com RescaleSlope e RescaleIntercept reais.
 * 3. Janelamento encefálico oficial Einstein [-15, 100] HU -> [0, 255].
 * 4. Redimensionamento 512x512 -> 256x256 com paridade matemática ao filtro BILINEAR (PIL/SimpleITK).
 * 5. Geração de tensor contínuo Float32Array(256 * 256 * 256) e cálculo volumétrico de voxel real.
 */

class DicomVolumeBuilder {
  static _bilinearTables = new Map();

  /**
   * Pré-calcula a tabela de pesos e índices do filtro BILINEAR (PIL/SimpleITK)
   * para redução de `inSize` -> `outSize` (ex.: 512 -> 256 ou 612 -> 256) com antialiasing.
   */
  static getBilinearTable(inSize = 512, outSize = 256) {
    const key = `${inSize}_${outSize}`;
    if (this._bilinearTables.has(key)) return this._bilinearTables.get(key);

    const table = [];
    const scale = inSize / outSize;
    const filterSupport = scale >= 1.0 ? scale : 1.0;

    for (let x = 0; x < outSize; x++) {
      const center = (x + 0.5) * scale - 0.5;
      const xMin = Math.max(0, Math.floor(center - filterSupport + 0.5) - 1);
      const xMax = Math.min(inSize - 1, Math.ceil(center + filterSupport) + 1);
      const rawIndices = [];
      const rawWeights = [];
      let wSum = 0.0;

      for (let idx = xMin; idx <= xMax; idx++) {
        const w = Math.max(0.0, 1.0 - Math.abs(idx - center) / filterSupport);
        if (w > 0.0) {
          rawIndices.push(idx);
          rawWeights.push(w);
          wSum += w;
        }
      }

      const indices = rawIndices;
      const weights = rawWeights.map(w => (wSum > 0 ? w / wSum : 0.0));
      table.push({ indices, weights });
    }

    this._bilinearTables.set(key, table);
    return table;
  }

  static getBilinearTable512to256() {
    return this.getBilinearTable(512, 256);
  }

  /**
   * Localiza o offset dos bytes de PixelData procurando pela tag DICOM (7FE0, 0010).
   */
  static findPixelDataOffset(uint8) {
    const len = uint8.length;
    // O preamble tem 128 bytes + 4 bytes 'DICM'. Começa a busca a partir de 132
    for (let i = 132; i < len - 12; i++) {
      if (uint8[i] === 0xE0 && uint8[i+1] === 0x7F && uint8[i+2] === 0x10 && uint8[i+3] === 0x00) {
        const vr1 = String.fromCharCode(uint8[i+4]);
        const vr2 = String.fromCharCode(uint8[i+5]);
        if (vr1 === 'O' && (vr2 === 'W' || vr2 === 'B')) {
          // Explicit VR (OW/OB): tag(4) + VR(2) + reserved(2) + length(4) = 12 bytes
          return i + 12;
        } else {
          // Implicit VR ou outro: tag(4) + length(4) = 8 bytes
          return i + 8;
        }
      }
    }
    return -1;
  }

  /**
   * Redimensiona uma fatia Float32Array (inRows x inCols) para 256x256 com separabilidade 2D (paridade PIL BILINEAR).
   */
  static resizeSliceTo256(srcSlice, inRows, inCols, dst256, dstOffset = 0) {
    const tableX = this.getBilinearTable(inCols, 256);
    const tableY = this.getBilinearTable(inRows, 256);
    const hTmp = new Float32Array(inRows * 256);

    for (let x = 0; x < 256; x++) {
      const { indices, weights } = tableX[x];
      const kLen = indices.length;
      for (let y = 0; y < inRows; y++) {
        const rowOff = y * inCols;
        let acc = 0.0;
        for (let k = 0; k < kLen; k++) {
          acc += srcSlice[rowOff + indices[k]] * weights[k];
        }
        hTmp[y * 256 + x] = acc;
      }
    }

    for (let y = 0; y < 256; y++) {
      const { indices, weights } = tableY[y];
      const kLen = indices.length;
      const dstRow = dstOffset + y * 256;
      for (let x = 0; x < 256; x++) {
        let acc = 0.0;
        for (let k = 0; k < kLen; k++) {
          acc += hTmp[indices[k] * 256 + x] * weights[k];
        }
        dst256[dstRow + x] = acc;
      }
    }
  }

  static resizeSlice512to256(src512, dst256, dstOffset = 0) {
    return this.resizeSliceTo256(src512, 512, 512, dst256, dstOffset);
  }

  /**
   * Lê o ArrayBuffer de um File com fallback automático para FileReader
   * caso file.arrayBuffer() falhe ou tenha sido desconectado.
   */
  static async readFileBuffer(file) {
    if (typeof file.arrayBuffer === 'function') {
      try {
        return await file.arrayBuffer();
      } catch (err1) {
        try {
          return await file.slice(0, file.size).arrayBuffer();
        } catch (err2) {
          console.warn(`[DicomVolumeBuilder] arrayBuffer() e slice() falharam em ${file.name}, tentando FileReader:`, err2);
        }
      }
    }
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(reader.error || new Error(`Falha ao ler ${file.name}`));
      reader.readAsArrayBuffer(file);
    });
  }

  /**
   * Reconstrói o volume tridimensional [256, 256, 256] Float32 a partir de fatias DICOM locais.
   * Utiliza Reamostragem Trilinear Contínua 3D (paridade com SimpleITK.Resample)
   * e descompactação nativa para Transfer Syntaxes compactadas (JPEG Lossless / RLE).
   * 
   * @param {Object} series - Objeto da série contendo a lista de `files: [{ file, z, instanceNumber }]`
   * @param {Function} onProgress - Callback de progresso { message, percent }
   */
  static async build(series, onProgress = () => {}) {
    if (!series || !series.files || series.files.length === 0) {
      throw new Error(`Série ${series ? series.series_id : ''} não possui fatias DICOM.`);
    }

    // Ordenação espacial considerando coordenadas reais de corte
    const sortedSlices = [...series.files].sort((a, b) => {
      if (a.z !== b.z) return a.z - b.z;
      return a.instanceNumber - b.instanceNumber;
    });

    const numSlices = sortedSlices.length;
    const targetSize = 256;
    const volume = new Float32Array(targetSize * targetSize * targetSize);

    const slope = series.rescale_slope !== undefined ? series.rescale_slope : 1.0;
    const intercept = series.rescale_intercept !== undefined ? series.rescale_intercept : 0.0;
    const isSigned = series.pixel_representation !== 0;
    const transferSyntaxUid = series.transfer_syntax_uid || '1.2.840.10008.1.2.1';
    const isCompressed = typeof DicomCodec !== 'undefined' && DicomCodec.isCompressed(transferSyntaxUid);

    // Janelamento encefálico oficial Einstein (SimpleITK IntensityWindowing: min=-15, max=100 HU -> [0, 255])
    const minHu = -15.0;
    const maxHu = 100.0;
    const huRange = maxHu - minHu; // 115.0

    const codecName = typeof DicomCodec !== 'undefined' ? DicomCodec.getCodecName(transferSyntaxUid) : 'Little Endian';
    onProgress({ percent: 12, message: `Carregando fatias (${numSlices} cortes • ${codecName})...` });

    const srcRows = series.rows || 512;
    const srcCols = series.cols || 512;
    const srcPixelCount = srcRows * srcCols;

    // Cache local de fatias 2D já decodificadas, com janelamento HU aplicado e redimensionadas para 256x256
    const slice256Cache = new Map();

    const getSlice256 = async (sliceIndex) => {
      const sIdx = Math.max(0, Math.min(numSlices - 1, sliceIndex));
      if (slice256Cache.has(sIdx)) {
        return slice256Cache.get(sIdx);
      }

      const sliceEntry = sortedSlices[sIdx];
      const buffer = await this.readFileBuffer(sliceEntry.file);
      const uint8 = new Uint8Array(buffer);
      const pixOff = this.findPixelDataOffset(uint8);

      if (pixOff === -1) {
        throw new Error(`Não foi possível localizar PixelData na fatia ${sIdx} (${sliceEntry.file.name}).`);
      }

      let sliceRows = sliceEntry.rows || srcRows;
      let sliceCols = sliceEntry.cols || srcCols;
      if (!isCompressed) {
        const availPixels = Math.floor((buffer.byteLength - pixOff) / 2);
        if (sliceRows * sliceCols > availPixels) {
          if (availPixels === 512 * 512) {
            sliceRows = 512;
            sliceCols = 512;
          } else {
            sliceRows = Math.max(1, Math.floor(availPixels / sliceCols));
          }
        }
      }
      const slicePixelCount = sliceRows * sliceCols;

      let rawPixels;
      if (isCompressed) {
        const frameBytes = DicomCodec.extractEncapsulatedFrame(buffer, pixOff);
        rawPixels = DicomCodec.decodeFrame(frameBytes, transferSyntaxUid, sliceCols, sliceRows, series.bits_allocated || 16);
      } else {
        rawPixels = isSigned
          ? new Int16Array(buffer, pixOff, slicePixelCount)
          : new Uint16Array(buffer, pixOff, slicePixelCount);
      }

      const srcSlice = new Float32Array(slicePixelCount);
      for (let p = 0; p < slicePixelCount; p++) {
        const hu = rawPixels[p] * slope + intercept;
        srcSlice[p] = Math.max(0.0, Math.min(1.0, (hu - minHu) / huRange)) * 255.0;
      }

      const dst256 = new Float32Array(256 * 256);
      this.resizeSliceTo256(srcSlice, sliceRows, sliceCols, dst256, 0);

      // Limita o cache em memória para até 64 fatias ativas para economizar RAM
      if (slice256Cache.size > 64) {
        const firstKey = slice256Cache.keys().next().value;
        slice256Cache.delete(firstKey);
      }

      slice256Cache.set(sIdx, dst256);
      return dst256;
    };

    // --- REAMOSTRAGEM TRILINEAR 3D CONTÍNUA (Equivalente ao SimpleITK Resample Linear) ---
    // Para cada plano axial de saída zOut [0..255], mapeia para coordenada contínua em Z
    // e interpola linearmente entre as duas fatias 2D vizinhas z0 e z1:
    const planeSize = targetSize * targetSize;

    for (let zOut = 0; zOut < targetSize; zOut++) {
      const zContinuous = (zOut / (targetSize - 1)) * (numSlices - 1);
      const z0 = Math.floor(zContinuous);
      const z1 = Math.min(numSlices - 1, z0 + 1);
      const fracZ = zContinuous - z0;

      const sliceA = await getSlice256(z0);
      const sliceB = fracZ > 0.001 ? await getSlice256(z1) : sliceA;

      const dstOffset = zOut * planeSize;

      if (fracZ <= 0.001 || z0 === z1) {
        volume.set(sliceA, dstOffset);
      } else {
        const w0 = 1.0 - fracZ;
        const w1 = fracZ;
        for (let p = 0; p < planeSize; p++) {
          volume[dstOffset + p] = sliceA[p] * w0 + sliceB[p] * w1;
        }
      }

      if (zOut % 16 === 0 || zOut === targetSize - 1) {
        const pct = Math.round(15 + (zOut / targetSize) * 78);
        onProgress({ percent: pct, message: `Reamostragem Trilinear 3D: ${zOut + 1}/${targetSize} cortes...` });
        // Yield para a UI respirar e atualizar barra de progresso
        await new Promise(r => setTimeout(r, 0));
      }
    }

    // Cálculo do volume do voxel real em cm³
    const zSpanMm = Math.abs(sortedSlices[numSlices - 1].z - sortedSlices[0].z) || (numSlices * (series.slice_thickness || 0.5));
    const pixelSpacing = series.pixel_spacing || [0.463, 0.463];
    const voxelDz = zSpanMm / targetSize;
    const voxelDx = (srcCols * pixelSpacing[1]) / targetSize;
    const voxelDy = (srcRows * pixelSpacing[0]) / targetSize;
    const voxelVolumeCm3 = (voxelDx * voxelDy * voxelDz) / 1000.0;

    onProgress({ percent: 96, message: 'Volume 3D pronto para inferência Edge AI!' });

    return {
      volume: volume,
      voxelVolumeCm3: voxelVolumeCm3,
      dimensions: [targetSize, targetSize, targetSize],
      originalSlices: numSlices,
      pixelSpacing: pixelSpacing,
      sliceThickness: series.slice_thickness || 0.5,
      codecUsed: codecName
    };
  }
}

// Expõe globalmente
window.DicomVolumeBuilder = DicomVolumeBuilder;
