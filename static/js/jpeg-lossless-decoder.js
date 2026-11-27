/**
 * DicomCodec & JpegLosslessDecoder - Descompactador Nativo Client-Side de Imagens Médicas DICOM
 * Hospital Israelita Albert Einstein • PROADI-SUS • BCIM / PROADI-SUS (2027-2029)
 * 
 * Implementa 100% em JavaScript puro (Zero Egress):
 * 1. Descompactação de JPEG Lossless (ITU-T T.81 / Processo 14 e SV1)
 *    Transfer Syntaxes:
 *    - 1.2.840.10008.1.2.4.70 (JPEG Lossless, Non-Hierarchical, First-Order Prediction / SV1)
 *    - 1.2.840.10008.1.2.4.57 (JPEG Lossless, Non-Hierarchical / Process 14)
 * 2. Descompactação de RLE Lossless (DICOM PS 3.5 Anexo G)
 *    Transfer Syntax:
 *    - 1.2.840.10008.1.2.5 (RLE Lossless)
 * 3. Parser e extrator de frames encapsulados DICOM (Tags FFFE,E000 / FFFE,E0DD)
 */

class JpegLosslessDecoder {
  constructor() {
    this.reset();
  }

  reset() {
    this.buffer = null;
    this.pos = 0;
    this.precision = 16;
    this.rows = 0;
    this.cols = 0;
    this.components = 0;
    this.huffmanTables = {};
    this.predictor = 1;
    this.pointTransform = 0;
  }

  decode(compressedBuffer) {
    this.reset();
    this.buffer = new Uint8Array(compressedBuffer);
    this.pos = 0;

    let foundSOS = false;

    while (this.pos < this.buffer.length) {
      if (this.buffer[this.pos] !== 0xFF) {
        this.pos++;
        continue;
      }

      this.pos++;
      const marker = this.buffer[this.pos++];

      if (marker === 0xD8) {
        // SOI (Start of Image)
        continue;
      } else if (marker === 0xC3) {
        // SOF3 (Lossless Huffman)
        this.parseSOF3();
      } else if (marker === 0xC4) {
        // DHT (Define Huffman Table)
        this.parseDHT();
      } else if (marker === 0xDA) {
        // SOS (Start of Scan)
        this.parseSOS();
        foundSOS = true;
        break; // O restante do buffer até EOI é o scan comprimido
      } else if (marker === 0xD9) {
        // EOI (End of Image)
        break;
      } else {
        // Pula outros marcadores (APPn, COM, etc.)
        const len = (this.buffer[this.pos] << 8) | this.buffer[this.pos + 1];
        this.pos += len;
      }
    }

    if (!foundSOS) {
      throw new Error('Marcador SOS (Start of Scan) não encontrado no stream JPEG Lossless.');
    }

    return this.decodeScan();
  }

  parseSOF3() {
    const len = (this.buffer[this.pos] << 8) | this.buffer[this.pos + 1];
    this.precision = this.buffer[this.pos + 2];
    this.rows = (this.buffer[this.pos + 3] << 8) | this.buffer[this.pos + 4];
    this.cols = (this.buffer[this.pos + 5] << 8) | this.buffer[this.pos + 6];
    this.components = this.buffer[this.pos + 7];
    this.pos += len;
  }

  parseDHT() {
    const len = (this.buffer[this.pos] << 8) | this.buffer[this.pos + 1];
    const end = this.pos + len;
    this.pos += 2;

    while (this.pos < end) {
      const tableInfo = this.buffer[this.pos++];
      const tableId = tableInfo & 0x0F;

      const bits = new Uint8Array(16);
      let count = 0;
      for (let i = 0; i < 16; i++) {
        bits[i] = this.buffer[this.pos++];
        count += bits[i];
      }

      const huffvals = new Uint8Array(count);
      for (let i = 0; i < count; i++) {
        huffvals[i] = this.buffer[this.pos++];
      }

      this.huffmanTables[tableId] = this.buildHuffmanTree(bits, huffvals);
    }
  }

  buildHuffmanTree(bits, huffvals) {
    const root = { child0: null, child1: null, value: -1 };
    let valIdx = 0;

    let code = 0;
    for (let len = 1; len <= 16; len++) {
      const numCodes = bits[len - 1];
      for (let i = 0; i < numCodes; i++) {
        const val = huffvals[valIdx++];
        this.insertHuffmanNode(root, code, len, val);
        code++;
      }
      code <<= 1;
    }

    return root;
  }

  insertHuffmanNode(root, code, len, val) {
    let curr = root;
    for (let i = len - 1; i >= 0; i--) {
      const bit = (code >> i) & 1;
      if (bit === 0) {
        if (!curr.child0) curr.child0 = { child0: null, child1: null, value: -1 };
        curr = curr.child0;
      } else {
        if (!curr.child1) curr.child1 = { child0: null, child1: null, value: -1 };
        curr = curr.child1;
      }
    }
    curr.value = val;
  }

  parseSOS() {
    const len = (this.buffer[this.pos] << 8) | this.buffer[this.pos + 1];
    this.predictor = this.buffer[this.pos + 2 + this.components * 2];
    this.pointTransform = this.buffer[this.pos + 2 + this.components * 2 + 2] & 0x0F;
    this.pos += len;
  }

  decodeScan() {
    const totalPixels = this.rows * this.cols;
    const output = new Int16Array(totalPixels);
    const table = this.huffmanTables[0] || Object.values(this.huffmanTables)[0];
    if (!table) {
      throw new Error('Nenhuma tabela de Huffman encontrada para decodificar JPEG Lossless.');
    }

    // Leitor de bits com suporte a byte stuffing (0xFF 0x00)
    let bitBuffer = 0;
    let bitsLeft = 0;
    const buf = this.buffer;
    let ptr = this.pos;
    const bufLen = buf.length;

    const readBit = () => {
      if (bitsLeft === 0) {
        if (ptr >= bufLen) return 0;
        let b = buf[ptr++];
        if (b === 0xFF) {
          if (ptr < bufLen && buf[ptr] === 0x00) {
            ptr++; // Pula 0x00 recheado
          }
        }
        bitBuffer = b;
        bitsLeft = 8;
      }
      bitsLeft--;
      return (bitBuffer >> bitsLeft) & 1;
    };

    const readBits = (n) => {
      let val = 0;
      for (let i = 0; i < n; i++) {
        val = (val << 1) | readBit();
      }
      return val;
    };

    const decodeSymbol = () => {
      let node = table;
      while (node && node.value === -1) {
        const b = readBit();
        node = b === 0 ? node.child0 : node.child1;
      }
      return node ? node.value : 0;
    };

    const decodeDiff = (numBits) => {
      if (numBits === 0) return 0;
      if (numBits === 16) return -32768;
      const val = readBits(numBits);
      if (val < (1 << (numBits - 1))) {
        return val - ((1 << numBits) - 1);
      }
      return val;
    };

    const initVal = 1 << (this.precision - 1 - this.pointTransform);
    const width = this.cols;
    const pred = this.predictor || 1;

    for (let r = 0; r < this.rows; r++) {
      const rowOffset = r * width;
      for (let c = 0; c < width; c++) {
        let px = 0;

        if (r === 0 && c === 0) {
          px = initVal;
        } else if (r === 0) {
          px = output[rowOffset + c - 1]; // Primeiro pixel da linha
        } else if (c === 0) {
          px = output[(r - 1) * width + c]; // Primeiro pixel da coluna
        } else {
          const ra = output[rowOffset + c - 1];          // Ra: Esquerda
          const rb = output[(r - 1) * width + c];        // Rb: Acima
          const rc = output[(r - 1) * width + c - 1];    // Rc: Acima-Esquerda

          switch (pred) {
            case 1: px = ra; break;
            case 2: px = rb; break;
            case 3: px = rc; break;
            case 4: px = ra + rb - rc; break;
            case 5: px = ra + ((rb - rc) >> 1); break;
            case 6: px = rb + ((ra - rc) >> 1); break;
            case 7: px = (ra + rb) >> 1; break;
            default: px = ra; break;
          }
        }

        const symbol = decodeSymbol();
        const diff = decodeDiff(symbol);
        const sample = (px + diff) & 0xFFFF;
        output[rowOffset + c] = sample;
      }
    }

    return output;
  }
}

class RleDecoder {
  /**
   * Decodificador RLE (Run-Length Encoding) DICOM conforme PS 3.5 Anexo G.
   */
  static decode(rleBuffer, rows, cols, bitsAllocated = 16) {
    const view = new DataView(rleBuffer.buffer, rleBuffer.byteOffset, rleBuffer.byteLength);
    const numSegments = view.getUint32(0, true);
    if (numSegments < 1 || numSegments > 15) {
      throw new Error(`RLE DICOM inválido: número de segmentos ${numSegments}`);
    }

    const offsets = [];
    for (let s = 0; s < numSegments; s++) {
      offsets.push(view.getUint32((s + 1) * 4, true));
    }
    offsets.push(rleBuffer.byteLength);

    const totalPixels = rows * cols;
    const segmentData = [];

    for (let s = 0; s < numSegments; s++) {
      const segStart = offsets[s];
      const segEnd = offsets[s + 1];
      const outSeg = new Uint8Array(totalPixels);
      let outIdx = 0;
      let ptr = segStart;

      while (ptr < segEnd && outIdx < totalPixels) {
        const count = rleBuffer[ptr++];
        if (count >= 0 && count <= 127) {
          // Copia literal
          const n = count + 1;
          for (let i = 0; i < n && ptr < segEnd && outIdx < totalPixels; i++) {
            outSeg[outIdx++] = rleBuffer[ptr++];
          }
        } else if (count >= 129 && count <= 255) {
          // Repete próximo byte
          const n = 257 - count;
          const val = rleBuffer[ptr++];
          for (let i = 0; i < n && outIdx < totalPixels; i++) {
            outSeg[outIdx++] = val;
          }
        }
      }
      segmentData.push(outSeg);
    }

    if (bitsAllocated === 16 && numSegments >= 2) {
      // Combina High Byte (Seg 0) e Low Byte (Seg 1)
      const out16 = new Int16Array(totalPixels);
      const highBytes = segmentData[0];
      const lowBytes = segmentData[1];
      for (let i = 0; i < totalPixels; i++) {
        out16[i] = (highBytes[i] << 8) | lowBytes[i];
      }
      return out16;
    } else {
      // 8 bits ou monocanal
      return segmentData[0];
    }
  }
}

class DicomCodec {
  /**
   * Identifica e descompacta o pixel data se necessário
   */
  static isCompressed(transferSyntaxUid) {
    if (!transferSyntaxUid) return false;
    const uid = transferSyntaxUid.trim();
    return [
      '1.2.840.10008.1.2.4.70', // JPEG Lossless SV1
      '1.2.840.10008.1.2.4.57', // JPEG Lossless Process 14
      '1.2.840.10008.1.2.5'     // RLE Lossless
    ].includes(uid);
  }

  static getCodecName(transferSyntaxUid) {
    if (!transferSyntaxUid) return 'Little Endian Descompactado';
    const uid = transferSyntaxUid.trim();
    if (uid === '1.2.840.10008.1.2.4.70') return 'JPEG Lossless (Process 14 / SV1)';
    if (uid === '1.2.840.10008.1.2.4.57') return 'JPEG Lossless (Process 14)';
    if (uid === '1.2.840.10008.1.2.5') return 'RLE Lossless';
    if (uid === '1.2.840.10008.1.2') return 'Implicit VR Little Endian';
    if (uid === '1.2.840.10008.1.2.1') return 'Explicit VR Little Endian';
    return uid;
  }

  /**
   * Extrai o frame compactado delimitado por (FFFE, E000) de uma sequência encapsulada
   */
  static extractEncapsulatedFrame(buffer, pixelDataOffset) {
    const view = new DataView(buffer);
    let offset = pixelDataOffset;

    // Procura o primeiro item com dados reais (pulando Basic Offset Table se vazia ou presente)
    while (offset < buffer.byteLength - 8) {
      const tagGroup = view.getUint16(offset, true);
      const tagElement = view.getUint16(offset + 2, true);

      if (tagGroup === 0xFFFE && tagElement === 0xE000) {
        // Item Tag
        const itemLength = view.getUint32(offset + 4, true);
        offset += 8;

        if (itemLength === 0) {
          // Basic Offset Table vazia, continua para o frame seguinte
          continue;
        }

        // Verifica se é o frame com dados ou BOT
        if (offset + itemLength <= buffer.byteLength) {
          const frameBytes = new Uint8Array(buffer, offset, itemLength);
          // Valida se inicia com SOI (0xFF, 0xD8) ou cabeçalho RLE
          if ((frameBytes[0] === 0xFF && frameBytes[1] === 0xD8) || (frameBytes[0] <= 15 && frameBytes[1] === 0)) {
            return frameBytes;
          }
        }
        offset += itemLength;
      } else if (tagGroup === 0xFFFE && tagElement === 0xE0DD) {
        // Sequence Delimitation Tag
        break;
      } else {
        offset++;
      }
    }

    // Se não encontrou delimitador FFFE,E000, tenta usar do offset em diante
    return new Uint8Array(buffer, pixelDataOffset);
  }

  /**
   * Descompacta o frame baseado na Transfer Syntax
   */
  static decodeFrame(frameBytes, transferSyntaxUid, rows, cols, bitsAllocated) {
    const uid = (transferSyntaxUid || '').trim();

    if (uid === '1.2.840.10008.1.2.4.70' || uid === '1.2.840.10008.1.2.4.57') {
      const decoder = new JpegLosslessDecoder();
      return decoder.decode(frameBytes);
    } else if (uid === '1.2.840.10008.1.2.5') {
      return RleDecoder.decode(frameBytes, rows, cols, bitsAllocated);
    }

    throw new Error(`Sintaxe de transferência comprimida não suportada: ${uid}`);
  }
}

window.JpegLosslessDecoder = JpegLosslessDecoder;
window.RleDecoder = RleDecoder;
window.DicomCodec = DicomCodec;
