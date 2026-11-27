/**
 * CornerstoneLite - Renderizador e Processador Radiológico 2D com Heatmap Térmico Jet
 * Suporta Raio-X de Tórax, visualização de ativação atencional (PCAM) e fusão atencional de TB.
 */

class CornerstoneLite {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    this.ctx = this.canvas ? this.canvas.getContext('2d') : null;
    this.baseImage = null;
    this.heatmapCanvas = document.createElement('canvas');
    this.heatmapCtx = this.heatmapCanvas.getContext('2d');
    this.heatmapOpacity = 0.65;
    this.showHeatmap = true;
    this.inverted = false;
    this.lastMaps = null;
    this.activeFindingIndex = 9; // Default: Tuberculose (fusão 7 e 6)
  }

  // --- 1. Carrega Imagem Base ---
  loadImage(imageSource) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => {
        this.baseImage = img;
        this.lastMaps = null; // Limpa qualquer heatmap residual de exame anterior
        this.inverted = false;
        if (this.heatmapCtx) {
          this.heatmapCtx.clearRect(0, 0, this.heatmapCanvas.width, this.heatmapCanvas.height);
        }
        this.render();
        resolve(img);
      };
      img.onerror = () => {
        reject(new Error(`Falha ao carregar imagem em "${imageSource}". Verifique a rota estática no servidor.`));
      };
      img.src = imageSource;
    });
  }

  clearHeatmap() {
    this.lastMaps = null;
    if (this.heatmapCtx) {
      this.heatmapCtx.clearRect(0, 0, this.heatmapCanvas.width, this.heatmapCanvas.height);
    }
    this.render();
  }

  // --- 2. Pré-processamento Planar Dinâmico (Tórax 512x512 NCHW ou Pele 380x380 NHWC ImageNet) ---
  getNormalizedTensorData(options = {}) {
    if (!this.baseImage) throw new Error('Nenhuma imagem carregada no visualizador 2D.');

    const targetW = options.targetWidth || 512;
    const targetH = options.targetHeight || 512;
    const normalization = options.normalization || 'chest'; // 'chest' ou 'imagenet'
    const layout = options.layout || (targetW === 380 ? 'NHWC' : 'NCHW');

    const offCanvas = document.createElement('canvas');
    offCanvas.width = targetW;
    offCanvas.height = targetH;
    const offCtx = offCanvas.getContext('2d');

    // Fundo para preservação de proporção (aspect ratio)
    offCtx.fillStyle = normalization === 'imagenet' ? '#000000' : '#808080';
    offCtx.fillRect(0, 0, targetW, targetH);

    const iw = this.baseImage.naturalWidth || this.baseImage.width;
    const ih = this.baseImage.naturalHeight || this.baseImage.height;
    const scale = Math.min(targetW / iw, targetH / ih);
    const nw = iw * scale;
    const nh = ih * scale;
    const dx = (targetW - nw) / 2;
    const dy = (targetH - nh) / 2;

    offCtx.drawImage(this.baseImage, dx, dy, nw, nh);
    const imgData = offCtx.getImageData(0, 0, targetW, targetH);
    const pixels = imgData.data;

    const totalPixels = targetW * targetH;
    const floatArray = new Float32Array(1 * 3 * targetW * targetH);

    if (normalization === 'imagenet') {
      // Normalização ImageNet: (pixel / 255.0 - mean) / std
      const meanR = 0.485, meanG = 0.456, meanB = 0.406;
      const stdR = 0.229, stdG = 0.224, stdB = 0.225;

      if (layout === 'NHWC') {
        // [1, H, W, 3] - formato nativo Keras/TensorFlow para EfficientNet
        for (let i = 0; i < totalPixels; i++) {
          const r = pixels[i * 4] / 255.0;
          const g = pixels[i * 4 + 1] / 255.0;
          const b = pixels[i * 4 + 2] / 255.0;

          floatArray[i * 3 + 0] = (r - meanR) / stdR;
          floatArray[i * 3 + 1] = (g - meanG) / stdG;
          floatArray[i * 3 + 2] = (b - meanB) / stdB;
        }
      } else {
        // [1, 3, H, W] - NCHW
        for (let i = 0; i < totalPixels; i++) {
          const r = pixels[i * 4] / 255.0;
          const g = pixels[i * 4 + 1] / 255.0;
          const b = pixels[i * 4 + 2] / 255.0;

          floatArray[i] = (r - meanR) / stdR;
          floatArray[totalPixels + i] = (g - meanG) / stdG;
          floatArray[2 * totalPixels + i] = (b - meanB) / stdB;
        }
      }
    } else {
      // Normalização padrão Raio-X de Tórax: (pixel - 128.0) / 64.0 nos 3 canais NCHW
      for (let i = 0; i < totalPixels; i++) {
        const r = pixels[i * 4];
        const g = pixels[i * 4 + 1];
        const b = pixels[i * 4 + 2];
        const gray = 0.299 * r + 0.587 * g + 0.114 * b;
        const normVal = (gray - 128.0) / 64.0;

        floatArray[i] = normVal;                  // Canal R
        floatArray[totalPixels + i] = normVal;      // Canal G
        floatArray[2 * totalPixels + i] = normVal;  // Canal B
      }
    }

    return floatArray;
  }

  // --- 3. Paleta Térmica Jet (Blue -> Cyan -> Yellow -> Red) ---
  getJetColor(value) {
    const v = Math.max(0.0, Math.min(1.0, value));
    let r = 0, g = 0, b = 0;

    if (v < 0.125) {
      r = 0; g = 0; b = 0.5 + 4 * v;
    } else if (v < 0.375) {
      r = 0; g = 4 * (v - 0.125); b = 1;
    } else if (v < 0.625) {
      r = 4 * (v - 0.375); g = 1; b = 1 - 4 * (v - 0.375);
    } else if (v < 0.875) {
      r = 1; g = 1 - 4 * (v - 0.625); b = 0;
    } else {
      r = 1 - 2 * (v - 0.875); g = 0; b = 0;
    }

    return [
      Math.round(r * 255),
      Math.round(g * 255),
      Math.round(b * 255),
      v > 0.15 ? Math.round(v * 255) : 0 // Transparência gradual em baixas ativações
    ];
  }

  // --- 4. Geração do Heatmap a partir dos Mapas 16x16 ---
  generateHeatmap(rawMaps, findingIndex = 9) {
    if (!rawMaps) return;
    this.lastMaps = rawMaps;
    this.activeFindingIndex = findingIndex;

    this.heatmapCanvas.width = 512;
    this.heatmapCanvas.height = 512;

    const smallCanvas = document.createElement('canvas');
    smallCanvas.width = 16;
    smallCanvas.height = 16;
    const smallCtx = smallCanvas.getContext('2d');
    const smallImgData = smallCtx.createImageData(16, 16);

    // Isola o mapa 16x16
    const map16 = new Float32Array(256);
    let min = Infinity, max = -Infinity;

    if (findingIndex === 9) {
      // Fusão Ponderada Oficial de Tuberculose: 0.65 * Lesão (head 7) + 0.35 * Opacidade (head 6)
      const offsetLesao = 7 * 256;
      const offsetOpac = 6 * 256;
      for (let i = 0; i < 256; i++) {
        const val = 0.65 * rawMaps[offsetLesao + i] + 0.35 * rawMaps[offsetOpac + i];
        map16[i] = val;
        if (val < min) min = val;
        if (val > max) max = val;
      }
    } else {
      // Patologia individual [0..8]
      const offset = findingIndex * 256;
      for (let i = 0; i < 256; i++) {
        const val = rawMaps[offset + i];
        map16[i] = val;
        if (val < min) min = val;
        if (val > max) max = val;
      }
    }

    // Normalização Min-Max [0..1]
    const range = (max - min) > 1e-6 ? (max - min) : 1.0;
    for (let i = 0; i < 256; i++) {
      const normVal = (map16[i] - min) / range;
      const rgba = this.getJetColor(normVal);
      smallImgData.data[i * 4 + 0] = rgba[0];
      smallImgData.data[i * 4 + 1] = rgba[1];
      smallImgData.data[i * 4 + 2] = rgba[2];
      smallImgData.data[i * 4 + 3] = rgba[3];
    }
    smallCtx.putImageData(smallImgData, 0, 0);

    // Upscale bilinear com suavização para 512x512
    this.heatmapCtx.imageSmoothingEnabled = true;
    this.heatmapCtx.imageSmoothingQuality = 'high';
    this.heatmapCtx.clearRect(0, 0, 512, 512);
    this.heatmapCtx.drawImage(smallCanvas, 0, 0, 512, 512);

    this.render();
  }

  // --- 5. Renderização Final no Canvas Visível ---
  render() {
    if (!this.ctx || !this.canvas) return;
    const w = this.canvas.width;
    const h = this.canvas.height;

    this.ctx.clearRect(0, 0, w, h);

    if (this.baseImage) {
      this.ctx.filter = this.inverted ? 'invert(1)' : 'none';
      this.ctx.drawImage(this.baseImage, 0, 0, w, h);
      this.ctx.filter = 'none';
    }

    if (this.showHeatmap && this.lastMaps) {
      this.ctx.globalAlpha = this.heatmapOpacity;
      this.ctx.drawImage(this.heatmapCanvas, 0, 0, w, h);
      this.ctx.globalAlpha = 1.0;
    }
  }

  setOpacity(val) {
    this.heatmapOpacity = val;
    this.render();
  }

  toggleHeatmap(show) {
    this.showHeatmap = show !== undefined ? show : !this.showHeatmap;
    this.render();
    return this.showHeatmap;
  }

  toggleInvert() {
    this.inverted = !this.inverted;
    this.render();
    return this.inverted;
  }
}

window.CornerstoneLite = CornerstoneLite;
