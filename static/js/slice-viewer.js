/**
 * SliceViewer - Visualizador Multiplanar Interativo de TC de Crânio + Segment Editor 3D (Estilo 3D Slicer)
 * Hospital Israelita Albert Einstein • Proadi-SUS Imaging Bank
 * 
 * Recursos:
 * - Planos ortogonais sincronizados: Axial (Z), Coronal (Y) e Sagital (X).
 * - Crosshairs coloridos (Vermelho=Axial, Verde=Coronal, Amarelo=Sagital) com clique/arraste/scroll.
 * - Segment Editor: Pincel 2D/3D Esférico (Paint), Borracha (Erase), Threshold de Intensidade (HU) e Preview de cursor.
 * - Suporte a 3 segmentos independentes: Parênquima (1 - Ciano), Ventrículos (2 - Magenta), Lesão/ROI (3 - Verde).
 */

class SliceViewer {
  constructor(canvasId, orientation = 'axial', options = {}) {
    this.canvas = document.getElementById(canvasId);
    if (!this.canvas) {
      console.warn(`Canvas com id '${canvasId}' não encontrado.`);
      return;
    }
    this.ctx = this.canvas.getContext('2d');
    this.size = 256;

    // Buffers volumétricos
    this.volume = null;
    this.brainMask = null;
    this.ventricleMask = null;
    this.roiMask = null;
    this.customSegments = []; // [{ id, name, colorHex, rgb: [r,g,b], mask: Uint8Array, visible: true }]

    // Estado de corte e exibição
    this.currentSlice = 128;
    this.orientation = orientation; // 'axial' (XY), 'coronal' (XZ), 'sagittal' (YZ)
    this.opacity = 0.55;
    this.showBrain = true;
    this.showVentricles = true;
    this.showRoi = true;
    this.windowLevel = 0.45;
    this.windowWidth = 0.8;

    // Crosshairs 3D sincronizados
    this.crosshair = { x: 128, y: 128, z: 128 };
    this.showCrosshair = true;

    // Segment Editor
    this.activeTool = 'crosshair'; // 'crosshair' | 'paint' | 'erase'
    this.activeSegment = 3;        // 1=Parênquima, 2=Ventrículos, 3=Lesão/ROI
    this.brushRadius = 6;          // 1..20 voxels
    this.brush3D = true;           // Esfera 3D ou disco 2D planar
    this.thresholdEnabled = false;
    this.thresholdMin = 0.15;
    this.thresholdMax = 0.85;

    // Cursor hover e traço ativo
    this.hoverPos = null;
    this._isPointerDown = false;
    this._activeStroke = null;

    // Callbacks externos
    this.onCrosshairMove = options.onCrosshairMove || null;
    this.onMaskLiveUpdate = options.onMaskLiveUpdate || null;
    this.onStrokeComplete = options.onStrokeComplete || null;

    this.initPointerEvents();
  }

  _getCanvasCoords(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    const S = this.size;
    const col = Math.max(0, Math.min(S - 1, Math.floor(((clientX - rect.left) / rect.width) * S)));
    const row = Math.max(0, Math.min(S - 1, Math.floor(((clientY - rect.top) / rect.height) * S)));
    return { col, row };
  }

  _canvasToVoxel(col, row) {
    const S = this.size;
    const slice = this.currentSlice;
    if (this.orientation === 'axial') {
      return { x: col, y: row, z: slice };
    } else if (this.orientation === 'coronal') {
      return { x: col, y: slice, z: S - 1 - row };
    } else {
      return { x: slice, y: col, z: S - 1 - row };
    }
  }

  initPointerEvents() {
    if (!this.canvas) return;

    this.canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      const delta = Math.sign(e.deltaY);
      const nextSlice = Math.max(0, Math.min(this.size - 1, this.currentSlice + delta));
      this.setSlice(nextSlice);

      // Sincroniza coordenada de crosshair correspondente a este plano
      if (this.onCrosshairMove) {
        const ch = { ...this.crosshair };
        if (this.orientation === 'axial') ch.z = nextSlice;
        else if (this.orientation === 'coronal') ch.y = nextSlice;
        else ch.x = nextSlice;
        this.onCrosshairMove(ch.x, ch.y, ch.z, this.orientation);
      }
    }, { passive: false });

    this.canvas.addEventListener('mousedown', (e) => {
      if (!this.volume || e.button !== 0) return;
      e.preventDefault();
      this._isPointerDown = true;
      const pos = this._getCanvasCoords(e.clientX, e.clientY);
      this.hoverPos = pos;

      if (this.activeTool === 'crosshair' || e.altKey) {
        this._MoveCrosshairAt(pos.col, pos.row);
      } else if (this.activeTool === 'paint' || this.activeTool === 'erase') {
        this._startStroke();
        this._applyBrushAt(pos.col, pos.row);
      }
    });

    this.canvas.addEventListener('mousemove', (e) => {
      if (!this.volume) return;
      const pos = this._getCanvasCoords(e.clientX, e.clientY);
      this.hoverPos = pos;

      if (this._isPointerDown) {
        if (this.activeTool === 'crosshair' || e.altKey) {
          this._MoveCrosshairAt(pos.col, pos.row);
        } else if (this.activeTool === 'paint' || this.activeTool === 'erase') {
          this._applyBrushAt(pos.col, pos.row);
        }
      } else if (this.activeTool === 'paint' || this.activeTool === 'erase') {
        this.render();
      }
    });

    const finishPointer = () => {
      if (!this._isPointerDown) return;
      this._isPointerDown = false;
      this._finishStroke();
    };

    window.addEventListener('mouseup', finishPointer);
    this.canvas.addEventListener('mouseleave', () => {
      this.hoverPos = null;
      if (this._isPointerDown) {
        finishPointer();
      } else {
        this.render();
      }
    });

    this.canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  }

  _MoveCrosshairAt(col, row) {
    const v = this._canvasToVoxel(col, row);
    this.crosshair = v;
    if (this.onCrosshairMove) {
      this.onCrosshairMove(v.x, v.y, v.z, this.orientation);
    } else {
      this.render();
    }
  }

  _getTargetMask() {
    if (this.activeSegment === 1) return this.brainMask;
    if (this.activeSegment === 2) return this.ventricleMask;
    if (this.activeSegment === 3) return this.roiMask;
    const custom = this.customSegments.find(s => s.id === this.activeSegment);
    return custom ? custom.mask : null;
  }

  setCustomSegments(segmentsList) {
    this.customSegments = Array.isArray(segmentsList) ? segmentsList : [];
    this.render();
  }

  _startStroke() {
    this._activeStroke = {
      segment: this.activeSegment,
      changes: new Map(), // idx -> previousVal
    };
  }

  _finishStroke() {
    if (!this._activeStroke) return;
    const stroke = this._activeStroke;
    this._activeStroke = null;
    if (stroke.changes.size === 0) return;

    const count = stroke.changes.size;
    const indices = new Uint32Array(count);
    const prevValues = new Uint8Array(count);
    const newValue = this.activeTool === 'paint' ? 1 : 0;
    let k = 0;
    for (const [idx, prev] of stroke.changes.entries()) {
      indices[k] = idx;
      prevValues[k] = prev;
      k++;
    }

    if (this.onStrokeComplete) {
      this.onStrokeComplete({
        segment: stroke.segment,
        indices,
        prevValues,
        newValue,
      });
    }
  }

  _applyBrushAt(col, row) {
    const mask = this._getTargetMask();
    if (!mask || !this.volume) return;

    const center = this._canvasToVoxel(col, row);
    const S = this.size;
    const S2 = S * S;
    const r = Math.max(1, this.brushRadius);
    const r2 = r * r;
    const targetVal = this.activeTool === 'paint' ? 1 : 0;

    const dxRange = (!this.brush3D && this.orientation === 'sagittal') ? 0 : r;
    const dyRange = (!this.brush3D && this.orientation === 'coronal') ? 0 : r;
    const dzRange = (!this.brush3D && this.orientation === 'axial') ? 0 : r;

    const x0 = Math.max(0, center.x - dxRange);
    const x1 = Math.min(S - 1, center.x + dxRange);
    const y0 = Math.max(0, center.y - dyRange);
    const y1 = Math.min(S - 1, center.y + dyRange);
    const z0 = Math.max(0, center.z - dzRange);
    const z1 = Math.min(S - 1, center.z + dzRange);

    let modifiedAny = false;

    for (let z = z0; z <= z1; z++) {
      const dz = z - center.z;
      const dz2 = dz * dz;
      const zOff = z * S2;
      for (let y = y0; y <= y1; y++) {
        const dy = y - center.y;
        const dyz2 = dz2 + dy * dy;
        if (dyz2 > r2) continue;
        const rowOff = zOff + y * S;
        for (let x = x0; x <= x1; x++) {
          const dx = x - center.x;
          if (dx * dx + dyz2 > r2) continue;

          const idx = rowOff + x;
          if (this.thresholdEnabled && this.activeTool === 'paint') {
            let val = this.volume[idx];
            if (val > 1.0) val /= 255.0;
            if (val < this.thresholdMin || val > this.thresholdMax) continue;
          }

          const prev = mask[idx];
          if (prev !== targetVal) {
            if (this._activeStroke && !this._activeStroke.changes.has(idx)) {
              this._activeStroke.changes.set(idx, prev);
            }
            mask[idx] = targetVal;
            modifiedAny = true;
          }
        }
      }
    }

    if (modifiedAny && this.onMaskLiveUpdate) {
      this.onMaskLiveUpdate(this.activeSegment);
    }
  }

  setVolumeData(volume, brainMask = null, ventricleMask = null, roiMask = null) {
    this.volume = volume;
    this.brainMask = brainMask;
    this.ventricleMask = ventricleMask;
    this.roiMask = roiMask;
    this.render();
  }

  setSlice(index) {
    this.currentSlice = Math.max(0, Math.min(this.size - 1, Math.round(index)));
    this.render();
  }

  setCrosshair(x, y, z) {
    this.crosshair = {
      x: Math.max(0, Math.min(this.size - 1, Math.round(x))),
      y: Math.max(0, Math.min(this.size - 1, Math.round(y))),
      z: Math.max(0, Math.min(this.size - 1, Math.round(z))),
    };
    if (this.orientation === 'axial') this.currentSlice = this.crosshair.z;
    else if (this.orientation === 'coronal') this.currentSlice = this.crosshair.y;
    else this.currentSlice = this.crosshair.x;
    this.render();
  }

  setToolConfig({ tool, segment, brushRadius, brush3D, thresholdEnabled, thresholdMin, thresholdMax, showCrosshair }) {
    if (tool !== undefined) {
      this.activeTool = tool;
      if (this.canvas) {
        this.canvas.style.cursor = tool === 'crosshair' ? 'crosshair' : 'none';
      }
    }
    if (segment !== undefined) this.activeSegment = segment;
    if (brushRadius !== undefined) this.brushRadius = brushRadius;
    if (brush3D !== undefined) this.brush3D = brush3D;
    if (thresholdEnabled !== undefined) this.thresholdEnabled = thresholdEnabled;
    if (thresholdMin !== undefined) this.thresholdMin = thresholdMin;
    if (thresholdMax !== undefined) this.thresholdMax = thresholdMax;
    if (showCrosshair !== undefined) this.showCrosshair = showCrosshair;
    this.render();
  }

  setOpacity(val) {
    this.opacity = Math.max(0, Math.min(1, val));
    this.render();
  }

  setToggles(showBrain, showVentricles, showRoi = true) {
    this.showBrain = showBrain;
    this.showVentricles = showVentricles;
    this.showRoi = showRoi;
    this.render();
  }

  setOrientation(orientation) {
    this.orientation = orientation;
    this.render();
  }

  render() {
    if (!this.canvas || !this.ctx || !this.volume) return;

    const S = this.size;
    const imgData = this.ctx.createImageData(S, S);
    const data = imgData.data;
    const slice = this.currentSlice;

    for (let row = 0; row < S; row++) {
      for (let col = 0; col < S; col++) {
        let x, y, z;

        if (this.orientation === 'axial') {
          x = col;
          y = row;
          z = slice;
        } else if (this.orientation === 'coronal') {
          x = col;
          y = slice;
          z = S - 1 - row;
        } else {
          x = slice;
          y = col;
          z = S - 1 - row;
        }

        const voxelIdx = z * S * S + y * S + x;
        const pixelIdx = (row * S + col) * 4;

        let rawVal = this.volume[voxelIdx];
        if (rawVal === undefined) rawVal = 0;
        if (rawVal > 1.0) rawVal /= 255.0;

        let displayVal = Math.max(0, Math.min(1, (rawVal - (this.windowLevel - this.windowWidth / 2)) / this.windowWidth));
        const gray = Math.round(displayVal * 255);

        let r = gray;
        let g = gray;
        let b = gray;

        const isRoi = this.roiMask && this.roiMask[voxelIdx] > 0;
        const isVentricle = this.ventricleMask && this.ventricleMask[voxelIdx] > 0.3;
        const isBrain = this.brainMask && this.brainMask[voxelIdx] > 0.3;

        if (this.showBrain && isBrain) {
          const alphaBrain = this.opacity * 0.45;
          r = Math.round(r * (1 - alphaBrain) + 14 * alphaBrain);
          g = Math.round(g * (1 - alphaBrain) + 165 * alphaBrain);
          b = Math.round(b * (1 - alphaBrain) + 233 * alphaBrain);
        }

        if (this.showVentricles && isVentricle) {
          r = Math.round(r * (1 - this.opacity) + 244 * this.opacity);
          g = Math.round(g * (1 - this.opacity) + 63 * this.opacity);
          b = Math.round(b * (1 - this.opacity) + 94 * this.opacity);
        }

        if (this.showRoi && isRoi) {
          const alphaRoi = Math.max(0.55, this.opacity);
          r = Math.round(r * (1 - alphaRoi) + 16 * alphaRoi);
          g = Math.round(g * (1 - alphaRoi) + 215 * alphaRoi);
          b = Math.round(b * (1 - alphaRoi) + 135 * alphaRoi);
        }

        if (this.customSegments.length > 0) {
          const alphaCustom = Math.max(0.55, this.opacity);
          const invCustom = 1 - alphaCustom;
          for (let sIdx = 0; sIdx < this.customSegments.length; sIdx++) {
            const seg = this.customSegments[sIdx];
            if (seg.visible && seg.mask && seg.mask[voxelIdx] > 0) {
              r = Math.round(r * invCustom + seg.rgb[0] * alphaCustom);
              g = Math.round(g * invCustom + seg.rgb[1] * alphaCustom);
              b = Math.round(b * invCustom + seg.rgb[2] * alphaCustom);
            }
          }
        }

        data[pixelIdx] = r;
        data[pixelIdx + 1] = g;
        data[pixelIdx + 2] = b;
        data[pixelIdx + 3] = 255;
      }
    }

    this.ctx.putImageData(imgData, 0, 0);

    // Camada de Overlay: Crosshairs, Cursor do Pincel e Marcadores Anatômicos
    this.ctx.save();

    // 1. Crosshairs Sincronizados (cores padrão 3D Slicer)
    if (this.showCrosshair) {
      let cx, cy, hColor, vColor;
      if (this.orientation === 'axial') {
        cx = this.crosshair.x;
        cy = this.crosshair.y;
        vColor = 'rgba(234, 179, 8, 0.72)';  // Sagital X (Amarelo)
        hColor = 'rgba(34, 197, 94, 0.72)';  // Coronal Y (Verde)
      } else if (this.orientation === 'coronal') {
        cx = this.crosshair.x;
        cy = S - 1 - this.crosshair.z;
        vColor = 'rgba(234, 179, 8, 0.72)';  // Sagital X (Amarelo)
        hColor = 'rgba(239, 68, 68, 0.72)';  // Axial Z (Vermelho)
      } else {
        cx = this.crosshair.y;
        cy = S - 1 - this.crosshair.z;
        vColor = 'rgba(34, 197, 94, 0.72)';  // Coronal Y (Verde)
        hColor = 'rgba(239, 68, 68, 0.72)';  // Axial Z (Vermelho)
      }

      this.ctx.setLineDash([4, 4]);
      this.ctx.lineWidth = 1;

      this.ctx.strokeStyle = vColor;
      this.ctx.beginPath();
      this.ctx.moveTo(cx + 0.5, 0);
      this.ctx.lineTo(cx + 0.5, S);
      this.ctx.stroke();

      this.ctx.strokeStyle = hColor;
      this.ctx.beginPath();
      this.ctx.moveTo(0, cy + 0.5);
      this.ctx.lineTo(S, cy + 0.5);
      this.ctx.stroke();
      this.ctx.setLineDash([]);
    }

    // 2. Preview circular do pincel quando hover em modo Paint / Erase
    if (this.hoverPos && (this.activeTool === 'paint' || this.activeTool === 'erase')) {
      let segColor = '#f87171';
      if (this.activeTool !== 'erase') {
        if (this.activeSegment === 1) segColor = '#38bdf8';
        else if (this.activeSegment === 2) segColor = '#f43f5e';
        else if (this.activeSegment === 3) segColor = '#10d787';
        else {
          const customSeg = this.customSegments.find(s => s.id === this.activeSegment);
          segColor = customSeg ? customSeg.colorHex : '#facc15';
        }
      }
      this.ctx.strokeStyle = segColor;
      this.ctx.lineWidth = 1.5;
      if (this.activeTool === 'erase') {
        this.ctx.setLineDash([3, 2]);
      }
      this.ctx.beginPath();
      this.ctx.arc(this.hoverPos.col + 0.5, this.hoverPos.row + 0.5, this.brushRadius, 0, Math.PI * 2);
      this.ctx.stroke();
      this.ctx.setLineDash([]);
    }

    // 3. Badge do corte (Canto inferior esquerdo para não colidir com view-label)
    this.ctx.fillStyle = 'rgba(15, 23, 42, 0.85)';
    this.ctx.fillRect(6, S - 24, 86, 18);
    this.ctx.fillStyle = '#38bdf8';
    this.ctx.font = 'bold 10px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
    this.ctx.textAlign = 'left';
    this.ctx.fillText(`Corte ${slice + 1}/${S}`, 11, S - 11);

    // 4. Marcadores Anatômicos Oficiais (R/L/A/P/S/I)
    this.ctx.fillStyle = 'rgba(255, 255, 255, 0.72)';
    this.ctx.font = 'bold 11px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';

    if (this.orientation === 'axial') {
      this.ctx.textAlign = 'center';
      this.ctx.fillText('A', S / 2, 16);
      this.ctx.fillText('P', S / 2, S - 7);
      this.ctx.textAlign = 'left';
      this.ctx.fillText('D', 7, S / 2);
      this.ctx.textAlign = 'right';
      this.ctx.fillText('E', S - 7, S / 2);
    } else if (this.orientation === 'coronal') {
      this.ctx.textAlign = 'center';
      this.ctx.fillText('S', S / 2, 16);
      this.ctx.fillText('I', S / 2, S - 7);
      this.ctx.textAlign = 'left';
      this.ctx.fillText('D', 7, S / 2);
      this.ctx.textAlign = 'right';
      this.ctx.fillText('E', S - 7, S / 2);
    } else {
      this.ctx.textAlign = 'center';
      this.ctx.fillText('S', S / 2, 16);
      this.ctx.fillText('I', S / 2, S - 7);
      this.ctx.textAlign = 'left';
      this.ctx.fillText('A', 7, S / 2);
      this.ctx.textAlign = 'right';
      this.ctx.fillText('P', S - 7, S / 2);
    }

    this.ctx.restore();
  }
}

if (typeof window !== 'undefined') window.SliceViewer = SliceViewer;
if (typeof module !== 'undefined' && module.exports) module.exports = SliceViewer;
