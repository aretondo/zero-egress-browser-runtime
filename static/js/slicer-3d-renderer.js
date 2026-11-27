/**
 * Slicer3DRenderer (Nível 2 — Malha 3D Suavizada WebGL / SurfaceNets + Taubin)
 * Substituto web de alta fidelidade para o 4º Quadrante do 3D Slicer.
 *
 * Recursos:
 * - Extração de superfícies poligonais fechadas via MarchingCubes3D (SurfaceNets + Taubin λ/μ)
 * - Shading Phong Blinn-Specular + Rim Light + Casca Cortical Fresnel translúcida (back-then-front)
 * - Box anatômico sutil + Cursor Crosshair 3D sincronizado com Axial (Z), Coronal (Y) e Sagital (X)
 * - Gizmo SVG 3D de orientação anatômica (E / P / S) + Presets rápidos de câmera
 * - Órbita (botão esquerdo), Pan (botão direito ou Shift+arraste), Zoom (scroll) e Reset (duplo clique)
 * - 100% Client-Side, zero dependências externas
 */

class Slicer3DRenderer {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    if (!this.canvas) {
      console.warn(`[Slicer3DRenderer] Canvas '${canvasId}' não encontrado.`);
      return;
    }

    this.size = 256;

    // Câmera orbital + pan
    this.yaw = -0.55;
    this.pitch = 0.32;
    this.zoom = 1.05;
    this.panX = 0.0;
    this.panY = 0.0;

    // Visibilidade e opacidade
    this.showBrain = true;
    this.showVentricles = true;
    this.showRoi = true;
    this.opacity = 0.65;
    this.showCrosshair = true;

    // Crosshair sincronizado (voxel 0..255)
    this.crosshair = { x: 128, y: 128, z: 128 };

    // Auto-rotação
    this.autoRotate = false;
    this._rafId = null;
    this._pendingRender = false;

    // Buffers GPU por segmento
    this.brainGpu = null;
    this.ventrGpu = null;
    this.roiGpu = null;
    this.extraSegments = []; // [{ id, rgb: [r,g,b], visible, gpu }]
    this._emptyState = true;

    // Estatísticas da cena (opcional para telemetria)
    this.meshStats = { brainTris: 0, ventrTris: 0, roiTris: 0 };

    // Inicializa WebGL (preferência WebGL2 para indices Uint32 nativos, fallback WebGL1)
    this.gl = null;
    this.isWebGL2 = false;
    this.hasUint32Idx = false;
    this._initWebGL();

    // Cria UI overlay sutil (Gizmo EPS + texto de estado vazio + presets compactos)
    this._initOverlayHud();
    this._initMouseEvents();
    this._initResizeObserver();

    this._syncCanvasResolution();
    this.render();
  }

  _initWebGL() {
    const opts = { antialias: true, alpha: false, preserveDrawingBuffer: true, powerPreference: 'high-performance' };
    let gl = this.canvas.getContext('webgl2', opts);
    if (gl) {
      this.isWebGL2 = true;
      this.hasUint32Idx = true;
    } else {
      gl = this.canvas.getContext('webgl', opts) || this.canvas.getContext('experimental-webgl', opts);
      if (gl) {
        this.hasUint32Idx = Boolean(gl.getExtension('OES_element_index_uint'));
      }
    }

    if (!gl) {
      console.error('[Slicer3DRenderer] WebGL indisponível neste navegador.');
      return;
    }
    this.gl = gl;

    // 1. Shader de Gradiente de Fundo (estilo 3D Slicer viewport)
    const bgVert = `
      attribute vec2 a_pos;
      varying vec2 v_uv;
      void main() {
        v_uv = a_pos * 0.5 + 0.5;
        gl_Position = vec4(a_pos, 0.9999, 1.0);
      }
    `;
    const bgFrag = `
      precision mediump float;
      varying vec2 v_uv;
      void main() {
        vec3 bottom = vec3(0.024, 0.035, 0.075);
        vec3 top    = vec3(0.102, 0.145, 0.255);
        float d = length(v_uv - vec2(0.5, 0.52));
        vec3 col = mix(bottom, top, smoothstep(0.05, 0.95, v_uv.y));
        col *= 1.0 - 0.22 * smoothstep(0.35, 0.95, d);
        gl_FragColor = vec4(col, 1.0);
      }
    `;
    this.bgProgram = this._createProgram(bgVert, bgFrag);
    this.bgPosLoc = gl.getAttribLocation(this.bgProgram, 'a_pos');
    this.bgBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bgBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);

    // 2. Shader de Superfície Anatômica (Blinn-Phong + Rim Light + Fresnel cortical shell)
    const meshVert = `
      attribute vec3 a_pos;
      attribute vec3 a_normal;
      uniform mat4 u_mvp;
      uniform mat4 u_mv;
      uniform mat3 u_normalMat;
      varying vec3 v_normal;
      varying vec3 v_viewPos;
      void main() {
        vec4 vp = u_mv * vec4(a_pos, 1.0);
        v_viewPos = vp.xyz;
        v_normal = normalize(u_normalMat * a_normal);
        gl_Position = u_mvp * vec4(a_pos, 1.0);
      }
    `;
    const meshFrag = `
      precision highp float;
      varying vec3 v_normal;
      varying vec3 v_viewPos;
      uniform vec3 u_color;
      uniform float u_alpha;
      uniform float u_isShell;
      uniform float u_specPower;
      uniform float u_specStrength;

      void main() {
        vec3 N = normalize(v_normal);
        if (!gl_FrontFacing) N = -N;
        vec3 V = normalize(-v_viewPos);

        // Iluminação tri-ponto estilo VTK / 3D Slicer
        vec3 L1 = normalize(vec3(-0.38, 0.58, 0.72));
        vec3 L2 = normalize(vec3(0.55, -0.35, 0.35));

        float diff1 = max(dot(N, L1), 0.0);
        float diff2 = max(dot(N, L2), 0.0);

        vec3 H1 = normalize(L1 + V);
        float spec = pow(max(dot(N, H1), 0.0), u_specPower) * u_specStrength;

        // Luz ambiente hemisférica suave
        float hemi = N.y * 0.5 + 0.5;
        vec3 ambient = mix(vec3(0.18, 0.21, 0.27), vec3(0.34, 0.38, 0.46), hemi);

        float ndv = clamp(abs(dot(N, V)), 0.0, 1.0);
        float rim = pow(1.0 - ndv, 2.2);

        vec3 lit = u_color * (ambient + 0.74 * diff1 + 0.22 * diff2)
                 + vec3(1.0, 0.99, 0.96) * spec
                 + u_color * (rim * (u_isShell > 0.5 ? 0.55 : 0.22));

        float finalAlpha = u_alpha;
        if (u_isShell > 0.5 && u_alpha < 0.92) {
          // Casca cortical estilo Raio-X Fresnel: centro transparente para enxergar ventrículos e lesão
          float fresnelAlpha = pow(1.0 - ndv, 1.45);
          finalAlpha = clamp(u_alpha * (0.20 + 0.95 * fresnelAlpha), 0.04, 0.92);
        }

        gl_FragColor = vec4(clamp(lit, 0.0, 1.0), finalAlpha);
      }
    `;
    this.meshProgram = this._createProgram(meshVert, meshFrag);
    this.meshLocs = {
      a_pos: gl.getAttribLocation(this.meshProgram, 'a_pos'),
      a_normal: gl.getAttribLocation(this.meshProgram, 'a_normal'),
      u_mvp: gl.getUniformLocation(this.meshProgram, 'u_mvp'),
      u_mv: gl.getUniformLocation(this.meshProgram, 'u_mv'),
      u_normalMat: gl.getUniformLocation(this.meshProgram, 'u_normalMat'),
      u_color: gl.getUniformLocation(this.meshProgram, 'u_color'),
      u_alpha: gl.getUniformLocation(this.meshProgram, 'u_alpha'),
      u_isShell: gl.getUniformLocation(this.meshProgram, 'u_isShell'),
      u_specPower: gl.getUniformLocation(this.meshProgram, 'u_specPower'),
      u_specStrength: gl.getUniformLocation(this.meshProgram, 'u_specStrength')
    };

    // 3. Shader de Linhas 3D (Bounding Box sutil + Crosshair sincronizado)
    const lineVert = `
      attribute vec3 a_pos;
      attribute vec3 a_col;
      uniform mat4 u_mvp;
      varying vec3 v_col;
      void main() {
        v_col = a_col;
        gl_Position = u_mvp * vec4(a_pos, 1.0);
      }
    `;
    const lineFrag = `
      precision mediump float;
      varying vec3 v_col;
      uniform float u_alpha;
      void main() {
        gl_FragColor = vec4(v_col, u_alpha);
      }
    `;
    this.lineProgram = this._createProgram(lineVert, lineFrag);
    this.lineLocs = {
      a_pos: gl.getAttribLocation(this.lineProgram, 'a_pos'),
      a_col: gl.getAttribLocation(this.lineProgram, 'a_col'),
      u_mvp: gl.getUniformLocation(this.lineProgram, 'u_mvp'),
      u_alpha: gl.getUniformLocation(this.lineProgram, 'u_alpha')
    };

    // Geometria fixa da caixa delimitadora (-128..128)
    this.boxBuf = gl.createBuffer();
    const B = 128;
    const bc = [0.22, 0.32, 0.48];
    const edges = [
      [-B,-B,-B, B,-B,-B], [B,-B,-B, B,B,-B], [B,B,-B, -B,B,-B], [-B,B,-B, -B,-B,-B],
      [-B,-B, B, B,-B, B], [B,-B, B, B,B, B], [B,B, B, -B,B, B], [-B,B, B, -B,-B, B],
      [-B,-B,-B,-B,-B, B], [B,-B,-B, B,-B, B], [B,B,-B, B,B, B], [-B,B,-B,-B,B, B]
    ];
    const boxVerts = [];
    for (const [x0, y0, z0, x1, y1, z1] of edges) {
      boxVerts.push(x0, y0, z0, bc[0], bc[1], bc[2], x1, y1, z1, bc[0], bc[1], bc[2]);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, this.boxBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(boxVerts), gl.STATIC_DRAW);
    this.boxVertCount = 24;

    // Buffer dinâmico para Crosshair 3D sincronizado (3 eixos = 6 vértices)
    this.crosshairBuf = gl.createBuffer();
  }

  _compileShader(type, src) {
    const gl = this.gl;
    const shader = gl.createShader(type);
    gl.shaderSource(shader, src);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const err = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw new Error(`Shader compile error: ${err}`);
    }
    return shader;
  }

  _createProgram(vsSrc, fsSrc) {
    const gl = this.gl;
    const vs = this._compileShader(gl.VERTEX_SHADER, vsSrc);
    const fs = this._compileShader(gl.FRAGMENT_SHADER, fsSrc);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const err = gl.getProgramInfoLog(prog);
      throw new Error(`Program link error: ${err}`);
    }
    return prog;
  }

  _initOverlayHud() {
    const pane = this.canvas.parentElement;
    if (!pane) return;

    // Mensagem central quando não há exame segmentado
    const emptyEl = document.createElement('div');
    emptyEl.className = 'slicer-3d-empty-state';
    emptyEl.innerHTML = '<span>Aguardando reconstrução 3D WebGL...</span>';
    Object.assign(emptyEl.style, {
      position: 'absolute',
      inset: '0',
      display: 'flex',
      alignItems: 'center',
      justifyContent: 'center',
      pointerEvents: 'none',
      color: '#64748b',
      fontSize: '0.78rem',
      fontWeight: '500',
      zIndex: '2'
    });
    pane.appendChild(emptyEl);
    this._emptyEl = emptyEl;

    // Presets compactos de visualização anatômica
    const presetBar = document.createElement('div');
    presetBar.className = 'slicer-3d-presets';
    Object.assign(presetBar.style, {
      position: 'absolute',
      top: '32px',
      left: '6px',
      display: 'flex',
      gap: '3px',
      zIndex: '5'
    });

    const presets = [
      { id: 'ISO', label: '3D', title: 'Visão isométrica padrão (ou duplo clique)' },
      { id: 'A', label: 'A', title: 'Vista Anterior' },
      { id: 'S', label: 'S', title: 'Vista Superior' },
      { id: 'E', label: 'E', title: 'Vista Lateral Esquerda (Sagital)' }
    ];
    presets.forEach(p => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'tool-btn';
      btn.textContent = p.label;
      btn.title = p.title;
      Object.assign(btn.style, {
        padding: '1px 6px',
        fontSize: '0.62rem',
        lineHeight: '1.3',
        opacity: '0.86'
      });
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        this.setViewPreset(p.id);
      });
      presetBar.appendChild(btn);
    });
    pane.appendChild(presetBar);

    // Gizmo SVG de eixos anatômicos (E / P / S)
    const svgNS = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(svgNS, 'svg');
    svg.setAttribute('viewBox', '0 0 64 64');
    Object.assign(svg.style, {
      position: 'absolute',
      top: '32px',
      right: '8px',
      width: '52px',
      height: '52px',
      pointerEvents: 'none',
      zIndex: '4'
    });

    this._gizmoAxes = [
      { vec: [1, 0, 0], color: '#eab308', label: 'E' },
      { vec: [0, 1, 0], color: '#22c55e', label: 'P' },
      { vec: [0, 0, 1], color: '#ef4444', label: 'S' }
    ].map(def => {
      const line = document.createElementNS(svgNS, 'line');
      line.setAttribute('x1', '32');
      line.setAttribute('y1', '32');
      line.setAttribute('stroke', def.color);
      line.setAttribute('stroke-width', '2');
      line.setAttribute('stroke-linecap', 'round');

      const text = document.createElementNS(svgNS, 'text');
      text.setAttribute('fill', def.color);
      text.setAttribute('font-size', '10');
      text.setAttribute('font-weight', '700');
      text.setAttribute('font-family', 'sans-serif');
      text.setAttribute('text-anchor', 'middle');
      text.setAttribute('dominant-baseline', 'central');
      text.textContent = def.label;

      svg.appendChild(line);
      svg.appendChild(text);
      return { ...def, line, text };
    });
    pane.appendChild(svg);
  }

  _initResizeObserver() {
    if (typeof ResizeObserver !== 'undefined') {
      this._ro = new ResizeObserver(() => {
        this._syncCanvasResolution();
        this.render();
      });
      this._ro.observe(this.canvas);
    } else {
      window.addEventListener('resize', () => {
        this._syncCanvasResolution();
        this.render();
      });
    }
  }

  _syncCanvasResolution() {
    if (!this.canvas) return;
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = rect.width > 20 ? Math.round(rect.width * dpr) : 768;
    const targetH = rect.height > 20 ? Math.round(rect.height * dpr) : 768;
    if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
      this.canvas.width = targetW;
      this.canvas.height = targetH;
    }
  }

  _initMouseEvents() {
    if (!this.canvas) return;
    let mode = null; // 'rotate' | 'pan'
    let lastX = 0;
    let lastY = 0;

    this.canvas.addEventListener('mousedown', (e) => {
      if (e.button === 0 && !e.shiftKey) {
        mode = 'rotate';
      } else if (e.button === 2 || e.button === 1 || (e.button === 0 && e.shiftKey)) {
        mode = 'pan';
      } else {
        return;
      }
      lastX = e.clientX;
      lastY = e.clientY;
      this.canvas.style.cursor = mode === 'pan' ? 'move' : 'grabbing';
      e.preventDefault();
    });

    window.addEventListener('mousemove', (e) => {
      if (!mode) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;

      if (mode === 'rotate') {
        this.yaw += dx * 0.011;
        this.pitch = Math.max(-1.52, Math.min(1.52, this.pitch + dy * 0.011));
      } else {
        const panScale = 0.55 / Math.max(0.4, this.zoom);
        this.panX += dx * panScale;
        this.panY -= dy * panScale;
      }
      this._scheduleRender();
    });

    window.addEventListener('mouseup', () => {
      if (mode) {
        mode = null;
        this.canvas.style.cursor = 'grab';
      }
    });

    this.canvas.addEventListener('wheel', (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.10 : 0.91;
      this.zoom = Math.max(0.45, Math.min(4.2, this.zoom * factor));
      this._scheduleRender();
    }, { passive: false });

    this.canvas.addEventListener('dblclick', () => {
      this.setViewPreset('ISO');
    });

    this.canvas.addEventListener('contextmenu', (e) => e.preventDefault());
    this.canvas.style.cursor = 'grab';
  }

  _scheduleRender() {
    if (this._pendingRender) return;
    this._pendingRender = true;
    requestAnimationFrame(() => {
      this._pendingRender = false;
      this.render();
    });
  }

  setViewPreset(preset) {
    this.panX = 0;
    this.panY = 0;
    if (preset === 'A') {
      this.yaw = 0.0;
      this.pitch = 0.0;
      this.zoom = 1.05;
    } else if (preset === 'S') {
      this.yaw = 0.0;
      this.pitch = 1.50;
      this.zoom = 1.05;
    } else if (preset === 'E') {
      this.yaw = -Math.PI * 0.5;
      this.pitch = 0.0;
      this.zoom = 1.05;
    } else {
      this.yaw = -0.55;
      this.pitch = 0.32;
      this.zoom = 1.05;
    }
    this.render();
  }

  setAutoRotate(enabled) {
    this.autoRotate = Boolean(enabled);
    if (this.autoRotate) {
      const tick = () => {
        if (!this.autoRotate) return;
        this.yaw += 0.014;
        this.render();
        this._rafId = requestAnimationFrame(tick);
      };
      if (this._rafId) cancelAnimationFrame(this._rafId);
      this._rafId = requestAnimationFrame(tick);
    } else if (this._rafId) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
  }

  setToggles(showBrain, showVentricles, showRoi = true, customSegments = null) {
    this.showBrain = showBrain;
    this.showVentricles = showVentricles;
    this.showRoi = showRoi;
    if (Array.isArray(customSegments)) {
      const visById = new Map(customSegments.map(s => [s.id, s.visible !== false]));
      this.extraSegments.forEach(entry => {
        if (visById.has(entry.id)) entry.visible = visById.get(entry.id);
      });
    }
    this.render();
  }

  setOpacity(val) {
    this.opacity = Math.max(0, Math.min(1, val));
    this.render();
  }

  setCrosshair(x, y, z) {
    this.crosshair = { x, y, z };
    this._scheduleRender();
  }

  _disposeGpuMesh(gpu) {
    if (!gpu || !this.gl) return;
    const gl = this.gl;
    if (gpu.posBuf) gl.deleteBuffer(gpu.posBuf);
    if (gpu.normBuf) gl.deleteBuffer(gpu.normBuf);
    if (gpu.idxBuf) gl.deleteBuffer(gpu.idxBuf);
  }

  _uploadMeshToGpu(mesh) {
    if (!this.gl || !mesh || mesh.triCount === 0) return null;
    const gl = this.gl;

    let positions = mesh.positions;
    let normals = mesh.normals;
    let indices = mesh.indices;
    let indexType = gl.UNSIGNED_INT;
    let drawCount = mesh.indices.length;

    // Fallback seguro caso navegador WebGL1 não suporte OES_element_index_uint e haja >65k vértices
    if (!this.hasUint32Idx && mesh.vertexCount > 65535) {
      const expandedPos = new Float32Array(drawCount * 3);
      const expandedNorm = new Float32Array(drawCount * 3);
      for (let i = 0; i < drawCount; i++) {
        const vi = indices[i] * 3;
        const di = i * 3;
        expandedPos[di] = positions[vi];
        expandedPos[di + 1] = positions[vi + 1];
        expandedPos[di + 2] = positions[vi + 2];
        expandedNorm[di] = normals[vi];
        expandedNorm[di + 1] = normals[vi + 1];
        expandedNorm[di + 2] = normals[vi + 2];
      }
      positions = expandedPos;
      normals = expandedNorm;
      indices = null;
    } else if (!this.hasUint32Idx) {
      indices = new Uint16Array(indices);
      indexType = gl.UNSIGNED_SHORT;
    }

    const posBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, positions, gl.STATIC_DRAW);

    const normBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, normBuf);
    gl.bufferData(gl.ARRAY_BUFFER, normals, gl.STATIC_DRAW);

    let idxBuf = null;
    if (indices) {
      idxBuf = gl.createBuffer();
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    }

    return {
      posBuf,
      normBuf,
      idxBuf,
      indexType,
      drawCount,
      triCount: mesh.triCount
    };
  }

  _buildSegmentGpu(mask, options) {
    if (!mask || typeof MarchingCubes3D === 'undefined') return null;
    const mesh = MarchingCubes3D.extractSurfaceMesh(mask, options);
    return this._uploadMeshToGpu(mesh);
  }

  /**
   * Reconstrói malhas 3D suaves para parênquima, ventrículos e ROI.
   */
  updateMasks(brainMask, ventricleMask, roiMask) {
    if (!this.canvas || !this.gl) return;
    this._disposeGpuMesh(this.brainGpu);
    this._disposeGpuMesh(this.ventrGpu);
    this._disposeGpuMesh(this.roiGpu);

    // Parênquima usa step=2 + Taubin 6 pares para casca orgânica ultra-suave em ~80ms
    this.brainGpu = this._buildSegmentGpu(brainMask, { size: this.size, step: 2, smoothPairs: 6 });
    // Ventrículos usam resolução cheia (step=1) + Taubin 6 pares para cornos nítidos e lisos
    this.ventrGpu = this._buildSegmentGpu(ventricleMask, { size: this.size, step: 1, smoothPairs: 6 });
    // ROI usa resolução cheia (step=1) + Taubin 4 pares para preservar micro-lesões
    this.roiGpu = this._buildSegmentGpu(roiMask, { size: this.size, step: 1, smoothPairs: 4 });

    this.meshStats.brainTris = this.brainGpu ? this.brainGpu.triCount : 0;
    this.meshStats.ventrTris = this.ventrGpu ? this.ventrGpu.triCount : 0;
    this.meshStats.roiTris = this.roiGpu ? this.roiGpu.triCount : 0;
    this._refreshEmptyFlag();
    this.render();
  }

  /**
   * Atualiza apenas a malha da ROI (super rápido após pinceladas).
   */
  updateRoiOnly(roiMask) {
    if (!this.canvas || !this.gl) return;
    this._disposeGpuMesh(this.roiGpu);
    this.roiGpu = this._buildSegmentGpu(roiMask, { size: this.size, step: 1, smoothPairs: 4 });
    this.meshStats.roiTris = this.roiGpu ? this.roiGpu.triCount : 0;
    this._refreshEmptyFlag();
    this.render();
  }

  /**
   * Atualiza todas as malhas de segmentos customizados (id >= 4).
   */
  updateExtraSegments(customSegments = []) {
    if (!this.canvas || !this.gl) return;
    this.extraSegments.forEach(s => this._disposeGpuMesh(s.gpu));
    this.extraSegments = (customSegments || []).map(seg => ({
      id: seg.id,
      rgb: seg.rgb || [250, 204, 21],
      visible: seg.visible !== false,
      gpu: seg.mask ? this._buildSegmentGpu(seg.mask, { size: this.size, step: 1, smoothPairs: 4 }) : null
    }));
    this._refreshEmptyFlag();
    this.render();
  }

  /**
   * Atualiza apenas a malha de um segmento customizado específico.
   */
  updateExtraSegmentOnly(seg) {
    if (!this.canvas || !this.gl || !seg) return;
    const idx = this.extraSegments.findIndex(s => s.id === seg.id);
    if (idx >= 0) this._disposeGpuMesh(this.extraSegments[idx].gpu);

    const entry = {
      id: seg.id,
      rgb: seg.rgb || [250, 204, 21],
      visible: seg.visible !== false,
      gpu: seg.mask ? this._buildSegmentGpu(seg.mask, { size: this.size, step: 1, smoothPairs: 4 }) : null
    };
    if (idx >= 0) this.extraSegments[idx] = entry;
    else this.extraSegments.push(entry);
    this._refreshEmptyFlag();
    this.render();
  }

  _refreshEmptyFlag() {
    const hasExtra = this.extraSegments.some(s => s.gpu !== null);
    this._emptyState = !(this.brainGpu || this.ventrGpu || this.roiGpu || hasExtra);
    if (this._emptyEl) {
      this._emptyEl.style.display = this._emptyState ? 'flex' : 'none';
    }
  }

  /**
   * Constrói matrizes ModelView (4x4), Projection (4x4), MVP (4x4) e Normal (3x3) column-major.
   * Transformação anatômica:
   *   1) Yaw ao redor de Z anatômico (Superior)
   *   2) Base rotateX(-90°): X=+E (direita), Y=+S (cima), Z=-Y_anat (Anterior p/ câmera) -> det = +1
   *   3) Pitch ao redor de X_cam + translação (panX, panY, -camDist)
   */
  _buildMatrices(W, H) {
    const cosY = Math.cos(this.yaw);
    const sinY = Math.sin(this.yaw);
    const cosP = Math.cos(this.pitch);
    const sinP = Math.sin(this.pitch);

    // Linhas da matriz de rotação 3x3 combinada R = Rx(pitch) * Rbase(-90°) * Rz(yaw)
    const r00 = cosY;
    const r01 = -sinY;
    const r02 = 0;

    const r10 = sinP * sinY;
    const r11 = sinP * cosY;
    const r12 = cosP;

    const r20 = -cosP * sinY;
    const r21 = -cosP * cosY;
    const r22 = sinP;

    const camDist = 420.0;

    // Column-major 4x4 ModelView
    const mv = new Float32Array([
      r00, r10, r20, 0,
      r01, r11, r21, 0,
      r02, r12, r22, 0,
      this.panX, this.panY, -camDist, 1
    ]);

    // Normal matrix (rotação pura ortonormal -> igual ao bloco 3x3 de MV)
    const normalMat = new Float32Array([
      r00, r10, r20,
      r01, r11, r21,
      r02, r12, r22
    ]);

    // Projeção perspectiva suave (FOV efetivo ajustado pelo zoom para escala clínica natural)
    const aspect = W / Math.max(1, H);
    const f = (1.65 * this.zoom);
    const near = 80.0;
    const far = 950.0;
    const nf = 1.0 / (near - far);

    const p00 = f / aspect;
    const p11 = f;
    const p22 = (far + near) * nf;
    const p32 = (2.0 * far * near) * nf;

    const proj = new Float32Array([
      p00, 0, 0, 0,
      0, p11, 0, 0,
      0, 0, p22, -1,
      0, 0, p32, 0
    ]);

    // mvp = proj * mv
    const mvp = new Float32Array(16);
    for (let col = 0; col < 4; col++) {
      const c0 = mv[col * 4];
      const c1 = mv[col * 4 + 1];
      const c2 = mv[col * 4 + 2];
      const c3 = mv[col * 4 + 3];
      for (let row = 0; row < 4; row++) {
        mvp[col * 4 + row] =
          proj[row] * c0 +
          proj[4 + row] * c1 +
          proj[8 + row] * c2 +
          proj[12 + row] * c3;
      }
    }

    return { mv, mvp, normalMat, r00, r01, r02, r10, r11, r12 };
  }

  _drawMesh(gpu, rgb, alpha, isShell, mats, cullMode = null) {
    if (!gpu) return;
    const gl = this.gl;
    const locs = this.meshLocs;

    if (cullMode !== null) {
      gl.enable(gl.CULL_FACE);
      gl.cullFace(cullMode);
    } else {
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.BACK);
    }

    gl.bindBuffer(gl.ARRAY_BUFFER, gpu.posBuf);
    gl.enableVertexAttribArray(locs.a_pos);
    gl.vertexAttribPointer(locs.a_pos, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, gpu.normBuf);
    gl.enableVertexAttribArray(locs.a_normal);
    gl.vertexAttribPointer(locs.a_normal, 3, gl.FLOAT, false, 0, 0);

    gl.uniformMatrix4fv(locs.u_mvp, false, mats.mvp);
    gl.uniformMatrix4fv(locs.u_mv, false, mats.mv);
    gl.uniformMatrix3fv(locs.u_normalMat, false, mats.normalMat);
    gl.uniform3f(locs.u_color, rgb[0], rgb[1], rgb[2]);
    gl.uniform1f(locs.u_alpha, alpha);
    gl.uniform1f(locs.u_isShell, isShell ? 1.0 : 0.0);
    gl.uniform1f(locs.u_specPower, isShell ? 32.0 : 42.0);
    gl.uniform1f(locs.u_specStrength, isShell ? 0.20 : 0.34);

    if (gpu.idxBuf) {
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gpu.idxBuf);
      gl.drawElements(gl.TRIANGLES, gpu.drawCount, gpu.indexType, 0);
    } else {
      gl.drawArrays(gl.TRIANGLES, 0, gpu.drawCount);
    }
  }

  _drawSceneLines(mats) {
    const gl = this.gl;
    const locs = this.lineLocs;

    gl.useProgram(this.lineProgram);
    gl.uniformMatrix4fv(locs.u_mvp, false, mats.mvp);

    // 1. Bounding box anatômico discreto
    gl.bindBuffer(gl.ARRAY_BUFFER, this.boxBuf);
    gl.enableVertexAttribArray(locs.a_pos);
    gl.vertexAttribPointer(locs.a_pos, 3, gl.FLOAT, false, 24, 0);
    gl.enableVertexAttribArray(locs.a_col);
    gl.vertexAttribPointer(locs.a_col, 3, gl.FLOAT, false, 24, 12);
    gl.uniform1f(locs.u_alpha, 0.22);
    gl.drawArrays(gl.LINES, 0, this.boxVertCount);

    // 2. Crosshair 3D sincronizado com os cortes MPR
    if (this.showCrosshair && !this._emptyState) {
      const half = this.size * 0.5;
      const cx = (this.crosshair.x ?? 128) - half;
      const cy = (this.crosshair.y ?? 128) - half;
      const cz = (this.crosshair.z ?? 128) - half;
      const tick = 14.0;
      const chVerts = new Float32Array([
        // Eixo X (Amarelo Sagital)
        cx - tick, cy, cz, 0.92, 0.70, 0.03,
        cx + tick, cy, cz, 0.92, 0.70, 0.03,
        // Eixo Y (Verde Coronal)
        cx, cy - tick, cz, 0.13, 0.77, 0.37,
        cx, cy + tick, cz, 0.13, 0.77, 0.37,
        // Eixo Z (Vermelho Axial)
        cx, cy, cz - tick, 0.94, 0.27, 0.27,
        cx, cy, cz + tick, 0.94, 0.27, 0.27
      ]);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.crosshairBuf);
      gl.bufferData(gl.ARRAY_BUFFER, chVerts, gl.DYNAMIC_DRAW);
      gl.vertexAttribPointer(locs.a_pos, 3, gl.FLOAT, false, 24, 0);
      gl.vertexAttribPointer(locs.a_col, 3, gl.FLOAT, false, 24, 12);
      gl.uniform1f(locs.u_alpha, 0.85);
      gl.drawArrays(gl.LINES, 0, 6);
    }

    gl.disableVertexAttribArray(locs.a_pos);
    gl.disableVertexAttribArray(locs.a_col);
  }

  _updateAxisGizmo(mats) {
    if (!this._gizmoAxes) return;
    const len = 18;
    const cx = 32;
    const cy = 32;

    for (const axis of this._gizmoAxes) {
      const [vx, vy, vz] = axis.vec;
      const sx = mats.r00 * vx + mats.r01 * vy + mats.r02 * vz;
      const sy = mats.r10 * vx + mats.r11 * vy + mats.r12 * vz;
      const ex = cx + sx * len;
      const ey = cy - sy * len; // SVG Y é para baixo

      axis.line.setAttribute('x2', ex.toFixed(1));
      axis.line.setAttribute('y2', ey.toFixed(1));
      axis.text.setAttribute('x', (cx + sx * (len + 7)).toFixed(1));
      axis.text.setAttribute('y', (cy - sy * (len + 7)).toFixed(1));
    }
  }

  render() {
    if (!this.canvas || !this.gl) return;
    const gl = this.gl;
    const W = this.canvas.width;
    const H = this.canvas.height;
    if (W <= 0 || H <= 0) return;

    gl.viewport(0, 0, W, H);
    gl.clearColor(0.02, 0.03, 0.07, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    // 1. Gradiente de fundo estilo 3D Slicer
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.disable(gl.BLEND);
    gl.depthMask(false);

    gl.useProgram(this.bgProgram);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bgBuf);
    gl.enableVertexAttribArray(this.bgPosLoc);
    gl.vertexAttribPointer(this.bgPosLoc, 2, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.disableVertexAttribArray(this.bgPosLoc);

    const mats = this._buildMatrices(W, H);
    this._updateAxisGizmo(mats);

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(true);

    // 2. Linhas de referência (bounding box + crosshair)
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    this._drawSceneLines(mats);

    if (this._emptyState) return;

    gl.useProgram(this.meshProgram);

    // 3. Estruturas internas opacas (Ventrículos, ROI e Segmentos Customizados)
    gl.disable(gl.BLEND);
    gl.depthMask(true);

    if (this.showVentricles && this.ventrGpu) {
      this._drawMesh(this.ventrGpu, [0.96, 0.25, 0.37], 1.0, false, mats, gl.BACK);
    }

    if (this.showRoi && this.roiGpu) {
      this._drawMesh(this.roiGpu, [0.06, 0.84, 0.53], 1.0, false, mats, gl.BACK);
    }

    if (this.extraSegments && this.extraSegments.length > 0) {
      for (const seg of this.extraSegments) {
        if (seg.visible && seg.gpu) {
          this._drawMesh(
            seg.gpu,
            [seg.rgb[0] / 255, seg.rgb[1] / 255, seg.rgb[2] / 255],
            1.0,
            false,
            mats,
            gl.BACK
          );
        }
      }
    }

    // 4. Casca cortical translúcida (passagem dupla back-then-front para zero artefatos de alpha)
    if (this.showBrain && this.brainGpu && this.opacity > 0.02) {
      const brainRgb = [0.22, 0.74, 0.97];
      if (this.opacity >= 0.92) {
        gl.disable(gl.BLEND);
        gl.depthMask(true);
        this._drawMesh(this.brainGpu, brainRgb, 1.0, false, mats, gl.BACK);
      } else {
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        gl.depthMask(false);
        // Primeiro faces traseiras, depois faces frontais
        this._drawMesh(this.brainGpu, brainRgb, this.opacity, true, mats, gl.FRONT);
        this._drawMesh(this.brainGpu, brainRgb, this.opacity, true, mats, gl.BACK);
        gl.depthMask(true);
      }
    }

    gl.disableVertexAttribArray(this.meshLocs.a_pos);
    gl.disableVertexAttribArray(this.meshLocs.a_normal);
  }
}

if (typeof window !== 'undefined') window.Slicer3DRenderer = Slicer3DRenderer;
if (typeof module !== 'undefined' && module.exports) module.exports = Slicer3DRenderer;
