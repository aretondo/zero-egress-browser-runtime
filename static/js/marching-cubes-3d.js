/**
 * MarchingCubes3D (SurfaceNets 3D + Suavização Taubin λ/μ)
 * Converte máscaras binárias 256×256×256 em malhas poligonais fechadas e suaves
 * com normais por vértice interpoladas para renderização WebGL estilo 3D Slicer / VTK.
 * 100% Client-Side, zero dependências externas.
 */

class MarchingCubes3D {
  /**
   * Extrai malha poligonal suavizada de uma máscara volumétrica (Uint8Array size³).
   * @param {Uint8Array} mask Volume binário (0 = fundo, >0 = segmento)
   * @param {Object} [options]
   * @param {number} [options.size=256] Dimensão cúbica do volume
   * @param {number} [options.step=1] Passo de amostragem (1 = resolução cheia, 2 = 2x mais rápido para casca externa)
   * @param {number} [options.smoothPairs=5] Pares de iterações Taubin (λ + μ = 2 sub-passos por par)
   * @param {number} [options.lambda=0.50] Fator de suavização positivo
   * @param {number} [options.mu=-0.53] Fator de inflação negativo (evita encolhimento de volume)
   * @returns {{ positions: Float32Array, normals: Float32Array, indices: Uint32Array, vertexCount: number, triCount: number }}
   */
  static extractSurfaceMesh(mask, options = {}) {
    const emptyResult = () => ({
      positions: new Float32Array(0),
      normals: new Float32Array(0),
      indices: new Uint32Array(0),
      vertexCount: 0,
      triCount: 0
    });

    if (!mask || mask.length === 0) return emptyResult();

    const S = options.size || 256;
    const S2 = S * S;
    const step = Math.max(1, (options.step || 1) | 0);
    const smoothPairs = options.smoothPairs !== undefined ? (options.smoothPairs | 0) : 5;
    const lambda = options.lambda !== undefined ? options.lambda : 0.50;
    const mu = options.mu !== undefined ? options.mu : -0.53;
    const half = S * 0.5;

    // 1. Bounding box rápido via varredura Uint32 para pular regiões vazias
    let minX = S, minY = S, minZ = S;
    let maxX = -1, maxY = -1, maxZ = -1;

    if ((mask.byteOffset & 3) === 0 && (mask.byteLength & 3) === 0 && S === 256) {
      const u32 = new Uint32Array(mask.buffer, mask.byteOffset, mask.byteLength >> 2);
      const u32PerRow = S >> 2; // 64
      const u32PerSlice = S2 >> 2; // 16384
      for (let z = 0; z < S; z++) {
        const zBase = z * u32PerSlice;
        let sliceHas = false;
        for (let y = 0; y < S; y++) {
          const rowBase = zBase + y * u32PerRow;
          for (let ux = 0; ux < u32PerRow; ux++) {
            if (u32[rowBase + ux] !== 0) {
              sliceHas = true;
              if (y < minY) minY = y;
              if (y > maxY) maxY = y;
              const bx = ux << 2;
              for (let k = 0; k < 4; k++) {
                if (mask[(z * S2) + (y * S) + bx + k]) {
                  const rx = bx + k;
                  if (rx < minX) minX = rx;
                  if (rx > maxX) maxX = rx;
                }
              }
            }
          }
        }
        if (sliceHas) {
          if (z < minZ) minZ = z;
          if (z > maxZ) maxZ = z;
        }
      }
    } else {
      for (let z = 0; z < S; z++) {
        const zOff = z * S2;
        for (let y = 0; y < S; y++) {
          const rowOff = zOff + y * S;
          for (let x = 0; x < S; x++) {
            if (mask[rowOff + x]) {
              if (x < minX) minX = x;
              if (x > maxX) maxX = x;
              if (y < minY) minY = y;
              if (y > maxY) maxY = y;
              if (z < minZ) minZ = z;
              if (z > maxZ) maxZ = z;
            }
          }
        }
      }
    }

    if (maxX < minX) return emptyResult();

    // 2. Subgrade com margem de 1 camada vazia em todas as 6 faces (garante malha 100% fechada)
    const xStart = minX;
    const yStart = minY;
    const zStart = minZ;
    const nxSample = Math.floor((maxX - xStart) / step) + 1;
    const nySample = Math.floor((maxY - yStart) / step) + 1;
    const nzSample = Math.floor((maxZ - zStart) / step) + 1;

    const gx = nxSample + 2;
    const gy = nySample + 2;
    const gz = nzSample + 2;
    const gxy = gx * gy;
    const totalGrid = gx * gy * gz;

    const occ = new Uint8Array(totalGrid);
    for (let sz = 0; sz < nzSample; sz++) {
      const vz = zStart + sz * step;
      const srcZ = vz * S2;
      const dstZ = (sz + 1) * gxy;
      for (let sy = 0; sy < nySample; sy++) {
        const vy = yStart + sy * step;
        const srcRow = srcZ + vy * S;
        const dstRow = dstZ + (sy + 1) * gx;
        for (let sx = 0; sx < nxSample; sx++) {
          const vx = xStart + sx * step;
          if (mask[srcRow + vx]) {
            occ[dstRow + sx + 1] = 1;
          } else if (step > 1) {
            // Para step > 1, verifica vizinho imediato para não perder bordas finas
            const maxKx = Math.min(step, S - vx);
            const maxKy = Math.min(step, S - vy);
            const maxKz = Math.min(step, S - vz);
            let found = 0;
            for (let kz = 0; kz < maxKz && !found; kz++) {
              const szz = (vz + kz) * S2;
              for (let ky = 0; ky < maxKy && !found; ky++) {
                const syy = szz + (vy + ky) * S;
                for (let kx = 0; kx < maxKx; kx++) {
                  if (mask[syy + vx + kx]) {
                    found = 1;
                    break;
                  }
                }
              }
            }
            if (found) occ[dstRow + sx + 1] = 1;
          }
        }
      }
    }

    // 3. Alocação de vértices nos centros duais de células de superfície (Surface Nets)
    const cellVert = new Int32Array(totalGrid);
    cellVert.fill(-1);

    const posList = [];
    let vCount = 0;

    for (let z = 0; z < gz - 1; z++) {
      const zOff = z * gxy;
      for (let y = 0; y < gy - 1; y++) {
        const rowOff = zOff + y * gx;
        for (let x = 0; x < gx - 1; x++) {
          const idx = rowOff + x;
          const b0 = occ[idx];
          const b1 = occ[idx + 1];
          const b2 = occ[idx + gx];
          const b3 = occ[idx + gx + 1];
          const b4 = occ[idx + gxy];
          const b5 = occ[idx + gxy + 1];
          const b6 = occ[idx + gxy + gx];
          const b7 = occ[idx + gxy + gx + 1];

          const sum = b0 + b1 + b2 + b3 + b4 + b5 + b6 + b7;
          if (sum === 0 || sum === 8) continue;

          // Calcula centroide das arestas que cruzam a superfície (0 -> 1)
          let cx = 0, cy = 0, cz = 0, crossings = 0;
          // 4 arestas X
          if (b0 ^ b1) { cx += 0.5; crossings++; }
          if (b2 ^ b3) { cx += 0.5; cy += 1.0; crossings++; }
          if (b4 ^ b5) { cx += 0.5; cz += 1.0; crossings++; }
          if (b6 ^ b7) { cx += 0.5; cy += 1.0; cz += 1.0; crossings++; }
          // 4 arestas Y
          if (b0 ^ b2) { cy += 0.5; crossings++; }
          if (b1 ^ b3) { cx += 1.0; cy += 0.5; crossings++; }
          if (b4 ^ b6) { cy += 0.5; cz += 1.0; crossings++; }
          if (b5 ^ b7) { cx += 1.0; cy += 0.5; cz += 1.0; crossings++; }
          // 4 arestas Z
          if (b0 ^ b4) { cz += 0.5; crossings++; }
          if (b1 ^ b5) { cx += 1.0; cz += 0.5; crossings++; }
          if (b2 ^ b6) { cy += 1.0; cz += 0.5; crossings++; }
          if (b3 ^ b7) { cx += 1.0; cy += 1.0; cz += 0.5; crossings++; }

          const invC = 1.0 / crossings;
          const px = xStart + (x - 1 + cx * invC) * step - half;
          const py = yStart + (y - 1 + cy * invC) * step - half;
          const pz = zStart + (z - 1 + cz * invC) * step - half;

          posList.push(px, py, pz);
          cellVert[idx] = vCount++;
        }
      }
    }

    if (vCount === 0) return emptyResult();

    // 4. Emissão de quads CCW apontando para fora nas arestas bipolares X, Y, Z
    // occ tem borda vazia garantida (=0) em 0 e g*-1, então todos os índices vizinhos estão dentro dos limites
    const quadList = [];
    for (let z = 0; z < gz - 1; z++) {
      const zOff = z * gxy;
      for (let y = 0; y < gy - 1; y++) {
        const rowOff = zOff + y * gx;
        for (let x = 0; x < gx - 1; x++) {
          const idx = rowOff + x;
          const c = occ[idx];

          // Aresta +X: (x,y,z) -> (x+1,y,z)
          if (c !== occ[idx + 1]) {
            const q0 = cellVert[idx - gx - gxy];
            const q1 = cellVert[idx - gxy];
            const q2 = cellVert[idx];
            const q3 = cellVert[idx - gx];
            if (c) quadList.push(q0, q1, q2, q3);
            else quadList.push(q0, q3, q2, q1);
          }

          // Aresta +Y: (x,y,z) -> (x,y+1,z)
          if (c !== occ[idx + gx]) {
            const q0 = cellVert[idx - 1 - gxy];
            const q1 = cellVert[idx - 1];
            const q2 = cellVert[idx];
            const q3 = cellVert[idx - gxy];
            if (c) quadList.push(q0, q1, q2, q3);
            else quadList.push(q0, q3, q2, q1);
          }

          // Aresta +Z: (x,y,z) -> (x,y,z+1)
          if (c !== occ[idx + gxy]) {
            const q0 = cellVert[idx - 1 - gx];
            const q1 = cellVert[idx - gx];
            const q2 = cellVert[idx];
            const q3 = cellVert[idx - 1];
            if (c) quadList.push(q0, q1, q2, q3);
            else quadList.push(q0, q3, q2, q1);
          }
        }
      }
    }

    const numQuads = quadList.length >> 2;
    if (numQuads === 0) return emptyResult();

    const positions = new Float32Array(posList);
    const quads = new Int32Array(quadList);

    // 5. Suavização Taubin (λ positivo seguido de μ negativo — preserva volume e elimina degraus)
    if (smoothPairs > 0) {
      const disp = new Float32Array(vCount * 3);
      const counts = new Uint16Array(vCount);
      const totalPasses = smoothPairs * 2;

      for (let pass = 0; pass < totalPasses; pass++) {
        disp.fill(0);
        counts.fill(0);

        for (let q = 0; q < quads.length; q += 4) {
          const a = quads[q];
          const b = quads[q + 1];
          const c = quads[q + 2];
          const d = quads[q + 3];
          const a3 = a * 3, b3 = b * 3, c3 = c * 3, d3 = d * 3;
          const ax = positions[a3], ay = positions[a3 + 1], az = positions[a3 + 2];
          const bx = positions[b3], by = positions[b3 + 1], bz = positions[b3 + 2];
          const cx = positions[c3], cy = positions[c3 + 1], cz = positions[c3 + 2];
          const dxp = positions[d3], dyp = positions[d3 + 1], dzp = positions[d3 + 2];

          // Soma das 4 arestas do quad (ab, bc, cd, da)
          disp[a3]     += (bx - ax) + (dxp - ax);
          disp[a3 + 1] += (by - ay) + (dyp - ay);
          disp[a3 + 2] += (bz - az) + (dzp - az);
          counts[a] += 2;

          disp[b3]     += (ax - bx) + (cx - bx);
          disp[b3 + 1] += (ay - by) + (cy - by);
          disp[b3 + 2] += (az - bz) + (cz - bz);
          counts[b] += 2;

          disp[c3]     += (bx - cx) + (dxp - cx);
          disp[c3 + 1] += (by - cy) + (dyp - cy);
          disp[c3 + 2] += (bz - cz) + (dzp - cz);
          counts[c] += 2;

          disp[d3]     += (cx - dxp) + (ax - dxp);
          disp[d3 + 1] += (cy - dyp) + (ay - dyp);
          disp[d3 + 2] += (cz - dzp) + (az - dzp);
          counts[d] += 2;
        }

        const factor = (pass & 1) === 0 ? lambda : mu;
        for (let v = 0; v < vCount; v++) {
          const deg = counts[v];
          if (deg === 0) continue;
          const w = factor / deg;
          const v3 = v * 3;
          positions[v3] += disp[v3] * w;
          positions[v3 + 1] += disp[v3 + 1] * w;
          positions[v3 + 2] += disp[v3 + 2] * w;
        }
      }
    }

    // 6. Triangulação adaptativa (escolhe a menor diagonal de cada quad para superfície mais suave)
    const triCount = numQuads * 2;
    const indices = new Uint32Array(triCount * 3);
    const normals = new Float32Array(vCount * 3);

    let tPtr = 0;
    for (let q = 0; q < quads.length; q += 4) {
      const i0 = quads[q];
      const i1 = quads[q + 1];
      const i2 = quads[q + 2];
      const i3 = quads[q + 3];

      const p0 = i0 * 3, p1 = i1 * 3, p2 = i2 * 3, p3 = i3 * 3;
      const d02x = positions[p0] - positions[p2];
      const d02y = positions[p0 + 1] - positions[p2 + 1];
      const d02z = positions[p0 + 2] - positions[p2 + 2];
      const d13x = positions[p1] - positions[p3];
      const d13y = positions[p1 + 1] - positions[p3 + 1];
      const d13z = positions[p1 + 2] - positions[p3 + 2];

      if (d02x * d02x + d02y * d02y + d02z * d02z <= d13x * d13x + d13y * d13y + d13z * d13z) {
        indices[tPtr++] = i0; indices[tPtr++] = i1; indices[tPtr++] = i2;
        indices[tPtr++] = i0; indices[tPtr++] = i2; indices[tPtr++] = i3;
      } else {
        indices[tPtr++] = i1; indices[tPtr++] = i2; indices[tPtr++] = i3;
        indices[tPtr++] = i1; indices[tPtr++] = i3; indices[tPtr++] = i0;
      }
    }

    // 7. Cálculo de normais suaves ponderadas pela área de cada triângulo
    for (let t = 0; t < indices.length; t += 3) {
      const a = indices[t];
      const b = indices[t + 1];
      const c = indices[t + 2];
      const a3 = a * 3, b3 = b * 3, c3 = c * 3;

      const abx = positions[b3] - positions[a3];
      const aby = positions[b3 + 1] - positions[a3 + 1];
      const abz = positions[b3 + 2] - positions[a3 + 2];

      const acx = positions[c3] - positions[a3];
      const acy = positions[c3 + 1] - positions[a3 + 1];
      const acz = positions[c3 + 2] - positions[a3 + 2];

      const nx = aby * acz - abz * acy;
      const ny = abz * acx - abx * acz;
      const nz = abx * acy - aby * acx;

      normals[a3] += nx; normals[a3 + 1] += ny; normals[a3 + 2] += nz;
      normals[b3] += nx; normals[b3 + 1] += ny; normals[b3 + 2] += nz;
      normals[c3] += nx; normals[c3 + 1] += ny; normals[c3 + 2] += nz;
    }

    for (let v = 0; v < vCount; v++) {
      const v3 = v * 3;
      const nx = normals[v3];
      const ny = normals[v3 + 1];
      const nz = normals[v3 + 2];
      const len = Math.hypot(nx, ny, nz);
      if (len > 1e-8) {
        const inv = 1.0 / len;
        normals[v3] *= inv;
        normals[v3 + 1] *= inv;
        normals[v3 + 2] *= inv;
      } else {
        normals[v3] = 0;
        normals[v3 + 1] = 0;
        normals[v3 + 2] = 1;
      }
    }

    return {
      positions,
      normals,
      indices,
      vertexCount: vCount,
      triCount
    };
  }
}

if (typeof window !== 'undefined') window.MarchingCubes3D = MarchingCubes3D;
if (typeof module !== 'undefined' && module.exports) module.exports = MarchingCubes3D;
