/**
 * NeuroClinicalBiomarkers - Biomarcadores Geométricos 3D, CDSS Normativo e Pré-Laudo (DeepCTE3D)
 * Hospital Israelita Albert Einstein • PROADI-SUS • BCIM / PROADI-SUS (2027-2029)
 *
 * Implementa 100% no cliente (zero egress, sem retreino de rede neural):
 * 1. Índice de Evans 3D Automático (cornos frontais / diâmetro interno máximo).
 * 2. Assimetria Ventricular D/E em relação ao plano sagital mediano anatômico.
 * 3. Cruzamento com as Curvas Normativas Brasileiras por Idade e Sexo (Silva et al., 2025).
 * 4. Seguimento Longitudinal DVP/DVE invariante à inclinação da cabeça (Delta Volume).
 * 5. Síntese Sindrômica CDSS + Pré-Laudo Quantitativo Estruturado em Português.
 */
(function (root) {
  'use strict';

  function normalizeAge(age) {
    const n = Number(age);
    if (!Number.isFinite(n)) return 68;
    return Math.max(0, Math.min(92, Math.round(n)));
  }

  function normalizeSex(sex) {
    const s = String(sex || '').trim().toUpperCase();
    return s.startsWith('F') ? 'F' : 'M';
  }

  /**
   * Calcula em passada única O(N) sobre os volumes 256^3:
   * - Plano sagital médio real do encéfalo (centroide X) para invariância a offset lateral
   * - Assimetria ventricular Direito vs Esquerdo (convenção radiológica: x < xMid = Direito)
   * - Índice de Evans 3D automático: largura transversal máxima dos cornos frontais (porção anterior)
   *   dividida pelo diâmetro transversal interno encefálico/craniano máximo nas fatias ventriculares.
   */
  function computeMorphometricBiomarkers(
    brainMask,
    ventricleMask,
    voxelSpacing = [1.0, 1.0, 1.0],
    voxelVolumeCm3 = 0.001,
    size = 256
  ) {
    if (!brainMask || !ventricleMask || brainMask.length === 0) {
      return null;
    }

    const S = size;
    const S2 = S * S;
    const dxMm = Math.max(0.1, Number(voxelSpacing[0]) || 1.0);
    const voxCm3 = Number(voxelVolumeCm3) > 0 ? Number(voxelVolumeCm3) : 0.001;

    let brainCount = 0;
    let brainSumX = 0;
    let bXMin = S, bXMax = -1;
    let bYMin = S, bYMax = -1;
    let bZMin = S, bZMax = -1;

    let vCount = 0;
    let vXMin = S, vXMax = -1;
    let vYMin = S, vYMax = -1;
    let vZMin = S, vZMax = -1;

    // 1. Passada rápida para bounding boxes e centroide sagital mediano real do encéfalo
    for (let z = 0; z < S; z++) {
      const zOff = z * S2;
      for (let y = 0; y < S; y++) {
        const rowOff = zOff + y * S;
        for (let x = 0; x < S; x++) {
          const idx = rowOff + x;
          if (brainMask[idx] === 1) {
            brainCount++;
            brainSumX += x;
            if (x < bXMin) bXMin = x;
            if (x > bXMax) bXMax = x;
            if (y < bYMin) bYMin = y;
            if (y > bYMax) bYMax = y;
            if (z < bZMin) bZMin = z;
            if (z > bZMax) bZMax = z;
          }
          if (ventricleMask[idx] === 1) {
            vCount++;
            if (x < vXMin) vXMin = x;
            if (x > vXMax) vXMax = x;
            if (y < vYMin) vYMin = y;
            if (y > vYMax) vYMax = y;
            if (z < vZMin) vZMin = z;
            if (z > vZMax) vZMax = z;
          }
        }
      }
    }

    if (brainCount === 0) {
      return null;
    }

    const xMid = brainSumX / brainCount;
    const vSpanY = vCount > 0 ? Math.max(1, vYMax - vYMin + 1) : 0;
    // Os cornos frontais situam-se na porção anterior (menor Y) do sistema ventricular supratentorial
    const frontalCutY = vCount > 0 ? vYMin + Math.floor(vSpanY * 0.48) : -1;

    let rightVox = 0;
    let leftVox = 0;
    let maxSkullVoxWidth = 0;
    let skullMeta = { z: Math.round((bZMin + bZMax) / 2), y: Math.round((bYMin + bYMax) / 2), xMin: bXMin, xMax: bXMax };
    let maxFrontalVoxWidth = 0;
    let frontalMeta = { z: vCount > 0 ? Math.round((vZMin + vZMax) / 2) : 128, y: vYMin, xMin: vXMin, xMax: vXMax };

    const zSkullLo = vCount > 0 ? Math.max(bZMin, vZMin - 10) : bZMin;
    const zSkullHi = vCount > 0 ? Math.min(bZMax, vZMax + 10) : bZMax;

    // 2. Passada focal para largura transversa craniana máxima, cornos frontais e lateralidade D/E
    for (let z = bZMin; z <= bZMax; z++) {
      const zOff = z * S2;
      const inSkullRange = z >= zSkullLo && z <= zSkullHi;
      const inVentrZ = vCount > 0 && z >= vZMin && z <= vZMax;

      for (let y = bYMin; y <= bYMax; y++) {
        const rowOff = zOff + y * S;
        let rowBMin = S;
        let rowBMax = -1;
        let rowVMin = S;
        let rowVMax = -1;
        let rowHasR = false;
        let rowHasL = false;

        for (let x = bXMin; x <= bXMax; x++) {
          const idx = rowOff + x;
          if (inSkullRange && brainMask[idx] === 1) {
            if (x < rowBMin) rowBMin = x;
            if (x > rowBMax) rowBMax = x;
          }
          if (inVentrZ && ventricleMask[idx] === 1) {
            if (x < xMid) {
              rightVox++;
              rowHasR = true;
            } else {
              leftVox++;
              rowHasL = true;
            }
            if (y <= frontalCutY) {
              if (x < rowVMin) rowVMin = x;
              if (x > rowVMax) rowVMax = x;
            }
          }
        }

        if (rowBMax >= rowBMin) {
          const wB = rowBMax - rowBMin + 1;
          if (wB > maxSkullVoxWidth) {
            maxSkullVoxWidth = wB;
            skullMeta = { z, y, xMin: rowBMin, xMax: rowBMax };
          }
        }

        // Para Evans dos cornos frontais, prioriza linhas onde ambos os hemisférios estão presentes (ou fallback unilateral)
        if (rowVMax >= rowVMin) {
          const wV = rowVMax - rowVMin + 1;
          const bilateralBonus = rowHasR && rowHasL;
          if (bilateralBonus && wV > maxFrontalVoxWidth) {
            maxFrontalVoxWidth = wV;
            frontalMeta = { z, y, xMin: rowVMin, xMax: rowVMax };
          }
        }
      }
    }

    // Fallback caso o ventrículo esteja fortemente comprimido em apenas 1 hemisfério
    if (vCount > 0 && maxFrontalVoxWidth === 0) {
      for (let z = vZMin; z <= vZMax; z++) {
        const zOff = z * S2;
        for (let y = vYMin; y <= frontalCutY; y++) {
          const rowOff = zOff + y * S;
          let rMin = S;
          let rMax = -1;
          for (let x = vXMin; x <= vXMax; x++) {
            if (ventricleMask[rowOff + x] === 1) {
              if (x < rMin) rMin = x;
              if (x > rMax) rMax = x;
            }
          }
          if (rMax >= rMin) {
            const wV = rMax - rMin + 1;
            if (wV > maxFrontalVoxWidth) {
              maxFrontalVoxWidth = wV;
              frontalMeta = { z, y, xMin: rMin, xMax: rMax };
            }
          }
        }
      }
    }

    const maxSkullWidthMm = Number((maxSkullVoxWidth * dxMm).toFixed(1));
    const frontalHornsWidthMm = Number((maxFrontalVoxWidth * dxMm).toFixed(1));
    const evansIndex = maxSkullWidthMm > 0
      ? Number((frontalHornsWidthMm / maxSkullWidthMm).toFixed(2))
      : 0.0;

    const rightVolCm3 = Number((rightVox * voxCm3).toFixed(1));
    const leftVolCm3 = Number((leftVox * voxCm3).toFixed(1));
    const totalVentr = rightVolCm3 + leftVolCm3;
    const meanSide = totalVentr > 0 ? totalVentr / 2 : 0;
    const asymmetryPct = meanSide > 0
      ? Number(((Math.abs(rightVolCm3 - leftVolCm3) / meanSide) * 100).toFixed(1))
      : 0.0;
    const dominantSide = asymmetryPct < 5
      ? 'Simétrico'
      : (rightVolCm3 > leftVolCm3 ? 'Direito > Esquerdo' : 'Esquerdo > Direito');
    const isAsymmetrySignificant = asymmetryPct >= 25.0 && totalVentr >= 2.0;

    return {
      midSagittalX: Number(xMid.toFixed(1)),
      evans: {
        index: evansIndex,
        frontalHornsWidthMm,
        maxSkullWidthMm,
        isVentriculomegaly: evansIndex > 0.30,
        frontalSliceZ: frontalMeta.z,
        frontalRowY: frontalMeta.y,
        skullSliceZ: skullMeta.z,
        skullRowY: skullMeta.y
      },
      asymmetry: {
        rightVolCm3,
        leftVolCm3,
        asymmetryPct,
        dominantSide,
        isSignificant: isAsymmetrySignificant
      }
    };
  }

  function formatPtNum(val, decimals = 1) {
    return Number(val || 0).toFixed(decimals).replace('.', ',');
  }

  /**
   * Cruza os volumes e métricas 3D com a curva normativa brasileira (Silva et al., 2025)
   * e com eventual exame prévio longitudinal, gerando classificação sindrômica e pré-laudo.
   */
  function evaluateClinicalCdss({
    volumes,
    biomarkers,
    age = 68,
    sex = 'M',
    normative = null,
    baseline = null
  }) {
    const safeAge = normalizeAge(age);
    const safeSex = normalizeSex(sex);
    const brainVol = Number(volumes?.brainVolumeCm3 || 0);
    const ventrVol = Number(volumes?.ventricleVolumeCm3 || 0);
    const vic = Number(volumes?.vicPercent || 0);
    const roiVol = Number(volumes?.roiVolumeCm3 || 0);

    const normApi = normative || (typeof root !== 'undefined' ? root.NeuroNormative : null);
    const brainPct = normApi ? normApi.calculatePercentile('intracranial', safeSex, safeAge, brainVol) : 50.0;
    const ventrPct = normApi ? normApi.calculatePercentile('ventricular', safeSex, safeAge, ventrVol) : 50.0;

    const evansIdx = biomarkers?.evans?.index ?? 0.0;
    const evansPositive = Boolean(biomarkers?.evans?.isVentriculomegaly);
    const asymPct = biomarkers?.asymmetry?.asymmetryPct ?? 0.0;
    const asymSig = Boolean(biomarkers?.asymmetry?.isSignificant);
    const domSide = biomarkers?.asymmetry?.dominantSide || 'Simétrico';

    // Longitudinal DVP / DVE (compara com baseline prévio salvo localmente)
    let longitudinal = null;
    if (baseline && Number.isFinite(Number(baseline.ventricleVolumeCm3))) {
      const prevV = Number(baseline.ventricleVolumeCm3);
      const prevB = Number(baseline.brainVolumeCm3 || 0);
      const prevVic = Number(baseline.vicPercent || 0);
      const prevEvans = Number(baseline.evansIndex || 0);
      const dV = Number((ventrVol - prevV).toFixed(1));
      const dVPct = prevV > 0 ? Number((((ventrVol - prevV) / prevV) * 100).toFixed(1)) : 0.0;
      const dB = Number((brainVol - prevB).toFixed(1));
      const dVic = Number((vic - prevVic).toFixed(2));
      const dEvans = Number((evansIdx - prevEvans).toFixed(2));

      let trend = 'stable';
      let trendLabel = 'Estabilidade Volumétrica';
      if (dVPct >= 10.0) {
        trend = 'expansion';
        trendLabel = 'Aumento Ventricular Significativo (Alertar DVP/Obstrução)';
      } else if (dVPct <= -10.0) {
        trend = 'reduction';
        trendLabel = 'Redução Ventricular (Drenagem Efetiva / Risco Hiperdrenagem)';
      }

      longitudinal = {
        baselineExamTitle: baseline.examTitle || 'Exame Prévio',
        baselineTimestamp: baseline.timestamp || null,
        deltaVentrCm3: dV,
        deltaVentrPct: dVPct,
        deltaBrainCm3: dB,
        deltaVicPp: dVic,
        deltaEvans: dEvans,
        trend,
        trendLabel
      };
    }

    // Classificação Sindrômica Determinística (5 Aplicações Clínicas)
    let category = 'normal';
    let severity = 'normal'; // 'critical' | 'high' | 'moderate' | 'normal'
    let title = '✅ Padrão Volumétrico e Normativo Preservado';
    let summary = '';
    let recommendation = 'Sem evidências de hidrocefalia desproporcional, colabamento ventricular ou assimetria hemisférica significativa.';

    const hasVentricularEnlargement = ventrPct >= 90 || vic > 3.5 || evansPositive;

    if (asymSig) {
      category = 'mass_asymmetry';
      severity = 'critical';
      title = '🚨 Assimetria Ventricular Acentuada (Criticidade)';
      summary = `Assimetria ventricular de ${formatPtNum(asymPct, 1)}% (${domSide}; D: ${formatPtNum(biomarkers.asymmetry.rightVolCm3)} cm³ vs. E: ${formatPtNum(biomarkers.asymmetry.leftVolCm3)} cm³), sugestiva de compressão unilateral / efeito de massa.`;
      recommendation = 'Priorizar avaliação radiológica imediata para afastar hematoma, lesão expansiva ou AVC com desvio/efeito de massa.';
    } else if (ventrPct <= 5.0 && brainPct >= 80.0 && vic < 1.2) {
      category = 'slit_ventricles';
      severity = 'high';
      title = '⚠️ Ventrículos Colabados (Padrão Slit Ventricles)';
      summary = `Sistema ventricular reduzido para a faixa etária (P${formatPtNum(ventrPct, 1)}; VIC ${formatPtNum(vic, 2)}%) com parênquima no percentil superior (P${formatPtNum(brainPct, 1)}).`;
      recommendation = 'Correlacionar imediatamente com clínica de edema cerebral difuso, hipertensão intracraniana ou hiperdrenagem valvular.';
    } else if (hasVentricularEnlargement && brainPct >= 10.0) {
      category = 'hpn_suspected';
      severity = 'high';
      title = '⚠️ Suspeita de HPN / Ventriculomegalia Desproporcional';
      summary = `Ectasia ventricular desproporcional ao parênquima (Ventrículos P${formatPtNum(ventrPct, 1)}; VIC ${formatPtNum(vic, 2)}%; Evans 3D ${formatPtNum(evansIdx, 2)}; Parênquima P${formatPtNum(brainPct, 1)}).`;
      recommendation = 'Padrão compatível com Hidrocefalia de Pressão Normal (HPN) ou hidrocefalia comunicante. Sugerida correlação com tríade de Hakim-Adams e avaliação neurocirúrgica (Tap Test / DVP).';
    } else if (brainPct < 10.0 && hasVentricularEnlargement) {
      category = 'ex_vacuo_atrophy';
      severity = 'moderate';
      title = '🟠 Atrofia Encefálica + Ectasia Ex-Vacuo';
      summary = `Redução volumétrica parenquimatosa acentuada para ${safeAge} anos (P${formatPtNum(brainPct, 1)}) acompanhada de alargamento ventricular proporcional (P${formatPtNum(ventrPct, 1)}; Evans ${formatPtNum(evansIdx, 2)}).`;
      recommendation = 'Padrão favorecendo involução parenquimatosa / ectasia compensatória (ex-vacuo) em vez de hidrocefalia hipertensiva isolada; correlacionar com declínio cognitivo.';
    } else if (brainPct < 10.0) {
      category = 'accelerated_aging';
      severity = 'moderate';
      title = '🟠 Envelhecimento Cerebral Acelerado (< P10)';
      summary = `Volume parenquimatoso reduzido para idade e sexo (${safeAge}a, ${safeSex}): ${formatPtNum(brainVol, 1)} cm³ (Percentil P${formatPtNum(brainPct, 1)} na curva brasileira).`;
      recommendation = 'Sinalização oportunística de perda parenquimatosa acima do esperado para a faixa etária; sugerida investigação cognitiva na APS/neurologia.';
    } else {
      summary = `Volumes dentro dos limites normativos para ${safeAge} anos, sexo ${safeSex === 'F' ? 'Feminino' : 'Masculino'} (Parênquima P${formatPtNum(brainPct, 1)}; Ventrículos P${formatPtNum(ventrPct, 1)}; VIC ${formatPtNum(vic, 2)}%; Evans 3D ${formatPtNum(evansIdx, 2)}).`;
    }

    const longSentence = longitudinal
      ? ` Em comparação longitudinal com "${longitudinal.baselineExamTitle}", observa-se variação ventricular de ${longitudinal.deltaVentrCm3 >= 0 ? '+' : ''}${formatPtNum(longitudinal.deltaVentrCm3, 1)} cm³ (${longitudinal.deltaVentrPct >= 0 ? '+' : ''}${formatPtNum(longitudinal.deltaVentrPct, 1)}%; ${longitudinal.trendLabel.toLowerCase()}).`
      : '';

    const roiSentence = roiVol > 0
      ? ` Lesão/ROI segmentada manualmente totalizando ${formatPtNum(roiVol, 1)} cm³.`
      : '';

    const preReportText =
      `ANÁLISE QUANTITATIVA 3D (DEEPCTE3D • CURVA NORMATIVA BRASILEIRA — ${safeAge} ANOS, SEXO ${safeSex}): ` +
      `Parênquima encefálico com volume de ${formatPtNum(brainVol, 1)} cm³ (Percentil P${formatPtNum(brainPct, 1)}) e ` +
      `sistema ventricular supratentorial com ${formatPtNum(ventrVol, 1)} cm³ (Percentil P${formatPtNum(ventrPct, 1)}; ` +
      `Direito ${formatPtNum(biomarkers?.asymmetry?.rightVolCm3 || 0, 1)} cm³ vs. Esquerdo ${formatPtNum(biomarkers?.asymmetry?.leftVolCm3 || 0, 1)} cm³, ` +
      `assimetria de ${formatPtNum(asymPct, 1)}%). ` +
      `Razão ventricular-intracraniana (VIC): ${formatPtNum(vic, 2)}%. ` +
      `Índice de Evans 3D automático: ${formatPtNum(evansIdx, 2)} (${formatPtNum(biomarkers?.evans?.frontalHornsWidthMm || 0, 1)} mm / ${formatPtNum(biomarkers?.evans?.maxSkullWidthMm || 0, 1)} mm).` +
      `${roiSentence}${longSentence} ` +
      `Impressão CDSS: ${summary} ${recommendation}`;

    return {
      age: safeAge,
      sex: safeSex,
      brainPercentile: brainPct,
      ventriclePercentile: ventrPct,
      category,
      severity,
      title,
      summary,
      recommendation,
      longitudinal,
      preReportText
    };
  }

  const api = {
    normalizeAge,
    normalizeSex,
    computeMorphometricBiomarkers,
    evaluateClinicalCdss
  };

  if (typeof window !== 'undefined') {
    window.NeuroClinicalBiomarkers = api;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = api;
  }
})(typeof window !== 'undefined' ? window : globalThis);
