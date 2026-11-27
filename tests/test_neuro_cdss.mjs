import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const TESTS_DIR = path.dirname(new URL(import.meta.url).pathname).replace(/^\/([A-Za-z]:)/, '$1');
const POC_DIR = path.resolve(TESTS_DIR, '..');

const NeuroNormative = require(path.join(POC_DIR, 'static', 'js', 'normative-curves.js'));
const NeuroClinicalBiomarkers = require(path.join(POC_DIR, 'static', 'js', 'neuro-clinical-biomarkers.js'));

function loadBrowserClass(relPath, exportName) {
  const code = fs.readFileSync(path.join(POC_DIR, relPath), 'utf8');
  const ctx = {
    window: {},
    console,
    TextEncoder,
    Uint8Array,
    Int32Array,
    Float32Array,
    Date,
    Math,
    crypto: globalThis.crypto,
  };
  ctx.window = ctx;
  ctx.globalThis = ctx;
  vm.createContext(ctx);
  vm.runInContext(code, ctx, { filename: relPath });
  return ctx[exportName] || ctx.window[exportName];
}

const FhirRndsBuilder = loadBrowserClass('static/js/fhir-rnds-builder.js', 'FhirRndsBuilder');
const DicomLoader = loadBrowserClass('static/js/dicom-loader.js', 'DicomLoader');

function makeBoxMask(size, x0, x1, y0, y1, z0, z1) {
  const mask = new Uint8Array(size * size * size);
  const S2 = size * size;
  for (let z = z0; z <= z1; z++) {
    for (let y = y0; y <= y1; y++) {
      const off = z * S2 + y * size;
      for (let x = x0; x <= x1; x++) {
        mask[off + x] = 1;
      }
    }
  }
  return mask;
}

test('NeuroNormative calcula percentis monotônicos de acordo com curvas Silva et al. 2025', () => {
  const series = NeuroNormative.getNormativeSeries('ventricular', 'M', 68);
  assert.equal(series.age, 68);
  assert.equal(series.sex, 'M');
  assert.ok(series.p5 < series.p50 && series.p50 < series.p95);

  const p50 = NeuroNormative.calculatePercentile('ventricular', 'M', 68, series.p50);
  assert.ok(Math.abs(p50 - 50) <= 0.2, `Esperado ~50, obtido ${p50}`);

  const pHigh = NeuroNormative.calculatePercentile('ventricular', 'M', 68, series.p95 + 15);
  assert.ok(pHigh >= 95.0);
});

test('computeMorphometricBiomarkers calcula Índice de Evans 3D e assimetria com invariância a deslocamento lateral', () => {
  // Volume sintético reduzido 64^3 (testa invariância ao size paramétrico e offset X)
  const S = 64;
  // Encéfalo deslocado em X: x de 16..45 (30 voxels de largura -> xMid ≈ 30.5)
  const brain = makeBoxMask(S, 16, 45, 10, 50, 16, 48);
  // Cornos frontais anteriores (y 15..20) simétricos em X: x 24..28 (5) e 33..37 (5) => largura total 24..37 = 14 voxels?
  // Vamos medir exatamente: 25..28 e 33..36 -> span total 25..36 = 12 voxels em largura craniana de 30 voxels => Evans = 12/30 = 0.40
  const ventr = new Uint8Array(S * S * S);
  const S2 = S * S;
  for (let z = 28; z <= 34; z++) {
    for (let y = 16; y <= 24; y++) {
      for (let x = 25; x <= 28; x++) ventr[z * S2 + y * S + x] = 1;
      for (let x = 33; x <= 36; x++) ventr[z * S2 + y * S + x] = 1;
    }
  }

  const bio = NeuroClinicalBiomarkers.computeMorphometricBiomarkers(brain, ventr, [1.5, 1.5, 1.5], 0.003375, S);
  assert.equal(bio.evans.frontalHornsWidthMm, 18.0); // 12 * 1.5
  assert.equal(bio.evans.maxSkullWidthMm, 45.0);     // 30 * 1.5
  assert.equal(bio.evans.index, 0.40);
  assert.equal(bio.evans.isVentriculomegaly, true);
  assert.equal(bio.asymmetry.isSignificant, false);
  assert.ok(bio.asymmetry.asymmetryPct < 1.0);
});

test('computeMorphometricBiomarkers detecta assimetria ventricular significativa D > E', () => {
  const S = 64;
  const brain = makeBoxMask(S, 10, 53, 10, 53, 10, 53); // centro X = 31.5
  // Ventrículo quase todo no hemisfério Direito radiológico (x < 31.5): ~4000 voxels vs ~200 no Esquerdo
  const ventr = new Uint8Array(S * S * S);
  const S2 = S * S;
  for (let z = 20; z <= 39; z++) {
    for (let y = 20; y <= 39; y++) {
      for (let x = 18; x <= 27; x++) ventr[z * S2 + y * S + x] = 1; // 4000 voxels (R)
      for (let x = 35; x <= 35; x++) ventr[z * S2 + y * S + x] = 1; // 400 voxels (L)
    }
  }
  const bio = NeuroClinicalBiomarkers.computeMorphometricBiomarkers(brain, ventr, [1.0, 1.0, 1.0], 0.001, S);
  assert.equal(bio.asymmetry.rightVolCm3, 4.0);
  assert.equal(bio.asymmetry.leftVolCm3, 0.4);
  assert.equal(bio.asymmetry.dominantSide, 'Direito > Esquerdo');
  assert.equal(bio.asymmetry.isSignificant, true);
});

test('evaluateClinicalCdss classifica as 5 aplicações clínicas e seguimento longitudinal DVP', () => {
  const baseBio = {
    evans: { index: 0.34, frontalHornsWidthMm: 46.0, maxSkullWidthMm: 135.0, isVentriculomegaly: true },
    asymmetry: { rightVolCm3: 32.0, leftVolCm3: 33.0, asymmetryPct: 3.1, dominantSide: 'Simétrico', isSignificant: false }
  };

  // 1. HPN Suspected (ventrículo muito alto, parênquima preservado)
  const hpn = NeuroClinicalBiomarkers.evaluateClinicalCdss({
    volumes: { brainVolumeCm3: 1380, ventricleVolumeCm3: 68, vicPercent: 4.93, roiVolumeCm3: 0 },
    biomarkers: baseBio,
    age: 68,
    sex: 'M',
    normative: NeuroNormative,
    baseline: {
      examTitle: 'TC Basal Prévia',
      brainVolumeCm3: 1385,
      ventricleVolumeCm3: 54.0,
      vicPercent: 3.9,
      evansIndex: 0.29
    }
  });
  assert.equal(hpn.category, 'hpn_suspected');
  assert.equal(hpn.longitudinal.deltaVentrCm3, 14.0);
  assert.equal(hpn.longitudinal.trend, 'expansion');
  assert.match(hpn.preReportText, /Índice de Evans 3D automático: 0,34/);
  assert.match(hpn.preReportText, /\+14,0 cm³/);

  // 2. Atrofia Ex-Vacuo (parênquima < P10 + ventrículo alto)
  const exVacuo = NeuroClinicalBiomarkers.evaluateClinicalCdss({
    volumes: { brainVolumeCm3: 980, ventricleVolumeCm3: 65, vicPercent: 6.63, roiVolumeCm3: 0 },
    biomarkers: baseBio,
    age: 68,
    sex: 'M',
    normative: NeuroNormative
  });
  assert.equal(exVacuo.category, 'ex_vacuo_atrophy');

  // 3. Envelhecimento Acelerado (parênquima < P10 + ventrículo normal)
  const aging = NeuroClinicalBiomarkers.evaluateClinicalCdss({
    volumes: { brainVolumeCm3: 980, ventricleVolumeCm3: 24, vicPercent: 2.45, roiVolumeCm3: 0 },
    biomarkers: {
      evans: { index: 0.24, frontalHornsWidthMm: 31, maxSkullWidthMm: 130, isVentriculomegaly: false },
      asymmetry: baseBio.asymmetry
    },
    age: 58,
    sex: 'M',
    normative: NeuroNormative
  });
  assert.equal(aging.category, 'accelerated_aging');

  // 4. Slit Ventricles (ventrículo <= P5 + parênquima >= P80 + VIC < 1.2)
  const slit = NeuroClinicalBiomarkers.evaluateClinicalCdss({
    volumes: { brainVolumeCm3: 1580, ventricleVolumeCm3: 5.0, vicPercent: 0.32, roiVolumeCm3: 0 },
    biomarkers: {
      evans: { index: 0.16, frontalHornsWidthMm: 22, maxSkullWidthMm: 138, isVentriculomegaly: false },
      asymmetry: baseBio.asymmetry
    },
    age: 28,
    sex: 'M',
    normative: NeuroNormative
  });
  assert.equal(slit.category, 'slit_ventricles');

  // 5. Assimetria crítica / Efeito de massa
  const mass = NeuroClinicalBiomarkers.evaluateClinicalCdss({
    volumes: { brainVolumeCm3: 1360, ventricleVolumeCm3: 28, vicPercent: 2.06, roiVolumeCm3: 0 },
    biomarkers: {
      evans: { index: 0.25, frontalHornsWidthMm: 34, maxSkullWidthMm: 136, isVentriculomegaly: false },
      asymmetry: { rightVolCm3: 22.0, leftVolCm3: 6.0, asymmetryPct: 114.3, dominantSide: 'Direito > Esquerdo', isSignificant: true }
    },
    age: 50,
    sex: 'M',
    normative: NeuroNormative
  });
  assert.equal(mass.category, 'mass_asymmetry');
  assert.equal(mass.severity, 'critical');
});

test('FhirRndsBuilder serializa componentes CDSS (Evans, Assimetria, Percentis e Pré-Laudo) no Modelo 2', () => {
  const builder = new FhirRndsBuilder({ cnes: 'LOCAL-SANDBOX' });
  const inf = {
    type: '3D_VOLUMETRY_SEGMENTATION',
    brainVolumeCm3: 1380,
    ventricleVolumeCm3: 68,
    vicPercent: 4.93,
    biomarkers: {
      evans: { index: 0.34, isVentriculomegaly: true },
      asymmetry: { asymmetryPct: 3.1, dominantSide: 'Simétrico', isSignificant: false }
    },
    clinicalCdss: {
      brainPercentile: 58.2,
      ventriclePercentile: 96.8,
      category: 'hpn_suspected',
      title: 'Suspeita de HPN',
      preReportText: 'Pre-laudo estruturado teste',
      longitudinal: { deltaVentrPct: 25.9 }
    }
  };
  const bundle = builder.buildModel2AiObservation(
    inf,
    { id: 'CT-1', modality: 'CT', patientName: 'Teste', patientCns: '700' },
    { model_name: 'DeepCTE3D' },
    { provider: 'wasm', totalTimeMs: 12500 }
  );
  const obs = bundle.entry.find(e => e.resource.resourceType === 'Observation').resource;
  const codes = obs.component.map(c => c.code.coding[0].code);
  assert.ok(codes.includes('LP-DEEPCTE3D-EVANS'));
  assert.ok(codes.includes('LP-DEEPCTE3D-ASYM'));
  assert.ok(codes.includes('LP-DEEPCTE3D-PCT-BRAIN'));
  assert.ok(codes.includes('LP-DEEPCTE3D-PCT-VENTR'));
  assert.ok(codes.includes('LP-DEEPCTE3D-DELTA-VENTR'));
  assert.ok(codes.includes('hpn_suspected'));
});

test('DicomLoader.readDicomHeaderPrefix trata idade anonimizada 000Y e ausência de tags como null, e lê 076Y corretamente', async () => {
  function buildExplicitPart10Dicom(tags) {
    const pre = Buffer.alloc(128, 0);
    const magic = Buffer.from('DICM', 'ascii');
    const chunks = [pre, magic];
    for (const [grp, el, vr, str] of tags) {
      const val = Buffer.from(str, 'ascii');
      const hdr = Buffer.alloc(8);
      hdr.writeUInt16LE(grp, 0);
      hdr.writeUInt16LE(el, 2);
      hdr.write(vr, 4, 2, 'ascii');
      hdr.writeUInt16LE(val.length, 6);
      chunks.push(hdr, val);
    }
    const total = Buffer.concat(chunks);
    return { slice: () => ({ arrayBuffer: async () => total.buffer.slice(total.byteOffset, total.byteOffset + total.byteLength) }) };
  }
  const loader = new DicomLoader();
  const emptyTags = await loader.readDicomHeaderPrefix(buildExplicitPart10Dicom([[0x0008, 0x0060, 'CS', 'CT']]));
  assert.equal(emptyTags.patientAge, null);
  assert.equal(emptyTags.patientSex, null);

  const anon = await loader.readDicomHeaderPrefix(buildExplicitPart10Dicom([
    [0x0010, 0x0040, 'CS', 'M '],
    [0x0010, 0x1010, 'AS', '000Y'],
  ]));
  assert.equal(anon.patientAge, null);
  assert.equal(anon.patientSex, 'M');

  const real = await loader.readDicomHeaderPrefix(buildExplicitPart10Dicom([
    [0x0010, 0x0040, 'CS', 'F '],
    [0x0010, 0x1010, 'AS', '076Y'],
  ]));
  assert.equal(real.patientAge, 76);
  assert.equal(real.patientSex, 'F');
});
