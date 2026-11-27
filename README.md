# Zero-Egress Browser Runtime

**Paper:** *Zero-Egress Browser Inference for Medical Imaging: Cross-Device Numerical Fidelity, Failure Modes, and FHIR R4-Formatted Reporting* (MIDL 2027 Special Track: Clinical Translation & Validation)  
**Authors:** Adriano Retondo, Guilherme Alberto Sousa Ribeiro, Luan Oliveira da Silva, Gustavo Sampaio Lima, Catarina Victória Nascimento de Oliveira, Joselisa Péres Queiroz de Paiva — *Banco de Imagens e Algoritmos (BCIM), Hospital Israelita Albert Einstein (PROADI-SUS), São Paulo, Brazil*  
**License:** Apache-2.0

> **Research Prototype Disclaimer:** `Zero-Egress Browser Runtime` is a non-cleared, non-medical-device technical validation platform intended strictly for offline research, cross-runtime numerical fidelity auditing, and clinician-in-the-loop workflow prototyping. It is **not** connected to RNDS or production PACS, does **not** certify regulatory/LGPD/HIPAA compliance, and does **not** establish clinical diagnostic effectiveness.

---

## 1. Overview

`Zero-Egress Browser Runtime` is a model-agnostic, browser-native runtime for 2D and 3D medical imaging inference built entirely on open web standards:

- **Raw-Image Zero-Egress Architecture:** All 2D radiographs, clinical skin photographs, and 3D head CT DICOM volumes are decoded, preprocessed, inferred, and post-processed inside the client browser sandbox under Cross-Origin Isolation (`COOP: same-origin`, `COEP: require-corp`), with **zero third-party CDN assets** and **zero raw pixel/DICOM egress** (verified empirically via headless Playwright network auditing).
- **Execution-Tier Safety (`UniversalEdgeEngine`):** Uses vendored ONNX Runtime Web `v1.18.0` (`ort.min.js` + `ort-wasm-simd-threaded.wasm`) with FP32 CPU WASM SIMD-first routing (`proxy=true`, `N_threads = min(4, hardwareConcurrency)`), eliminating mobile WebGL FP16 precision drift and supporting explicit `?mode=2d` gating on memory-constrained mobile devices.
- **On-Demand OTA Model Governance:** `GET /api/model-registry` serves artifact metadata and SHA-256 digests (`cache: no-store`); the browser validates downloaded and `IndexedDB`-cached buffers via native **WebCrypto SHA-256** prior to ONNX session compilation (fail-closed on digest mismatch).
- **3D Web Studio (PoC):** Browser-side DICOM parsing (Explicit/Implicit VR, JPEG Lossless), Hounsfield windowing (`[-15, 100]` HU), fixed-grid `256^3` resampling, 3D morphological filtering (`Morphology3D`), watertight Dual SurfaceNets + Taubin smoothing (`MarchingCubes3D`), WebGL rendering, and `NIfTI-1` export (`16 MiB`).
- **Local HL7 FHIR R4 Technical Bundles:** `FhirRndsBuilder` serializes HL7 FHIR R4-formatted technical result bundles (`4.9–7.9 kB`) locally with RadLex, LOINC, SNOMED CT vocabularies and WebCrypto SHA-256 fingerprints (offline local serialization only; no external RNDS/PACS transmission).

---

## 2. Repository Structure

```text
zero-egress-browser-runtime/
├── run_poc.py                           # Multi-threaded static HTTP/HTTPS server with COOP/COEP headers & --public-only allowlist
├── edge_server_services.py              # Fail-closed OTA SHA-256 model registry, series listing, benchmark telemetry persistence
├── index.html                           # Multimodal 2D/3D browser runtime UI (offline sandbox)
├── benchmark.html                       # Standardized cross-device / cross-provider in-browser benchmark suite
├── ranking.html                         # Local benchmark telemetry explorer
├── static/
│   ├── css/styles.css                   # UI stylesheet
│   ├── js/                              # Frontend modules + vendored ONNX Runtime Web v1.18.0 (CDN-free)
│   ├── models/README.md                 # Expected ONNX artifact contracts & full SHA-256 digests (weights governed internally)
│   ├── cohort30-manifest.json           # Complete N=30 open-access Cohort-30 manifest (NLM Montgomery, ISIC CC-0, TCIA)
│   ├── exams-manifest.json              # Open-access demo study manifest
│   └── example_exams/                   # Lightweight public-domain / CC-0 2D demo samples + TCIA license & fetch guide
├── benchmarks/                          # Sanitized official audited browser benchmark logs (72 official logs + pilot ablations)
├── experiments/                         # Reference PyTorch/Keras/Python-ORT baseline JSONs & Playwright zero-egress audit log
├── scripts/
│   ├── consolidar_benchmarks_midl.py    # Fail-closed audit consolidator reproducing all metrics, LaTeX tables, and Figures 1–3
│   ├── export_self_contained_models.py  # Parameterized ONNX packaging helper (Thorax 2D / Neuro 3D)
│   └── export_melanoma_onnx.py          # Parameterized ONNX packaging helper (Skin 2D)
└── tests/
    ├── test_server_api.py               # Python unit & live HTTP/HTTPS COOP/COEP + --public-only security tests
    ├── test_consolidar_benchmarks.py    # Consolidator & 3D FNV-1a fail-closed parity audit tests
    ├── test_zero_egress_network.py      # Automated headless Playwright network-egress audit (0 external origins, 0 B raw pixel egress)
    ├── test_bench_utils.mjs             # Node.js unit tests (statistics, FNV-1a, Morphology3D, NIfTI-1, FHIR R4)
    ├── test_neuro_cdss.mjs              # Node.js unit tests (volumetric biomarkers & FHIR serialization)
    └── test_ranking.mjs                 # Node.js unit tests (benchmark ranking aggregation)
```

---

## 3. Data & Model Governance (Sanitized Public Release)

To respect patient privacy, institutional IRB governance, and proprietary model ownership:
- **Zero institutional patient data** are distributed in this repository (the institutional 57-slice and 567-slice head CTs and institutional 2D images are excluded).
- **Pre-trained BCIM ONNX weights** (`torax_cxr_selfcontained.onnx`, `melanoma_clinical_selfcontained.onnx`, `neuro_ct_selfcontained.onnx`) are governed internally and excluded from Git; see [`static/models/README.md`](static/models/README.md) for exact input/output contracts and expected SHA-256 digests.
- **Open-access Cohort-30** (`N = 30`: 10 NLM Montgomery CXRs, 10 ISIC CC-0 skin photos, 10 TCIA head CTs) is fully indexed in [`static/cohort30-manifest.json`](static/cohort30-manifest.json); see [`static/example_exams/README.md`](static/example_exams/README.md).
- All benchmark telemetry logs in `benchmarks/` and `experiments/` have been sanitized to remove local LAN IPs, personal tunnel domains, hostnames, and absolute workstation paths while preserving every numerical timing, probability, and 3D `FNV-1a` mask fingerprint verbatim.

---

## 4. Reproducing Audit & Consolidation Results (No Private Weights Required)

All consolidated metrics across **28 devices, 6 OS–ISA platforms, 3 browser engines, and 72 audited logs**, plus all LaTeX tables and Figures 1–3, can be reproduced directly from this repository:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Run fail-closed consolidator (regenerates outputs/tables/*.tex, outputs/figures/*.pdf|png, and metrics JSON)
python scripts/consolidar_benchmarks_midl.py

# 2. Run Python unit, HTTP/HTTPS security, and consolidator parity tests
pytest tests/ -v

# 3. Run JavaScript domain unit tests (Node.js >= 20)
node --test tests/test_bench_utils.mjs tests/test_neuro_cdss.mjs tests/test_ranking.mjs
```

---

## 5. Running the Local Zero-Egress Browser Server & Live Benchmarks

After provisioning compatible self-contained `.onnx` models in `static/models/` (see [`static/models/README.md`](static/models/README.md)) and open-access DICOM series (see [`static/example_exams/README.md`](static/example_exams/README.md)):

```bash
# Start local server in isolated open-access mode (COOP/COEP headers on port 8002)
python run_poc.py --public-only --no-browser
```

Open in a cross-origin-isolated browser:
- **Runtime UI:** `http://127.0.0.1:8002/`
- **Single-Case Open-Access Parity:** `http://127.0.0.1:8002/benchmark.html?dataset=public`
- **Benchmark 2 (Cohort-30, N=30):** `http://127.0.0.1:8002/benchmark.html?dataset=cohort30`
- **Benchmark 3 / 5 (Execution-Tier Matrix, locked `wasm-first`):** `http://127.0.0.1:8002/benchmark.html?dataset=tiers&skip_webgl=skin` (append `&mode=2d` on memory-constrained mobile devices)

### Running the Headless Playwright Zero-Egress Network Audit

With Playwright Chromium installed (`playwright install chromium`) and ONNX/TCIA assets provisioned (or pointed via `ZERO_EGRESS_MODELS_DIR` and `ZERO_EGRESS_EXAMS_DIR`):

```bash
pytest tests/test_zero_egress_network.py -v
```

---

## 6. Key Audited Technical Findings (Summary)

- **Execution-Provider Safety:** Mobile WebGL 2.0 FP16 shader drift on ARM Mali-G610 flipped 7/10 borderline dermatological predictions (Chrome `3/10`, Firefox `0/10`); enforcing CPU WASM SIMD FP32-first routing restored `10/10` top-1 concordance (`Δp_max <= 1.1e-4` across all `26/26` held-out multi-OS configurations) and outperformed WebGL on 4/6 laboratory devices.
- **3D Volumetric Parity:** `22/26` held-out configurations completed fixed-grid `256^3` 3D head CT segmentation (4 restricted to `2d_only` under mobile RAM ceilings), with `22/22` producing identical 32-bit `FNV-1a` binarized-mask fingerprints across all 10 TCIA CTs.
- **Platform Preprocessing Gate:** Apple CoreGraphics HTML5 Canvas PNG downsampling shifted chest radiograph `CXR-09` across the `0.40` threshold (`0.447 -> 0.384`, `9/10` concordance in all 5/5 iOS WebKit runs), establishing a deployment gate requiring deterministic pure-WASM image decoding before operational iOS 2D screening.
- **Network Boundary Audit:** Headless Playwright auditing recorded `80` same-origin requests (`79` GETs + `1` `5,978 B` benchmark telemetry POST), `0` external origins, `0` WebSockets, and `0 B` of raw image or DICOM egress.

---

## 7. License

Released under the [Apache License 2.0](LICENSE).
