# Zero-Egress Browser Runtime

**Paper:** *Zero-Egress Browser Inference for Medical Imaging: Cross-Device Numerical Fidelity, Runtime Discrepancies, and Operational Boundaries* (MIDL 2027 Special Track: Clinical Translation & Validation)  
**Authors:** Adriano Retondo, Guilherme Alberto Sousa Ribeiro, Luan Oliveira da Silva, Gustavo Sampaio Lima, Catarina Victória Nascimento de Oliveira, Joselisa Péres Queiroz de Paiva — *Image Department, Hospital Israelita Albert Einstein, São Paulo, Brazil; Institute of Mathematical and Computer Sciences (ICMC), University of São Paulo (USP), São Carlos, Brazil*  
**Funding:** Program for Support to the Institutional Development of the Unified Health System (Proadi-SUS, 01/2024; NUP: 25000.156740/2023-25) in collaboration with Hospital Israelita Albert Einstein, as part of the Proadi-SUS Imaging Bank project  
**License:** Apache-2.0

> **Research Prototype Disclaimer:** `Zero-Egress Browser Runtime` is a non-cleared, non-medical-device technical validation platform intended strictly for offline research, cross-runtime numerical fidelity auditing, and clinician-in-the-loop workflow prototyping. It is **not** connected to RNDS or production PACS, does **not** certify regulatory/LGPD/HIPAA compliance, and does **not** establish clinical diagnostic effectiveness.

---

## Reviewer Quickstart (2-Minute End-to-End Verification — No Private Weights Needed)

Reviewers can reproduce **both** the manuscript's consolidated tables/figures **and** live in-browser 2D/3D execution + zero-egress auditing without Ministry of Health weights or external dataset downloads:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Regenerate all manuscript LaTeX tables, Figures 1–3, and fail-closed 3D FNV-1a audit from the 72 sanitized logs
python scripts/consolidar_benchmarks_midl.py

# 2. Run Python unit, HTTP/HTTPS COOP-COEP security, consolidator, and public smoke E2E tests
#    (install Chromium once via `playwright install chromium` to also execute live browser zero-egress tests)
pytest tests/ -v

# 3. Run JavaScript domain unit tests (Node.js >= 20)
node --test tests/test_bench_utils.mjs tests/test_neuro_cdss.mjs tests/test_ranking.mjs

# 4. (Optional) Interactive live browser demo with lightweight public non-clinical smoke-test ONNX models + synthetic CT phantom
python scripts/build_public_smoke_models.py --with-dicom-phantom
python run_poc.py --no-browser
# Open http://127.0.0.1:8002/ (clinical UI) or http://127.0.0.1:8002/benchmark.html?dataset=public
```

> **Note on Public Smoke-Test Models:** `scripts/build_public_smoke_models.py` generates three tiny (`< 5 KB` each) Apache-2.0 **non-clinical** FP32 ONNX models + a 42-slice mathematical ellipsoid CT phantom matching the exact I/O contracts, `metadata_props`, and WebGL failure operators (`ReduceSum v14` and `5D Conv`). They allow reviewers to inspect live 2D/3D WASM SIMD execution, WebCrypto SHA-256 OTA verification, watertight SurfaceNets meshes, NIfTI-1 export, FHIR R4 serialization, and zero-egress network isolation without redistributing Ministry of Health checkpoints or patient data.

---

## 1. Overview

`Zero-Egress Browser Runtime` is a model-agnostic, browser-native runtime for 2D and 3D medical imaging inference built entirely on open web standards:

- **Raw-Image Zero-Egress Architecture:** All 2D radiographs, clinical skin photographs, and 3D head CT DICOM volumes are decoded, preprocessed, inferred, and post-processed inside the client browser sandbox under Cross-Origin Isolation (`COOP: same-origin`, `COEP: require-corp`), with **zero third-party CDN assets** and **zero raw pixel/DICOM egress** (audited empirically in `benchmark.html` via headless Playwright).
- **Deployment Safety (`UniversalEdgeEngine`):** Uses vendored ONNX Runtime Web `v1.18.0` (`ort.min.js` + `ort-wasm-simd-threaded.wasm`) with FP32 CPU WASM SIMD-first routing (`proxy=true`, `N_threads = min(4, hardwareConcurrency)`), mitigating mobile WebGL FP16 precision drift on tested devices and supporting explicit `?mode=2d` gating on memory-constrained mobile devices.
- **On-Demand OTA Model Governance:** `GET /api/model-registry` serves artifact metadata and SHA-256 digests (`cache: no-store`); the browser validates downloaded and `IndexedDB`-cached buffers via native **WebCrypto SHA-256** prior to ONNX session compilation (fail-closed on digest mismatch).
- **3D Web Studio (PoC):** Browser-side DICOM parsing (Explicit/Implicit VR, JPEG Lossless), Hounsfield windowing (`[-15, 100]` HU), fixed-grid `256^3` resampling, 3D morphological filtering (`Morphology3D`), watertight Dual SurfaceNets + Taubin smoothing (`MarchingCubes3D`), WebGL rendering, and `NIfTI-1` export (`16 MiB`).
- **Local HL7 FHIR R4 Technical Bundles:** `FhirRndsBuilder` serializes HL7 FHIR R4-formatted technical result bundles (`4.9–7.9 kB`) locally with RadLex, LOINC, SNOMED CT vocabularies and WebCrypto SHA-256 digests (offline local serialization only; no external RNDS/PACS transmission).

---

## 2. Repository Structure

```text
zero-egress-browser-runtime/
├── run_poc.py                           # Multi-threaded static HTTP/HTTPS server with COOP/COEP headers & --public-only allowlist
├── edge_server_services.py              # Fail-closed OTA SHA-256 model registry, series listing, benchmark telemetry persistence
├── index.html                           # Multimodal 2D/3D browser runtime UI (offline sandbox; no telemetry endpoint invoked)
├── benchmark.html                       # Standardized cross-device / cross-provider in-browser benchmark suite
├── ranking.html                         # Local benchmark telemetry explorer
├── static/
│   ├── css/styles.css                   # UI stylesheet
│   ├── js/                              # Frontend modules + vendored ONNX Runtime Web v1.18.0 (CDN-free)
│   ├── models/README.md                 # Expected ONNX artifact contracts & full SHA-256 digests (Ministry of Health IP; weights not public)
│   ├── cohort30-manifest.json           # Complete N=30 open-access Cohort-30 manifest (NLM Montgomery, ISIC CC-0, TCIA)
│   ├── exams-manifest.json              # Open-access demo study manifest
│   └── example_exams/                   # Lightweight public-domain / CC-0 2D demo samples + TCIA license & fetch guide
├── benchmarks/                          # Sanitized official audited browser benchmark logs (72 official logs + pilot ablations)
├── experiments/                         # Reference PyTorch/Keras/Python-ORT baseline JSONs, Playwright zero-egress audit log
│   └── ios_cxr09_ablation/              # Controlled CXR-09 iOS Safari/Chrome vs. Desktop/PIL tensor-isolation JSONs
├── scripts/
│   ├── consolidar_benchmarks_midl.py    # Fail-closed audit consolidator reproducing all metrics, LaTeX tables, and Figures 1–3
│   ├── build_public_smoke_models.py     # Generates lightweight public non-clinical ONNX smoke models + synthetic 42f CT phantom
│   ├── export_self_contained_models.py  # Parameterized ONNX packaging helper (Thorax 2D / Neuro 3D)
│   └── export_melanoma_onnx.py          # Parameterized ONNX packaging helper (Skin 2D)
└── tests/
    ├── test_server_api.py               # Python unit & live HTTP/HTTPS COOP/COEP + --public-only security tests
    ├── test_consolidar_benchmarks.py    # Consolidator & 3D FNV-1a fail-closed parity audit tests
    ├── test_public_smoke_e2e.py         # Standalone Playwright E2E zero-egress audit (`index.html` + `benchmark.html` + WebGL failure repro) using public smoke models
    ├── test_zero_egress_network.py      # Automated headless Playwright network-egress audit with official study models & TCIA 42f CT
    ├── test_bench_utils.mjs             # Node.js unit tests (statistics, FNV-1a, Morphology3D, NIfTI-1, FHIR R4)
    ├── test_neuro_cdss.mjs              # Node.js unit tests (volumetric biomarkers & FHIR serialization)
    └── test_ranking.mjs                 # Node.js unit tests (benchmark ranking aggregation)
```

---

## 3. Data & Model Governance (Sanitized Public Release)

To respect patient privacy, institutional IRB governance, and model intellectual property:
- **Zero institutional patient data** are distributed in this repository (the institutional 57-slice and 567-slice head CTs and institutional 2D images are excluded).
- **Model weights (`torax_cxr_selfcontained.onnx`, `melanoma_clinical_selfcontained.onnx`, `neuro_ct_selfcontained.onnx`):** The three pre-trained research models evaluated in the study are the **intellectual property of the Brazilian Ministry of Health** and are **not publicly available at this time**. See [`static/models/README.md`](static/models/README.md) for exact input/output contracts and verified SHA-256 digests.
- **Open-access Cohort-30** (`N = 30`: 10 NLM Montgomery CXRs, 10 ISIC CC-0 skin photos, 10 TCIA head CTs) is fully indexed in [`static/cohort30-manifest.json`](static/cohort30-manifest.json); see [`static/example_exams/README.md`](static/example_exams/README.md).
- All benchmark telemetry logs in `benchmarks/` and `experiments/` have been sanitized to remove local LAN IPs, personal tunnel domains, hostnames, and absolute workstation paths while preserving every numerical timing, probability, and 3D `FNV-1a` mask hash verbatim.

---

## 4. What Can Be Reproduced Without Model Weights

All consolidated metrics across **28 devices, 6 OS–ISA platforms, 3 browser engines, and 72 audited logs**, plus all LaTeX tables, Figures 1–3, and offline unit/server tests, can be reproduced directly from this repository without private weights:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 1. Run fail-closed consolidator (regenerates outputs/tables/*.tex, outputs/figures/*.pdf|png, and metrics JSON)
python scripts/consolidar_benchmarks_midl.py

# 2. Run Python unit, HTTP/HTTPS security, and consolidator parity tests
#    (Playwright E2E test skips cleanly when ONNX weights are not provisioned)
pytest tests/ -v

# 3. Run JavaScript domain unit tests (Node.js >= 20)
node --test tests/test_bench_utils.mjs tests/test_neuro_cdss.mjs tests/test_ranking.mjs
```

---

## 5. Running Live Browser Inference & Playwright Audit (Requires Model Weights)

Repeating inference with the three study models requires authorized access to the Brazilian Ministry of Health model weights (or compatible custom ONNX models staged in `static/models/`, see [`static/models/README.md`](static/models/README.md)) and open-access DICOM series (see [`static/example_exams/README.md`](static/example_exams/README.md)):

```bash
# Start local server in isolated open-access mode (COOP/COEP headers on port 8002)
python run_poc.py --public-only --no-browser
```

Open in a cross-origin-isolated browser:
- **Runtime UI:** `http://127.0.0.1:8002/`
- **Single-Case Open-Access Parity:** `http://127.0.0.1:8002/benchmark.html?dataset=public`
- **Benchmark 2 (Cohort-30, N=30):** `http://127.0.0.1:8002/benchmark.html?dataset=cohort30`
- **Benchmark 3 / 5 (Provider Matrix, locked `wasm-first`):** `http://127.0.0.1:8002/benchmark.html?dataset=tiers&skip_webgl=skin` (append `&mode=2d` on memory-constrained mobile devices)

### Headless Playwright Zero-Egress Network Audit

With Playwright Chromium installed (`playwright install chromium`) and ONNX/TCIA assets provisioned (or pointed via `ZERO_EGRESS_MODELS_DIR` and `ZERO_EGRESS_EXAMS_DIR`):

```bash
pytest tests/test_zero_egress_network.py -v
```

---

## 6. Key Audited Technical Findings (Summary)

- **Precision & Provider Safety:** Mobile WebGL 2.0 FP16 shader drift on ARM Mali-G610 inverted 7/10 borderline out-of-domain ISIC skin predictions (Chrome `3/10`, Firefox `0/10`; median top-two Softmax margin `0.0133`); enforcing CPU WASM SIMD FP32-first routing restored `10/10` top-1 concordance on that device and dataset (`Δp_max <= 1.1e-4` across all `26/26` held-out multi-OS configurations) and outperformed WebGL on 4/6 laboratory devices.
- **3D Volumetric Parity:** On 22 previously untested devices (`26` device–browser combinations reusing Cohort-30), `22/26` configurations completed fixed-grid `256^3` 3D head CT segmentation (`4/26` restricted to `2d_only` under mobile memory limits), with all `22/22` completed configurations producing identical 32-bit `FNV-1a` binarized-mask hashes across all 10 TCIA CTs (`DSC >= 0.99999`, `<= 2` brain / `1` ventricular boundary voxel vs. native Keras).
- **iOS Preprocessing Discrepancy (Causally Isolated):** Independently of FP32 precision, iOS WebKit HTML5 Canvas preprocessing lowered chest radiograph `CXR-09` across the `0.40` threshold (`0.4475` native PyTorch / `0.4467` non-iOS browsers -> `0.3843` in all `5/5` iOS WebKit runs, `9/10` concordance). Controlled tensor-isolation ablations on both iOS Safari and iOS Chrome (`experiments/ios_cxr09_ablation/`) confirmed bit-identical altered Canvas tensors (`SHA-256 d78fb1ab...`, `62.0%` elements differing from Desktop Chrome), while injecting the fixed Desktop tensor restored `0.4467` (`Δp_max = 0.000000`) and injecting the PIL tensor yielded `0.4475` (`Δp_max = 1e-6`), motivating a recommended platform gate blocking iOS 2D Canvas screening until deterministic pure-WASM decoding and resizing are validated.
- **Network Boundary Audit:** Headless Playwright auditing of `benchmark.html` (`public_only` mode) recorded `80` same-origin requests (`79` GETs + `1` `5,978 B` benchmark telemetry POST to `/api/save-benchmark`), `0` external origins, `0` WebSockets, and `0 B` of raw image or DICOM egress. Static code inspection confirms `index.html` invokes no telemetry endpoint.

---

## 7. MIDL Reproducibility Checklist Summary

| MIDL Reproducibility Criterion | Status | Location / Notes |
| :--- | :--- | :--- |
| **Public Code & Evaluation Scripts** | Yes (Apache-2.0) | Full browser runtime (`static/js/`, `run_poc.py`, `edge_server_services.py`), ONNX packaging scripts (`scripts/`), fail-closed consolidator (`scripts/consolidar_benchmarks_midl.py`), and unit/audit test suites (`tests/`). |
| **Dependencies & Environment** | Yes | [`requirements.txt`](requirements.txt) (Python ≥ 3.10), Node.js ≥ 20 for JS unit tests, and vendored ONNX Runtime Web `v1.18.0` under `static/js/`. |
| **Reproducible Tables & Figures** | Yes (without weights) | `python scripts/consolidar_benchmarks_midl.py` regenerates all manuscript LaTeX tables and Figures 1–3 directly from the 72 sanitized audited logs in `benchmarks/` and reference JSONs in `experiments/`. |
| **Datasets** | Public (`Cohort-30`) / Restricted (2 institutional CTs) | Complete manifest of all `N = 30` open-access studies in [`static/cohort30-manifest.json`](static/cohort30-manifest.json) (NLM Montgomery Public Domain, ISIC CC-0, TCIA CC BY 3.0/4.0; see [`static/example_exams/README.md`](static/example_exams/README.md)). Two retrospective institutional head CTs are excluded for patient/IRB governance. |
| **Pre-Trained Model Weights** | Not public (Ministry of Health IP) | The three evaluated research models are intellectual property of the Brazilian Ministry of Health and are not publicly distributed at this time; exact tensor contracts and 64-character SHA-256 digests are published in [`static/models/README.md`](static/models/README.md). |

---

## 8. License

Released under the [Apache License 2.0](LICENSE).
