# Self-Contained ONNX Model Provisioning

The three pre-trained research models evaluated in the study are the **intellectual property of the Brazilian Ministry of Health** and are **not publicly available at this time** (non-cleared, non-medical-device research models).

## Expected Artifacts & Verified WebCrypto SHA-256 Digests

Authorized researchers with access to the model weights—or users evaluating compatible custom self-contained FP32 ONNX models—can place `.onnx` artifacts in this directory (`static/models/`) to enable live in-browser inference and Playwright zero-egress auditing:

| Workload | Filename | Version | Input Tensor | Exact Size (Bytes) | Verified SHA-256 Digest |
| :--- | :--- | :--- | :--- | ---: | :--- |
| **Thorax 2D** | `torax_cxr_selfcontained.onnx` | `v2.0.0` | `[1, 3, 512, 512]` | `50,959,280` | `69851e815896d6cd53066ad519fb9e0eb1e2b262d89bff273930405da4be00b2` |
| **Skin 2D** | `melanoma_clinical_selfcontained.onnx` | `v1.0.0` | `[1, 380, 380, 3]` | `79,739,379` | `4a07aa6c2a3a21242b546b089736fcd044e98e89387d84b0316757db4ce9c64f` |
| **Neuro 3D** | `neuro_ct_selfcontained.onnx` | `v1.2.0` | `[1, 256, 256, 256, 1]` | `23,792,413` | `218d357abe420d052940f6627810742afba37759fb221268d09947e331b0dd16` |

## Instant Public Non-Clinical Smoke-Test Models (For Reviewers)

To test live in-browser 2D/3D WASM SIMD execution, WebCrypto SHA-256 OTA verification, SurfaceNets 3D meshing, FHIR R4 serialization, and deterministic WebGL failure modes (`ReduceSum v14` and `5D Conv`) **without** Ministry of Health weights, run:

```bash
python scripts/build_public_smoke_models.py --with-dicom-phantom
```

This generates three lightweight (`< 5 KB` each) Apache-2.0 non-clinical FP32 ONNX models directly into `static/models/` (refusing to overwrite any existing `> 1 MB` study checkpoint unless `--force` is passed), clearly marked `*-smoke` in `metadata_props`.

## Packaging Custom ONNX Models

`Zero-Egress Browser Runtime` is model-agnostic: any ONNX model conforming to the self-contained Protobuf `metadata_props` contract can be packaged using:

```bash
THORAX_SRC_ONNX=/path/to/raw_thorax.onnx NEURO_SRC_ONNX=/path/to/raw_neuro.onnx python scripts/export_self_contained_models.py
MELANOMA_WEIGHTS_H5=/path/to/keras_weights.h5 python scripts/export_melanoma_onnx.py
```

The OTA endpoint (`GET /api/model-registry`) dynamically computes SHA-256 digests over all `.onnx` artifacts staged in `static/models/`, and the browser client enforces fail-closed WebCrypto SHA-256 verification prior to ONNX Runtime Web session compilation.
