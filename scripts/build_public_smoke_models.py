#!/usr/bin/env python3
"""
Build lightweight public non-clinical smoke-test ONNX models and an optional
synthetic 42-slice head CT DICOM phantom for instant end-to-end reviewer verification.

Zero-Egress Browser Runtime — MIDL 2027 (Apache-2.0)

Why this script exists:
- The three study checkpoints evaluated in the manuscript are the intellectual
  property of the Brazilian Ministry of Health and cannot be redistributed publicly.
- This generator builds three tiny (< 50 KB total), deterministic FP32 ONNX models
  using only `onnx` and `numpy` (no private weights, no external downloads) that
  conform 100% to the runtime's input/output tensor contracts, Protobuf
  `metadata_props`, and key execution-provider operators:
    1. `torax_cxr_selfcontained.onnx`  ([1, 3, 512, 512] -> [1, 10] + [1, 9, 16, 16])
       Includes an opset-14 `ReduceSum` with tensor-based axes, reproducing the
       deterministic WebGL 2.0 failure mode while running cleanly in WASM SIMD FP32.
    2. `melanoma_clinical_selfcontained.onnx` ([1, 380, 380, 3] -> [1, 4] Softmax)
       Uses standard 2D `Conv` + `GlobalAveragePool` + `Softmax`, compatible with
       both WebGL 2.0 and WASM SIMD FP32.
    3. `neuro_ct_selfcontained.onnx` ([1, 256, 256, 256, 1] -> [1, 256, 256, 256, 3])
       Includes a genuine 5D `Conv` (1x1x1) + `Softmax`, reproducing the deterministic
       WebGL 2.0 `"2-dimensional conv only"` failure mode while segmenting the
       synthetic head CT phantom into concentric brain + bilateral ventricle masks
       suitable for Morphology3D, watertight Dual SurfaceNets, NIfTI-1, and FHIR R4.

WARNING:
  These generated artifacts are STRICTLY NON-CLINICAL SMOKE-TEST MODELS for
  verifying the browser runtime, WebCrypto SHA-256 OTA verification, WebGL vs.
  WASM routing, 3D mesh/NIfTI/FHIR pipelines, and Playwright zero-egress auditing.
  They do NOT reproduce the clinical probabilities or latencies of the Ministry of
  Health study checkpoints.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import struct
from pathlib import Path
from typing import Dict

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = REPO_ROOT / "static" / "models"
DEFAULT_PHANTOM_DIR = REPO_ROOT / "example_exams" / "TC_Cranio" / "Series_TCIA_AntiPD1_HeadCT_42f"
PHANTOM_MARKER = ".synthetic_smoke_phantom"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _guard_not_overwriting_real_weights(out_path: Path, force: bool) -> None:
    """Refuse to overwrite full-size (> 1 MB) study ONNX checkpoints unless --force."""
    if out_path.is_file() and out_path.stat().st_size > 1_000_000 and not force:
        raise FileExistsError(
            f"Refusing to overwrite large existing ONNX file ({out_path.stat().st_size:,} B): {out_path}\n"
            "Pass --force or choose a separate --models-dir to keep study checkpoints untouched."
        )


def _attach_metadata(model: onnx.ModelProto, metadata: Dict[str, str]) -> None:
    del model.metadata_props[:]
    for key, value in metadata.items():
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = value


def build_smoke_thorax(models_dir: Path, force: bool = False) -> Path:
    """Build Thorax 2D smoke model ([1,3,512,512] -> clinical_probabilities [1,10], maps [1,9,16,16])."""
    out_path = models_dir / "torax_cxr_selfcontained.onnx"
    _guard_not_overwriting_real_weights(out_path, force=force)

    rng = np.random.default_rng(202701)
    conv_w = (rng.normal(0.0, 0.08, size=(9, 3, 3, 3))).astype(np.float32)
    conv_b = np.array([-0.55, -0.45, -0.50, -0.40, -0.52, -0.65, -0.35, -0.30, -0.48], dtype=np.float32)

    w_init = numpy_helper.from_array(conv_w, name="smoke_conv_w")
    b_init = numpy_helper.from_array(conv_b, name="smoke_conv_b")
    axes_hw = helper.make_tensor("reduce_axes_hw", TensorProto.INT64, [2], [2, 3])
    inv_256 = helper.make_tensor("inv_256", TensorProto.FLOAT, [1], [1.0 / 256.0])

    # Post-processing constants matching export_self_contained_models.py verbatim
    idx_opac = helper.make_tensor("idx_opac", TensorProto.INT64, [1], [6])
    idx_lesao = helper.make_tensor("idx_lesao", TensorProto.INT64, [1], [7])
    weight_opac = helper.make_tensor("weight_opac", TensorProto.FLOAT, [1, 1], [0.35])
    weight_lesao = helper.make_tensor("weight_lesao", TensorProto.FLOAT, [1, 1], [0.65])

    nodes = [
        helper.make_node(
            "Conv",
            inputs=["input", "smoke_conv_w", "smoke_conv_b"],
            outputs=["maps"],
            name="Smoke_SpatialConv",
            kernel_shape=[3, 3],
            strides=[32, 32],
            pads=[1, 1, 1, 1],
        ),
        # Deliberate opset-14 ReduceSum with tensor axes input (reproduces WebGL 2.0 failure mode)
        helper.make_node(
            "ReduceSum",
            inputs=["maps", "reduce_axes_hw"],
            outputs=["maps_sum"],
            name="Smoke_PCAM_ReduceSum_v14",
            keepdims=0,
        ),
        helper.make_node("Mul", inputs=["maps_sum", "inv_256"], outputs=["logits"], name="Smoke_MeanLogits"),
        helper.make_node("Sigmoid", inputs=["logits"], outputs=["probabilities_9"], name="PostProc_Sigmoid"),
        helper.make_node("Gather", inputs=["probabilities_9", "idx_opac"], outputs=["p_opac_raw"], name="Gather_Opacidade", axis=1),
        helper.make_node("Gather", inputs=["probabilities_9", "idx_lesao"], outputs=["p_lesao_raw"], name="Gather_Lesao", axis=1),
        helper.make_node("Mul", inputs=["p_opac_raw", "weight_opac"], outputs=["weighted_opac"], name="Mul_Opacidade"),
        helper.make_node("Mul", inputs=["p_lesao_raw", "weight_lesao"], outputs=["weighted_lesao"], name="Mul_Lesao"),
        helper.make_node("Add", inputs=["weighted_lesao", "weighted_opac"], outputs=["score_tb"], name="Add_Score_Triage"),
        helper.make_node("Concat", inputs=["probabilities_9", "score_tb"], outputs=["clinical_probabilities"], name="Concat_Clinical_Probabilities", axis=1),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="PublicSmokeThorax2D",
        inputs=[helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 512, 512])],
        outputs=[
            helper.make_tensor_value_info("clinical_probabilities", TensorProto.FLOAT, [1, 10]),
            helper.make_tensor_value_info("maps", TensorProto.FLOAT, [1, 9, 16, 16]),
        ],
        initializer=[w_init, b_init, axes_hw, inv_256, idx_opac, idx_lesao, weight_opac, weight_lesao],
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    model.ir_version = 8
    _attach_metadata(
        model,
        {
            "model_name": "Public-Smoke-Thorax2D-NonClinical",
            "version": "2.0.0-smoke",
            "description": "PUBLIC NON-CLINICAL SMOKE-TEST MODEL (not Ministry of Health study weights); matches Thorax 2D I/O contract and ReduceSum v14 operator.",
            "modality": "CR,DX",
            "body_part": "CHEST",
            "dimensionality": "2D",
            "preferred_ep": "wasm,webgl,webgpu",
            "input_tensor_name": "input",
            "input_shape": "1,3,512,512",
            "input_normalization": "(pixel - 128.0) / 64.0",
            "output_probabilities_name": "clinical_probabilities",
            "output_maps_name": "maps",
            "classes": "Atelectasia,Cardiomegalia,Alargamento Mediastino,Consolidação,Edema Pulmonar,Pneumotórax,Opacidade Pulmonar,Lesão Pulmonar,Derrame Pleural,Tuberculose (Escore Composto)",
            "radlex_codes": "RID28493,RID5791,RID28530,RID43255,RID4866,RID5352,RID28530,RID38780,RID34539,RID39500",
            "loinc_codes": "18748-4",
            "thresholds": "0.42,0.48,0.45,0.46,0.44,0.35,0.45,0.40,0.42,0.40",
            "snomed_ct_codes": "49436004,8186001,2717009,40974000,195662009,36118008,278500003,300958000,60046008,56717001",
            "institution": "Zero-Egress Browser Runtime — Public Smoke-Test Artifact (Apache-2.0)",
            "project": "MIDL 2027 Reproducibility Smoke Test",
        },
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))
    return out_path


def build_smoke_skin(models_dir: Path, force: bool = False) -> Path:
    """Build Skin 2D smoke model ([1,380,380,3] -> clinical_probabilities [1,4] Softmax)."""
    out_path = models_dir / "melanoma_clinical_selfcontained.onnx"
    _guard_not_overwriting_real_weights(out_path, force=force)

    rng = np.random.default_rng(202702)
    conv_w = (rng.normal(0.0, 0.12, size=(4, 3, 3, 3))).astype(np.float32)
    conv_b = np.array([-0.20, -0.10, 0.45, -0.15], dtype=np.float32)

    w_init = numpy_helper.from_array(conv_w, name="skin_conv_w")
    b_init = numpy_helper.from_array(conv_b, name="skin_conv_b")

    nodes = [
        helper.make_node("Transpose", inputs=["input_image"], outputs=["x_nchw"], name="NHWC_to_NCHW", perm=[0, 3, 1, 2]),
        helper.make_node(
            "Conv",
            inputs=["x_nchw", "skin_conv_w", "skin_conv_b"],
            outputs=["feat"],
            name="Smoke_SkinConv2D",
            kernel_shape=[3, 3],
            strides=[4, 4],
            pads=[1, 1, 1, 1],
        ),
        helper.make_node("GlobalAveragePool", inputs=["feat"], outputs=["pooled"], name="Smoke_GAP"),
        helper.make_node("Flatten", inputs=["pooled"], outputs=["logits"], name="Smoke_Flatten", axis=1),
        helper.make_node("Softmax", inputs=["logits"], outputs=["clinical_probabilities"], name="Smoke_Softmax", axis=1),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="PublicSmokeSkin2D",
        inputs=[helper.make_tensor_value_info("input_image", TensorProto.FLOAT, [1, 380, 380, 3])],
        outputs=[helper.make_tensor_value_info("clinical_probabilities", TensorProto.FLOAT, [1, 4])],
        initializer=[w_init, b_init],
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    _attach_metadata(
        model,
        {
            "model_name": "Public-Smoke-Skin2D-NonClinical",
            "version": "1.0.0-smoke",
            "description": "PUBLIC NON-CLINICAL SMOKE-TEST MODEL (not Ministry of Health study weights); matches Skin 2D NHWC Softmax contract.",
            "modality": "XC,DM",
            "body_part": "SKIN",
            "dimensionality": "2D",
            "preferred_ep": "wasm,webgl,webgpu",
            "input_tensor_name": "input_image",
            "input_shape": "1,380,380,3",
            "input_normalization": "imagenet",
            "output_probabilities_name": "clinical_probabilities",
            "classes": "suspeita-melanoma,suspeita-pre-malignidade,suspeita-carcinoma,sem-suspeita-cancer",
            "radlex_codes": "RID38870,RID38871,RID38872,RID38873",
            "loinc_codes": "95655-7",
            "thresholds": "0.50,0.40,0.50,0.50",
            "snomed_ct_codes": "2092003,400010006,254701007,102957003",
            "institution": "Zero-Egress Browser Runtime — Public Smoke-Test Artifact (Apache-2.0)",
            "project": "MIDL 2027 Reproducibility Smoke Test",
        },
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))
    return out_path


def build_smoke_neuro(models_dir: Path, force: bool = False) -> Path:
    """
    Build Neuro 3D smoke model ([1,256,256,256,1] -> activation_26 [1,256,256,256,3]).

    Uses a real 5D Conv (kernel 1x1x1) + Softmax whose piecewise-linear logits map
    windowed [0, 255] intensities cleanly to [brain, ventricle, background]:
      - Air / outside head (x ~ 0):        z = [-14.0,  1.0, 5.0] -> background (~0.98)
      - CSF / ventricles   (x ~ 45, 5 HU): z = [  4.0, 10.0, 5.0] -> ventricle  (~0.99)
      - Brain parenchyma   (x ~ 122,40HU): z = [ 34.8, 25.4, 5.0] -> brain      (~1.00)
    Also reproduces the deterministic WebGL 2.0 `"2-dimensional conv only"` failure mode.
    """
    out_path = models_dir / "neuro_ct_selfcontained.onnx"
    _guard_not_overwriting_real_weights(out_path, force=force)

    conv3d_w = np.array([0.4, 0.2, 0.0], dtype=np.float32).reshape((3, 1, 1, 1, 1))
    conv3d_b = np.array([-14.0, 1.0, 5.0], dtype=np.float32)

    w_init = numpy_helper.from_array(conv3d_w, name="neuro_conv3d_w")
    b_init = numpy_helper.from_array(conv3d_b, name="neuro_conv3d_b")

    nodes = [
        helper.make_node("Transpose", inputs=["input_1"], outputs=["x_ncdhw"], name="NDHWC_to_NCDHW", perm=[0, 4, 1, 2, 3]),
        # Deliberate 5D Conv (reproduces WebGL 2.0 "2-dimensional conv only" failure mode)
        helper.make_node(
            "Conv",
            inputs=["x_ncdhw", "neuro_conv3d_w", "neuro_conv3d_b"],
            outputs=["logits_ncdhw"],
            name="Smoke_Conv3D_1x1x1",
            kernel_shape=[1, 1, 1],
            strides=[1, 1, 1],
            pads=[0, 0, 0, 0, 0, 0],
        ),
        helper.make_node("Softmax", inputs=["logits_ncdhw"], outputs=["probs_ncdhw"], name="Smoke_Softmax3D", axis=1),
        helper.make_node("Transpose", inputs=["probs_ncdhw"], outputs=["activation_26"], name="NCDHW_to_NDHWC", perm=[0, 2, 3, 4, 1]),
    ]

    graph = helper.make_graph(
        nodes=nodes,
        name="PublicSmokeNeuro3D",
        inputs=[helper.make_tensor_value_info("input_1", TensorProto.FLOAT, [1, 256, 256, 256, 1])],
        outputs=[helper.make_tensor_value_info("activation_26", TensorProto.FLOAT, [1, 256, 256, 256, 3])],
        initializer=[w_init, b_init],
    )

    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    model.ir_version = 8
    _attach_metadata(
        model,
        {
            "model_name": "Public-Smoke-Neuro3D-NonClinical",
            "version": "1.2.0-smoke",
            "description": "PUBLIC NON-CLINICAL SMOKE-TEST MODEL (not Ministry of Health study weights); matches Neuro 3D 256^3 contract and 5D Conv operator.",
            "modality": "CT",
            "body_part": "HEAD",
            "dimensionality": "3D",
            "preferred_ep": "wasm",
            "input_tensor_name": "input_1",
            "input_shape": "1,256,256,256,1",
            "hu_window": "width=80,center=40",
            "output_tensor_name": "activation_26",
            "classes": "Parênquima Cerebral,Sistema Ventricular,Fundo/Estruturas Ósseas",
            "radlex_codes": "RID11281,RID10363,RID39556",
            "segmentation_thresholds": "0.35,0.45,0.50",
            "metric_definitions": "brain_volume_cm3,ventricle_volume_cm3,vic_ratio_percent",
            "institution": "Zero-Egress Browser Runtime — Public Smoke-Test Artifact (Apache-2.0)",
            "project": "MIDL 2027 Reproducibility Smoke Test",
        },
    )
    onnx.checker.check_model(model)
    onnx.save(model, str(out_path))
    return out_path


# ---------------------------------------------------------------------------
# Minimal Pure-Python DICOM Part 10 Writer (Explicit VR Little Endian)
# ---------------------------------------------------------------------------

def _dcm_elem(group: int, elem: int, vr: str, value: bytes) -> bytes:
    """Encode a single Explicit VR Little Endian DICOM data element."""
    if len(value) % 2 == 1:
        pad = b"\x00" if vr in ("UI", "OB", "OW", "UN") else b" "
        value = value + pad
    if vr in ("OB", "OW", "OF", "SQ", "UT", "UN"):
        return struct.pack("<HH2sHI", group, elem, vr.encode("ascii"), 0, len(value)) + value
    return struct.pack("<HH2sH", group, elem, vr.encode("ascii"), len(value)) + value


def build_synthetic_ct_phantom(
    phantom_dir: Path,
    num_slices: int = 42,
    matrix_size: int = 256,
    force: bool = False,
) -> Path:
    """
    Generate a 42-slice synthetic head CT DICOM phantom (Explicit VR Little Endian)
    containing a concentric brain parenchyma ellipsoid (~40 HU) and bilateral
    ventricular ellipsoids (~5 HU) in air (-1000 HU).

    Zero patient data; purely mathematical ellipsoid phantom for reviewer smoke testing.
    """
    existing_dcms = list(phantom_dir.glob("*.dcm")) if phantom_dir.is_dir() else []
    if existing_dcms and not (phantom_dir / PHANTOM_MARKER).is_file() and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing real DICOM series ({len(existing_dcms)} files) in {phantom_dir}.\n"
            "Pass --dicom-dir <other_path> or --force if you intentionally want to replace it."
        )

    phantom_dir.mkdir(parents=True, exist_ok=True)
    series_uid = "1.2.826.0.1.3680043.8.498.20270001.42"
    study_uid = "1.2.826.0.1.3680043.8.498.20270001"
    pixel_spacing = 0.85  # mm (256 * 0.85 = 217.6 mm FOV)
    slice_thickness = 3.5  # mm (42 * 3.5 = 147 mm z-span)

    yy, xx = np.mgrid[0:matrix_size, 0:matrix_size].astype(np.float32)
    cy = (matrix_size - 1) / 2.0
    cx = (matrix_size - 1) / 2.0
    dy = (yy - cy) / (matrix_size * 0.34)
    dx = (xx - cx) / (matrix_size * 0.28)

    # Bilateral lateral ventricle centers in normalized slice coordinates
    vent_left_dx = (xx - (cx - matrix_size * 0.065)) / (matrix_size * 0.045)
    vent_right_dx = (xx - (cx + matrix_size * 0.065)) / (matrix_size * 0.045)
    vent_dy = (yy - cy) / (matrix_size * 0.11)

    for idx in range(num_slices):
        z_mm = round(idx * slice_thickness, 2)
        dz = (idx - (num_slices - 1) / 2.0) / (num_slices * 0.38)
        vent_dz = (idx - (num_slices - 1) / 2.0) / (num_slices * 0.18)

        # Stored int16 values with RescaleSlope=1, RescaleIntercept=0 => HU directly
        hu = np.full((matrix_size, matrix_size), -1000, dtype=np.int16)
        brain_mask = (dx * dx + dy * dy + dz * dz) <= 1.0
        vent_mask = (
            ((vent_left_dx * vent_left_dx + vent_dy * vent_dy + vent_dz * vent_dz) <= 1.0)
            | ((vent_right_dx * vent_right_dx + vent_dy * vent_dy + vent_dz * vent_dz) <= 1.0)
        ) & brain_mask

        hu[brain_mask] = 40   # Soft brain parenchyma (~40 HU -> windowed ~122)
        hu[vent_mask] = 5     # Ventricular CSF (~5 HU -> windowed ~44)

        sop_uid = f"{series_uid}.{idx + 1}"
        # File Meta Information (Group 0x0002)
        meta_body = b"".join(
            [
                _dcm_elem(0x0002, 0x0001, "OB", b"\x00\x01"),
                _dcm_elem(0x0002, 0x0002, "UI", b"1.2.840.10008.5.1.4.1.1.2"),
                _dcm_elem(0x0002, 0x0003, "UI", sop_uid.encode("ascii")),
                _dcm_elem(0x0002, 0x0010, "UI", b"1.2.840.10008.1.2.1"),
            ]
        )
        meta_group = _dcm_elem(0x0002, 0x0000, "UL", struct.pack("<I", len(meta_body))) + meta_body

        dataset = b"".join(
            [
                _dcm_elem(0x0008, 0x0020, "DA", b"20261204"),
                _dcm_elem(0x0008, 0x0060, "CS", b"CT"),
                _dcm_elem(0x0008, 0x0070, "LO", b"SYNTHETIC PHANTOM"),
                _dcm_elem(0x0008, 0x103E, "LO", b"Synthetic Head CT Phantom (Axial Soft Brain Volume)"),
                _dcm_elem(0x0010, 0x0010, "PN", b"PHANTOM^SYNTHETIC"),
                _dcm_elem(0x0010, 0x0020, "LO", b"SYNTH-CT-42"),
                _dcm_elem(0x0010, 0x0040, "CS", b"M"),
                _dcm_elem(0x0010, 0x1010, "AS", b"068Y"),
                _dcm_elem(0x0018, 0x0015, "CS", b"HEAD"),
                _dcm_elem(0x0018, 0x0050, "DS", f"{slice_thickness:.2f}".encode("ascii")),
                _dcm_elem(0x0018, 0x1210, "SH", b"STANDARD"),
                _dcm_elem(0x0020, 0x000D, "UI", study_uid.encode("ascii")),
                _dcm_elem(0x0020, 0x000E, "UI", series_uid.encode("ascii")),
                _dcm_elem(0x0020, 0x0013, "IS", str(idx + 1).encode("ascii")),
                _dcm_elem(0x0020, 0x0032, "DS", f"0.0\\0.0\\{z_mm:.2f}".encode("ascii")),
                _dcm_elem(0x0020, 0x0037, "DS", b"1\\0\\0\\0\\1\\0"),
                _dcm_elem(0x0028, 0x0002, "US", struct.pack("<H", 1)),
                _dcm_elem(0x0028, 0x0004, "CS", b"MONOCHROME2"),
                _dcm_elem(0x0028, 0x0010, "US", struct.pack("<H", matrix_size)),
                _dcm_elem(0x0028, 0x0011, "US", struct.pack("<H", matrix_size)),
                _dcm_elem(0x0028, 0x0030, "DS", f"{pixel_spacing:.3f}\\{pixel_spacing:.3f}".encode("ascii")),
                _dcm_elem(0x0028, 0x0100, "US", struct.pack("<H", 16)),
                _dcm_elem(0x0028, 0x0101, "US", struct.pack("<H", 16)),
                _dcm_elem(0x0028, 0x0102, "US", struct.pack("<H", 15)),
                _dcm_elem(0x0028, 0x0103, "US", struct.pack("<H", 1)),
                _dcm_elem(0x0028, 0x1050, "DS", b"40"),
                _dcm_elem(0x0028, 0x1051, "DS", b"80"),
                _dcm_elem(0x0028, 0x1052, "DS", b"0"),
                _dcm_elem(0x0028, 0x1053, "DS", b"1"),
                _dcm_elem(0x7FE0, 0x0010, "OW", hu.astype("<i2").tobytes()),
            ]
        )

        out_dcm = phantom_dir / f"slice_{idx + 1:04d}.dcm"
        out_dcm.write_bytes(b"\x00" * 128 + b"DICM" + meta_group + dataset)

    (phantom_dir / PHANTOM_MARKER).write_text(
        "Synthetic mathematical ellipsoid head CT phantom generated by scripts/build_public_smoke_models.py.\n"
        "Not real patient data.\n",
        encoding="utf-8",
    )
    return phantom_dir


def verify_smoke_models(models_dir: Path) -> None:
    """Run Python ONNX Runtime FP32 sanity verification across all three smoke models."""
    import onnxruntime as ort

    # 1. Thorax 2D
    sess_t = ort.InferenceSession(str(models_dir / "torax_cxr_selfcontained.onnx"), providers=["CPUExecutionProvider"])
    probs_t, maps_t = sess_t.run(None, {"input": np.zeros((1, 3, 512, 512), dtype=np.float32)})
    assert probs_t.shape == (1, 10), f"Unexpected Thorax probs shape: {probs_t.shape}"
    assert maps_t.shape == (1, 9, 16, 16), f"Unexpected Thorax maps shape: {maps_t.shape}"
    assert np.all(np.isfinite(probs_t)) and np.all((probs_t >= 0.0) & (probs_t <= 1.0))

    # 2. Skin 2D
    sess_s = ort.InferenceSession(str(models_dir / "melanoma_clinical_selfcontained.onnx"), providers=["CPUExecutionProvider"])
    probs_s = sess_s.run(None, {"input_image": np.zeros((1, 380, 380, 3), dtype=np.float32)})[0]
    assert probs_s.shape == (1, 4), f"Unexpected Skin probs shape: {probs_s.shape}"
    assert abs(float(np.sum(probs_s)) - 1.0) < 1e-5

    # 3. Neuro 3D
    sess_n = ort.InferenceSession(str(models_dir / "neuro_ct_selfcontained.onnx"), providers=["CPUExecutionProvider"])
    vol = np.zeros((1, 256, 256, 256, 1), dtype=np.float32)
    vol[0, 100:156, 100:156, 100:156, 0] = 122.0  # Brain (~40 HU)
    vol[0, 120:136, 120:136, 120:136, 0] = 44.0   # Ventricle (~5 HU)
    out_n = sess_n.run(None, {"input_1": vol})[0]
    assert out_n.shape == (1, 256, 256, 256, 3), f"Unexpected Neuro output shape: {out_n.shape}"
    # Verify tissue separation at sample voxels
    assert float(out_n[0, 10, 10, 10, 2]) > 0.90, "Air voxel should predict background"
    assert float(out_n[0, 105, 105, 105, 0]) > 0.95, "Brain voxel should predict parenchyma"
    assert float(out_n[0, 128, 128, 128, 1]) > 0.95, "CSF voxel should predict ventricle"


def build_all(
    models_dir: Path = DEFAULT_MODELS_DIR,
    with_dicom_phantom: bool = False,
    dicom_dir: Path = DEFAULT_PHANTOM_DIR,
    force: bool = False,
    verify: bool = True,
) -> Dict[str, Path]:
    models_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "thorax": build_smoke_thorax(models_dir, force=force),
        "skin": build_smoke_skin(models_dir, force=force),
        "neuro": build_smoke_neuro(models_dir, force=force),
    }
    if with_dicom_phantom:
        paths["dicom_phantom"] = build_synthetic_ct_phantom(dicom_dir, force=force)
    if verify:
        verify_smoke_models(models_dir)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate lightweight public non-clinical smoke-test ONNX models (and optional synthetic CT DICOM phantom)."
    )
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR, help="Output directory for smoke-test ONNX files.")
    parser.add_argument("--with-dicom-phantom", action="store_true", help="Also generate a 42-slice synthetic head CT DICOM phantom.")
    parser.add_argument("--dicom-dir", type=Path, default=DEFAULT_PHANTOM_DIR, help="Output directory for the synthetic CT DICOM phantom.")
    parser.add_argument("--force", action="store_true", help="Allow overwriting existing large ONNX or non-phantom DICOM files.")
    parser.add_argument("--no-verify", action="store_true", help="Skip Python ONNX Runtime sanity verification.")
    args = parser.parse_args()

    print("=" * 76)
    print(" Zero-Egress Browser Runtime — Public Non-Clinical Smoke-Test Builder")
    print("=" * 76)
    paths = build_all(
        models_dir=args.models_dir,
        with_dicom_phantom=args.with_dicom_phantom,
        dicom_dir=args.dicom_dir,
        force=args.force,
        verify=not args.no_verify,
    )
    for key in ("thorax", "skin", "neuro"):
        p = paths[key]
        print(f" [OK] {p.name:38s}  {p.stat().st_size:7,d} B  SHA-256: {_sha256_file(p)[:16]}...")
    if "dicom_phantom" in paths:
        dcms = sorted(paths["dicom_phantom"].glob("*.dcm"))
        total_mb = sum(f.stat().st_size for f in dcms) / (1024 * 1024)
        print(f" [OK] Synthetic CT phantom: {len(dcms)} slices ({total_mb:.2f} MB) -> {paths['dicom_phantom']}")
    if not args.no_verify:
        print(" [OK] Python ONNX Runtime FP32 sanity check passed on all 3 smoke models.")
    print("-" * 76)
    print(" NOTE: Non-clinical smoke-test artifacts only (not Ministry of Health weights).")
    print("       Start live browser runtime: python run_poc.py --public-only")
    print("=" * 76)


if __name__ == "__main__":
    main()
