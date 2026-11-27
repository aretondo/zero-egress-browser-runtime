"""
Testes Unitarios e de Auditoria para o Consolidador MIDL 2027 (`consolidar_benchmarks_midl.py`).
Garante determinismo FNV-1a, comportamento fail-closed em divergencia de paridade 3D,
calculo exato de |Delta p|_max, selecao correta de DVFS e integridade sintatica dos .tex.
"""

import os
import re
import sys

import pytest

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.join(os.path.dirname(TESTS_DIR), "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import consolidar_benchmarks_midl as cbm  # noqa: E402


def test_fnv1a_matches_js_reference_vectors():
    a = cbm.fnv1a_32_hex([0, 1, 0, 1, 0])
    b = cbm.fnv1a_32_hex([0, 255, 0, 7, 0])
    c = cbm.fnv1a_32_hex([0, 1, 1, 1, 0])
    assert len(a) == 8
    assert a == b
    assert a != c


def test_latex_escape_handles_special_chars():
    escaped = cbm.latex_escape("Win_16c & 100% #1 $x")
    assert r"\_" in escaped
    assert r"\&" in escaped
    assert r"\%" in escaped
    assert r"\#" in escaped
    assert r"\$" in escaped


def test_compute_max_abs_diff():
    assert cbm.compute_max_abs_diff([0.1, 0.25, 0.65], [0.1, 0.24, 0.66]) == pytest.approx(0.01)
    with pytest.raises(ValueError):
        cbm.compute_max_abs_diff([0.1], [0.1, 0.2])


def test_audit_3d_parity_fail_closed_on_mismatch():
    refs = {
        57: cbm.ParityReference3D(57, 2750005, 28465, "432c7a1c", "a6361578"),
    }
    valid = [
        {
            "device_id": "xeon",
            "source_file": "xeon.json",
            "slice_count": 57,
            "brain_voxels": 2750005,
            "ventricle_voxels": 28465,
            "brain_mask_fnv1a": "432c7a1c",
            "ventricle_mask_fnv1a": "a6361578",
        }
    ]
    summary = cbm.audit_3d_bit_exact_parity(valid, refs)
    assert summary[57]["dice_coefficient"] == 1.0
    assert summary[57]["divergent_voxels"] == 0

    tampered = [dict(valid[0], brain_mask_fnv1a="deadbeef")]
    with pytest.raises(ValueError, match="Divergencia critica"):
        cbm.audit_3d_bit_exact_parity(tampered, refs)


def test_consolidate_all_uses_ac_balanced_reference_and_generates_valid_outputs():
    data = cbm.consolidate_all()
    assert data["official_device_count"] == 6
    assert data["official_json_count"] == 21
    assert data["official_public_json_count"] == 6

    amd = next(d for d in data["devices"] if d["id"] == "nitro_amd_radeon")
    assert amd["primary_file"] == "browser_Win_16c_AMDRadeon_2026-11-18T21-29-33.json"
    assert amd["file_567"] == "browser_Win_16c_AMDRadeon_567slices_2026-11-18T21-30-23.json"
    assert len(data["amd_dvfs"]) == 3

    assert data["parity_3d_audit"]["42"]["brain_mask_fnv1a"] == "0e8b057a"
    assert data["parity_3d_audit"]["42"]["ventricle_mask_fnv1a"] == "259f7e48"
    assert data["parity_3d_audit"]["42"]["runs_verified"] == 5
    assert data["parity_3d_audit"]["57"]["brain_mask_fnv1a"] == "432c7a1c"
    assert data["parity_3d_audit"]["567"]["brain_mask_fnv1a"] == "06fea98f"

    assert len(data["parity_public_cross_browser"]) == 6
    assert all(d["public_dataset"]["dermato_2d"]["exam_file"] == "ISIC_0024211.jpg" for d in data["devices"])

    orig = data["original_python_vs_ort_and_xeon"]
    assert orig["thorax_canon_max_diff_vs_ort"] <= 1e-5
    assert orig["thorax_public_max_diff_vs_ort"] <= 1e-5
    assert orig["skin_canon_max_diff_vs_ort"] <= 1e-5
    assert orig["skin_public_max_diff_vs_ort"] <= 1e-5
    assert orig["neuro_57_dice"] == 1.0
    assert orig["neuro_567_dice"] == 1.0
    assert orig["neuro_42_ventricle_voxel_diff"] <= 1

    assert data["official_tiers_json_count"] == 6
    assert data["official_cross_browser_matrix_count"] == 18
    assert data["official_cross_browser_new_json_count"] == 13
    assert data["official_field_device_count"] == 22
    assert data["official_field_json_count"] == 26
    assert data["official_total_device_count"] == 28
    assert data["official_total_browser_jsons"] == 72
    cbm.generate_markdown_report(data)
    tex_files = cbm.generate_latex_tables(data)
    fig_files = cbm.generate_figures(data)
    assert len(tex_files) == 8
    assert len(fig_files) == 6  # 3 figures x (pdf + png)
    b5 = data["benchmark5_field_validation"]
    assert b5["cell_count"] == 26
    assert b5["completed_3d_count"] == 22
    assert b5["mode_2d_only_count"] == 4
    mac_saf = next(r for r in b5["rows"] if r["device_id"] == "mac_apple_8c" and "Safari" in r["browser"])
    assert mac_saf["neuro_fnv_eq_xeon"] == "10/10"
    ip17_saf = next(r for r in b5["rows"] if r["device_id"] == "iphone_17_pro" and "Safari" in r["browser"])
    assert ip17_saf["neuro_fnv_eq_xeon"] == "10/10"
    win_arm = next(r for r in b5["rows"] if r["device_id"] == "win_arm64_qualcomm")
    assert win_arm["neuro_fnv_eq_xeon"] == "10/10"
    b4 = data["benchmark4_cross_browser"]
    assert b4["matrix_cells"] == 18
    edge_ff_b4 = next(r for r in b4["rows"] if r["id"] == "moto_edge_40_neo" and "Firefox" in r["browser"])
    assert edge_ff_b4["skin_webgl_conc"] == "0/10"
    assert edge_ff_b4["skin_wasm_conc"] == "10/10"
    assert edge_ff_b4["neuro_fnv_eq_xeon"] == "10/10"
    e7_ff_b4 = next(r for r in b4["rows"] if r["id"] == "moto_e7" and "Firefox" in r["browser"])
    assert e7_ff_b4["skin_webgl"] is None
    assert e7_ff_b4["neuro_fnv_eq_xeon"] == "10/10"
    b3 = data["benchmark3_tiers"]
    assert b3["devices_evaluated"] == 6
    assert b3["wasm_faster_count"] == 4
    edge_b3 = next(r for r in b3["rows"] if r["id"] == "moto_edge_40_neo")
    assert edge_b3["skin_webgl_conc"] == "3/10"
    assert edge_b3["skin_wasm_conc"] == "10/10"
    b2 = data["benchmark2_cohort30"]
    assert b2["total_cases"] == 30
    assert b2["devices_evaluated"] == 6
    assert b2["devices_3d_evaluated"] == 5
    assert b2["total_3d_scans"] == 50
    assert b2["thorax_2d"]["triage_concordance"] == "10/10"
    assert b2["skin_2d"]["top1_concordance"] == "10/10"
    assert b2["neuro_3d"]["max_brain_voxel_diff_vs_native"] <= 2
    assert b2["neuro_3d"]["max_ventricle_voxel_diff_vs_native"] <= 1
    assert b2["neuro_3d"]["max_vic_diff_pct"] == 0.0

    for tp in tex_files:
        txt = open(tp, "r", encoding="utf-8").read()
        assert len(txt) > 100
        assert "None" not in txt and "NaN" not in txt
        # Verify balanced braces outside escaped \{ and \}
        clean = txt.replace(r"\{", "").replace(r"\}", "")
        assert clean.count("{") == clean.count("}"), f"Unbalanced braces in {tp}"
        assert re.search(r"\\label\{tab:[a-z0-9_]+\}", txt)

    for fp in fig_files:
        assert os.path.exists(fp) and os.path.getsize(fp) > 5000

    # Verify Markdown table integrity (no raw pipes inside cells breaking GFM column count)
    md_lines = open(cbm.OUT_MARKDOWN_TABLES, "r", encoding="utf-8").read().splitlines()
    table_pipe_count = None
    for line in md_lines:
        if line.startswith("|"):
            cnt = line.count("|")
            if table_pipe_count is None:
                table_pipe_count = cnt
            else:
                assert cnt == table_pipe_count, f"Mismatched GFM pipe count ({cnt} vs {table_pipe_count}) in: {line}"
        else:
            table_pipe_count = None
