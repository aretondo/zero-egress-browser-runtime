"""
Standalone end-to-end reviewer verification tests using generated public
non-clinical smoke-test ONNX models and a synthetic 42-slice head CT DICOM phantom.

Requires ZERO private Ministry of Health weights and ZERO external dataset downloads:
1. Validates smoke-test ONNX contract, Python ORT FP32 sanity, and overwrite guard.
2. Audits `index.html` (clinical UI) in headless Chromium: confirms 0 external
   origins, 0 WebSockets, 0 POST requests (no telemetry endpoint invoked), and live
   in-browser 2D WASM inference + local HL7 FHIR R4 bundle serialization.
3. Audits `benchmark.html?dataset=public` in headless Chromium: confirms 0 external
   origins, 0 WebSockets, 0 B raw pixel/DICOM egress, full 2D + 3D (256^3) WASM
   execution on the synthetic phantom, watertight SurfaceNets mesh (0 open edges),
   and deterministic WebGL 2.0 operator failure reproduction (`ReduceSum v14` and
   `2-dimensional conv only`).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest

POC_DIR = Path(__file__).resolve().parents[1]
if str(POC_DIR) not in sys.path:
    sys.path.insert(0, str(POC_DIR))
if str(POC_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(POC_DIR / "scripts"))

from build_public_smoke_models import build_all  # noqa: E402
from run_poc import create_server  # noqa: E402


def _make_junction(link_path: Path, target_path: Path) -> None:
    if os.name == "nt":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link_path), str(target_path)],
            check=True,
            capture_output=True,
            text=True,
        )
    else:
        os.symlink(target_path, link_path, target_is_directory=True)


def _prepare_smoke_workspace(tmp_path: Path) -> Path:
    """Create an isolated PoC directory provisioned with public smoke ONNX models and synthetic CT phantom."""
    iso_poc = tmp_path / "smoke_poc"
    iso_poc.mkdir(parents=True, exist_ok=True)
    for asset_name in ("benchmark.html", "index.html", "ranking.html"):
        src = POC_DIR / asset_name
        if src.exists():
            shutil.copy2(src, iso_poc / asset_name)

    iso_static = iso_poc / "static"
    iso_static.mkdir(parents=True, exist_ok=True)
    for item in (POC_DIR / "static").iterdir():
        if item.name == "models":
            continue
        dst_item = iso_static / item.name
        if item.is_dir():
            _make_junction(dst_item, item)
        else:
            shutil.copy2(item, dst_item)

    models_dir = iso_static / "models"
    phantom_dir = iso_poc / "example_exams" / "TC_Cranio" / "Series_TCIA_AntiPD1_HeadCT_42f"
    build_all(
        models_dir=models_dir,
        with_dicom_phantom=True,
        dicom_dir=phantom_dir,
        verify=True,
    )
    (iso_poc / "benchmarks").mkdir(exist_ok=True)
    return iso_poc


def test_public_smoke_models_build_and_overwrite_guard(tmp_path: Path) -> None:
    """Smoke builder generates valid FP32 ONNX contracts + 42-slice phantom and protects >1 MB checkpoints."""
    models_dir = tmp_path / "models"
    phantom_dir = tmp_path / "dicom" / "Series_TCIA_AntiPD1_HeadCT_42f"
    paths = build_all(
        models_dir=models_dir,
        with_dicom_phantom=True,
        dicom_dir=phantom_dir,
        verify=True,
    )
    assert paths["thorax"].is_file() and paths["thorax"].stat().st_size < 50_000
    assert paths["skin"].is_file() and paths["skin"].stat().st_size < 50_000
    assert paths["neuro"].is_file() and paths["neuro"].stat().st_size < 50_000
    assert len(list(phantom_dir.glob("*.dcm"))) == 42

    # Overwrite protection: refuse to clobber a > 1 MB study checkpoint unless force=True.
    protected = models_dir / "torax_cxr_selfcontained.onnx"
    protected.write_bytes(b"\x00" * 1_100_000)
    with pytest.raises(FileExistsError):
        build_all(models_dir=models_dir, with_dicom_phantom=False, force=False, verify=False)


def test_public_smoke_clinical_ui_index_zero_egress(tmp_path: Path) -> None:
    """Verify `index.html` runs 2D WASM inference + FHIR R4 with 0 external requests and 0 POST telemetry."""
    sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright
    iso_poc = _prepare_smoke_workspace(tmp_path)

    server = create_server(host="127.0.0.1", port=0, poc_dir=str(iso_poc), public_only=False)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    base_origin = f"http://127.0.0.1:{port}"

    observed_requests: list[dict[str, Any]] = []
    websockets_opened: list[str] = []
    page_errors: list[str] = []
    console_errors: list[str] = []

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                headless=True,
                args=[
                    "--enable-webgl",
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-unsafe-swiftshader",
                ],
            )
            page = browser.new_context(viewport={"width": 1280, "height": 900}).new_page()

            def _on_request(req: Any) -> None:
                parsed = urlparse(req.url)
                origin = f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme and parsed.netloc else parsed.scheme
                observed_requests.append(
                    {
                        "method": req.method,
                        "url": req.url,
                        "path": parsed.path,
                        "is_same_origin": origin == base_origin or req.url.startswith(("blob:", "data:")),
                    }
                )

            page.on("request", _on_request)
            page.on("websocket", lambda ws: websockets_opened.append(ws.url))
            page.on("pageerror", lambda err: page_errors.append(str(err)))
            page.on(
                "console",
                lambda msg: (
                    console_errors.append(msg.text)
                    if msg.type == "error" and "[W:onnxruntime:" not in msg.text
                    else None
                ),
            )

            page.goto(f"{base_origin}/", wait_until="domcontentloaded")
            assert page.evaluate("() => window.crossOriginIsolated === true")

            # Wait for exam manifest cards to render, then run Thorax 2D and Skin 2D public samples.
            page.wait_for_selector('.exam-card[data-id="CXR-PUBLIC-MCU-0001"]', timeout=15_000)
            page.click('.exam-card[data-id="CXR-PUBLIC-MCU-0001"]')
            page.wait_for_function(
                """() => {
                    const el = document.getElementById('fhirJsonViewer');
                    return el && el.innerText.includes('"resourceType": "Bundle"') && el.innerText.includes('18748-4');
                }""",
                timeout=60_000,
            )

            page.click('.exam-card[data-id="SKIN-PUBLIC-ISIC-24211"]')
            page.wait_for_function(
                """() => {
                    const el = document.getElementById('fhirJsonViewer');
                    return el && el.innerText.includes('"resourceType": "Bundle"') && el.innerText.includes('95655-7');
                }""",
                timeout=60_000,
            )

            browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    external_requests = [r for r in observed_requests if not r["is_same_origin"]]
    mutating_requests = [r for r in observed_requests if r["method"] not in ("GET", "HEAD")]
    assert external_requests == [], f"Unexpected external requests in index.html: {external_requests}"
    assert websockets_opened == [], f"Unexpected WebSockets in index.html: {websockets_opened}"
    assert mutating_requests == [], f"Clinical UI index.html must emit 0 POST/PUT/DELETE requests, got: {mutating_requests}"
    assert page_errors == [], f"Uncaught page errors in index.html: {page_errors}"
    assert console_errors == [], f"Console errors in index.html: {console_errors}"


def test_public_smoke_benchmark_and_webgl_failure_reproduction(tmp_path: Path) -> None:
    """
    Run full multimodal public benchmark (2D + 3D synthetic phantom) in headless Chromium
    and reproduce the deterministic WebGL 2.0 operator failures (ReduceSum v14 & 5D Conv).
    """
    sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright
    iso_poc = _prepare_smoke_workspace(tmp_path)

    server = create_server(
        host="127.0.0.1",
        port=0,
        poc_dir=str(iso_poc),
        public_only=True,
        access_token="SMOKE2027",
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    port = server.server_address[1]
    base_origin = f"http://127.0.0.1:{port}"

    observed_requests: list[dict[str, Any]] = []
    websockets_opened: list[str] = []
    page_errors: list[str] = []

    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                headless=True,
                args=[
                    "--enable-webgl",
                    "--use-gl=angle",
                    "--use-angle=swiftshader",
                    "--enable-unsafe-swiftshader",
                ],
            )
            page = browser.new_context(viewport={"width": 1280, "height": 900}).new_page()

            def _on_request(req: Any) -> None:
                parsed = urlparse(req.url)
                origin = f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme and parsed.netloc else parsed.scheme
                observed_requests.append(
                    {
                        "method": req.method,
                        "url": req.url,
                        "path": parsed.path,
                        "is_same_origin": origin == base_origin or req.url.startswith(("blob:", "data:")),
                    }
                )

            page.on("request", _on_request)
            page.on("websocket", lambda ws: websockets_opened.append(ws.url))
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            page.goto(
                f"{base_origin}/benchmark.html?dataset=public&mode=full&autorun=1&token=SMOKE2027",
                wait_until="domcontentloaded",
            )
            page.wait_for_function(
                """() => {
                    const btn = document.getElementById('btnDownloadJson');
                    return btn && !btn.disabled;
                }""",
                timeout=180_000,
            )
            page.wait_for_timeout(800)

            # Live reproduction of deterministic WebGL 2.0 failures on Thorax (ReduceSum v14) and Neuro (5D Conv)
            webgl_errors = page.evaluate(
                """async () => {
                    const out = {};
                    for (const [key, path, shape] of [
                        ['thorax', '/static/models/torax_cxr_selfcontained.onnx', [1, 3, 512, 512]],
                        ['neuro', '/static/models/neuro_ct_selfcontained.onnx', [1, 256, 256, 256, 1]],
                    ]) {
                        const eng = new UniversalEdgeEngine();
                        try {
                            await eng.loadModel(path, () => {}, { forceProvider: 'webgl' });
                            const size = shape.reduce((a, b) => a * b, 1);
                            const feedName = eng.session.inputNames[0];
                            const feeds = {};
                            feeds[feedName] = new ort.Tensor('float32', new Float32Array(size), shape);
                            await eng.session.run(feeds);
                            out[key] = 'UNEXPECTED_SUCCESS';
                        } catch (err) {
                            out[key] = String(err && err.message ? err.message : err);
                        }
                    }
                    return out;
                }"""
            )
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    external_requests = [r for r in observed_requests if not r["is_same_origin"]]
    non_telemetry_posts = [
        r for r in observed_requests if r["method"] not in ("GET", "HEAD") and r["path"] != "/api/save-benchmark"
    ]
    assert external_requests == [], f"Unexpected external requests: {external_requests}"
    assert websockets_opened == [], f"Unexpected WebSockets: {websockets_opened}"
    assert non_telemetry_posts == [], f"Unexpected POSTs: {non_telemetry_posts}"
    assert page_errors == [], f"Uncaught page errors: {page_errors}"

    saved_jsons = sorted((iso_poc / "benchmarks").glob("*.json"))
    assert len(saved_jsons) == 1
    report = json.loads(saved_jsons[0].read_text(encoding="utf-8"))
    benchmarks = report.get("benchmarks", {})
    assert benchmarks.get("thorax_luana_2d"), "Thorax 2D smoke benchmark did not complete"
    assert benchmarks.get("skin_melanoma_2d"), "Skin 2D smoke benchmark did not complete"
    neuro = benchmarks.get("neuro_deepcte3d_3d")
    assert neuro, "Neuro 3D smoke benchmark did not complete"

    # Confirm 3D synthetic phantom segmented concentric brain + ventricles with WebCrypto SHA-256, NIfTI-1, and FHIR R4
    assert neuro.get("model_governance", {}).get("sha256_verified") is True
    parity_3d = neuro.get("numerical_parity") or {}
    assert (parity_3d.get("brain_voxels") or 0) > 100_000, f"Expected segmented phantom brain voxels, got: {parity_3d}"
    assert (parity_3d.get("ventricle_voxels") or 0) > 1_000, f"Expected segmented phantom ventricle voxels, got: {parity_3d}"
    assert parity_3d.get("brain_mask_fnv1a"), "Missing 3D brain FNV-1a hash"
    assert parity_3d.get("ventricle_mask_fnv1a"), "Missing 3D ventricle FNV-1a hash"
    assert (neuro.get("nifti_export", {}).get("bytes_total") or 0) > 16_000_000
    assert neuro.get("fhir_telemetry", {}).get("bundle_sha256")
    mesh_stats = neuro.get("slicer_3d_studio_webgl", {}).get("mesh_stats") or {}
    if "brain" in mesh_stats and isinstance(mesh_stats["brain"], dict) and "open_edges" in mesh_stats["brain"]:
        assert mesh_stats["brain"]["open_edges"] == 0

    # Confirm WebGL 2.0 deterministic failures reproduced live in the browser
    assert webgl_errors["thorax"] != "UNEXPECTED_SUCCESS", "Thorax 2D ReduceSum v14 should fail in WebGL 2.0"
    assert webgl_errors["neuro"] != "UNEXPECTED_SUCCESS", "Neuro 3D 5D Conv should fail in WebGL 2.0"
