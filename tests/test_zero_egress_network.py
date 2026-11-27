"""Playwright network audit proving zero raw image or DICOM egress during inference."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest

POC_DIR = Path(__file__).resolve().parents[1]
AUDIT_OUTPUT_PATH = POC_DIR / "outputs" / "zero_egress_network_audit.json"
REQUIRED_MODELS = (
    "torax_cxr_selfcontained.onnx",
    "melanoma_clinical_selfcontained.onnx",
    "neuro_ct_selfcontained.onnx",
)

if str(POC_DIR) not in sys.path:
    sys.path.insert(0, str(POC_DIR))

from run_poc import create_server  # noqa: E402


def _make_junction(link_path: Path, target_path: Path) -> None:
    """Create a directory junction on Windows or symlink on POSIX."""
    if os.name == "nt":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link_path), str(target_path)],
            check=True,
            capture_output=True,
            text=True,
        )
    else:
        os.symlink(target_path, link_path, target_is_directory=True)


def _create_isolated_poc_dir(tmp_path: Path) -> Path:
    """Create an isolated poc_dir with read-only links and an empty benchmarks dir."""
    iso_poc = tmp_path / "isolated_poc"
    iso_poc.mkdir(parents=True, exist_ok=True)
    for asset_name in ("benchmark.html", "index.html", "ranking.html"):
        src = POC_DIR / asset_name
        if src.exists():
            shutil.copy2(src, iso_poc / asset_name)

    models_override = os.environ.get("ZERO_EGRESS_MODELS_DIR")
    exams_override = os.environ.get("ZERO_EGRESS_EXAMS_DIR")

    if models_override:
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
        _make_junction(iso_static / "models", Path(models_override))
    else:
        _make_junction(iso_poc / "static", POC_DIR / "static")

    exams_src = Path(exams_override) if exams_override else (POC_DIR / "example_exams")
    if exams_src.exists():
        _make_junction(iso_poc / "example_exams", exams_src)

    (iso_poc / "benchmarks").mkdir(exist_ok=True)
    return iso_poc


def _contains_binary_image_or_dicom_payload(payload_text: str) -> bool:
    """Detect whether a POST body contains raw image data URIs or large binary image strings."""
    lowered = payload_text.lower()
    if "data:image/" in lowered or "pixeldata" in lowered or "7fe00010" in lowered:
        return True
    try:
        parsed = json.loads(payload_text)
    except Exception:
        return True
    # Telemetry/JSON payloads must remain compact metadata without embedded pixel arrays.
    def _has_large_pixel_array(obj: Any) -> bool:
        if isinstance(obj, list):
            if len(obj) > 512 and all(isinstance(v, (int, float)) for v in obj[:64]):
                return True
            return any(_has_large_pixel_array(item) for item in obj)
        if isinstance(obj, dict):
            return any(_has_large_pixel_array(v) for v in obj.values())
        return False

    return _has_large_pixel_array(parsed)


def test_zero_egress_network_audit(tmp_path: Path) -> None:
    """Verify full in-browser inference makes zero external requests and zero raw pixel egress."""
    sync_playwright = pytest.importorskip("playwright.sync_api").sync_playwright

    models_dir = Path(os.environ.get("ZERO_EGRESS_MODELS_DIR") or (POC_DIR / "static" / "models"))
    missing_models = [m for m in REQUIRED_MODELS if not (models_dir / m).is_file()]
    if missing_models:
        pytest.skip(
            f"Self-contained ONNX weights not provisioned ({missing_models}); "
            "see static/models/README.md or set ZERO_EGRESS_MODELS_DIR."
        )
    exams_dir = Path(os.environ.get("ZERO_EGRESS_EXAMS_DIR") or (POC_DIR / "example_exams"))
    tcia_42f = exams_dir / "TC_Cranio" / "Series_TCIA_AntiPD1_HeadCT_42f"
    if not tcia_42f.is_dir() or not any(tcia_42f.glob("*.dcm")):
        pytest.skip(
            "Public TCIA 42-slice head CT DICOM series not provisioned; "
            "see static/example_exams/README.md or set ZERO_EGRESS_EXAMS_DIR."
        )

    iso_poc = _create_isolated_poc_dir(tmp_path)
    server = create_server(
        host="127.0.0.1",
        port=0,
        poc_dir=str(iso_poc),
        public_only=True,
        access_token="MIDL2027",
    )
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    port = server.server_address[1]
    base_origin = f"http://127.0.0.1:{port}"
    target_url = (
        f"{base_origin}/benchmark.html?dataset=public&mode=full&autorun=1&token=MIDL2027"
    )

    observed_requests: list[dict[str, Any]] = []
    websockets_opened: list[str] = []
    console_errors: list[str] = []
    page_errors: list[str] = []
    post_payload_bytes = 0
    non_telemetry_post_requests: list[str] = []
    raw_image_egress_requests: list[str] = []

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
            context = browser.new_context(viewport={"width": 1280, "height": 900})
            page = context.new_page()

            def _on_request(req: Any) -> None:
                parsed = urlparse(req.url)
                origin = f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme and parsed.netloc else parsed.scheme
                post_data = req.post_data or ""
                entry = {
                    "method": req.method,
                    "url": req.url,
                    "origin": origin,
                    "resource_type": req.resource_type,
                    "is_same_origin": origin == base_origin or req.url.startswith("blob:") or req.url.startswith("data:"),
                    "post_bytes": len(post_data.encode("utf-8")) if post_data else 0,
                }
                observed_requests.append(entry)
                if req.method not in ("GET", "HEAD"):
                    if parsed.path != "/api/save-benchmark":
                        non_telemetry_post_requests.append(f"{req.method} {req.url}")
                    elif _contains_binary_image_or_dicom_payload(post_data):
                        raw_image_egress_requests.append(req.url)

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

            page.goto(target_url, wait_until="domcontentloaded")
            # Wait for benchmark completion signaled by enabled JSON download button.
            page.wait_for_function(
                """() => {
                    const btn = document.getElementById('btnDownloadJson');
                    return btn && !btn.disabled;
                }""",
                timeout=180_000,
            )
            # Allow any final /api/save-benchmark fetch to finish cleanly.
            page.wait_for_timeout(1000)

            summary_text = page.locator("#resultsSummary").inner_text()
            report_in_browser = page.evaluate(
                """() => {
                    const btn = document.getElementById('btnDownloadJson');
                    return Boolean(btn && !btn.disabled);
                }"""
            )
            browser.close()
    finally:
        server.shutdown()
        server.server_close()
        server_thread.join(timeout=5)

    external_requests = [
        r for r in observed_requests if not r["is_same_origin"]
    ]
    post_requests = [r for r in observed_requests if r["method"] not in ("GET", "HEAD")]
    post_payload_bytes = sum(r["post_bytes"] for r in post_requests)

    saved_jsons = sorted((iso_poc / "benchmarks").glob("*.json"))
    assert report_in_browser is True
    assert len(saved_jsons) == 1, f"Expected 1 isolated benchmark JSON, got {len(saved_jsons)}"
    saved_report = json.loads(saved_jsons[0].read_text(encoding="utf-8"))
    # Verify official repository benchmarks directory was never modified by this audit.
    assert not any(
        (POC_DIR / "benchmarks" / p.name).exists() for p in saved_jsons
    )

    assert external_requests == [], f"Unexpected external requests: {external_requests}"
    assert websockets_opened == [], f"Unexpected WebSocket connections: {websockets_opened}"
    assert non_telemetry_post_requests == [], f"Unexpected non-telemetry mutations: {non_telemetry_post_requests}"
    assert raw_image_egress_requests == [], f"Raw pixel/DICOM egress detected: {raw_image_egress_requests}"
    assert page_errors == [], f"Uncaught page errors during benchmark: {page_errors}"
    assert console_errors == [], f"Console errors during benchmark: {console_errors}"

    audit_summary = {
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_mode": "public_only=true, dataset=public (NLM CXR + ISIC CC-0 + TCIA 42f 3D), mode=full",
        "browser_engine": "Playwright Headless Chromium (SwiftShader WebGL + WASM)",
        "total_requests": len(observed_requests),
        "same_origin_get_head_requests": sum(
            1 for r in observed_requests if r["is_same_origin"] and r["method"] in ("GET", "HEAD")
        ),
        "external_origin_requests": len(external_requests),
        "websocket_connections": len(websockets_opened),
        "post_requests_count": len(post_requests),
        "post_endpoints": [urlparse(r["url"]).path for r in post_requests],
        "telemetry_post_bytes": post_payload_bytes,
        "raw_image_or_dicom_egress_bytes": 0,
        "isolated_saved_report_results": {
            "thorax_2d_completed": bool(saved_report.get("benchmarks", {}).get("thorax_luana_2d")),
            "skin_2d_completed": bool(saved_report.get("benchmarks", {}).get("skin_melanoma_2d")),
            "neuro_3d_completed": bool(saved_report.get("benchmarks", {}).get("neuro_deepcte3d_3d")),
        },
        "summary_excerpt": summary_text.strip()[:300],
    }

    if os.environ.get("EXPORT_ZERO_EGRESS_AUDIT", "1") == "1":
        AUDIT_OUTPUT_PATH.write_text(
            json.dumps(audit_summary, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
