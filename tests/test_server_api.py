"""
Testes Unitários e de Integração — Servidor HTTP & Microsserviço OTA (`run_poc.py` / `edge_server_services.py`).
Segue a metodologia do Cycle Fase 2 (happy path, casos de borda, fail-fast e fail-closed).
"""

import hashlib
import http.client
import json
import os
import ssl
import sys
import threading
import urllib.error
import urllib.request

import pytest

POC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if POC_DIR not in sys.path:
    sys.path.insert(0, POC_DIR)

import edge_server_services as svc
from run_poc import PUBLIC_SAVE_RATE_LIMIT, create_https_server, create_server


@pytest.fixture
def tmp_poc_dir(tmp_path):
    """Cria uma árvore PoC isolada em disco temporário para testar sem sujar o repositório."""
    models_dir = tmp_path / "static" / "models"
    models_dir.mkdir(parents=True)
    series_dir = tmp_path / "example_exams" / "TC_Cranio" / "Series_Demo_01"
    series_dir.mkdir(parents=True)

    (tmp_path / "index.html").write_text("<html><body>Index OK</body></html>", encoding="utf-8")
    (tmp_path / "benchmark.html").write_text("<html><body>Bench OK</body></html>", encoding="utf-8")

    onnx_payload = b"ONNX-DUMMY-WEIGHTS-V1"
    (models_dir / "torax_cxr_selfcontained.onnx").write_bytes(onnx_payload)
    (models_dir / "melanoma_clinical_selfcontained.onnx").write_bytes(b"SKIN-DUMMY-V1")
    (models_dir / "ignored.txt").write_text("not a model", encoding="utf-8")

    (series_dir / "slice_002.dcm").write_bytes(b"DICM-2")
    (series_dir / "slice_001.dcm").write_bytes(b"DICM-1")

    return tmp_path


@pytest.fixture
def live_server(tmp_poc_dir):
    """Sobe um EdgeAiHTTPServer real em porta efêmera (0) e encerra ao final do teste."""
    server = create_server("127.0.0.1", 0, poc_dir=str(tmp_poc_dir))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}", tmp_poc_dir
    server.shutdown()
    server.server_close()


def _http_get(url: str):
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            return resp.status, dict(resp.headers), resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read().decode("utf-8")


def _http_post_raw(url: str, raw_bytes: bytes, headers=None):
    req = urllib.request.Request(
        url,
        data=raw_bytes,
        method="POST",
        headers=headers or {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers), resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read().decode("utf-8")


# ---------------------------------------------------------------------------
# TESTES UNITÁRIOS (Serviços de Domínio)
# ---------------------------------------------------------------------------

def test_is_safe_path_segment_rejects_traversal():
    assert svc.is_safe_path_segment("Series_Demo_01") is True
    assert svc.is_safe_path_segment("torax_cxr_selfcontained.onnx") is True
    assert svc.is_safe_path_segment("") is False
    assert svc.is_safe_path_segment(None) is False
    assert svc.is_safe_path_segment("../secret") is False
    assert svc.is_safe_path_segment("a/b") is False
    assert svc.is_safe_path_segment("a\\b") is False


def test_model_registry_hashes_and_ota_cache_invalidation(tmp_poc_dir):
    reg1 = svc.get_model_registry(str(tmp_poc_dir))
    assert reg1["status"] == "ok"
    assert set(reg1["models"].keys()) == {
        "melanoma_clinical_selfcontained.onnx",
        "torax_cxr_selfcontained.onnx",
    }
    expected_sha_v1 = hashlib.sha256(b"ONNX-DUMMY-WEIGHTS-V1").hexdigest()
    assert reg1["models"]["torax_cxr_selfcontained.onnx"]["sha256"] == expected_sha_v1

    # Atualiza o binário (OTA) e confirma invalidação automática do cache por tamanho/mtime
    model_file = tmp_poc_dir / "static" / "models" / "torax_cxr_selfcontained.onnx"
    v2_bytes = b"ONNX-UPDATED-WEIGHTS-VERSION-2"
    model_file.write_bytes(v2_bytes)

    reg2 = svc.get_model_registry(str(tmp_poc_dir), filter_model="torax_cxr_selfcontained.onnx")
    assert reg2["model"]["sha256"] == hashlib.sha256(v2_bytes).hexdigest()
    assert reg2["model"]["size_bytes"] == len(v2_bytes)
    assert svc.get_model_registry(str(tmp_poc_dir), filter_model="inexistente.onnx") is None


def test_list_demo_series_sorted_and_missing(tmp_poc_dir):
    res = svc.list_demo_series(str(tmp_poc_dir), "Series_Demo_01")
    assert res["count"] == 2
    assert res["files"] == [
        "/example_exams/TC_Cranio/Series_Demo_01/slice_001.dcm",
        "/example_exams/TC_Cranio/Series_Demo_01/slice_002.dcm",
    ]
    assert svc.list_demo_series(str(tmp_poc_dir), "Series_Missing") is None


def test_save_benchmark_sanitizes_filename_and_appends_extension(tmp_poc_dir):
    rel_path = svc.save_benchmark_report(
        str(tmp_poc_dir),
        {"filename": "../../evil$name", "results": {"ok": 1}},
    )
    assert rel_path == "benchmarks/evil_name.json"
    saved = json.loads((tmp_poc_dir / rel_path).read_text(encoding="utf-8"))
    assert saved == {"ok": 1}

    with pytest.raises(ValueError):
        svc.save_benchmark_report(str(tmp_poc_dir), ["not-a-dict"])


# ---------------------------------------------------------------------------
# TESTES DE INTEGRAÇÃO HTTP (Servidor Efêmero + Headers + Rotas API)
# ---------------------------------------------------------------------------

def test_http_static_and_coop_coep_headers(live_server):
    base_url, _ = live_server
    status, headers, body = _http_get(f"{base_url}/")
    assert status == 200
    assert "Index OK" in body
    lower_headers = {k.lower(): v for k, v in headers.items()}
    assert lower_headers["cross-origin-opener-policy"] == "same-origin"
    assert lower_headers["cross-origin-embedder-policy"] == "require-corp"


def test_http_model_registry_contract_and_fail_closed(live_server):
    base_url, _ = live_server

    status, _, raw = _http_get(f"{base_url}/api/model-registry")
    assert status == 200
    data = json.loads(raw)
    assert "torax_cxr_selfcontained.onnx" in data["models"]

    status, _, raw = _http_get(f"{base_url}/api/model-registry?model=torax_cxr_selfcontained.onnx")
    assert status == 200
    assert json.loads(raw)["model"]["filename"] == "torax_cxr_selfcontained.onnx"

    status_404, _, _ = _http_get(f"{base_url}/api/model-registry?model=nao_existe.onnx")
    assert status_404 == 404

    status_400, _, _ = _http_get(f"{base_url}/api/model-registry?model=../etc/passwd")
    assert status_400 == 400


def test_http_demo_series_and_host_info(live_server):
    base_url, _ = live_server

    status, _, raw = _http_get(f"{base_url}/api/list-demo-series?series=Series_Demo_01")
    assert status == 200
    assert json.loads(raw)["count"] == 2

    status_400, _, _ = _http_get(f"{base_url}/api/list-demo-series?series=../../Windows")
    assert status_400 == 400

    status_404, _, _ = _http_get(f"{base_url}/api/list-demo-series?series=Series_Inexistente")
    assert status_404 == 404

    status_host, _, raw_host = _http_get(f"{base_url}/api/host-info")
    assert status_host == 200
    host_data = json.loads(raw_host)
    assert host_data["hostname"]
    assert host_data["logical_cpus"] >= 1


def test_http_save_benchmark_persists_and_rejects_invalid_payloads(live_server):
    base_url, poc_dir = live_server

    payload = json.dumps({"filename": "bench_unit_test.json", "results": {"vic_percent": 1.03}}).encode("utf-8")
    status, _, raw = _http_post_raw(f"{base_url}/api/save-benchmark", payload)
    assert status == 200
    resp = json.loads(raw)
    assert resp == {"ok": True, "path": "benchmarks/bench_unit_test.json"}
    assert (poc_dir / "benchmarks" / "bench_unit_test.json").is_file()

    # JSON malformado deve falhar em 400 (fail-fast)
    status_bad, _, raw_bad = _http_post_raw(f"{base_url}/api/save-benchmark", b"{not-json")
    assert status_bad == 400
    assert json.loads(raw_bad)["ok"] is False

    # Rota desconhecida retorna 404
    status_404, _, _ = _http_post_raw(f"{base_url}/api/unknown", b"{}")
    assert status_404 == 404


def test_https_self_signed_cert_and_coop_coep_headers(tmp_poc_dir):
    cert_path, key_path = svc.ensure_self_signed_lan_cert(str(tmp_poc_dir), "127.0.0.1")
    assert os.path.isfile(cert_path)
    assert os.path.isfile(key_path)

    server = create_https_server("127.0.0.1", 0, poc_dir=str(tmp_poc_dir), cert_path=cert_path, key_path=key_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        unverified_ctx = ssl._create_unverified_context()
        with urllib.request.urlopen(f"https://127.0.0.1:{port}/", timeout=5, context=unverified_ctx) as resp:
            headers = {k.lower(): v for k, v in resp.headers.items()}
            assert resp.status == 200
            assert headers["cross-origin-opener-policy"] == "same-origin"
            assert headers["cross-origin-embedder-policy"] == "require-corp"
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# TESTES DE MODO PÚBLICO (--public-only) E TOKEN DE CONVITE (--access-token)
# ---------------------------------------------------------------------------

def test_public_only_allowlist_and_token_validation():
    # Allowlist de arquivos e rotas públicas
    assert svc.is_path_allowed_in_public_mode("/") is True
    assert svc.is_path_allowed_in_public_mode("/benchmark.html?dataset=tiers&token=abc") is True
    assert svc.is_path_allowed_in_public_mode("/static/js/ort-wasm-simd-threaded.wasm") is True
    assert svc.is_path_allowed_in_public_mode("/static/models/torax_cxr_selfcontained.onnx") is True
    assert svc.is_path_allowed_in_public_mode("/static/example_exams/MCUCXR_0001_0.png") is True
    assert svc.is_path_allowed_in_public_mode("/static/example_exams/cohort30/cxr/MCUCXR_0001_0.png") is True
    assert svc.is_path_allowed_in_public_mode("/example_exams/TC_Cranio/Series_TCIA_Cohort30_01/00000001.dcm") is True
    assert svc.is_path_allowed_in_public_mode("/api/save-benchmark") is True

    # Bloqueio fail-closed de exames institucionais, código-fonte, diretórios e traversal
    for blocked in (
        "/index.html",
        "/run_poc.py",
        "/static/example_exams/rx_14bf8de766.jpg",
        "/static/example_exams/dermato_clinica.jpg",
        "/example_exams/TC_Cranio/Series_280d3431-7404fb38-0571ceba-d8eb14de-24ec440e/00000001.dcm",
        "/example_exams/TC_Cranio/Series_eb7338c3-26df2a5f-d55e09aa-c134e714-0a547fae/00000001.dcm",
        "/static/example_exams/cohort30/cxr/",
        "/static/js/",
        "/benchmarks/browser_XEON.json",
        "/.certs/lan_key.pem",
        "/static/models/../run_poc.py",
        "/static/models/%2e%2e/run_poc.py",
        "/static/example_exams/cohort30/other/evil.png",
    ):
        assert svc.is_path_allowed_in_public_mode(blocked) is False, f"Deveria bloquear: {blocked}"

    # Token em tempo constante (query, header, cookie)
    assert svc.validate_access_token(None) == (True, False)
    assert svc.validate_access_token("midl-secret", query_token="midl-secret") == (True, True)
    assert svc.validate_access_token("midl-secret", header_token="midl-secret") == (True, False)
    assert svc.validate_access_token("midl-secret", cookie_header=f"{svc.ACCESS_COOKIE_NAME}=midl-secret; other=1") == (True, False)
    assert svc.validate_access_token("midl-secret", query_token="wrong") == (False, False)

    # Validação mínima do payload público
    with pytest.raises(ValueError):
        svc.validate_public_benchmark_payload({"foo": "bar"})
    svc.validate_public_benchmark_payload({
        "filename": "test.json",
        "results": {"environment": {"browser": {"browser_name": "Firefox"}}, "tiers_matrix": {}},
    })


def test_http_public_only_isolation_token_cookie_and_rate_limit(tmp_poc_dir):
    # Prepara arquivos públicos e institucionais extras na árvore isolada
    js_dir = tmp_poc_dir / "static" / "js"
    js_dir.mkdir(parents=True)
    (js_dir / "ort.min.js").write_text("console.log('ort');", encoding="utf-8")

    ex_dir = tmp_poc_dir / "static" / "example_exams"
    ex_dir.mkdir(parents=True)
    (ex_dir / "rx_14bf8de766.jpg").write_bytes(b"INSTITUTIONAL-CXR")
    (ex_dir / "MCUCXR_0001_0.png").write_bytes(b"PUBLIC-NLM-CXR")

    tcia_dir = tmp_poc_dir / "example_exams" / "TC_Cranio" / "Series_TCIA_AntiPD1_HeadCT_42f"
    tcia_dir.mkdir(parents=True)
    (tcia_dir / "00000001.dcm").write_bytes(b"PUBLIC-TCIA-DCM")
    (tmp_poc_dir / "run_poc.py").write_text("# secret server source", encoding="utf-8")

    token = "midl-convite-2027"
    server = create_server("127.0.0.1", 0, poc_dir=str(tmp_poc_dir), public_only=True, access_token=token)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        # 1. Runtime JS isento de cookie responde 200; rotas protegidas sem token -> 401
        st_js, _, _ = _http_get(f"{base_url}/static/js/ort.min.js")
        assert st_js == 200

        st_no_tok, _, body_401 = _http_get(f"{base_url}/benchmark.html")
        assert st_no_tok == 401
        assert "Código de convite" in body_401

        st_onnx_401, _, _ = _http_get(f"{base_url}/static/models/torax_cxr_selfcontained.onnx")
        assert st_onnx_401 == 401

        st_post_401, _, _ = _http_post_raw(f"{base_url}/api/save-benchmark", b"{}")
        assert st_post_401 == 401

        # 2. Query ?token= autoriza, seta cookie HttpOnly e traz headers COOP/COEP/CORP
        st_ok, hdr_ok, body_ok = _http_get(f"{base_url}/benchmark.html?dataset=tiers&token={token}")
        assert st_ok == 200
        assert "Bench OK" in body_ok
        lower_hdr = {k.lower(): v for k, v in hdr_ok.items()}
        assert lower_hdr["cross-origin-opener-policy"] == "same-origin"
        assert lower_hdr["cross-origin-embedder-policy"] == "require-corp"
        assert lower_hdr["cross-origin-resource-policy"] == "same-origin"
        assert f"{svc.ACCESS_COOKIE_NAME}={token}" in lower_hdr.get("set-cookie", "")

        cookie_hdr = {"Cookie": f"{svc.ACCESS_COOKIE_NAME}={token}"}

        # 3. GET / redireciona 302 para /benchmark.html?dataset=tiers
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/", headers=cookie_hdr)
        resp_root = conn.getresponse()
        resp_root.read()
        assert resp_root.status == 302
        assert resp_root.getheader("Location") == "/benchmark.html?dataset=tiers"
        conn.close()

        # 4. /api/host-info sanitizado + bloqueio 403 em dados institucionais
        req_host = urllib.request.Request(f"{base_url}/api/host-info", headers=cookie_hdr)
        with urllib.request.urlopen(req_host, timeout=5) as r:
            host_data = json.loads(r.read().decode("utf-8"))
            assert host_data["public_only"] is True
            assert host_data["hostname"] == "Zero-Egress-Public-Gateway"

        for forbidden_path in (
            "/index.html",
            "/run_poc.py",
            "/static/example_exams/rx_14bf8de766.jpg",
            "/api/list-demo-series?series=Series_Demo_01",
            f"/api/list-demo-series?series={svc.DEFAULT_DEMO_SERIES_ID}",
        ):
            req_f = urllib.request.Request(f"{base_url}{forbidden_path}", headers=cookie_hdr)
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(req_f, timeout=5)
            assert exc_info.value.code == 403, f"Esperava 403 em {forbidden_path}"

        # 5. Datasets públicos e /api/save-benchmark funcionam autenticados; schema inválido -> 400; rate limit -> 429
        req_pub_series = urllib.request.Request(
            f"{base_url}/api/list-demo-series?series=Series_TCIA_AntiPD1_HeadCT_42f",
            headers=cookie_hdr,
        )
        with urllib.request.urlopen(req_pub_series, timeout=5) as r:
            assert r.status == 200
            assert json.loads(r.read().decode("utf-8"))["count"] == 1

        req_bad_save = urllib.request.Request(
            f"{base_url}/api/save-benchmark",
            data=json.dumps({"filename": "x.json", "results": {"bad": 1}}).encode("utf-8"),
            method="POST",
            headers={**cookie_hdr, "Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as exc_bad:
            urllib.request.urlopen(req_bad_save, timeout=5)
        assert exc_bad.value.code == 400

        valid_payload = json.dumps({
            "filename": "browser_Guest_firefox_tiers_test.json",
            "results": {
                "environment": {"browser": {"browser_name": "Firefox", "browser_engine": "Gecko"}},
                "tiers_matrix": {"thorax_2d": {}},
            },
        }).encode("utf-8")
        for _ in range(PUBLIC_SAVE_RATE_LIMIT - 1):
            st_s, _, raw_s = _http_post_raw(
                f"{base_url}/api/save-benchmark",
                valid_payload,
                headers={"X-Access-Token": token, "Content-Type": "application/json"},
            )
            assert st_s == 200
            assert json.loads(raw_s)["ok"] is True

        st_429, _, _ = _http_post_raw(
            f"{base_url}/api/save-benchmark",
            valid_payload,
            headers={"X-Access-Token": token, "Content-Type": "application/json"},
        )
        assert st_429 == 429
    finally:
        server.shutdown()
        server.server_close()


def test_local_only_ranking_guard_and_aggregation(tmp_poc_dir):
    # 1. Proteção fail-closed de cabeçalhos de proxy / túneis / IP público
    assert svc.is_local_only_request("127.0.0.1", {"Host": "127.0.0.1:8002"}, public_only=False) is True
    assert svc.is_local_only_request("192.168.1.50", {"Host": "192.168.1.10:8002"}, public_only=False) is True
    assert svc.is_local_only_request("127.0.0.1", {"Host": "127.0.0.1:8002"}, public_only=True) is False
    assert svc.is_local_only_request("127.0.0.1", {"Host": "benchmark.example.org", "CF-Connecting-IP": "1.2.3.4"}, public_only=False) is False
    assert svc.is_local_only_request("127.0.0.1", {"Host": "benchmark.example.org"}, public_only=False) is False
    assert svc.is_local_only_request("8.8.8.8", {"Host": "127.0.0.1:8002"}, public_only=False) is False

    # 2. Prepara 2 JSONs em benchmarks/ (1 desktop + 1 iPhone) e ranking.html
    (tmp_poc_dir / "ranking.html").write_text("<html><body>Ranking OK</body></html>", encoding="utf-8")
    bench_dir = tmp_poc_dir / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    (bench_dir / "browser_Win_28c_RTX5050_teste_ultima_versao_tiers_test.json").write_text(json.dumps({
        "environment": {
            "device_label": "Win_28c_RTX5050",
            "dataset_preset": "tiers",
            "suite_mode": "full",
            "browser": {"browser_name": "Chrome", "browser_version": "157.0", "hardware_concurrency": 28},
        },
        "tiers_matrix": {
            "thorax_2d": {"wasm": {"status": "supported", "inference": {"mean_ms": 600.0}, "cases": []}},
            "skin_2d": {"wasm": {"status": "supported", "inference": {"mean_ms": 380.0}, "cases": [{"top_class": "melanoma"}] * 10}},
            "neuro_3d": {"wasm": {"status": "supported", "inference": {"mean_ms": 13000.0}, "cases": [{"brain_mask_fnv1a": "a", "ventricle_mask_fnv1a": "b"}] * 10}},
        },
    }), encoding="utf-8")
    (bench_dir / "browser_iPhone17Pro_safari_tiers_test.json").write_text(json.dumps({
        "environment": {
            "device_label": "iPhone17Pro",
            "dataset_preset": "tiers",
            "suite_mode": "full",
            "browser": {"browser_name": "Safari", "browser_version": "27.2", "client_device": "Apple iOS Device", "hardware_concurrency": 4},
        },
        "tiers_matrix": {
            "thorax_2d": {"wasm": {"status": "supported", "inference": {"mean_ms": 392.9}, "cases": []}},
            "skin_2d": {"wasm": {"status": "supported", "inference": {"mean_ms": 205.2}, "cases": [{"top_class": "melanoma"}] * 10}},
            "neuro_3d": {"wasm": {"status": "supported", "inference": {"mean_ms": 5575.4}, "cases": [{"brain_mask_fnv1a": "a", "ventricle_mask_fnv1a": "b"}] * 10}},
        },
    }), encoding="utf-8")

    # 3. Agregação pura
    agg = svc.get_benchmarks_ranking(str(tmp_poc_dir))
    assert agg["totalFiles"] == 2
    iphone = next(e for e in agg["entries"] if e["deviceLabel"] == "iPhone17Pro")
    assert iphone["deviceClass"] == "mobile"
    assert iphone["tiers"]["neuro_3d"]["wasm"]["parityMatch"] == 10
    assert iphone["tiers"]["skin_2d"]["wasm"]["parityMatch"] == 10

    # 4. Servidor local permite acesso direto e bloqueia via proxy externo (403)
    server = create_server("127.0.0.1", 0, poc_dir=str(tmp_poc_dir), public_only=False)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        st_page, _, body_page = _http_get(f"http://127.0.0.1:{port}/ranking.html")
        assert st_page == 200
        assert "Ranking OK" in body_page

        st_api, _, body_api = _http_get(f"http://127.0.0.1:{port}/api/benchmarks-ranking")
        assert st_api == 200
        assert json.loads(body_api)["totalFiles"] == 2

        for blocked_path in ("/ranking.html", "/api/benchmarks-ranking"):
            req_ext = urllib.request.Request(
                f"http://127.0.0.1:{port}{blocked_path}",
                headers={"CF-Connecting-IP": "189.10.20.30", "Host": "benchmark.example.org"},
            )
            with pytest.raises(urllib.error.HTTPError) as exc:
                urllib.request.urlopen(req_ext, timeout=5)
            assert exc.value.code == 403
    finally:
        server.shutdown()
        server.server_close()


def test_http_full_mode_root_keeps_root_after_token(tmp_poc_dir):
    """Sem --public-only, entrar em / com --access-token deve pedir token e manter em / (index.html), sem redirecionar ao benchmark."""
    token = "MIDL2027"
    server = create_server("127.0.0.1", 0, poc_dir=str(tmp_poc_dir), public_only=False, access_token=token)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        st_root_401, _, body_401 = _http_get(f"{base_url}/")
        assert st_root_401 == 401
        assert "action='/'" in body_401
        assert "action='/benchmark.html'" not in body_401

        st_bench_401, _, body_bench_401 = _http_get(f"{base_url}/benchmark.html")
        assert st_bench_401 == 401
        assert "action='/benchmark.html'" in body_bench_401

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", f"/?token={token}")
        resp_auth = conn.getresponse()
        body_auth = resp_auth.read().decode("utf-8")
        assert resp_auth.status == 200
        assert "Index OK" in body_auth
        assert f"{svc.ACCESS_COOKIE_NAME}={token}" in (resp_auth.getheader("Set-Cookie") or "")
        conn.close()

        req_cookie = urllib.request.Request(f"{base_url}/", headers={"Cookie": f"{svc.ACCESS_COOKIE_NAME}={token}"})
        with urllib.request.urlopen(req_cookie, timeout=5) as r:
            assert r.status == 200
            assert "Index OK" in r.read().decode("utf-8")
    finally:
        server.shutdown()
        server.server_close()
