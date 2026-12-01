"""
Zero-Egress Browser Runtime — Local Static & OTA HTTP/HTTPS Server.
Proadi-SUS Imaging Bank / Hospital Israelita Albert Einstein

Servidor HTTP estático multi-thread (Python Standard Library) com headers COOP/COEP
para WebAssembly Multi-Threading (SharedArrayBuffer) e roteamento enxuto para as APIs
de governança e coleta científica. Toda a lógica de domínio vive em `edge_server_services.py`.
"""

import argparse
import json
import os
import ssl
import sys
import threading
import time
import webbrowser
from collections import deque
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from edge_server_services import (
    ACCESS_COOKIE_NAME,
    DEFAULT_DEMO_SERIES_ID,
    DEFAULT_HOST,
    DEFAULT_HTTPS_PORT,
    DEFAULT_PORT,
    MAX_BENCHMARK_PAYLOAD_BYTES,
    ensure_self_signed_lan_cert,
    get_benchmarks_ranking,
    get_host_hardware_info,
    get_lan_ip,
    get_model_registry,
    get_public_host_info,
    is_local_only_request,
    is_path_allowed_in_public_mode,
    is_public_series_id,
    is_safe_path_segment,
    is_token_exempt_asset,
    list_demo_series,
    save_benchmark_report,
    validate_access_token,
    validate_public_benchmark_payload,
)

POC_DIR = os.path.dirname(os.path.abspath(__file__))
PUBLIC_SAVE_RATE_LIMIT = 30
PUBLIC_SAVE_RATE_WINDOW_SEC = 600.0


def _build_invite_html(target_path: str = "/benchmark.html", default_dataset: str = "tiers") -> bytes:
    """Página HTML minimalista 401 com formulário de código de convite."""
    is_bench = target_path == "/benchmark.html"
    action = "/benchmark.html" if is_bench else "/"
    safe_ds = default_dataset if default_dataset in ("public", "cohort30", "tiers") else "tiers"
    hidden_ds = f"<input type='hidden' name='dataset' value='{safe_ds}'>" if is_bench else ""
    subtitle = (
        "Zero-Egress Browser Runtime — Public Benchmark Mode"
        if is_bench
        else "Zero-Egress Browser Runtime — Invite-Gated Access"
    )
    btn_label = "Desbloquear Benchmark" if is_bench else "Desbloquear Acesso"
    html_str = (
        "<!DOCTYPE html><html lang='pt-BR'><head><meta charset='UTF-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1.0'>"
        "<title>Zero-Egress Browser Runtime — Access Gate</title>"
        "<style>body{margin:0;padding:24px;font-family:system-ui,sans-serif;background:#0b1120;color:#e2e8f0;"
        "display:flex;align-items:center;justify-content:center;min-height:100vh;}"
        ".box{max-width:420px;width:100%;background:#111827;border:1px solid #1e293b;border-radius:12px;padding:24px;}"
        "h1{margin:0 0 8px;font-size:1.15rem;color:#f8fafc;}p{color:#94a3b8;font-size:0.88rem;line-height:1.45;}"
        "input{width:100%;box-sizing:border-box;padding:10px 12px;margin:12px 0;background:#050811;"
        "border:1px solid #334155;border-radius:7px;color:#f8fafc;font-size:0.95rem;}"
        "button{width:100%;padding:10px 14px;background:#0284c7;border:none;border-radius:7px;"
        "color:#fff;font-weight:600;font-size:0.95rem;cursor:pointer;}</style></head><body>"
        f"<div class='box'><h1>{subtitle}</h1>"
        "<p>Acesso protegido por código de convite. Insira o token recebido para liberar o acesso local nesta sessão.</p>"
        f"<form method='GET' action='{action}'>{hidden_ds}"
        "<input type='password' name='token' placeholder='Código de convite (token)' required autofocus>"
        f"<button type='submit'>{btn_label}</button></form></div></body></html>"
    )
    return html_str.encode("utf-8")


class EdgeAiStaticHandler(SimpleHTTPRequestHandler):
    """Handler HTTP estático + roteamento DRY para endpoints de governança e benchmark."""

    def __init__(self, *args, **kwargs):
        self._pending_auth_cookie = None
        directory = kwargs.pop("directory", None)
        if directory is None:
            srv = args[2] if len(args) >= 3 else kwargs.get("server")
            directory = getattr(srv, "poc_dir", POC_DIR)
        super().__init__(*args, directory=directory, **kwargs)

    def _is_public_only(self) -> bool:
        return bool(getattr(self.server, "public_only", False))

    def _access_token(self) -> str | None:
        return getattr(self.server, "access_token", None)

    def _client_ip(self) -> str:
        fwd = self.headers.get("X-Forwarded-For", "")
        if fwd:
            return fwd.split(",")[0].strip()
        return self.client_address[0] if self.client_address else "unknown"

    def _is_https_request(self) -> bool:
        return isinstance(self.connection, ssl.SSLSocket) or self.headers.get("X-Forwarded-Proto", "").lower() == "https"

    def end_headers(self):
        # Desbloqueia SharedArrayBuffer para ONNX Runtime Web WASM Multi-Thread
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        if not self._is_public_only():
            self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-cache, must-revalidate")
        if getattr(self, "_pending_auth_cookie", None):
            sec_attr = "; Secure" if self._is_https_request() else ""
            self.send_header(
                "Set-Cookie",
                f"{ACCESS_COOKIE_NAME}={self._pending_auth_cookie}; Path=/; HttpOnly; SameSite=Lax{sec_attr}",
            )
            self._pending_auth_cookie = None
        super().end_headers()

    def _send_json(self, status_code: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, status_code: int, body: bytes):
        self.send_response(status_code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def list_directory(self, path):
        if self._is_public_only():
            self._send_json(403, {"ok": False, "error": "Listagem de diretórios desativada no modo público."})
            return None
        return super().list_directory(path)

    def _check_access(self, parsed, params, is_post: bool = False) -> bool:
        if self._is_public_only() and not is_path_allowed_in_public_mode(parsed.path):
            self._send_json(403, {"ok": False, "error": "Recurso bloqueado no modo --public-only."})
            return False

        expected_token = self._access_token()
        if expected_token and not is_token_exempt_asset(parsed.path):
            query_token = params.get("token", [None])[0]
            header_token = self.headers.get("X-Access-Token")
            cookie_header = self.headers.get("Cookie")
            authorized, from_query = validate_access_token(
                expected_token,
                query_token=query_token,
                header_token=header_token,
                cookie_header=cookie_header,
            )
            if not authorized:
                if not is_post and parsed.path in ("/", "/index.html", "/benchmark.html") and not query_token:
                    ds = params.get("dataset", ["tiers"])[0]
                    target_path = "/benchmark.html" if (self._is_public_only() or parsed.path == "/benchmark.html") else "/"
                    self._send_html(401, _build_invite_html(target_path=target_path, default_dataset=ds))
                else:
                    self._send_json(401, {"ok": False, "error": "Token de acesso obrigatório ou inválido."})
                return False
            if from_query:
                self._pending_auth_cookie = expected_token

        return True

    def _poc_dir(self) -> str:
        return getattr(self.server, "poc_dir", POC_DIR)

    def do_GET(self):
        self._pending_auth_cookie = None
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)

        if not self._check_access(parsed, params, is_post=False):
            return

        if parsed.path == "/api/list-demo-series":
            series = params.get("series", [DEFAULT_DEMO_SERIES_ID])[0]
            if not is_safe_path_segment(series):
                self._send_json(400, {"error": "Parâmetro series inválido"})
                return
            if self._is_public_only() and not is_public_series_id(series):
                self._send_json(403, {"error": "Série restrita bloqueada no modo --public-only"})
                return
            payload = list_demo_series(self._poc_dir(), series)
            if payload is None:
                self._send_json(404, {"error": f"Série não encontrada: {series}"})
                return
            self._send_json(200, payload)
            return

        if parsed.path == "/api/model-registry":
            filter_model = params.get("model", [None])[0]
            if filter_model is not None and not is_safe_path_segment(filter_model):
                self._send_json(400, {"status": "error", "error": "Parâmetro model inválido"})
                return
            registry = get_model_registry(self._poc_dir(), filter_model=filter_model)
            if registry is None:
                self._send_json(404, {"status": "error", "error": f"Modelo não encontrado: {filter_model}"})
                return
            self._send_json(200, registry)
            return

        if parsed.path == "/api/host-info":
            info = get_public_host_info() if self._is_public_only() else get_host_hardware_info()
            self._send_json(200, info)
            return

        if parsed.path in ("/ranking.html", "/api/benchmarks-ranking") or parsed.path.startswith("/benchmarks/"):
            if not is_local_only_request(self._client_ip(), self.headers, public_only=self._is_public_only()):
                self._send_json(403, {"ok": False, "error": "Ranking disponível apenas em acesso local direto."})
                return

        if parsed.path == "/api/benchmarks-ranking":
            self._send_json(200, get_benchmarks_ranking(self._poc_dir()))
            return

        if parsed.path in ("/", ""):
            if self._is_public_only():
                self.send_response(302)
                self.send_header("Location", "/benchmark.html?dataset=tiers")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self):
        self._pending_auth_cookie = None
        parsed = urlparse(self.path)
        params = parse_qs(parsed.query)

        if not self._check_access(parsed, params, is_post=True):
            return

        if parsed.path == "/api/save-benchmark":
            if self._is_public_only() and not self.server.allow_public_save(self._client_ip()):
                self._send_json(429, {"ok": False, "error": "Limite de envios excedido temporariamente. Aguarde alguns minutos."})
                return
            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                if content_len <= 0 or content_len > MAX_BENCHMARK_PAYLOAD_BYTES:
                    raise ValueError("Payload de benchmark inválido ou acima de 5 MB.")
                raw = self.rfile.read(content_len)
                data = json.loads(raw.decode("utf-8"))
                if self._is_public_only():
                    validate_public_benchmark_payload(data)
                saved_rel_path = save_benchmark_report(self._poc_dir(), data)
                self._send_json(200, {"ok": True, "path": saved_rel_path})
            except Exception as err:
                self._send_json(400, {"ok": False, "error": str(err)})
            return

        self._send_json(404, {"ok": False, "error": "Rota não encontrada"})

    def log_message(self, format, *args):
        sys.stderr.write(f"[{self.log_date_time_string()}] {args[0]} - {args[1]}\n")


class EdgeAiHTTPServer(ThreadingHTTPServer):
    request_queue_size = 64
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address,
        RequestHandlerClass,
        poc_dir: str = POC_DIR,
        public_only: bool = False,
        access_token: str | None = None,
    ):
        self.poc_dir = poc_dir
        self.public_only = bool(public_only)
        self.access_token = access_token or None
        self._save_rate_log: dict[str, deque[float]] = {}
        self._rate_lock = threading.Lock()
        super().__init__(server_address, RequestHandlerClass)

    def allow_public_save(self, client_ip: str) -> bool:
        """Limita POST /api/save-benchmark por IP em janela deslizante no modo --public-only."""
        now = time.monotonic()
        with self._rate_lock:
            bucket = self._save_rate_log.setdefault(client_ip, deque())
            while bucket and (now - bucket[0]) > PUBLIC_SAVE_RATE_WINDOW_SEC:
                bucket.popleft()
            if len(bucket) >= PUBLIC_SAVE_RATE_LIMIT:
                return False
            bucket.append(now)
            return True

    def handle_error(self, request, client_address):
        exc_type, _, _ = sys.exc_info()
        if exc_type in (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            return
        super().handle_error(request, client_address)


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    poc_dir: str = POC_DIR,
    public_only: bool = False,
    access_token: str | None = None,
) -> EdgeAiHTTPServer:
    """Factory isolada para iniciar o servidor em testes automatizados (porta 0) ou produção."""
    return EdgeAiHTTPServer(
        (host, port),
        EdgeAiStaticHandler,
        poc_dir=poc_dir,
        public_only=public_only,
        access_token=access_token,
    )


def create_https_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_HTTPS_PORT,
    poc_dir: str = POC_DIR,
    cert_path: str = "",
    key_path: str = "",
    public_only: bool = False,
    access_token: str | None = None,
) -> EdgeAiHTTPServer:
    """Factory isolada para servidor HTTPS LAN (desbloqueia SharedArrayBuffer/WebCrypto em Firefox e Safari)."""
    server = EdgeAiHTTPServer(
        (host, port),
        EdgeAiStaticHandler,
        poc_dir=poc_dir,
        public_only=public_only,
        access_token=access_token,
    )
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.load_cert_chain(certfile=cert_path, keyfile=key_path)
    server.socket = ctx.wrap_socket(server.socket, server_side=True)
    return server


def open_browser(local_url: str):
    time.sleep(1.0)
    print(f"\n[+] Opening Zero-Egress Browser Runtime in browser: {local_url}")
    webbrowser.open(local_url)


def parse_cli_args(argv=None):
    parser = argparse.ArgumentParser(description="Zero-Egress Browser Runtime — Static Server & In-Browser Benchmark Suite")
    parser.add_argument("--no-browser", action="store_true", help="Não abre o navegador automaticamente.")
    parser.add_argument("--https", action="store_true", help="Inicia também servidor HTTPS LAN (certificado autoassinado local).")
    parser.add_argument("--public-only", action="store_true", help="Bloqueia 100%% dos exames institucionais e rotas administrativas (modo seguro para túnel/internet).")
    parser.add_argument("--access-token", default=os.environ.get("RNDS_ACCESS_TOKEN", ""), help="Token de convite obrigatório (?token=... / Cookie / X-Access-Token).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"Porta HTTP (padrão {DEFAULT_PORT}).")
    parser.add_argument("--https-port", type=int, default=DEFAULT_HTTPS_PORT, help=f"Porta HTTPS LAN (padrão {DEFAULT_HTTPS_PORT}).")
    return parser.parse_args(argv)


def main():
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_cli_args()
    os.chdir(POC_DIR)
    lan_ip = get_lan_ip()
    enable_https = args.https
    public_only = args.public_only
    access_token = (args.access_token or "").strip() or None
    local_url = f"http://127.0.0.1:{args.port}"
    lan_url = f"http://{lan_ip}:{args.port}"
    lan_https_url = f"https://{lan_ip}:{args.https_port}"

    print("=" * 76)
    print("  Hospital Israelita Albert Einstein — Proadi-SUS Imaging Bank")
    print("  Zero-Egress Browser Runtime • Proadi-SUS Imaging Bank / Hospital Israelita Albert Einstein")
    print(f"  Modo Servidor:    {'PUBLIC-ONLY (Zero Exames Institucionais)' if public_only else 'COMPLETO (PoC Local/LAN)'}")
    print(f"  Autenticação:     {'Token de Convite ATIVO' if access_token else 'Sem token (aberto na origem)'}")
    print(f"  URL Local:        {local_url}")
    print(f"  URL na Rede (LAN): {lan_url}")
    if enable_https:
        print(f"  URL HTTPS (LAN):  {lan_https_url}  [Firefox / Safari Secure Context]")
    if access_token:
        print(f"  External Invite:  https://<your-tls-host>/benchmark.html?dataset=tiers&token={access_token}")
    print("  Arquitetura:      100% Client-Side / Zero Egress (Nenhum DICOM sai da máquina)")
    print("  Hardware Edge:    ONNX Runtime Web (WASM SIMD FP32-First / WebGL / WebGPU)")
    print("  Local Output: HL7 FHIR R4-Formatted Technical Result Bundles + WebCrypto SHA-256 (Offline)")
    print("=" * 76)

    if not args.no_browser:
        threading.Thread(target=open_browser, args=(local_url,), daemon=True).start()

    server = create_server(
        DEFAULT_HOST,
        args.port,
        poc_dir=POC_DIR,
        public_only=public_only,
        access_token=access_token,
    )
    https_server = None
    if enable_https:
        cert_path, key_path = ensure_self_signed_lan_cert(POC_DIR, lan_ip)
        https_server = create_https_server(
            DEFAULT_HOST,
            args.https_port,
            poc_dir=POC_DIR,
            cert_path=cert_path,
            key_path=key_path,
            public_only=public_only,
            access_token=access_token,
        )
        threading.Thread(target=https_server.serve_forever, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[*] Servidor encerrado.")
        server.server_close()
        if https_server:
            https_server.shutdown()
            https_server.server_close()


if __name__ == "__main__":
    main()
