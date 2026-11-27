"""
Zero-Egress Browser Runtime — Domain Services & Fail-Closed OTA Registry.
Responsabilidades isoladas e testáveis sem dependência de socket HTTP:
- Coleta de metadados do host (hardware local)
- Validação de segmentos de caminho (anti-path-traversal)
- Registro e digest SHA-256 para governança OTA de modelos ONNX
- Listagem de séries DICOM demo e persistência segura de relatórios JSON
"""

import datetime
import hashlib
import hmac
import ipaddress
import json
import os
import platform
import re
import socket
import sys
import time
from http.cookies import SimpleCookie
from urllib.parse import unquote

DEFAULT_PORT = 8002
DEFAULT_HTTPS_PORT = 8443
DEFAULT_HOST = "0.0.0.0"
DEFAULT_DEMO_SERIES_ID = "Series_280d3431-7404fb38-0571ceba-d8eb14de-24ec440e"
MAX_BENCHMARK_PAYLOAD_BYTES = 5 * 1024 * 1024  # 5 MiB

ACCESS_COOKIE_NAME = "rnds_bench_token"
PUBLIC_EXAM_EXACT_PATHS = frozenset({
    "/static/example_exams/MCUCXR_0001_0.png",
    "/static/example_exams/ISIC_0024211.jpg",
    "/static/cohort30-manifest.json",
})
PUBLIC_API_PATHS = frozenset({
    "/api/host-info",
    "/api/model-registry",
    "/api/list-demo-series",
    "/api/save-benchmark",
})
PUBLIC_STATIC_ASSET_EXTS = (".js", ".wasm")
PUBLIC_IMAGE_EXTS = (".png", ".jpg", ".jpeg")

_MODEL_REGISTRY_CACHE = {}


def is_safe_path_segment(value: str) -> bool:
    """Rejeita segmentos vazios ou com tentativa de path traversal (fail-closed)."""
    if not value or not isinstance(value, str):
        return False
    return ".." not in value and "/" not in value and "\\" not in value


def compute_file_sha256(path: str) -> str:
    """Calcula digest SHA-256 em streaming para manifestos OTA de modelos ONNX."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_host_hardware_info() -> dict:
    """Coleta metadados básicos de hardware (hostname, CPU, RAM) sem dependências externas."""
    cpu_name = platform.processor() or "Unknown CPU"
    ram_gb = None

    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            if val:
                cpu_name = str(val).strip()
            winreg.CloseKey(key)
        except Exception:
            pass
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            mem = MEMORYSTATUSEX()
            mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
                ram_gb = round(mem.ullTotalPhys / (1024 ** 3), 2)
        except Exception:
            pass
    elif os.path.isfile("/proc/meminfo"):
        try:
            with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        ram_gb = round(kb / (1024 ** 2), 2)
                        break
        except Exception:
            pass

    return {
        "hostname": socket.gethostname(),
        "os": platform.platform(),
        "arch": platform.machine(),
        "cpu_name": cpu_name,
        "logical_cpus": os.cpu_count(),
        "ram_gb": ram_gb,
        "python_version": platform.python_version(),
        "public_only": False,
    }


def get_public_host_info() -> dict:
    """Retorna metadados sanitizados do gateway público sem expor hostname/hardware privado."""
    return {
        "hostname": "Zero-Egress-Public-Gateway",
        "os": "Public Edge Gateway",
        "arch": "x86_64",
        "cpu_name": "Redacted (Public Mode)",
        "logical_cpus": None,
        "ram_gb": None,
        "python_version": None,
        "public_only": True,
    }


def is_public_series_id(series_id: str) -> bool:
    """Permite exclusivamente séries públicas TCIA (nunca séries institucionais) no modo --public-only."""
    return is_safe_path_segment(series_id) and series_id.startswith("Series_TCIA_")


def is_path_allowed_in_public_mode(url_path: str) -> bool:
    """Allowlist fail-closed estrita para exposição externa: bloqueia exames institucionais, JSONs salvos e código-fonte."""
    if not isinstance(url_path, str):
        return False
    raw = unquote(url_path.split("?", 1)[0].split("#", 1)[0])
    if not raw.startswith("/") or ".." in raw or "\\" in raw or "\x00" in raw:
        return False
    if raw in ("/", "/benchmark.html", "/favicon.ico"):
        return True
    if raw in PUBLIC_API_PATHS or raw in PUBLIC_EXAM_EXACT_PATHS:
        return True
    if raw.startswith("/static/js/"):
        seg = raw[len("/static/js/"):]
        return is_safe_path_segment(seg) and seg.lower().endswith(PUBLIC_STATIC_ASSET_EXTS)
    if raw.startswith("/static/models/"):
        seg = raw[len("/static/models/"):]
        return is_safe_path_segment(seg) and seg.lower().endswith(".onnx")
    if raw.startswith("/static/example_exams/cohort30/"):
        rest = raw[len("/static/example_exams/cohort30/"):]
        parts = rest.split("/")
        return (
            len(parts) == 2
            and parts[0] in ("cxr", "skin")
            and is_safe_path_segment(parts[1])
            and parts[1].lower().endswith(PUBLIC_IMAGE_EXTS)
        )
    if raw.startswith("/example_exams/TC_Cranio/"):
        rest = raw[len("/example_exams/TC_Cranio/"):]
        parts = rest.split("/")
        return (
            len(parts) == 2
            and is_public_series_id(parts[0])
            and is_safe_path_segment(parts[1])
        )
    return False


def is_token_exempt_asset(url_path: str) -> bool:
    """Assets de runtime público (.js/.wasm em /static/js/) dispensam cookie para evitar falhas em Web Workers cross-engine."""
    raw = unquote((url_path or "").split("?", 1)[0].split("#", 1)[0])
    if raw == "/favicon.ico":
        return True
    if raw.startswith("/static/js/") and ".." not in raw and "\\" not in raw:
        seg = raw[len("/static/js/"):]
        return is_safe_path_segment(seg) and seg.lower().endswith(PUBLIC_STATIC_ASSET_EXTS)
    return False


def validate_access_token(
    expected_token: str | None,
    query_token: str | None = None,
    header_token: str | None = None,
    cookie_header: str | None = None,
) -> tuple[bool, bool]:
    """Valida token de convite em tempo constante via query (?token=), header X-Access-Token ou cookie HttpOnly."""
    if not expected_token:
        return True, False
    expected = str(expected_token)
    if query_token and hmac.compare_digest(str(query_token), expected):
        return True, True
    if header_token and hmac.compare_digest(str(header_token), expected):
        return True, False
    if cookie_header:
        jar = SimpleCookie()
        try:
            jar.load(cookie_header)
        except Exception:
            jar = None
        if jar and ACCESS_COOKIE_NAME in jar:
            val = jar[ACCESS_COOKIE_NAME].value
            if val and hmac.compare_digest(str(val), expected):
                return True, False
    return False, False


def validate_public_benchmark_payload(payload: dict) -> None:
    """Garante esquema mínimo válido antes de persistir relatórios enviados por convidados externos."""
    if not isinstance(payload, dict):
        raise ValueError("Payload JSON deve ser um objeto.")
    body = payload.get("results", payload)
    if not isinstance(body, dict):
        raise ValueError("Campo 'results' deve ser um objeto JSON.")
    env = body.get("environment")
    if not isinstance(env, dict) or not isinstance(env.get("browser"), dict):
        raise ValueError("Relatório inválido: 'environment.browser' obrigatório.")
    if not any(k in body for k in ("tiers_matrix", "cohort30", "benchmarks")):
        raise ValueError("Relatório inválido: resultados de benchmark ausentes.")


def get_lan_ip() -> str:
    """Descobre o IP LAN principal para acesso de clientes Wi-Fi."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def get_model_registry(poc_dir: str, filter_model: str = None):
    """Retorna catálogo oficial de modelos ONNX com tamanho e SHA-256 para validação OTA."""
    models_dir = os.path.join(poc_dir, "static", "models")
    models = {}
    if os.path.isdir(models_dir):
        for fname in sorted(os.listdir(models_dir)):
            if not fname.lower().endswith(".onnx"):
                continue
            fpath = os.path.join(models_dir, fname)
            if not os.path.isfile(fpath):
                continue
            st = os.stat(fpath)
            cache_key = (fpath, fname)
            cached = _MODEL_REGISTRY_CACHE.get(cache_key)
            if cached and cached["mtime_ns"] == st.st_mtime_ns and cached["size_bytes"] == st.st_size:
                entry = cached["entry"]
            else:
                sha = compute_file_sha256(fpath)
                entry = {
                    "filename": fname,
                    "size_bytes": st.st_size,
                    "sha256": sha,
                    "download_url": f"/static/models/{fname}",
                    "updated_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime)),
                }
                _MODEL_REGISTRY_CACHE[cache_key] = {
                    "mtime_ns": st.st_mtime_ns,
                    "size_bytes": st.st_size,
                    "entry": entry,
                }
            models[fname] = entry

    if filter_model is not None:
        if filter_model not in models:
            return None
        return {
            "status": "ok",
            "service": "Zero-Egress Browser Runtime — Model Registry & OTA Governance",
            "model": models[filter_model],
            "models": {filter_model: models[filter_model]},
        }

    return {
        "status": "ok",
        "service": "Zero-Egress Browser Runtime — Model Registry & OTA Governance",
        "models": models,
    }


def list_demo_series(poc_dir: str, series_id: str) -> dict:
    """Lista arquivos ordenados de uma série DICOM demo existente no disco."""
    series_dir = os.path.join(poc_dir, "example_exams", "TC_Cranio", series_id)
    if not os.path.isdir(series_dir):
        return None
    files = sorted(
        f for f in os.listdir(series_dir)
        if os.path.isfile(os.path.join(series_dir, f))
    )
    return {
        "series": series_id,
        "count": len(files),
        "files": [f"/example_exams/TC_Cranio/{series_id}/{fname}" for fname in files],
    }


def save_benchmark_report(poc_dir: str, payload: dict) -> str:
    """Sanitiza nome do arquivo e persiste relatório JSON em benchmarks/."""
    if not isinstance(payload, dict):
        raise ValueError("Payload JSON deve ser um objeto.")

    raw_name = str(payload.get("filename") or f"browser_benchmark_{int(time.time())}.json")
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", os.path.basename(raw_name)).lstrip("._")
    if not safe_name:
        safe_name = f"browser_benchmark_{int(time.time())}.json"
    if not safe_name.endswith(".json"):
        safe_name += ".json"

    bench_dir = os.path.join(poc_dir, "benchmarks")
    os.makedirs(bench_dir, exist_ok=True)
    target_path = os.path.join(bench_dir, safe_name)

    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(payload.get("results", payload), f, indent=2, ensure_ascii=False)

    return f"benchmarks/{safe_name}"


def ensure_self_signed_lan_cert(poc_dir: str, lan_ip: str = "127.0.0.1") -> tuple[str, str]:
    """Gera (ou reutiliza) certificado TLS autoassinado local com SAN do IP LAN para Firefox/Safari Secure Context."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    certs_dir = os.path.join(poc_dir, ".certs")
    os.makedirs(certs_dir, exist_ok=True)
    cert_path = os.path.join(certs_dir, "lan_cert.pem")
    key_path = os.path.join(certs_dir, "lan_key.pem")
    meta_path = os.path.join(certs_dir, "lan_ip.txt")

    if (
        os.path.isfile(cert_path)
        and os.path.isfile(key_path)
        and os.path.isfile(meta_path)
        and open(meta_path, "r", encoding="utf-8").read().strip() == lan_ip
    ):
        return cert_path, key_path

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Zero-Egress Browser Runtime Local LAN"),
        x509.NameAttribute(NameOID.COMMON_NAME, lan_ip),
    ])
    san_entries = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
    ]
    try:
        parsed_ip = ipaddress.ip_address(lan_ip)
        if str(parsed_ip) != "127.0.0.1":
            san_entries.append(x509.IPAddress(parsed_ip))
    except ValueError:
        san_entries.append(x509.DNSName(lan_ip))

    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .sign(key, hashes.SHA256())
    )

    with open(key_path, "wb") as fk:
        fk.write(
            key.private_bytes(
                encoding=serialization.Encoding.PEM,
                format=serialization.PrivateFormat.TraditionalOpenSSL,
                encryption_algorithm=serialization.NoEncryption(),
            )
        )
    with open(cert_path, "wb") as fc:
        fc.write(cert.public_bytes(serialization.Encoding.PEM))
    with open(meta_path, "w", encoding="utf-8") as fm:
        fm.write(lan_ip)

    return cert_path, key_path


def _extract_host_without_port(host_header: str) -> str:
    """Extrai o hostname de um cabeçalho Host HTTP (suporta IPv4, domínio e [IPv6]:porta)."""
    raw = str(host_header or "").strip().lower()
    if not raw:
        return ""
    if raw.startswith("["):
        end = raw.find("]")
        return raw[1:end] if end != -1 else raw
    if raw.count(":") == 1:
        return raw.split(":", 1)[0]
    return raw


def is_local_only_request(client_ip: str, headers=None, public_only: bool = False) -> bool:
    """Restringe rotas administrativas/ranking estritamente a acessos diretos locais/LAN."""
    if public_only:
        return False

    hdrs = headers or {}
    lower_keys = {str(k).lower(): str(v) for k, v in hdrs.items()} if hasattr(hdrs, "items") else {}
    for proxy_hdr in ("cf-connecting-ip", "cf-ray", "x-forwarded-for", "x-forwarded-host", "forwarded"):
        if lower_keys.get(proxy_hdr):
            return False

    ip_clean = str(client_ip or "").split("%", 1)[0].strip()
    try:
        ip_obj = ipaddress.ip_address(ip_clean)
        if not (ip_obj.is_loopback or ip_obj.is_private):
            return False
    except ValueError:
        return False

    host_only = _extract_host_without_port(lower_keys.get("host", ""))
    if host_only and host_only not in ("localhost", "127.0.0.1", "::1") and not host_only.endswith(".local"):
        try:
            host_ip = ipaddress.ip_address(host_only)
            if not (host_ip.is_loopback or host_ip.is_private):
                return False
        except ValueError:
            return False

    return True


def _classify_device_category(browser: dict, device_label: str) -> str:
    """Classifica o dispositivo em 'mobile' ou 'desktop' a partir dos metadados do navegador."""
    ua = str(browser.get("user_agent") or "").lower()
    plat = str(browser.get("platform") or "").lower()
    client = str(browser.get("client_device") or "").lower()
    lbl = str(device_label or "").lower()
    if any(k in ua or k in plat or k in client or k in lbl for k in (
        "iphone", "ipad", "ipod", "android", "mobile", "moto", "sm-", "poco", "2602bpc18g", "xiaomi", "samsung"
    )):
        return "mobile"
    return "desktop"


def _extract_tier_block(info: dict, task: str, ref_skin_top1: list, ref_neuro_fnv: list) -> dict:
    """Normaliza estatísticas e paridade de um bloco (webgpu/webgl/wasm) de benchmark."""
    if not isinstance(info, dict):
        return {"status": "missing"}
    status = info.get("status")
    if status != "supported":
        return {
            "status": status or "unsupported",
            "error": info.get("error") or info.get("reason") or "",
        }

    inf = info.get("inference") or {}
    cases = info.get("cases") or []
    out = {
        "status": "supported",
        "provider": info.get("active_provider"),
        "compileMs": info.get("compile_ms"),
        "runs": inf.get("runs") if inf.get("runs") is not None else len(cases),
        "meanMs": inf.get("mean_ms"),
        "medianMs": inf.get("median_ms"),
        "stdMs": inf.get("std_ms"),
        "minMs": inf.get("min_ms"),
        "maxMs": inf.get("max_ms"),
        "casesCount": len(cases),
    }
    if task == "skin_2d" and cases and len(ref_skin_top1) == len(cases):
        matches = sum(1 for i, c in enumerate(cases) if c.get("top_class") == ref_skin_top1[i])
        out["parityMatch"] = matches
        out["parityTotal"] = len(cases)
    elif task == "neuro_3d" and cases and len(ref_neuro_fnv) == len(cases):
        matches = sum(
            1 for i, c in enumerate(cases)
            if (c.get("brain_mask_fnv1a"), c.get("ventricle_mask_fnv1a")) == ref_neuro_fnv[i]
        )
        out["parityMatch"] = matches
        out["parityTotal"] = len(cases)
    return out


def get_benchmarks_ranking(poc_dir: str) -> dict:
    """Lê todos os JSONs em benchmarks/ e devolve registros normalizados para ranking em tempo real."""
    bench_dir = os.path.join(poc_dir, "benchmarks")
    parsed_files = []
    if os.path.isdir(bench_dir):
        for fname in sorted(os.listdir(bench_dir)):
            if not fname.lower().endswith(".json"):
                continue
            fpath = os.path.join(bench_dir, fname)
            if not os.path.isfile(fpath):
                continue
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, dict) or "environment" not in data:
                    continue
                st = os.stat(fpath)
                mtime_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(st.st_mtime))
                parsed_files.append((fname, st.st_mtime, mtime_iso, data))
            except Exception:
                continue

    # Seleciona baseline WASM canônica (preferência RTX5050_teste_ultima_versao, senão primeiro tiers full válido)
    ref_skin_top1 = []
    ref_neuro_fnv = []
    preferred = [item for item in parsed_files if "teste_ultima_versao_tiers" in item[0] and "RTX5050" in item[0]]
    candidates = preferred + [item for item in parsed_files if "tiers_matrix" in item[3]]
    for _, _, _, d in candidates:
        tm = d.get("tiers_matrix") or {}
        sc = (tm.get("skin_2d") or {}).get("wasm", {}).get("cases") or []
        nc = (tm.get("neuro_3d") or {}).get("wasm", {}).get("cases") or []
        if not ref_skin_top1 and len(sc) >= 10:
            ref_skin_top1 = [c.get("top_class") for c in sc]
        if not ref_neuro_fnv and len(nc) >= 10:
            ref_neuro_fnv = [(c.get("brain_mask_fnv1a"), c.get("ventricle_mask_fnv1a")) for c in nc]
        if ref_skin_top1 and ref_neuro_fnv:
            break

    entries = []
    for fname, mtime_epoch, mtime_iso, d in parsed_files:
        env = d.get("environment") or {}
        browser = env.get("browser") or {}
        webgl = browser.get("webgl") or {}
        device_label = env.get("device_label") or browser.get("client_device") or fname
        gpu_renderer = str(webgl.get("renderer") or "")
        hw_cores = browser.get("hardware_concurrency")

        # Canonicaliza variantes do servidor XEON 28-core (incluindo spoof GTX 980 do Firefox)
        if hw_cores == 28 or str(device_label).startswith("Win_28c_"):
            if "E5-2680v4" not in str(device_label):
                device_label = "XEON_28c_RTX5050"
            if "GTX 980" in gpu_renderer:
                gpu_renderer = "ANGLE (NVIDIA, NVIDIA GeForce RTX 5050 — Firefox spoof: GTX 980)"

        if "tiers_matrix" in d:
            preset = env.get("dataset_preset") or "tiers"
        elif "cohort30" in d:
            preset = env.get("dataset_preset") or "cohort30"
        else:
            preset = env.get("dataset_preset") or ("public" if "_public_" in fname else "canonical")

        suite_mode = env.get("suite_mode") or ("2d_only" if "2d_only" in fname else "full")
        tiers = {"thorax_2d": {}, "skin_2d": {}, "neuro_3d": {}}

        if "tiers_matrix" in d:
            tm = d.get("tiers_matrix") or {}
            for task in ("thorax_2d", "skin_2d", "neuro_3d"):
                tblock = tm.get(task) or {}
                for tier in ("wasm", "webgl", "webgpu"):
                    tiers[task][tier] = _extract_tier_block(tblock.get(tier), task, ref_skin_top1, ref_neuro_fnv)
        elif "cohort30" in d:
            c30 = d.get("cohort30") or {}
            for task in ("thorax_2d", "skin_2d", "neuro_3d"):
                tb = c30.get(task) or {}
                if tb and not tb.get("skipped") and tb.get("inference"):
                    tiers[task]["wasm"] = _extract_tier_block({**tb, "status": "supported"}, task, ref_skin_top1, ref_neuro_fnv)
                elif tb:
                    tiers[task]["wasm"] = {"status": "skipped", "error": tb.get("reason") or "skipped"}
        else:
            bm = d.get("benchmarks") or {}
            map_single = [
                ("thorax_2d", "thorax_cxr_2d"),
                ("skin_2d", "skin_melanoma_2d"),
                ("neuro_3d", "neuro_deepcte3d_3d"),
            ]
            for task, bkey in map_single:
                blk = bm.get(bkey) or {}
                if blk and not blk.get("skipped") and blk.get("inference"):
                    prov = str(blk.get("active_provider") or "").lower()
                    tname = "webgpu" if "webgpu" in prov else ("webgl" if "webgl" in prov else "wasm")
                    tiers[task][tname] = _extract_tier_block({**blk, "status": "supported"}, task, ref_skin_top1, ref_neuro_fnv)
                elif blk:
                    tiers[task]["wasm"] = {"status": "skipped", "error": blk.get("reason") or "skipped"}

        entries.append({
            "filename": fname,
            "mtimeEpoch": mtime_epoch,
            "mtimeIso": mtime_iso,
            "timestampIso": env.get("timestamp_iso") or mtime_iso,
            "datasetPreset": preset,
            "suiteMode": suite_mode,
            "deviceLabel": device_label,
            "clientDevice": browser.get("client_device") or "",
            "deviceClass": _classify_device_category(browser, device_label),
            "browserName": browser.get("browser_name") or "Chrome",
            "browserVersion": browser.get("browser_version") or "",
            "browserEngine": browser.get("browser_engine") or "",
            "hardwareConcurrency": browser.get("hardware_concurrency"),
            "deviceMemoryGb": browser.get("device_memory_gb"),
            "gpuRenderer": gpu_renderer,
            "crossOriginIsolated": bool(browser.get("cross_origin_isolated")),
            "numThreads": browser.get("ort_wasm_num_threads"),
            "accessOrigin": env.get("access_origin") or "",
            "tiers": tiers,
        })

    entries.sort(key=lambda e: e["mtimeEpoch"], reverse=True)
    return {
        "status": "ok",
        "generatedAtIso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "totalFiles": len(entries),
        "entries": entries,
    }
