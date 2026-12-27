"""Offline verification: looks for accidental network/API dependencies.

Checks (see scripts/offline_check.py for the command-line wrapper):
 1. Static scan of project .py files for network/cloud/API libraries (AST imports).
 2. Static scan for hard-coded web URLs and API-key style names inside code.
 3. requirements.txt scan for cloud/API client packages.
 4. Local configuration (no telemetry, localhost only).
 5. Runtime test of the offline guard (external connection must be blocked, loopback allowed).
What this CANNOT prove: the internal behaviour of third-party packages (Streamlit, PyTorch,
Ultralytics) was not audited line by line; the runtime guard is what blocks them in offline mode.
"""
from __future__ import annotations

import ast
import json
import re
import socket
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from core import offline_guard

BANNED_IMPORTS = {
    "requests", "urllib.request", "urllib3", "http.client", "httpx", "aiohttp", "ftplib", "smtplib",
    "telnetlib", "websocket", "websockets", "boto3", "botocore", "openai", "anthropic", "google.cloud",
    "firebase_admin", "azure", "paramiko", "pymongo", "psycopg2", "mysql", "redis", "sentry_sdk",
    "posthog", "mixpanel", "aiortc", "streamlit_webrtc", "huggingface_hub", "gradio_client", "wandb",
}
BANNED_REQUIREMENTS = {"requests", "httpx", "aiohttp", "boto3", "openai", "anthropic", "firebase-admin",
                       "streamlit-webrtc", "aiortc", "sentry-sdk", "posthog", "mixpanel", "wandb",
                       "huggingface-hub", "google-cloud-storage", "pymongo", "psycopg2", "redis"}
SOCKET_ALLOWED_IN = {"core/offline_guard.py", "core/offline_verify.py"}
SKIP_DIRS = {"tests", ".venv", "venv", "env", "__pycache__", "site-packages", ".git", "node_modules"}
URL_RE = re.compile(r"https?://(?!127\.0\.0\.1|localhost)", re.I)
SECRET_NAME_RE = re.compile(r"(API[_-]?KEY|ACCESS[_-]?TOKEN|SECRET[_-]?KEY|AUTH[_-]?TOKEN)", re.I)


def _py_files(root: Path) -> List[Path]:
    return [p for p in root.rglob("*.py") if not (set(p.relative_to(root).parts) & SKIP_DIRS)]


def _imports(tree: ast.AST) -> List[str]:
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.append(node.module)
    return names


def _is_banned(mod: str) -> bool:
    return any(mod == b or mod.startswith(b + ".") for b in BANNED_IMPORTS)


def check_static_code(root: Path) -> Dict:
    bad_imports, urls, secrets = [], [], []
    for p in _py_files(root):
        rel = p.relative_to(root).as_posix()
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError as exc:
            bad_imports.append(f"{rel}: syntax error {exc}")
            continue
        for mod in _imports(tree):
            if _is_banned(mod):
                bad_imports.append(f"{rel}: imports {mod}")
            if mod.split(".")[0] == "socket" and rel not in SOCKET_ALLOWED_IN:
                bad_imports.append(f"{rel}: imports socket (only the offline guard may)")
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if rel not in SOCKET_ALLOWED_IN and URL_RE.search(node.value):
                    urls.append(f"{rel}:{node.lineno}")
                if SECRET_NAME_RE.search(node.value) and rel not in SOCKET_ALLOWED_IN:
                    secrets.append(f"{rel}:{node.lineno}")
    ok = not (bad_imports or urls or secrets)
    return {"name": "static_code_scan", "passed": ok, "files_scanned": len(_py_files(root)),
            "detail": {"banned_imports": bad_imports, "web_url_literals": urls, "api_key_names": secrets}}


def check_requirements(root: Path) -> Dict:
    req = root / "requirements.txt"
    found = []
    if req.exists():
        for line in req.read_text(encoding="utf-8").splitlines():
            name = re.split(r"[<>=!~\[; ]", line.strip(), maxsplit=1)[0].lower().replace("_", "-")
            if name in BANNED_REQUIREMENTS:
                found.append(name)
    return {"name": "requirements_scan", "passed": req.exists() and not found,
            "detail": {"found_banned": found, "requirements_exists": req.exists()}}


def check_local_config(root: Path) -> Dict:
    cfg = root / ".streamlit" / "config.toml"
    text = cfg.read_text(encoding="utf-8") if cfg.exists() else ""
    no_stats = re.search(r"gatherUsageStats\s*=\s*false", text, re.I) is not None
    localhost = re.search(r'address\s*=\s*"127\.0\.0\.1"', text) is not None
    env_example = (root / ".env.example").read_text(encoding="utf-8") if (root / ".env.example").exists() else ""
    no_keys = not SECRET_NAME_RE.search(env_example.replace("EOTD_", ""))
    return {"name": "local_config", "passed": no_stats and localhost and no_keys,
            "detail": {"usage_stats_disabled": no_stats, "bound_to_localhost": localhost,
                       "no_api_keys_in_env_example": no_keys}}


def check_runtime_guard() -> Dict:
    was_enabled = offline_guard.is_enabled()
    results = {}
    offline_guard.enable()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.settimeout(1)
            s.connect(("8.8.8.8", 53))
            results["external_connect_blocked"] = False
        except offline_guard.OfflineModeError:
            results["external_connect_blocked"] = True
        except OSError:
            results["external_connect_blocked"] = False
        finally:
            s.close()
        try:
            socket.getaddrinfo("example.com", 80)
            results["dns_lookup_blocked"] = False
        except offline_guard.OfflineModeError:
            results["dns_lookup_blocked"] = True
        except OSError:
            results["dns_lookup_blocked"] = False
        # loopback must still work (Streamlit needs it). bind/listen are inside the try:
        # on a locked-down host they raise OSError, which would otherwise escape and kill
        # the whole report instead of recording one failed check, and leak the socket.
        srv = cli = None
        try:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.bind(("127.0.0.1", 0)); srv.listen(1)
            cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            cli.connect(("127.0.0.1", srv.getsockname()[1]))
            results["loopback_allowed"] = True
        except OSError:
            results["loopback_allowed"] = False
        finally:
            for sk in (cli, srv):
                if sk is not None:
                    sk.close()
    finally:
        if not was_enabled:
            offline_guard.disable()
    return {"name": "runtime_offline_guard", "passed": all(results.values()), "detail": results}


def run_all(root: Path, report_path: Path | None = None) -> Dict:
    root = Path(root)
    checks = [check_static_code(root), check_requirements(root), check_local_config(root), check_runtime_guard()]
    report = {"created_at": datetime.now().isoformat(timespec="seconds"),
              "all_passed": all(c["passed"] for c in checks), "checks": checks,
              "limits": ["Third-party package internals (Streamlit, PyTorch, Ultralytics) were not audited line by "
                         "line; the runtime guard blocks their external connections when offline mode is on.",
                         "This report does not prove behaviour with the computer's network cable unplugged; "
                         "test that yourself (see docs/installation.md)."]}
    if report_path:
        report_path = Path(report_path); report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
