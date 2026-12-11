"""Lightweight local web UI server for modernization inputs with background Langfuse tracing."""

from collections import OrderedDict
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
import urllib.parse
import uuid

import requests

from src.evaluator import STANDARDS
from src.modernization_workflow import (
    _get_tracing_environment,
    _is_tracing_enabled,
    _redact_for_telemetry,
    run_modernization_workflow,
    run_project_modernization_workflow,
    run_repo_modernization_workflow,
)
from src.ollama_client import MODEL_NAME, OLLAMA_URL
from src.repo_scanner import scan_repository

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional when env vars are already exported
    load_dotenv = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UI_HTML_PATH = PROJECT_ROOT / "ui" / "index.html"
MAX_BODY_BYTES = 1_048_576
MAX_JOB_HISTORY = 50

DEFAULT_SUITE = [
    {"name": "springboot", "version": "2.5.0"},
    {"name": "react", "version": "18.2.0"},
    {"name": "angular", "version": "16.0.0"},
    {"name": "dotnet", "version": "8.0.0"},
    {"name": "nodejs", "version": "20.11.0"},
    {"name": "struts", "version": "2.3.37"},
]


def _utc_now_iso():
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def _clean_optional_str(value):
    """Return stripped non-empty string or None."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _ensure_env_loaded():
    """Load .env once when available so Langfuse config reflects local settings."""
    if load_dotenv is not None:
        load_dotenv()


def _check_ollama_status(timeout_s=1.0):
    """Check whether local Ollama is reachable without failing if offline."""
    parsed = urllib.parse.urlsplit(OLLAMA_URL)
    tags_url = f"{parsed.scheme}://{parsed.netloc}/api/tags"
    try:
        resp = requests.get(tags_url, timeout=timeout_s)
        reachable = resp.status_code == 200
    except Exception:
        reachable = False
    return {
        "model": MODEL_NAME,
        "url": OLLAMA_URL,
        "reachable": reachable,
    }


def build_ui_config(check_ollama=True):
    """Build non-secret configuration and runtime status for the UI."""
    _ensure_env_loaded()
    tech_standards = STANDARDS.get("technologyStandards", {})
    frameworks = []
    for key, spec in tech_standards.items():
        if not isinstance(spec, dict):
            continue
        version_policy = spec.get("versionPolicy") or {}
        frameworks.append({
            "id": key,
            "display_name": spec.get("displayName", key),
            "allowed_versions": list(version_policy.get("allowedVersions") or []),
        })

    base_url = _clean_optional_str(os.getenv("LANGFUSE_BASE_URL")) or "https://cloud.langfuse.com"
    tracing_enabled = _is_tracing_enabled()
    policy_pack = STANDARDS.get("policyPack") or {}

    return {
        "policy_pack": {
            "id": policy_pack.get("id"),
            "name": policy_pack.get("name", "Organizational Modernization Standards"),
            "status": policy_pack.get("status", "unknown"),
        },
        "frameworks": frameworks,
        "default_suite": list(DEFAULT_SUITE),
        "langfuse": {
            "enabled": tracing_enabled,
            "base_url": base_url.rstrip("/"),
            "environment": _get_tracing_environment(),
        },
        "ollama": _check_ollama_status() if check_ollama else {
            "model": MODEL_NAME,
            "url": OLLAMA_URL,
            "reachable": None,
        },
    }


def normalize_run_request(payload):
    """Validate and normalize a UI run submission payload."""
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object.")

    mode = _clean_optional_str(payload.get("mode")) or "single"
    if mode not in {"single", "repo", "project"}:
        raise ValueError("mode must be one of: single, repo, project.")

    include_policy_context = bool(payload.get("include_policy_context", True))
    include_unmapped = bool(payload.get("include_unmapped", False))
    project_name = _clean_optional_str(payload.get("project_name"))
    user_id = _clean_optional_str(payload.get("user_id"))
    environment = _clean_optional_str(payload.get("environment"))
    session_id = _clean_optional_str(payload.get("session_id")) or f"ui-{uuid.uuid4().hex[:8]}"

    normalized = {
        "mode": mode,
        "include_policy_context": include_policy_context,
        "include_unmapped": include_unmapped,
        "project_name": project_name,
        "user_id": user_id,
        "environment": environment,
        "session_id": session_id,
    }

    if mode == "single":
        component = _clean_optional_str(payload.get("component"))
        current_version = _clean_optional_str(payload.get("current_version"))
        if not component:
            raise ValueError("component is required for single mode.")
        if not current_version:
            raise ValueError("current_version is required for single mode.")
        normalized["component"] = component
        normalized["current_version"] = current_version
        normalized["input_summary"] = f"{component}@{current_version}"
    elif mode == "repo":
        repo_target = _clean_optional_str(payload.get("repo_target"))
        if not repo_target:
            raise ValueError("repo_target (local path or Git URL) is required for repo mode.")
        normalized["repo_target"] = repo_target
        normalized["input_summary"] = repo_target
    else:
        raw_deps = payload.get("dependencies")
        if not isinstance(raw_deps, list) or not raw_deps:
            raise ValueError("dependencies must be a non-empty list for project mode.")
        cleaned_deps = []
        for idx, dep in enumerate(raw_deps, start=1):
            if not isinstance(dep, dict):
                raise ValueError(f"Dependency #{idx} must be a JSON object.")
            dep_name = _clean_optional_str(dep.get("name") or dep.get("component"))
            dep_version = _clean_optional_str(dep.get("version") or dep.get("current_version"))
            if not dep_name or not dep_version:
                raise ValueError(f"Dependency #{idx} must include both name and version.")
            cleaned_deps.append({"name": dep_name, "version": dep_version})
        normalized["dependencies"] = cleaned_deps
        normalized["project_name"] = project_name or "ui-project"
        normalized["input_summary"] = f"{normalized['project_name']} ({len(cleaned_deps)} dependencies)"

    return normalized


class RunJobManager:
    """Thread-safe in-memory manager executing workflows asynchronously with Langfuse tracing."""

    def __init__(self, max_history=MAX_JOB_HISTORY):
        self._lock = threading.Lock()
        self._jobs = OrderedDict()
        self._max_history = max_history

    def submit(self, payload):
        """Validate payload, register a queued job, and execute it on a background thread."""
        spec = normalize_run_request(payload)
        _ensure_env_loaded()

        job_id = uuid.uuid4().hex[:12]
        tracing_enabled = _is_tracing_enabled()
        effective_env = _get_tracing_environment(spec.get("environment"))
        base_url = (
            _clean_optional_str(os.getenv("LANGFUSE_BASE_URL")) or "https://cloud.langfuse.com"
        ).rstrip("/")

        job = {
            "job_id": job_id,
            "status": "queued",
            "mode": spec["mode"],
            "input_summary": spec["input_summary"],
            "project_name": spec.get("project_name"),
            "session_id": spec["session_id"],
            "user_id": spec.get("user_id"),
            "include_policy_context": spec["include_policy_context"],
            "environment": effective_env,
            "langfuse": {
                "enabled": tracing_enabled,
                "base_url": base_url,
                "session_id": spec["session_id"],
            },
            "created_at": _utc_now_iso(),
            "started_at": None,
            "finished_at": None,
            "elapsed_ms": None,
            "result": None,
            "error": None,
        }

        with self._lock:
            self._jobs[job_id] = job
            while len(self._jobs) > self._max_history:
                self._jobs.popitem(last=False)

        worker = threading.Thread(
            target=self._execute_job,
            args=(job_id, spec),
            name=f"langfuse-ui-job-{job_id}",
            daemon=True,
        )
        worker.start()
        return self.get_job(job_id)

    def _execute_job(self, job_id, spec):
        """Run the target modernization workflow in the background and record outcome."""
        start_perf = time.perf_counter()
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job["status"] = "running"
            job["started_at"] = _utc_now_iso()

        try:
            mode = spec["mode"]
            if mode == "single":
                result = run_modernization_workflow(
                    component=spec["component"],
                    current_version=spec["current_version"],
                    project_name=spec.get("project_name") or "ui-single-check",
                    session_id=spec["session_id"],
                    user_id=spec.get("user_id"),
                    include_policy_context=spec["include_policy_context"],
                    environment=spec.get("environment"),
                    tags=["ui-trigger"],
                    include_telemetry=True,
                )
            elif mode == "repo":
                result = run_repo_modernization_workflow(
                    repo_target=spec["repo_target"],
                    project_name=spec.get("project_name"),
                    session_id=spec["session_id"],
                    user_id=spec.get("user_id"),
                    include_policy_context=spec["include_policy_context"],
                    include_unmapped=spec["include_unmapped"],
                    environment=spec.get("environment"),
                    include_telemetry=True,
                )
            else:
                result = run_project_modernization_workflow(
                    {
                        "name": spec["project_name"],
                        "dependencies": spec["dependencies"],
                    },
                    session_id=spec["session_id"],
                    user_id=spec.get("user_id"),
                    include_policy_context=spec["include_policy_context"],
                    environment=spec.get("environment"),
                    include_telemetry=True,
                )

            elapsed_ms = round((time.perf_counter() - start_perf) * 1000, 2)
            with self._lock:
                job = self._jobs.get(job_id)
                if job is not None:
                    job["status"] = "completed"
                    job["finished_at"] = _utc_now_iso()
                    job["elapsed_ms"] = elapsed_ms
                    job["result"] = _redact_for_telemetry(result)
                    if isinstance(result, dict) and result.get("project_name"):
                        job["project_name"] = result["project_name"]
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - start_perf) * 1000, 2)
            with self._lock:
                job = self._jobs.get(job_id)
                if job is not None:
                    job["status"] = "failed"
                    job["finished_at"] = _utc_now_iso()
                    job["elapsed_ms"] = elapsed_ms
                    job["error"] = _redact_for_telemetry(str(exc))

    def get_job(self, job_id):
        """Return a snapshot copy of one job or None."""
        with self._lock:
            job = self._jobs.get(job_id)
            return json.loads(json.dumps(job)) if job is not None else None

    def list_jobs(self):
        """Return recent job summaries newest-first."""
        with self._lock:
            items = list(self._jobs.values())
        summaries = []
        for job in reversed(items):
            res = job.get("result") if isinstance(job.get("result"), dict) else {}
            summaries.append({
                "job_id": job["job_id"],
                "status": job["status"],
                "mode": job["mode"],
                "input_summary": job["input_summary"],
                "project_name": job.get("project_name"),
                "session_id": job["session_id"],
                "include_policy_context": job["include_policy_context"],
                "environment": job["environment"],
                "created_at": job["created_at"],
                "elapsed_ms": job["elapsed_ms"],
                "outcome_status": res.get("status") if res else None,
            })
        return summaries


def create_ui_server(host="127.0.0.1", port=8080, job_manager=None, html_path=None):
    """Create a ThreadingHTTPServer bound to host:port serving the modernization UI and API."""
    manager = job_manager or RunJobManager()
    resolved_html = Path(html_path) if html_path else UI_HTML_PATH

    class ModernizationUIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):  # pragma: no cover - quiet server logs
            return

        def _send_json(self, status_code, payload):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, status_code, html_bytes):
            self.send_response(status_code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(html_bytes)

        def _read_json_body(self):
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise ValueError("Content-Length header is required.")
            try:
                content_length = int(raw_len)
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header.") from exc
            if content_length < 0 or content_length > MAX_BODY_BYTES:
                raise ValueError(f"Request body must be between 0 and {MAX_BODY_BYTES} bytes.")
            raw_bytes = self.rfile.read(content_length)
            try:
                return json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("Request body must be valid UTF-8 JSON.") from exc

        def do_GET(self):
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path

            if path in {"/", "/index.html"}:
                if not resolved_html.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "UI template not found."})
                    return
                self._send_html(HTTPStatus.OK, resolved_html.read_bytes())
                return

            if path == "/api/config":
                query = urllib.parse.parse_qs(parsed.query)
                check_ollama = query.get("check_ollama", ["true"])[0].lower() != "false"
                self._send_json(HTTPStatus.OK, build_ui_config(check_ollama=check_ollama))
                return

            if path == "/api/runs":
                self._send_json(HTTPStatus.OK, {"runs": manager.list_jobs()})
                return

            if path.startswith("/api/runs/"):
                job_id = path[len("/api/runs/"):].strip("/")
                if not job_id or "/" in job_id:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Run not found."})
                    return
                job = manager.get_job(job_id)
                if job is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Run '{job_id}' not found."})
                    return
                self._send_json(HTTPStatus.OK, job)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found."})

        def do_POST(self):
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path

            if path == "/api/scan":
                try:
                    payload = self._read_json_body()
                    if not isinstance(payload, dict):
                        raise ValueError("Request body must be a JSON object.")
                    repo_target = _clean_optional_str(payload.get("repo_target"))
                    if not repo_target:
                        raise ValueError("repo_target is required.")
                    include_unmapped = bool(payload.get("include_unmapped", False))
                    scan_result = scan_repository(repo_target, include_unmapped=include_unmapped)
                    self._send_json(HTTPStatus.OK, scan_result)
                except FileNotFoundError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/runs":
                try:
                    payload = self._read_json_body()
                    job = manager.submit(payload)
                    self._send_json(HTTPStatus.ACCEPTED, job)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found."})

    server = ThreadingHTTPServer((host, int(port)), ModernizationUIHandler)
    server.job_manager = manager
    return server
