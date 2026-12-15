"""FastAPI + Uvicorn web UI and API server for modernization inputs with Langfuse tracing."""

import asyncio
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hmac
import json
from pathlib import Path
import socket
import threading
import time
from typing import Any, Literal
import urllib.parse
import uuid

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field
import requests
from starlette.exceptions import HTTPException as StarletteHTTPException
import uvicorn

from src.config import DEFAULT_DEPENDENCY_SUITE, get_settings, load_env
from src.config import clean_optional_str as _clean_optional_str
from src.evaluator import STANDARDS
from src.logging_config import get_logger
from src.modernization_workflow import (
    _get_tracing_environment,
    _is_tracing_enabled,
    _redact_for_telemetry,
    run_modernization_workflow,
    run_project_modernization_workflow,
    run_repo_modernization_workflow,
)
from src.ollama_client import _resolve_model_name, _resolve_ollama_url
from src.repo_scanner import scan_repository

logger = get_logger(__name__)

_INITIAL_SETTINGS = get_settings()
PROJECT_ROOT = Path(__file__).resolve().parent.parent
UI_HTML_PATH = PROJECT_ROOT / "ui" / "index.html"
MAX_BODY_BYTES = _INITIAL_SETTINGS.ui_max_body_bytes
MAX_JOB_HISTORY = _INITIAL_SETTINGS.ui_max_job_history

DEFAULT_SUITE = [dict(item) for item in DEFAULT_DEPENDENCY_SUITE]


class ScanRequest(BaseModel):
    """Request payload for repository manifest scanning."""

    repo_target: str
    include_unmapped: bool = False


class DependencyInput(BaseModel):
    """Single dependency input item for project-mode workflow runs."""

    model_config = ConfigDict(extra="allow")

    name: str | None = None
    component: str | None = None
    version: str | None = None
    current_version: str | None = None


class RunRequestBody(BaseModel):
    """Request payload for submitting a single, repo, or project modernization run."""

    model_config = ConfigDict(extra="allow")

    mode: Literal["single", "repo", "project"] = "single"
    component: str | None = None
    current_version: str | None = None
    repo_target: str | None = None
    dependencies: list[DependencyInput] | None = None
    project_name: str | None = None
    session_id: str | None = None
    user_id: str | None = None
    environment: str | None = None
    include_policy_context: bool = True
    include_unmapped: bool = False


class ErrorResponse(BaseModel):
    """Standardized API error payload."""

    error: str


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(examples=["ok"])
    timestamp: str


def _utc_now_iso():
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


def _ensure_env_loaded():
    """Load .env once when available so Langfuse config reflects local settings."""
    load_env()


def _check_ollama_status(timeout_s=1.0):
    """Check whether local Ollama is reachable without failing if offline."""
    ollama_url = _resolve_ollama_url()
    model_name = _resolve_model_name()
    parsed = urllib.parse.urlsplit(ollama_url)
    tags_url = f"{parsed.scheme}://{parsed.netloc}/api/tags"
    try:
        resp = requests.get(tags_url, timeout=timeout_s)
        reachable = resp.status_code == 200
    except Exception as exc:
        logger.debug("Ollama status probe failed", extra={"tags_url": tags_url, "error": str(exc)})
        reachable = False
    return {
        "model": model_name,
        "url": ollama_url,
        "reachable": reachable,
    }


def build_ui_config(check_ollama=True):
    """Build non-secret configuration and runtime status for the UI."""
    _ensure_env_loaded()
    settings = get_settings(load_dotenv_file=False)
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

    base_url = settings.langfuse_base_url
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
            "base_url": base_url,
            "environment": _get_tracing_environment(),
        },
        "ollama": _check_ollama_status() if check_ollama else {
            "model": _resolve_model_name(),
            "url": _resolve_ollama_url(),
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
    """Thread-safe in-memory manager executing workflows asynchronously via a bounded worker pool."""

    def __init__(self, max_history=None, max_workers=None):
        settings = get_settings()
        self._lock = threading.Lock()
        self._jobs = OrderedDict()
        self._max_history = max_history if max_history is not None else settings.ui_max_job_history
        workers = max_workers if max_workers is not None else settings.ui_max_workers
        self._executor = ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="langfuse-ui-job",
        )

    def shutdown(self, wait=True):
        """Shut down the background worker pool."""
        self._executor.shutdown(wait=wait)

    def submit(self, payload):
        """Validate payload, register a queued job, and execute it on a background worker."""
        spec = normalize_run_request(payload)
        _ensure_env_loaded()
        settings = get_settings(load_dotenv_file=False)

        job_id = uuid.uuid4().hex[:12]
        tracing_enabled = _is_tracing_enabled()
        effective_env = _get_tracing_environment(spec.get("environment"))
        base_url = settings.langfuse_base_url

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

        self._executor.submit(self._execute_job, job_id, spec)
        logger.info(
            "UI background job queued",
            extra={
                "job_id": job_id,
                "mode": spec["mode"],
                "session_id": spec["session_id"],
                "environment": effective_env,
            },
        )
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
            logger.info(
                "UI background job completed",
                extra={
                    "job_id": job_id,
                    "mode": spec["mode"],
                    "elapsed_ms": elapsed_ms,
                    "outcome_status": result.get("status") if isinstance(result, dict) else None,
                },
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - start_perf) * 1000, 2)
            logger.exception(
                "UI background job failed",
                extra={"job_id": job_id, "mode": spec["mode"], "elapsed_ms": elapsed_ms},
            )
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


def _resolve_max_body_bytes():
    """Return configured max request body bytes, honoring module-level overrides."""
    if MAX_BODY_BYTES != _INITIAL_SETTINGS.ui_max_body_bytes:
        return MAX_BODY_BYTES
    return get_settings(load_dotenv_file=False).ui_max_body_bytes


def _verify_bearer_auth(request: Request):
    """Enforce Bearer token authentication on API routes when UI_AUTH_TOKEN is configured."""
    expected_token = get_settings(load_dotenv_file=False).ui_auth_token
    if not expected_token:
        return
    auth_header = request.headers.get("authorization", "")
    scheme, _, token = auth_header.partition(" ")
    if scheme.lower() != "bearer" or not token or not hmac.compare_digest(token, expected_token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _apply_security_headers(response, path):
    """Attach baseline HTTP security headers and cache-control policy."""
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if path in {"/", "/index.html", "/healthz"} or path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-store")
    if path in {"/", "/index.html"}:
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; "
            "script-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'",
        )


def create_app(job_manager=None, html_path=None) -> FastAPI:
    """Create and configure the FastAPI application for the modernization UI and API."""
    resolved_html = Path(html_path) if html_path else UI_HTML_PATH
    owns_manager = job_manager is None

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        if getattr(fastapi_app.state, "job_manager", None) is None:
            fastapi_app.state.job_manager = RunJobManager()
        try:
            yield
        finally:
            if owns_manager:
                fastapi_app.state.job_manager.shutdown(wait=False)

    fastapi_app = FastAPI(
        title="AI Modernization Compliance API",
        version="0.1.0",
        description="Modernization policy compliance evaluation, repository scanning, and Langfuse telemetry API.",
        lifespan=lifespan,
    )
    fastapi_app.state.job_manager = job_manager

    def _get_manager() -> RunJobManager:
        mgr = getattr(fastapi_app.state, "job_manager", None)
        if mgr is None:
            mgr = RunJobManager()
            fastapi_app.state.job_manager = mgr
        return mgr

    @fastapi_app.middleware("http")
    async def security_and_access_middleware(request: Request, call_next):
        start_perf = time.perf_counter()
        path = request.url.path
        max_bytes = _resolve_max_body_bytes()

        raw_len = request.headers.get("content-length")
        if raw_len is not None:
            try:
                content_length = int(raw_len)
            except ValueError:
                resp = JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"error": "Invalid Content-Length header."},
                )
                _apply_security_headers(resp, path)
                return resp
            if content_length < 0 or content_length > max_bytes:
                resp = JSONResponse(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    content={"error": f"Request body must be between 0 and {max_bytes} bytes."},
                )
                _apply_security_headers(resp, path)
                return resp

        try:
            response = await call_next(request)
        except Exception:
            logger.exception("Unhandled UI server error", extra={"method": request.method, "path": path})
            response = JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={"error": "Internal server error."},
            )

        _apply_security_headers(response, path)
        elapsed_ms = round((time.perf_counter() - start_perf) * 1000, 2)
        logger.info(
            "HTTP request",
            extra={
                "method": request.method,
                "path": path,
                "status_code": response.status_code,
                "elapsed_ms": elapsed_ms,
                "client_ip": request.client.host if request.client else None,
            },
        )
        return response

    @fastapi_app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(_request: Request, exc: StarletteHTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": str(exc.detail)},
            headers=exc.headers,
        )

    @fastapi_app.exception_handler(RequestValidationError)
    async def validation_exception_handler(_request: Request, exc: RequestValidationError):
        messages = [str(err.get("msg", "Invalid input")) for err in exc.errors()]
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": "; ".join(messages) or "Invalid request payload."},
        )

    @fastapi_app.exception_handler(PermissionError)
    async def permission_exception_handler(_request: Request, exc: PermissionError):
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            content={"error": _redact_for_telemetry(str(exc))},
        )

    @fastapi_app.exception_handler(ValueError)
    async def value_exception_handler(_request: Request, exc: ValueError):
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"error": _redact_for_telemetry(str(exc))},
        )

    @fastapi_app.get("/healthz", response_model=HealthResponse, tags=["system"])
    def healthz():
        """Liveness/readiness health endpoint."""
        return {"status": "ok", "timestamp": _utc_now_iso()}

    @fastapi_app.get("/", include_in_schema=False)
    @fastapi_app.get("/index.html", include_in_schema=False)
    def serve_ui_html():
        if not resolved_html.is_file():
            return JSONResponse(
                status_code=status.HTTP_404_NOT_FOUND,
                content={"error": "UI template not found."},
            )
        return HTMLResponse(content=resolved_html.read_text(encoding="utf-8"))

    @fastapi_app.get(
        "/api/config",
        dependencies=[Depends(_verify_bearer_auth)],
        tags=["config"],
    )
    def get_config(check_ollama: bool = True) -> dict[str, Any]:
        """Return non-secret policy, Langfuse, and Ollama status metadata."""
        return build_ui_config(check_ollama=check_ollama)

    @fastapi_app.get(
        "/api/runs",
        dependencies=[Depends(_verify_bearer_auth)],
        tags=["runs"],
    )
    def list_runs() -> dict[str, Any]:
        """List recent workflow runs newest-first."""
        return {"runs": _get_manager().list_jobs()}

    @fastapi_app.get(
        "/api/runs/{job_id}",
        dependencies=[Depends(_verify_bearer_auth)],
        responses={404: {"model": ErrorResponse}},
        tags=["runs"],
    )
    def get_run(job_id: str) -> dict[str, Any]:
        """Get full status and results for a single workflow run."""
        job = _get_manager().get_job(job_id)
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Run '{job_id}' not found.",
            )
        return job

    @fastapi_app.post(
        "/api/scan",
        dependencies=[Depends(_verify_bearer_auth)],
        responses={400: {"model": ErrorResponse}, 403: {"model": ErrorResponse}},
        tags=["scanner"],
    )
    def scan_repo(body: ScanRequest) -> dict[str, Any]:
        """Scan a local directory or Git URL for framework/dependency manifests."""
        repo_target = _clean_optional_str(body.repo_target)
        if not repo_target:
            raise ValueError("repo_target is required.")
        try:
            return scan_repository(repo_target, include_unmapped=body.include_unmapped)
        except (FileNotFoundError, RuntimeError) as exc:
            raise ValueError(str(exc)) from exc

    @fastapi_app.post(
        "/api/runs",
        status_code=status.HTTP_202_ACCEPTED,
        dependencies=[Depends(_verify_bearer_auth)],
        responses={400: {"model": ErrorResponse}},
        tags=["runs"],
    )
    def submit_run(body: RunRequestBody) -> dict[str, Any]:
        """Queue a single, repo, or project modernization compliance workflow run."""
        return _get_manager().submit(body.model_dump())

    return fastapi_app


class UvicornServerAdapter:
    """Adapter running a FastAPI app via Uvicorn with pre-bound socket and clean lifecycle hooks."""

    def __init__(self, app: FastAPI, host: str, port: int, job_manager: RunJobManager):
        self.app = app
        self.job_manager = job_manager
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        self._socket = socket.socket(family, socket.SOCK_STREAM)
        if hasattr(socket, "SO_REUSEADDR"):
            self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket.bind((host, int(port)))
        self._socket.listen(128)
        self._socket.setblocking(False)
        self.server_address = self._socket.getsockname()[:2]
        config = uvicorn.Config(
            app,
            host=self.server_address[0],
            port=self.server_address[1],
            log_config=None,
            access_log=False,
        )
        self._uvicorn_server = uvicorn.Server(config)
        self._started_event = threading.Event()
        self._stopped_event = threading.Event()

    def serve_forever(self):
        """Run the Uvicorn ASGI server until shutdown() is called."""
        self._started_event.set()
        try:
            asyncio.run(self._uvicorn_server.serve(sockets=[self._socket]))
        finally:
            self._stopped_event.set()

    def shutdown(self):
        """Signal Uvicorn to exit gracefully and wait briefly for loop teardown."""
        self._uvicorn_server.should_exit = True
        if self._started_event.is_set():
            self._stopped_event.wait(timeout=3.0)

    def server_close(self):
        """Close the listening socket."""
        try:
            self._socket.close()
        except OSError:
            pass


def create_ui_server(host=None, port=None, job_manager=None, html_path=None):
    """Create a Uvicorn-backed server serving the FastAPI modernization UI and API."""
    settings = get_settings()
    effective_host = host if host is not None else settings.ui_host
    effective_port = int(port) if port is not None else settings.ui_port
    if effective_host not in {"127.0.0.1", "localhost", "::1"} and not settings.ui_auth_token:
        logger.warning(
            "UI server bound to non-loopback host without UI_AUTH_TOKEN configured",
            extra={"host": effective_host, "port": effective_port},
        )
    manager = job_manager or RunJobManager()
    fastapi_app = create_app(job_manager=manager, html_path=html_path)
    return UvicornServerAdapter(
        app=fastapi_app,
        host=effective_host,
        port=effective_port,
        job_manager=manager,
    )


app = create_app()
