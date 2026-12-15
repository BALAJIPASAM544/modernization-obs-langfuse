"""Centralized environment-driven configuration for the modernization compliance platform."""

from dataclasses import dataclass
import os
from pathlib import Path
import re

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional when env vars are already exported
    load_dotenv = None

SECRET_PATTERNS = (
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}\b"),
    re.compile(r"(?i)\b(api_key|secret|password|token)\s*[:=]\s*['\"][^'\"]{6,}['\"]"),
)


def redact_secrets_in_text(text):
    """Mask known credential/secret patterns inside a string."""
    if not isinstance(text, str):
        return text
    redacted = text
    for pattern in SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STANDARDS_PATH = PROJECT_ROOT / "config" / "standards.json"
DEFAULT_OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:3b"
DEFAULT_OLLAMA_TIMEOUT_SECONDS = 180.0
DEFAULT_OLLAMA_MAX_RETRIES = 1
DEFAULT_LANGFUSE_BASE_URL = "https://cloud.langfuse.com"
DEFAULT_LANGFUSE_ENVIRONMENT = "local-poc"
DEFAULT_LOG_LEVEL = "INFO"
DEFAULT_LOG_FORMAT = "text"
DEFAULT_UI_HOST = "127.0.0.1"
DEFAULT_UI_PORT = 8080
DEFAULT_UI_MAX_BODY_BYTES = 1_048_576
DEFAULT_UI_MAX_JOB_HISTORY = 50
DEFAULT_UI_MAX_WORKERS = 4
DEFAULT_GIT_CLONE_TIMEOUT_SECONDS = 120
DEFAULT_SCANNER_MAX_FILE_BYTES = 2_097_152

DEFAULT_DEPENDENCY_SUITE = (
    {"name": "springboot", "version": "2.5.0"},
    {"name": "react", "version": "18.2.0"},
    {"name": "angular", "version": "16.0.0"},
    {"name": "dotnet", "version": "8.0.0"},
    {"name": "nodejs", "version": "20.11.0"},
    {"name": "struts", "version": "2.3.37"},
)


def clean_optional_str(value):
    """Return stripped non-empty string or None."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None

VALID_LOG_LEVELS = frozenset({"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"})
VALID_LOG_FORMATS = frozenset({"text", "json"})
_FALSY_VALUES = frozenset({"false", "0", "no", "off"})

_ENV_LOADED = False


def load_env(force=False):
    """Load variables from .env once without overriding exported environment variables."""
    global _ENV_LOADED
    if load_dotenv is None:
        return False
    if force or not _ENV_LOADED:
        load_dotenv(override=False)
        _ENV_LOADED = True
        return True
    return False


def _read_str(name, default=None):
    """Return stripped non-empty environment variable or default."""
    raw = os.getenv(name)
    if raw is None:
        return default
    cleaned = raw.strip()
    return cleaned if cleaned else default


def _read_bool(name, default=True):
    """Parse boolean environment variable flag."""
    raw = _read_str(name)
    if raw is None:
        return default
    return raw.lower() not in _FALSY_VALUES


def _read_int(name, default, minimum=None, maximum=None):
    """Parse and range-check an integer environment variable."""
    raw = _read_str(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}.") from exc
    if minimum is not None and value < minimum:
        raise ValueError(f"Environment variable {name} must be >= {minimum}, got {value}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"Environment variable {name} must be <= {maximum}, got {value}.")
    return value


def _read_float(name, default, minimum=None):
    """Parse and range-check a floating-point environment variable."""
    raw = _read_str(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}.") from exc
    if minimum is not None and value < minimum:
        raise ValueError(f"Environment variable {name} must be >= {minimum}, got {value}.")
    return value


def _read_standards_path():
    """Resolve standards.json path from STANDARDS_PATH or project default."""
    raw = _read_str("STANDARDS_PATH")
    if raw is None:
        return DEFAULT_STANDARDS_PATH
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = (PROJECT_ROOT / candidate).resolve()
    return candidate


def _read_path_list(name):
    """Parse an os.pathsep-separated directory list into resolved Path objects."""
    raw = _read_str(name)
    if raw is None:
        return ()
    roots = []
    for entry in raw.split(os.pathsep):
        cleaned = entry.strip()
        if not cleaned:
            continue
        roots.append(Path(cleaned).expanduser().resolve())
    return tuple(roots)


def _read_csv_lower(name):
    """Parse a comma-separated string list into normalized lowercase entries."""
    raw = _read_str(name)
    if raw is None:
        return ()
    return tuple(item.strip().lower() for item in raw.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    """Validated runtime configuration snapshot resolved from environment variables."""

    ollama_url: str
    ollama_model: str
    ollama_timeout_s: float
    ollama_max_retries: int
    standards_path: Path
    langfuse_tracing_flag: bool
    langfuse_public_key: str | None
    langfuse_secret_key: str | None
    langfuse_base_url: str
    langfuse_environment: str
    log_level: str
    log_format: str
    ui_host: str
    ui_port: int
    ui_max_body_bytes: int
    ui_max_job_history: int
    ui_max_workers: int
    ui_auth_token: str | None
    git_clone_timeout_s: int
    repo_allowed_roots: tuple[Path, ...]
    git_allowed_hosts: tuple[str, ...]
    git_allow_insecure_http: bool
    scanner_max_file_bytes: int

    @property
    def langfuse_tracing_enabled(self) -> bool:
        """Return True when tracing is enabled and both Langfuse API keys are present."""
        return bool(
            self.langfuse_tracing_flag
            and self.langfuse_public_key
            and self.langfuse_secret_key
        )


def get_settings(load_dotenv_file=True) -> Settings:
    """Read and validate runtime settings from environment variables."""
    if load_dotenv_file:
        load_env()

    log_level = _read_str("LOG_LEVEL", DEFAULT_LOG_LEVEL).upper()
    if log_level not in VALID_LOG_LEVELS:
        raise ValueError(
            f"Environment variable LOG_LEVEL must be one of {sorted(VALID_LOG_LEVELS)}, got {log_level!r}."
        )

    log_format = _read_str("LOG_FORMAT", DEFAULT_LOG_FORMAT).lower()
    if log_format not in VALID_LOG_FORMATS:
        raise ValueError(
            f"Environment variable LOG_FORMAT must be one of {sorted(VALID_LOG_FORMATS)}, got {log_format!r}."
        )

    langfuse_env = (
        _read_str("LANGFUSE_TRACING_ENVIRONMENT")
        or _read_str("LANGFUSE_ENVIRONMENT")
        or DEFAULT_LANGFUSE_ENVIRONMENT
    )

    return Settings(
        ollama_url=_read_str("OLLAMA_URL", DEFAULT_OLLAMA_URL),
        ollama_model=_read_str("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
        ollama_timeout_s=_read_float("OLLAMA_TIMEOUT_SECONDS", DEFAULT_OLLAMA_TIMEOUT_SECONDS, minimum=0.1),
        ollama_max_retries=_read_int("OLLAMA_MAX_RETRIES", DEFAULT_OLLAMA_MAX_RETRIES, minimum=0),
        standards_path=_read_standards_path(),
        langfuse_tracing_flag=_read_bool("LANGFUSE_TRACING_ENABLED", default=True),
        langfuse_public_key=_read_str("LANGFUSE_PUBLIC_KEY"),
        langfuse_secret_key=_read_str("LANGFUSE_SECRET_KEY"),
        langfuse_base_url=_read_str("LANGFUSE_BASE_URL", DEFAULT_LANGFUSE_BASE_URL).rstrip("/"),
        langfuse_environment=langfuse_env,
        log_level=log_level,
        log_format=log_format,
        ui_host=_read_str("UI_HOST", DEFAULT_UI_HOST),
        ui_port=_read_int("UI_PORT", DEFAULT_UI_PORT, minimum=0, maximum=65535),
        ui_max_body_bytes=_read_int("UI_MAX_BODY_BYTES", DEFAULT_UI_MAX_BODY_BYTES, minimum=1024),
        ui_max_job_history=_read_int("UI_MAX_JOB_HISTORY", DEFAULT_UI_MAX_JOB_HISTORY, minimum=1),
        ui_max_workers=_read_int("UI_MAX_WORKERS", DEFAULT_UI_MAX_WORKERS, minimum=1, maximum=64),
        ui_auth_token=_read_str("UI_AUTH_TOKEN"),
        git_clone_timeout_s=_read_int("GIT_CLONE_TIMEOUT_SECONDS", DEFAULT_GIT_CLONE_TIMEOUT_SECONDS, minimum=1),
        repo_allowed_roots=_read_path_list("REPO_ALLOWED_ROOTS"),
        git_allowed_hosts=_read_csv_lower("GIT_ALLOWED_HOSTS"),
        git_allow_insecure_http=_read_bool("GIT_ALLOW_INSECURE_HTTP", default=False),
        scanner_max_file_bytes=_read_int(
            "SCANNER_MAX_FILE_BYTES",
            DEFAULT_SCANNER_MAX_FILE_BYTES,
            minimum=1024,
        ),
    )
