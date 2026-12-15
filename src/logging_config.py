"""Structured logging configuration (text or JSON) with secret redaction."""

from datetime import datetime, timezone
import json
import logging
import sys

from src.config import get_settings, redact_secrets_in_text

APP_LOGGER_PREFIX = "src"
_HANDLER_MARKER = "_modernization_structured_handler"

_RESERVED_RECORD_ATTRS = frozenset({
    "args",
    "asctime",
    "created",
    "exc_info",
    "exc_text",
    "filename",
    "funcName",
    "levelname",
    "levelno",
    "lineno",
    "module",
    "msecs",
    "message",
    "msg",
    "name",
    "pathname",
    "process",
    "processName",
    "relativeCreated",
    "stack_info",
    "thread",
    "threadName",
    "taskName",
})


def _sanitize_log_value(value):
    """Redact secrets recursively from structured log values."""
    if isinstance(value, str):
        return redact_secrets_in_text(value)
    if isinstance(value, list):
        return [_sanitize_log_value(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_log_value(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _sanitize_log_value(v) for k, v in value.items()}
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact_secrets_in_text(str(value))


def _extract_extra_fields(record):
    """Return sanitized custom attributes attached via logging extra={}."""
    extras = {}
    for key, value in record.__dict__.items():
        if key in _RESERVED_RECORD_ATTRS or key.startswith("_"):
            continue
        extras[key] = _sanitize_log_value(value)
    return extras


class StructuredJsonFormatter(logging.Formatter):
    """Format log records as single-line JSON objects for log aggregators."""

    def format(self, record):
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets_in_text(record.getMessage()),
        }
        extras = _extract_extra_fields(record)
        if extras:
            payload.update(extras)
        if record.exc_info:
            payload["exception"] = redact_secrets_in_text(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


class StructuredTextFormatter(logging.Formatter):
    """Format log records as readable key=value lines for local development."""

    def format(self, record):
        ts = datetime.fromtimestamp(record.created, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        message = redact_secrets_in_text(record.getMessage())
        base = f"{ts} {record.levelname} [{record.name}] {message}"
        extras = _extract_extra_fields(record)
        if extras:
            kv = " ".join(f"{k}={json.dumps(v, default=str)}" for k, v in sorted(extras.items()))
            base = f"{base} | {kv}"
        if record.exc_info:
            exc_text = redact_secrets_in_text(self.formatException(record.exc_info))
            base = f"{base}\n{exc_text}"
        return base


def _build_formatter(log_format):
    """Instantiate the configured log formatter."""
    if log_format == "json":
        return StructuredJsonFormatter()
    return StructuredTextFormatter()


def configure_logging(level=None, log_format=None, stream=None, force=False):
    """Configure structured logging for application and CLI loggers idempotently."""
    settings = get_settings()
    effective_level = (level or settings.log_level).strip().upper()
    effective_format = (log_format or settings.log_format).strip().lower()
    if effective_format not in {"text", "json"}:
        raise ValueError(f"Unsupported log format {effective_format!r}. Expected 'text' or 'json'.")

    target_stream = stream if stream is not None else sys.stderr
    formatter = _build_formatter(effective_format)
    root_logger = logging.getLogger()
    root_logger.setLevel(effective_level)

    existing = None
    for handler in root_logger.handlers:
        if getattr(handler, _HANDLER_MARKER, False):
            existing = handler
            break

    if existing is not None and not force:
        existing.setLevel(effective_level)
        existing.setFormatter(formatter)
        if stream is not None:
            existing.setStream(target_stream)
        return root_logger

    if existing is not None and force:
        root_logger.removeHandler(existing)

    handler = logging.StreamHandler(target_stream)
    handler.setLevel(effective_level)
    handler.setFormatter(formatter)
    setattr(handler, _HANDLER_MARKER, True)
    root_logger.addHandler(handler)
    return root_logger


def get_logger(name):
    """Return a module logger under the application logging hierarchy."""
    return logging.getLogger(name)
