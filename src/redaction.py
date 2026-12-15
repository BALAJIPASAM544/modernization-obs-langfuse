"""Telemetry and error payload redaction helpers."""

from src.config import redact_secrets_in_text
from src.evaluator import CODE_FIELDS, STANDARDS


def should_redact_telemetry():
    """Return True when policy requires redacting secrets or sensitive source."""
    return bool(STANDARDS.get("audit", {}).get("avoidRecordingSecretsOrSensitiveSource", True))


def redact_for_telemetry(value):
    """Return a copy of telemetry data with secrets and sensitive source fields redacted."""
    if not should_redact_telemetry():
        return value
    if isinstance(value, str):
        return redact_secrets_in_text(value)
    if isinstance(value, list):
        return [redact_for_telemetry(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_for_telemetry(item) for item in value)
    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            if key in CODE_FIELDS and isinstance(item, str) and item.strip():
                redacted[key] = "[REDACTED]"
            else:
                redacted[key] = redact_for_telemetry(item)
        return redacted
    return value


def redact_kwargs(kwargs, keys):
    """Redact selected keyword arguments before passing them to Langfuse."""
    sanitized = dict(kwargs)
    for key in keys:
        if key in sanitized and sanitized[key] is not None:
            sanitized[key] = redact_for_telemetry(sanitized[key])
    return sanitized
