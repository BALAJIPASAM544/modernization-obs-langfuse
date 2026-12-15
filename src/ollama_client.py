from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from string import Template
import sys
import time

from packaging.version import InvalidVersion, Version
import requests

from src.config import get_settings
from src.evaluator import check_recommendation, extract_allowed_versions, find_framework
from src.logging_config import get_logger

logger = get_logger(__name__)

_INITIAL_SETTINGS = get_settings()
_INITIAL_OLLAMA_URL = _INITIAL_SETTINGS.ollama_url
_INITIAL_MODEL_NAME = _INITIAL_SETTINGS.ollama_model

OLLAMA_URL = _INITIAL_OLLAMA_URL
MODEL_NAME = _INITIAL_MODEL_NAME
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = PROJECT_ROOT / "prompts"
SYSTEM_PROMPT_FILE = "recommendation_system.txt"
USER_PROMPT_FILE = "recommendation_user.txt"
BASELINE_SYSTEM_PROMPT_FILE = "baseline_recommendation_system.txt"
BASELINE_USER_PROMPT_FILE = "baseline_recommendation_user.txt"
CANDIDATE_SYSTEM_PROMPT_FILE = "variants/candidate_recommendation_system.txt"
CANDIDATE_USER_PROMPT_FILE = "variants/candidate_recommendation_user.txt"
PROMPT_VARIANTS = {
    "production": (SYSTEM_PROMPT_FILE, USER_PROMPT_FILE),
    "unguided_baseline": (BASELINE_SYSTEM_PROMPT_FILE, BASELINE_USER_PROMPT_FILE),
    "candidate": (CANDIDATE_SYSTEM_PROMPT_FILE, CANDIDATE_USER_PROMPT_FILE),
}
REQUIRED_FIELDS = (
    "component",
    "current",
    "initial_recommended",
    "recommended",
    "reason",
)
STRING_FIELDS = (
    "component",
    "current",
    "initial_recommended",
    "recommended",
    "reason",
)
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "component": {"type": "string"},
        "current": {"type": "string"},
        "initial_recommended": {"type": "string"},
        "recommended": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": list(REQUIRED_FIELDS),
    "additionalProperties": False,
}


def _resolve_prompt_files(include_policy_context=True, prompt_variant=None):
    """Resolve (system_file, user_file, version_prefix) for default or named prompt variants."""
    if prompt_variant is not None:
        key = str(prompt_variant).strip()
        if key not in PROMPT_VARIANTS:
            raise ValueError(
                f"Unknown prompt_variant {prompt_variant!r}. Valid options: {sorted(PROMPT_VARIANTS)}"
            )
        sys_file, usr_file = PROMPT_VARIANTS[key]
        prefix = (
            "local"
            if key == "production"
            else ("baseline" if key == "unguided_baseline" else key)
        )
        return sys_file, usr_file, prefix

    if include_policy_context:
        return SYSTEM_PROMPT_FILE, USER_PROMPT_FILE, "local"
    return BASELINE_SYSTEM_PROMPT_FILE, BASELINE_USER_PROMPT_FILE, "baseline"


def _load_prompt(filename):
    """Load a non-empty prompt template from the prompts directory."""
    prompts_root = PROMPTS_DIR.resolve()
    path = (prompts_root / filename).resolve()
    try:
        path.relative_to(prompts_root)
    except ValueError as exc:
        raise ValueError(f"Prompt file path escapes prompts directory: {filename}") from exc

    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")

    content = path.read_text(encoding="utf-8").strip()
    if not content:
        raise ValueError(f"Prompt file is empty: {path}")

    return content


def _to_mustache_template(template_text):
    """Convert Python $var placeholders to Langfuse {{var}} mustache placeholders."""
    return re.sub(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?", r"{{\1}}", template_text)


def build_langfuse_chat_prompt_payload(include_policy_context=True, prompt_variant=None):
    """Build Langfuse chat prompt messages with {{var}} variables from local prompt files."""
    sys_file, usr_file, _ = _resolve_prompt_files(
        include_policy_context=include_policy_context,
        prompt_variant=prompt_variant,
    )
    return [
        {"role": "system", "content": _to_mustache_template(_load_prompt(sys_file))},
        {"role": "user", "content": _to_mustache_template(_load_prompt(usr_file))},
    ]


def _build_messages_and_version(
    component,
    current_version,
    allowed_versions=None,
    include_policy_context=True,
    prompt_client=None,
    prompt_variant=None,
):
    """Build system/user messages from Langfuse prompt or external templates with version ID."""
    subs = {
        "component_json": json.dumps(component),
        "current_json": json.dumps(current_version),
    }
    if include_policy_context:
        subs["allowed_json"] = json.dumps(list(allowed_versions))

    if prompt_client is not None:
        compiled = prompt_client.compile(**subs)
        if isinstance(compiled, list):
            messages = [dict(msg) for msg in compiled]
        else:
            messages = [{"role": "user", "content": str(compiled)}]
        version_tag = (
            f"langfuse:{prompt_client.name}:v{prompt_client.version}"
            if getattr(prompt_client, "name", None) and getattr(prompt_client, "version", None) is not None
            else "langfuse-prompt"
        )
        return messages, version_tag

    sys_file, usr_file, prefix = _resolve_prompt_files(
        include_policy_context=include_policy_context,
        prompt_variant=prompt_variant,
    )
    system_prompt = _load_prompt(sys_file)
    user_template_text = _load_prompt(usr_file)
    user_template = Template(user_template_text)
    user_prompt = user_template.substitute(**subs)

    digest = hashlib.sha256(
        f"{system_prompt}\n---\n{user_template_text}".encode("utf-8")
    ).hexdigest()[:12]
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return messages, f"{prefix}-{digest}"


def _build_messages(
    component,
    current_version,
    allowed_versions=None,
    include_policy_context=True,
):
    """Build system and user messages from external prompt templates."""
    messages, _ = _build_messages_and_version(
        component,
        current_version,
        allowed_versions=allowed_versions,
        include_policy_context=include_policy_context,
    )
    return messages


def _validate_inputs(component, current_version, allowed_versions, include_policy_context=True):
    """Validate caller inputs before sending a prompt to Ollama."""
    if not isinstance(component, str) or not component.strip():
        raise ValueError("component must be a non-empty string.")
    if not isinstance(current_version, str) or not current_version.strip():
        raise ValueError("current_version must be a non-empty string.")
    if include_policy_context and (
        not allowed_versions or not any(str(v).strip() for v in allowed_versions)
    ):
        raise ValueError("allowed_versions must contain at least one allowed version or specifier.")


def _extract_usage(response_data):
    """Extract Langfuse-compatible token usage from an Ollama /api/chat response."""
    prompt_tokens = response_data.get("prompt_eval_count")
    completion_tokens = response_data.get("eval_count")

    has_prompt = isinstance(prompt_tokens, int) and not isinstance(prompt_tokens, bool) and prompt_tokens >= 0
    has_completion = isinstance(completion_tokens, int) and not isinstance(completion_tokens, bool) and completion_tokens >= 0

    if not has_prompt and not has_completion:
        return None

    input_count = prompt_tokens if has_prompt else 0
    output_count = completion_tokens if has_completion else 0
    return {
        "input": input_count,
        "output": output_count,
        "total": input_count + output_count,
    }


def _extract_content_and_usage(response):
    """Parse the Ollama HTTP JSON response and return (content, usage_details)."""
    try:
        response_data = response.json()
    except ValueError as exc:
        raise ValueError("Ollama returned invalid JSON.") from exc

    if not isinstance(response_data, dict):
        raise ValueError("Ollama response payload must be a JSON object.")

    message = response_data.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ValueError("Ollama response is missing message.content.")

    return message["content"], _extract_usage(response_data)


def _extract_content(response):
    """Parse the Ollama HTTP JSON response and return the assistant message content."""
    content, _ = _extract_content_and_usage(response)
    return content


def _validate_recommendation(recommendation):
    """Validate model JSON structure, field types, and concrete release version syntax."""
    if not isinstance(recommendation, dict):
        raise ValueError("Model response must be a JSON object.")

    missing = [field for field in REQUIRED_FIELDS if field not in recommendation]
    if missing:
        raise ValueError(f"Model response is missing required fields: {', '.join(missing)}")

    empty = [
        field
        for field in STRING_FIELDS
        if not isinstance(recommendation[field], str) or not recommendation[field].strip()
    ]
    if empty:
        raise ValueError(f"Model response fields must be non-empty strings: {', '.join(empty)}")

    if "matches_standards" in recommendation and not isinstance(
        recommendation["matches_standards"], bool
    ):
        raise ValueError("Model response field 'matches_standards' must be a boolean.")

    for field in ("initial_recommended", "recommended"):
        raw_version = recommendation[field].strip()
        try:
            parsed_version = Version(raw_version)
            if parsed_version.is_prerelease or parsed_version.is_devrelease:
                raise InvalidVersion("Pre-release versions are not permitted.")
        except InvalidVersion as exc:
            raise ValueError(
                f"Field '{field}' is not a valid concrete release version: {raw_version!r}"
            ) from exc


def _extract_stream_content_and_usage(response):
    """Consume an Ollama NDJSON stream and return (content, usage_details, completion_start_time)."""
    chunks = []
    completion_start_time = None
    last_payload = None
    saw_line = False

    for raw_line in response.iter_lines(decode_unicode=True):
        if not raw_line:
            continue
        saw_line = True
        try:
            chunk_data = json.loads(raw_line)
        except ValueError as exc:
            raise ValueError("Ollama returned invalid JSON.") from exc

        if not isinstance(chunk_data, dict):
            raise ValueError("Ollama stream chunk must be a JSON object.")

        last_payload = chunk_data
        message = chunk_data.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            text = message["content"]
            if text:
                if completion_start_time is None:
                    completion_start_time = datetime.now(timezone.utc)
                chunks.append(text)

    if not saw_line:
        content, usage = _extract_content_and_usage(response)
        return content, usage, datetime.now(timezone.utc)

    content = "".join(chunks)
    if not content:
        raise ValueError("Ollama response is missing message.content.")

    usage = _extract_usage(last_payload) if isinstance(last_payload, dict) else None
    return content, usage, completion_start_time


def _resolve_ollama_url():
    """Return active Ollama URL, honoring module monkeypatches or live env overrides."""
    if OLLAMA_URL != _INITIAL_OLLAMA_URL:
        return OLLAMA_URL
    return get_settings().ollama_url


def _resolve_model_name():
    """Return active Ollama model name, honoring module monkeypatches or live env overrides."""
    if MODEL_NAME != _INITIAL_MODEL_NAME:
        return MODEL_NAME
    return get_settings().ollama_model


def _request_ollama_with_usage(messages, timeout):
    """Send a streaming chat request to Ollama and return (content, usage_details, completion_start_time)."""
    ollama_url = _resolve_ollama_url()
    model_name = _resolve_model_name()
    payload = {
        "model": model_name,
        "messages": messages,
        "format": RESPONSE_SCHEMA,
        "stream": True,
        "options": {
            "temperature": 0
        }
    }

    try:
        response = requests.post(
            ollama_url,
            json=payload,
            stream=True,
            timeout=timeout
        )
        response.raise_for_status()
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        body = exc.response.text[:300] if exc.response is not None else ""
        logger.error(
            "Ollama HTTP error",
            extra={"status_code": status, "ollama_url": ollama_url, "model": model_name},
        )
        raise RuntimeError(f"Ollama HTTP {status} error: {body}") from exc
    except requests.RequestException as exc:
        logger.error(
            "Ollama communication failed",
            extra={"ollama_url": ollama_url, "model": model_name, "error": str(exc)},
        )
        raise RuntimeError(f"Failed to communicate with Ollama at {ollama_url}: {exc}") from exc

    return _extract_stream_content_and_usage(response)


def _request_ollama(messages, timeout):
    """Send a chat request to Ollama and return the raw assistant content string."""
    content, _, _ = _request_ollama_with_usage(messages, timeout=timeout)
    return content


def _build_metrics(
    attempts,
    total_input_tokens,
    total_output_tokens,
    has_usage,
    prompt_version=None,
    prompt_messages=None,
    attempt_history=None,
    completion_start_time=None,
):
    """Build aggregated attempt, retry, prompt, TTFT, and token usage metrics."""
    usage_details = None
    if has_usage:
        usage_details = {
            "input": total_input_tokens,
            "output": total_output_tokens,
            "total": total_input_tokens + total_output_tokens,
        }

    metrics = {
        "attempts": attempts,
        "retries": max(0, attempts - 1),
        "usage_details": usage_details,
        "completion_start_time": completion_start_time,
    }
    if prompt_version is not None:
        metrics["prompt_version"] = prompt_version
    if prompt_messages is not None:
        metrics["prompt_messages"] = prompt_messages
    if attempt_history is not None:
        metrics["attempt_history"] = attempt_history
    return metrics


def generate_recommendation_with_metrics(
        component,
        current_version,
        allowed_versions=None,
        timeout=None,
        max_retries=None,
        include_policy_context=True,
        prompt_client=None,
        prompt_variant=None,
):
    """Generate a validated recommendation along with attempt, retry, TTFT, and token metrics."""
    settings = get_settings()
    effective_timeout = settings.ollama_timeout_s if timeout is None else timeout
    effective_max_retries = settings.ollama_max_retries if max_retries is None else max_retries

    _validate_inputs(
        component,
        current_version,
        allowed_versions,
        include_policy_context=include_policy_context,
    )
    if effective_max_retries < 0:
        raise ValueError("max_retries must be non-negative.")

    messages, prompt_version = _build_messages_and_version(
        component,
        current_version,
        allowed_versions=allowed_versions,
        include_policy_context=include_policy_context,
        prompt_client=prompt_client,
        prompt_variant=prompt_variant,
    )
    initial_messages = list(messages)

    last_error = None
    attempts = 0
    total_input_tokens = 0
    total_output_tokens = 0
    has_usage = False
    first_completion_start_time = None
    attempt_history = []

    for attempt in range(effective_max_retries + 1):
        attempts += 1
        attempt_start = time.perf_counter()
        attempt_messages = list(messages)
        try:
            content, usage, completion_start_time = _request_ollama_with_usage(
                messages,
                timeout=effective_timeout,
            )
        except Exception as exc:
            attempt_history.append({
                "attempt": attempts,
                "success": False,
                "latency_ms": round((time.perf_counter() - attempt_start) * 1000, 2),
                "completion_start_time": None,
                "messages": attempt_messages,
                "raw_content": None,
                "output": None,
                "usage_details": None,
                "error": str(exc),
            })
            exc.metrics = _build_metrics(
                attempts,
                total_input_tokens,
                total_output_tokens,
                has_usage,
                prompt_version=prompt_version,
                prompt_messages=initial_messages,
                attempt_history=attempt_history,
                completion_start_time=first_completion_start_time,
            )
            raise

        if first_completion_start_time is None and completion_start_time is not None:
            first_completion_start_time = completion_start_time

        if usage is not None:
            has_usage = True
            total_input_tokens += usage["input"]
            total_output_tokens += usage["output"]

        try:
            recommendation = json.loads(content)
            _validate_recommendation(recommendation)
            attempt_history.append({
                "attempt": attempts,
                "success": True,
                "latency_ms": round((time.perf_counter() - attempt_start) * 1000, 2),
                "completion_start_time": completion_start_time,
                "messages": attempt_messages,
                "raw_content": content,
                "output": recommendation,
                "usage_details": usage,
                "error": None,
            })
            return {
                "recommendation": recommendation,
                "metrics": _build_metrics(
                    attempts,
                    total_input_tokens,
                    total_output_tokens,
                    has_usage,
                    prompt_version=prompt_version,
                    prompt_messages=initial_messages,
                    attempt_history=attempt_history,
                    completion_start_time=first_completion_start_time,
                ),
            }
        except (json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            attempt_history.append({
                "attempt": attempts,
                "success": False,
                "latency_ms": round((time.perf_counter() - attempt_start) * 1000, 2),
                "completion_start_time": completion_start_time,
                "messages": attempt_messages,
                "raw_content": content,
                "output": None,
                "usage_details": usage,
                "error": str(exc),
            })
            if attempt == effective_max_retries:
                break
            logger.warning(
                "Ollama recommendation validation failed; retrying",
                extra={
                    "component": component,
                    "attempt": attempts,
                    "max_retries": effective_max_retries,
                    "error": str(exc),
                },
            )
            messages.append({"role": "assistant", "content": content})
            messages.append({
                "role": "user",
                "content": (
                    f"Your previous response was invalid ({exc}). "
                    "Return valid JSON only matching the schema, with concrete "
                    "release version strings for 'initial_recommended' and 'recommended'."
                )
            })

    err = ValueError(
        f"Model failed to produce a valid recommendation after {effective_max_retries + 1} attempt(s): {last_error}"
    )
    err.metrics = _build_metrics(
        attempts,
        total_input_tokens,
        total_output_tokens,
        has_usage,
        prompt_version=prompt_version,
        prompt_messages=initial_messages,
        attempt_history=attempt_history,
        completion_start_time=first_completion_start_time,
    )
    raise err from last_error


def generate_recommendation(
        component,
        current_version,
        allowed_versions=None,
        timeout=None,
        max_retries=None,
        include_policy_context=True,
):
    """Generate and structurally validate a version recommendation."""
    return generate_recommendation_with_metrics(
        component=component,
        current_version=current_version,
        allowed_versions=allowed_versions,
        timeout=timeout,
        max_retries=max_retries,
        include_policy_context=include_policy_context,
    )["recommendation"]


def resolve_allowed_versions(component):
    """Look up the canonical framework key and allowed versions from standards.json."""
    framework_key, framework = find_framework(component)
    if not framework:
        raise ValueError(f"Framework {component!r} is not defined in standards.json.")

    allowed = extract_allowed_versions(framework)
    if not allowed:
        raise ValueError(f"No allowed versions configured for {framework_key!r} in standards.json.")

    return framework_key, allowed


def recommend_and_evaluate(component, current_version, timeout=None, max_retries=None):
    """Resolve policy from standards.json, generate LLM recommendation, and evaluate it."""
    framework_key, allowed_versions = resolve_allowed_versions(component)
    recommendation = generate_recommendation(
        component=framework_key,
        current_version=current_version,
        allowed_versions=allowed_versions,
        timeout=timeout,
        max_retries=max_retries,
    )
    evaluation = check_recommendation(recommendation)
    return {
        "input": {
            "component": component,
            "resolved_framework": framework_key,
            "current_version": current_version,
            "allowed_versions": allowed_versions,
        },
        "recommendation": recommendation,
        "evaluation": evaluation,
        "final_status": evaluation["status"],
    }


if __name__ == "__main__":
    target_component = sys.argv[1] if len(sys.argv) > 1 else "react"
    target_version = sys.argv[2] if len(sys.argv) > 2 else "19.3.0"
    result = recommend_and_evaluate(target_component, target_version)
    print(json.dumps(result, indent=2))
