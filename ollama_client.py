import json
import requests
from packaging.version import InvalidVersion, Version

from evaluator import version_matches

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen2.5-coder:3b"
REQUIRED_FIELDS = ("component", "current", "recommended", "reason")
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "component": {"type": "string"},
        "current": {"type": "string"},
        "recommended": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": list(REQUIRED_FIELDS),
    "additionalProperties": False,
}


def _validate_inputs(component, current_version, allowed_versions):
    """Validate caller inputs before sending a prompt to Ollama."""
    if not isinstance(component, str) or not component.strip():
        raise ValueError("component must be a non-empty string.")
    if not isinstance(current_version, str) or not current_version.strip():
        raise ValueError("current_version must be a non-empty string.")
    if not allowed_versions or not any(str(v).strip() for v in allowed_versions):
        raise ValueError("allowed_versions must contain at least one allowed version or specifier.")


def _extract_content(response):
    """Parse the Ollama HTTP JSON response and return the assistant message content."""
    try:
        response_data = response.json()
    except ValueError as exc:
        raise ValueError("Ollama returned invalid JSON.") from exc

    if not isinstance(response_data, dict):
        raise ValueError("Ollama response payload must be a JSON object.")

    message = response_data.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ValueError("Ollama response is missing message.content.")

    return message["content"]


def _validate_recommendation(recommendation, allowed_versions):
    """Validate model JSON structure, field types, version syntax, and policy compliance."""
    if not isinstance(recommendation, dict):
        raise ValueError("Model response must be a JSON object.")

    missing = [field for field in REQUIRED_FIELDS if field not in recommendation]
    if missing:
        raise ValueError(f"Model response is missing required fields: {', '.join(missing)}")

    empty = [
        field
        for field in REQUIRED_FIELDS
        if not isinstance(recommendation[field], str) or not recommendation[field].strip()
    ]
    if empty:
        raise ValueError(f"Model response fields must be non-empty strings: {', '.join(empty)}")

    recommended = recommendation["recommended"].strip()
    try:
        Version(recommended)
    except InvalidVersion as exc:
        raise ValueError(f"Recommended value is not a valid version: {recommended!r}") from exc

    if not any(version_matches(entry, recommended) for entry in allowed_versions):
        raise ValueError(
            f"Recommended version {recommended!r} does not match allowed_versions: {allowed_versions}"
        )


def _request_ollama(messages, timeout):
    """Send a chat request to Ollama and return the raw assistant content string."""
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "format": RESPONSE_SCHEMA,
        "stream": False,
        "options": {
            "temperature": 0
        }
    }

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=timeout
        )
        response.raise_for_status()
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        body = exc.response.text[:300] if exc.response is not None else ""
        raise RuntimeError(f"Ollama HTTP {status} error: {body}") from exc
    except requests.RequestException as exc:
        raise RuntimeError(f"Failed to communicate with Ollama at {OLLAMA_URL}: {exc}") from exc

    return _extract_content(response)


def generate_recommendation(
        component,
        current_version,
        allowed_versions,
        timeout=180,
        max_retries=1
):
    """Generate and validate a version recommendation within allowed_versions."""
    _validate_inputs(component, current_version, allowed_versions)
    if max_retries < 0:
        raise ValueError("max_retries must be non-negative.")

    component_json = json.dumps(component)
    current_json = json.dumps(current_version)
    allowed_json = json.dumps(list(allowed_versions))

    prompt = f"""You are a software modernization recommendation engine.
Framework: {component_json}
Current Version: {current_json}
Allowed Versions: {allowed_json}

Instructions:
1. Analyze the current version and pick a single concrete target version that satisfies Allowed Versions (for example, "4.2.0", never a range expression like ">=4.2.0").
2. Summarize your analysis and why the chosen version satisfies Allowed Versions in the "reason" field.
3. Do not claim that the version is officially approved beyond the policy information provided.
4. Return a single valid JSON object only (no markdown or extra text) matching this schema:
{{
    "component": {component_json},
    "current": {current_json},
    "recommended": "single concrete version string (e.g. 4.2.0)",
    "reason": "short explanation"
}}"""

    messages = [
        {
            "role": "system",
            "content": (
                "Generate cautious modernization recommendations. "
                "Follow the supplied policy context, select a single concrete "
                "version within Allowed Versions, and return valid JSON matching "
                "the requested schema."
            )
        },
        {
            "role": "user",
            "content": prompt
        }
    ]

    last_error = None
    for attempt in range(max_retries + 1):
        content = _request_ollama(messages, timeout=timeout)
        try:
            recommendation = json.loads(content)
            _validate_recommendation(recommendation, allowed_versions)
            return recommendation
        except (json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            if attempt == max_retries:
                break
            messages.append({"role": "assistant", "content": content})
            messages.append({
                "role": "user",
                "content": (
                    f"Your previous response was invalid ({exc}). "
                    "Return valid JSON only with all required non-empty string fields "
                    "and a concrete 'recommended' version within Allowed Versions."
                )
            })

    raise ValueError(
        f"Model failed to produce a valid recommendation after {max_retries + 1} attempt(s): {last_error}"
    ) from last_error


if __name__ == "__main__":
    result = generate_recommendation(
        component="springboot",
        current_version="2.5.0",
        allowed_versions=[">=4.2.0,<4.3.0"]
    )

    print(json.dumps(result, indent=2))