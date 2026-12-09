import json
import sys
from pathlib import Path
from string import Template

import requests
from packaging.version import InvalidVersion, Version

from evaluator import check_recommendation, find_framework, version_matches

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen2.5-coder:3b"
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
SYSTEM_PROMPT_FILE = "recommendation_system.txt"
USER_PROMPT_FILE = "recommendation_user.txt"
REQUIRED_FIELDS = (
    "component",
    "current",
    "initial_recommended",
    "matches_standards",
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
        "matches_standards": {"type": "boolean"},
        "recommended": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": list(REQUIRED_FIELDS),
    "additionalProperties": False,
}


def _load_prompt(filename):
    """Load a non-empty prompt template from the prompts directory."""
    path = PROMPTS_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")

    content = path.read_text(encoding="utf-8").strip()
    if not content:
        raise ValueError(f"Prompt file is empty: {path}")

    return content


def _build_messages(component, current_version, allowed_versions):
    """Build system and user messages from external prompt templates."""
    system_prompt = _load_prompt(SYSTEM_PROMPT_FILE)
    user_template = Template(_load_prompt(USER_PROMPT_FILE))
    user_prompt = user_template.substitute(
        component_json=json.dumps(component),
        current_json=json.dumps(current_version),
        allowed_json=json.dumps(list(allowed_versions)),
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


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
        for field in STRING_FIELDS
        if not isinstance(recommendation[field], str) or not recommendation[field].strip()
    ]
    if empty:
        raise ValueError(f"Model response fields must be non-empty strings: {', '.join(empty)}")

    if not isinstance(recommendation["matches_standards"], bool):
        raise ValueError("Model response field 'matches_standards' must be a boolean.")

    initial_recommended = recommendation["initial_recommended"].strip()
    try:
        parsed_initial = Version(initial_recommended)
        if parsed_initial.is_prerelease or parsed_initial.is_devrelease:
            raise InvalidVersion("Pre-release versions are not permitted.")
    except InvalidVersion as exc:
        raise ValueError(
            f"Initial recommended value is not a valid release version: {initial_recommended!r}"
        ) from exc

    recommended = recommendation["recommended"].strip()
    try:
        parsed_recommended = Version(recommended)
        if parsed_recommended.is_prerelease or parsed_recommended.is_devrelease:
            raise InvalidVersion("Pre-release versions are not permitted.")
    except InvalidVersion as exc:
        raise ValueError(
            f"Recommended value is not a valid release version: {recommended!r}"
        ) from exc

    initial_matches = any(
        version_matches(entry, initial_recommended) for entry in allowed_versions
    )
    if recommendation["matches_standards"] != initial_matches:
        raise ValueError(
            f"'matches_standards' was {recommendation['matches_standards']}, "
            f"but initial_recommended {initial_recommended!r} "
            f"{'matches' if initial_matches else 'does not match'} allowed_versions: {allowed_versions}"
        )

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

    messages = _build_messages(component, current_version, allowed_versions)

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
                    "Return valid JSON only matching the schema, with concrete version "
                    "strings for 'initial_recommended' and 'recommended', an accurate "
                    "'matches_standards' boolean, and 'recommended' within Allowed Versions."
                )
            })

    raise ValueError(
        f"Model failed to produce a valid recommendation after {max_retries + 1} attempt(s): {last_error}"
    ) from last_error


def resolve_allowed_versions(component):
    """Look up the canonical framework key and allowed versions from standards.json."""
    framework_key, framework = find_framework(component)
    if not framework:
        raise ValueError(f"Framework {component!r} is not defined in standards.json.")

    version_policy = framework.get("versionPolicy", {})
    allowed = (
        version_policy.get("allowedVersions")
        or version_policy.get("approvedVersions")
        or []
    )
    if not allowed:
        raise ValueError(f"No allowed versions configured for {framework_key!r} in standards.json.")

    return framework_key, allowed


def recommend_and_evaluate(component, current_version, timeout=180, max_retries=1):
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