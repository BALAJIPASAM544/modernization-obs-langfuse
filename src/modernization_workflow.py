"""End-to-end AI modernization compliance workflow with Langfuse observability."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
import time
import uuid

import requests
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from src.evaluator import (
    CODE_FIELDS,
    EVALUATOR_VERSION,
    SECRET_PATTERNS,
    STANDARDS,
    check_recommendation,
    find_framework,
)
from src.ollama_client import (
    MODEL_NAME,
    build_langfuse_chat_prompt_payload,
    generate_recommendation,
    generate_recommendation_with_metrics,
)
from src.repo_scanner import scan_repository
from src.stage_evaluators import evaluate_modernization_payload

_DEFAULT_GENERATE_RECOMMENDATION = generate_recommendation
DEFAULT_GUIDED_PROMPT_NAME = "modernization-recommendation"
DEFAULT_BASELINE_PROMPT_NAME = "modernization-baseline"

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional if env vars are already exported
    load_dotenv = None

_DOTENV_LOADED = False

try:
    from langfuse import get_client, propagate_attributes
except ImportError:  # pragma: no cover - keeps workflow functional without langfuse
    get_client = None
    propagate_attributes = None


class _NoOpObservation:
    """Fallback observation object used when Langfuse tracing is disabled or unavailable."""

    def update(self, **kwargs):
        return self

    def score_trace(self, **kwargs):
        return None


def _is_tracing_enabled():
    """Return True when Langfuse tracing is enabled and credentials are configured."""
    flag = os.getenv("LANGFUSE_TRACING_ENABLED", "true").strip().lower()
    if flag in {"false", "0", "no", "off"}:
        return False

    return bool(
        os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
        and os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    )


def _get_tracing_environment(environment=None):
    """Return the Langfuse tracing environment label from arg or environment variables."""
    cleaned = _clean_optional_str(environment)
    if cleaned:
        return cleaned
    return (
        _clean_optional_str(os.getenv("LANGFUSE_TRACING_ENVIRONMENT"))
        or _clean_optional_str(os.getenv("LANGFUSE_ENVIRONMENT"))
        or "local-poc"
    )


def _get_langfuse_prompt_name(include_policy_context=True, prompt_name=None):
    """Return the configured Langfuse prompt name for guided or baseline runs."""
    cleaned = _clean_optional_str(prompt_name)
    if cleaned:
        return cleaned
    if include_policy_context:
        return _clean_optional_str(os.getenv("LANGFUSE_PROMPT_NAME")) or DEFAULT_GUIDED_PROMPT_NAME
    return _clean_optional_str(os.getenv("LANGFUSE_BASELINE_PROMPT_NAME")) or DEFAULT_BASELINE_PROMPT_NAME


def _read_cost_rate(env_var):
    """Parse an optional per-1M-token USD cost rate from environment variables."""
    raw = os.getenv(env_var, "").strip()
    if not raw:
        return 0.0
    try:
        value = float(raw)
        return value if value >= 0 else 0.0
    except ValueError:
        return 0.0


def _compute_cost_details(usage_details):
    """Compute Langfuse cost_details dict from token usage and optional env rates."""
    if not isinstance(usage_details, dict):
        return None
    input_tokens = usage_details.get("input", 0) or 0
    output_tokens = usage_details.get("output", 0) or 0
    input_rate = _read_cost_rate("OLLAMA_INPUT_COST_PER_1M")
    output_rate = _read_cost_rate("OLLAMA_OUTPUT_COST_PER_1M")
    input_cost = round((input_tokens / 1_000_000) * input_rate, 8)
    output_cost = round((output_tokens / 1_000_000) * output_rate, 8)
    return {
        "input": input_cost,
        "output": output_cost,
        "total": round(input_cost + output_cost, 8),
    }


def publish_prompt_to_langfuse(
    include_policy_context=True,
    prompt_name=None,
    labels=None,
    commit_message=None,
    prompt_variant=None,
):
    """Publish local prompt template files to Langfuse Prompt Management as a chat prompt."""
    lf = _get_langfuse_client()
    if lf is None:
        raise RuntimeError(
            "Langfuse tracing is disabled or credentials are missing; cannot publish prompt."
        )

    target_name = _get_langfuse_prompt_name(
        include_policy_context=include_policy_context,
        prompt_name=prompt_name,
    )
    payload = build_langfuse_chat_prompt_payload(
        include_policy_context=include_policy_context,
        prompt_variant=prompt_variant,
    )
    effective_labels = list(labels) if labels else ["production"]
    return lf.create_prompt(
        name=target_name,
        prompt=payload,
        labels=effective_labels,
        type="chat",
        config={"model": MODEL_NAME, "temperature": 0},
        commit_message=commit_message or "Synced from local prompts/ template",
    )


def _resolve_langfuse_prompt(
    lf,
    include_policy_context=True,
    prompt_name=None,
    prompt_version=None,
    prompt_label=None,
    prompt_variant=None,
):
    """Fetch a prompt from Langfuse Prompt Management, bootstrapping once if missing."""
    if lf is None:
        return None

    # Local named prompt variants run from prompts/variants/ unless a Langfuse prompt is explicitly targeted.
    if prompt_variant is not None and not (prompt_name or prompt_version is not None or prompt_label):
        return None

    target_name = _get_langfuse_prompt_name(
        include_policy_context=include_policy_context,
        prompt_name=prompt_name,
    )
    effective_label = _clean_optional_str(prompt_label) or _clean_optional_str(
        os.getenv("LANGFUSE_PROMPT_LABEL")
    )

    fetch_kwargs = {"type": "chat", "cache_ttl_seconds": 60}
    if prompt_version is not None:
        fetch_kwargs["version"] = int(prompt_version)
    else:
        fetch_kwargs["label"] = effective_label or "production"

    try:
        prompt_client = lf.get_prompt(target_name, **fetch_kwargs)
        if getattr(prompt_client, "is_fallback", False):
            return None
        return prompt_client
    except Exception:
        if prompt_version is not None or (effective_label and effective_label != "production"):
            return None
        try:
            payload = build_langfuse_chat_prompt_payload(
                include_policy_context=include_policy_context
            )
            created = lf.create_prompt(
                name=target_name,
                prompt=payload,
                labels=["production"],
                type="chat",
                config={"model": MODEL_NAME, "temperature": 0},
                commit_message="Initial POC prompt bootstrap",
            )
            return None if getattr(created, "is_fallback", False) else created
        except Exception:
            return None


def _get_langfuse_client():
    """Load environment variables once and return a Langfuse client when tracing is active."""
    global _DOTENV_LOADED
    if load_dotenv is not None and not _DOTENV_LOADED:
        load_dotenv()
        _DOTENV_LOADED = True

    if get_client is None or not _is_tracing_enabled():
        return None

    try:
        return get_client()
    except Exception:
        return None


def _should_redact_telemetry():
    """Return True when policy requires redacting secrets or sensitive source."""
    return bool(STANDARDS.get("audit", {}).get("avoidRecordingSecretsOrSensitiveSource", True))


def _redact_string(text):
    """Mask any hardcoded secret pattern found inside a text string."""
    redacted = text
    for pattern in SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


def _redact_for_telemetry(value):
    """Return a copy of telemetry data with secrets and sensitive source fields redacted."""
    if not _should_redact_telemetry():
        return value
    if isinstance(value, str):
        return _redact_string(value)
    if isinstance(value, list):
        return [_redact_for_telemetry(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_for_telemetry(item) for item in value)
    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            if key in CODE_FIELDS and isinstance(item, str) and item.strip():
                redacted[key] = "[REDACTED]"
            else:
                redacted[key] = _redact_for_telemetry(item)
        return redacted
    return value


def _redact_kwargs(kwargs, keys):
    """Redact selected keyword arguments before passing them to Langfuse."""
    sanitized = dict(kwargs)
    for key in keys:
        if key in sanitized and sanitized[key] is not None:
            sanitized[key] = _redact_for_telemetry(sanitized[key])
    return sanitized


@contextmanager
def _safe_telemetry_context(cm_factory, fallback=None):
    """Enter and exit a telemetry context manager without breaking workflow execution."""
    cm = None
    resource = fallback
    try:
        cm = cm_factory()
        resource = cm.__enter__()
    except Exception:
        yield fallback
        return

    exc_info = (None, None, None)
    try:
        yield resource
    except BaseException as exc:
        exc_info = (type(exc), exc, exc.__traceback__)
        raise
    finally:
        try:
            cm.__exit__(*exc_info)
        except Exception:
            pass


@contextmanager
def _start_observation(lf, **kwargs):
    """Open a Langfuse observation or yield a no-op span when tracing is inactive."""
    if lf is None:
        yield _NoOpObservation()
        return

    sanitized_kwargs = _redact_kwargs(kwargs, ("input", "output", "metadata", "status_message"))
    with _safe_telemetry_context(
        lambda: lf.start_as_current_observation(**sanitized_kwargs),
        fallback=_NoOpObservation(),
    ) as span:
        yield span


@contextmanager
def _trace_attributes(lf, **kwargs):
    """Attach trace-level attributes when Langfuse is active."""
    if lf is None or propagate_attributes is None:
        yield
        return

    sanitized_kwargs = _redact_kwargs(kwargs, ("metadata", "user_id", "session_id"))
    with _safe_telemetry_context(lambda: propagate_attributes(**sanitized_kwargs)):
        yield


def _safe_update(span, **kwargs):
    """Update a Langfuse observation without letting telemetry failures break the workflow."""
    try:
        sanitized_kwargs = _redact_kwargs(kwargs, ("input", "output", "metadata", "status_message"))
        span.update(**sanitized_kwargs)
    except Exception:
        pass


def _safe_score_trace(span, **kwargs):
    """Record a Langfuse trace score without overriding or failing workflow execution."""
    try:
        sanitized_kwargs = _redact_kwargs(kwargs, ("comment", "metadata"))
        span.score_trace(**sanitized_kwargs)
    except Exception:
        pass


def _safe_flush(lf):
    """Flush buffered Langfuse telemetry safely."""
    if lf is None:
        return
    try:
        lf.flush()
    except Exception:
        pass


def _is_valid_version_entry(entry):
    """Return True if a policy entry is a valid exact version or PEP 440 specifier."""
    if not isinstance(entry, str) or not entry.strip():
        return False

    cleaned = entry.strip()
    try:
        if not any(op in cleaned for op in ("<", ">", "=", "!", "~")):
            Version(cleaned)
        else:
            SpecifierSet(cleaned)
        return True
    except (InvalidVersion, InvalidSpecifier):
        return False


def _extract_allowed_versions(framework):
    """Extract valid target version ranges from a resolved framework policy."""
    version_policy = framework.get("versionPolicy")
    if not isinstance(version_policy, dict):
        return []

    raw_allowed = (
        version_policy.get("allowedVersions")
        or version_policy.get("approvedVersions")
        or []
    )
    if not isinstance(raw_allowed, list) or not raw_allowed:
        return []

    if not all(_is_valid_version_entry(entry) for entry in raw_allowed):
        return []

    return [entry.strip() for entry in raw_allowed]


def _get_unknown_policy_status(framework=None):
    """Read fail-closed status for unknown frameworks or policies from standards.json."""
    if isinstance(framework, dict):
        vp_unknown = framework.get("versionPolicy", {}).get("unknownVersionResult")
        if vp_unknown:
            return vp_unknown
    return STANDARDS.get("enforcement", {}).get("onUnknownPolicyOrVersion", "needs_review")


def _build_result(
    framework,
    current_version,
    recommendation,
    evaluation,
    status,
    error_type=None,
    error=None,
):
    """Build a consistent JSON-compatible workflow response."""
    result = {
        "framework": framework,
        "current_version": current_version,
        "recommendation": recommendation,
        "evaluation": evaluation,
        "status": status,
    }
    if error_type is not None:
        result["error_type"] = error_type
    if error is not None:
        result["error"] = error
    return result


def _classify_generation_error(exc):
    """Map exceptions from ollama_client into clear technical error categories."""
    cause = exc.__cause__
    if isinstance(exc, requests.Timeout) or isinstance(cause, requests.Timeout):
        return "model_timeout", f"Ollama request timed out: {exc}"
    if isinstance(exc, requests.ConnectionError) or isinstance(cause, requests.ConnectionError):
        return "ollama_unavailable", f"Ollama service is unavailable: {exc}"
    if isinstance(exc, json.JSONDecodeError) or isinstance(cause, json.JSONDecodeError):
        return "invalid_model_json", f"Model returned invalid JSON: {exc}"
    if isinstance(exc, ValueError):
        message = str(exc)
        if "missing required fields" in message.lower():
            return "missing_required_fields", message
        return "invalid_model_response", message
    if isinstance(exc, RuntimeError):
        return "ollama_error", str(exc)
    return "unexpected_generation_error", f"Unexpected recommendation error: {exc}"


def _get_governance_metadata():
    """Return concise, filterable governance metadata from standards.json and evaluator."""
    policy_pack = STANDARDS.get("policyPack", {})
    enforcement = STANDARDS.get("enforcement", {})
    advisory_only = bool(
        enforcement.get("automatedChecksAreAdvisoryUntilApproved", False)
        or policy_pack.get("approvalRequiredBeforeEnforcement", False)
    )
    meta = {
        "evaluator_version": EVALUATOR_VERSION,
        "advisory_only": advisory_only,
    }
    if policy_pack.get("id"):
        meta["policy_pack_id"] = str(policy_pack["id"])
    if policy_pack.get("status"):
        meta["policy_pack_status"] = str(policy_pack["status"])
    if STANDARDS.get("schemaVersion"):
        meta["policy_schema_version"] = str(STANDARDS["schemaVersion"])
    return meta


def _clean_optional_str(value):
    """Return stripped non-empty string or None."""
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _record_attempt_spans(lf, llm_metrics):
    """Emit child spans for individual Ollama attempts when retries or failures occur."""
    if not isinstance(llm_metrics, dict):
        return
    attempt_history = llm_metrics.get("attempt_history")
    if not isinstance(attempt_history, list) or not attempt_history:
        return
    if len(attempt_history) == 1 and attempt_history[0].get("success"):
        return

    prompt_version = llm_metrics.get("prompt_version")
    total_attempts = len(attempt_history)
    for idx, item in enumerate(attempt_history):
        if not isinstance(item, dict):
            continue
        attempt_num = item.get("attempt", idx + 1)
        success = bool(item.get("success"))
        is_last = idx == total_attempts - 1
        level = "DEFAULT" if success else ("ERROR" if is_last else "WARNING")
        span_meta = {
            "attempt": attempt_num,
            "success": success,
            "latency_ms": item.get("latency_ms"),
        }
        if item.get("usage_details") is not None:
            span_meta["usage_details"] = item["usage_details"]
        if prompt_version is not None:
            span_meta["prompt_version"] = prompt_version

        span_kwargs = {
            "name": f"ollama-attempt-{attempt_num}",
            "as_type": "span",
            "input": {"messages": item.get("messages")},
            "metadata": span_meta,
        }
        if prompt_version is not None:
            span_kwargs["version"] = prompt_version

        with _start_observation(lf, **span_kwargs) as attempt_span:
            output_payload = (
                item.get("output")
                if success
                else {"raw_content": item.get("raw_content"), "error": item.get("error")}
            )
            _safe_update(
                attempt_span,
                output=output_payload,
                level=level,
                status_message=item.get("error"),
            )


def _record_policy_scores(root_span, evaluation):
    """Emit Langfuse scores matching the deterministic evaluator's decision."""
    status = evaluation["status"]
    reason = evaluation.get("reason")

    _safe_score_trace(
        root_span,
        name="compliance_status",
        value=status,
        data_type="CATEGORICAL",
        comment=reason,
    )

    if status in {"compliant", "non_compliant"}:
        _safe_score_trace(
            root_span,
            name="compliance_approved",
            value=1 if status == "compliant" else 0,
            data_type="BOOLEAN",
            comment=reason,
        )

    initial_eval = evaluation.get("initialEvaluation")
    if isinstance(initial_eval, dict) and initial_eval.get("status") in {"compliant", "non_compliant"}:
        _safe_score_trace(
            root_span,
            name="initial_llm_compliance",
            value=1 if initial_eval["status"] == "compliant" else 0,
            data_type="BOOLEAN",
            comment=initial_eval.get("reason"),
        )


def _finalize_result(
    root_span,
    lf,
    result,
    total_start,
    llm_latency_ms=None,
    eval_latency_ms=None,
    llm_metrics=None,
    project_name=None,
    session_id=None,
    user_id=None,
    include_telemetry=False,
    experiment_metadata=None,
):
    """Record the final-workflow-result span, update the root trace, and return result."""
    total_latency_ms = round((time.perf_counter() - total_start) * 1000, 2)
    latency_metadata = {"total_latency_ms": total_latency_ms}
    if llm_latency_ms is not None:
        latency_metadata["llm_latency_ms"] = llm_latency_ms
    if eval_latency_ms is not None:
        latency_metadata["evaluation_latency_ms"] = eval_latency_ms

    llm_summary_meta = {}
    if isinstance(llm_metrics, dict):
        if "attempts" in llm_metrics:
            llm_summary_meta["llm_attempts"] = llm_metrics["attempts"]
        if "retries" in llm_metrics:
            llm_summary_meta["llm_retries"] = llm_metrics["retries"]
        if llm_metrics.get("prompt_name"):
            llm_summary_meta["llm_prompt_name"] = llm_metrics["prompt_name"]
        if llm_metrics.get("prompt_version") is not None:
            llm_summary_meta["llm_prompt_version"] = llm_metrics["prompt_version"]
        if llm_metrics.get("ttft_ms") is not None:
            llm_summary_meta["llm_ttft_ms"] = llm_metrics["ttft_ms"]
        usage = llm_metrics.get("usage_details")
        if isinstance(usage, dict):
            llm_summary_meta["llm_input_tokens"] = usage.get("input")
            llm_summary_meta["llm_output_tokens"] = usage.get("output")
            llm_summary_meta["llm_total_tokens"] = usage.get("total")
        cost = llm_metrics.get("cost_details")
        if isinstance(cost, dict):
            llm_summary_meta["llm_total_cost_usd"] = cost.get("total")

    group_meta = {}
    if project_name is not None:
        group_meta["project_name"] = project_name
    if session_id is not None:
        group_meta["session_id"] = session_id
    if user_id is not None:
        group_meta["user_id"] = user_id

    governance_meta = _get_governance_metadata()

    is_error = result["status"] == "error"
    level = "ERROR" if is_error else ("WARNING" if result["status"] != "compliant" else "DEFAULT")
    status_message = result.get("error") if is_error else (
        result["evaluation"].get("reason") if isinstance(result.get("evaluation"), dict) else None
    )

    with _start_observation(
        lf,
        name="final-workflow-result",
        as_type="span",
        input={"framework": result["framework"], "current_version": result["current_version"]},
    ) as final_span:
        _safe_update(
            final_span,
            output=result,
            level=level,
            status_message=status_message,
            metadata={
                **latency_metadata,
                **llm_summary_meta,
                **group_meta,
                **governance_meta,
                "status": result["status"],
            },
        )

    _safe_score_trace(
        root_span,
        name="workflow_error",
        value=1 if is_error else 0,
        data_type="BOOLEAN",
        comment=result.get("error") if is_error else f"Status: {result['status']}",
    )
    _safe_score_trace(
        root_span,
        name="end_to_end_compliant",
        value=1 if result["status"] == "compliant" else 0,
        data_type="BOOLEAN",
        comment=status_message,
    )
    if not is_error and isinstance(result.get("evaluation"), dict):
        _record_policy_scores(root_span, result["evaluation"])

    if isinstance(llm_metrics, dict) and "retries" in llm_metrics:
        _safe_score_trace(
            root_span,
            name="llm_retries",
            value=llm_metrics["retries"],
            data_type="NUMERIC",
            comment=f"Attempts: {llm_metrics.get('attempts')}",
        )

    _safe_update(
        root_span,
        output=result,
        level=level,
        status_message=status_message,
        metadata={
            "framework": result["framework"],
            "current_version": result["current_version"],
            "final_status": result["status"],
            "model": MODEL_NAME,
            **({"error_type": result["error_type"], "error": result["error"]} if is_error else {}),
            **latency_metadata,
            **llm_summary_meta,
            **group_meta,
            **governance_meta,
            **(experiment_metadata if isinstance(experiment_metadata, dict) else {}),
        },
    )
    if include_telemetry:
        result = dict(result)
        result["telemetry"] = {
            **latency_metadata,
            **llm_summary_meta,
            **governance_meta,
            "model": MODEL_NAME,
            "prompt_source": llm_metrics.get("prompt_source") if isinstance(llm_metrics, dict) else None,
            "usage_details": llm_metrics.get("usage_details") if isinstance(llm_metrics, dict) else None,
            "cost_details": llm_metrics.get("cost_details") if isinstance(llm_metrics, dict) else None,
        }
    return result


def _execute_modernization_steps(
    lf,
    execution_id,
    component,
    current_version,
    raw_input,
    include_policy_context=True,
    prompt_name=None,
    prompt_version=None,
    prompt_label=None,
    prompt_variant=None,
):
    """Run validation, policy lookup, LLM recommendation, and deterministic evaluation."""
    # Step 1: Workflow initialization & input validation
    with _start_observation(
        lf,
        name="workflow-initialization",
        as_type="span",
        input=raw_input,
    ) as init_span:
        if not isinstance(component, str) or not component.strip():
            _safe_update(
                init_span,
                level="ERROR",
                status_message="Component name must be a non-empty string.",
                output={"valid": False, "error_type": "invalid_input"},
            )
            return (
                _build_result(
                    framework=component,
                    current_version=current_version,
                    recommendation=None,
                    evaluation=None,
                    status="error",
                    error_type="invalid_input",
                    error="Component name must be a non-empty string.",
                ),
                None,
                None,
                None,
            )

        if not isinstance(current_version, str) or not current_version.strip():
            _safe_update(
                init_span,
                level="ERROR",
                status_message="Current version must be a non-empty string.",
                output={"valid": False, "error_type": "invalid_input"},
            )
            return (
                _build_result(
                    framework=component.strip(),
                    current_version=current_version,
                    recommendation=None,
                    evaluation=None,
                    status="error",
                    error_type="invalid_input",
                    error="Current version must be a non-empty string.",
                ),
                None,
                None,
                None,
            )

        clean_component = component.strip()
        clean_version = current_version.strip()
        _safe_update(
            init_span,
            output={
                "valid": True,
                "component": clean_component,
                "current_version": clean_version,
                "workflow_execution_id": execution_id,
            },
        )

    # Step 2-5: Framework and policy resolution against standards.json
    with _start_observation(
        lf,
        name="framework-policy-resolution",
        as_type="span",
        input={"component": clean_component},
    ) as policy_span:
        try:
            framework_key, framework = find_framework(clean_component)
        except Exception as exc:
            err = f"Failed to resolve framework policy: {exc}"
            _safe_update(
                policy_span,
                level="ERROR",
                status_message=err,
                output={"error_type": "evaluator_error", "error": err},
            )
            return (
                _build_result(
                    framework=clean_component,
                    current_version=clean_version,
                    recommendation=None,
                    evaluation=None,
                    status="error",
                    error_type="evaluator_error",
                    error=err,
                ),
                None,
                None,
                None,
            )

        if not framework:
            unknown_status = _get_unknown_policy_status()
            reason = f"{clean_component} is not defined in the policy pack."
            _safe_update(
                policy_span,
                level="WARNING",
                status_message=reason,
                output={"resolved": False, "status": unknown_status, "reason": reason},
            )
            return (
                _build_result(
                    framework=clean_component,
                    current_version=clean_version,
                    recommendation=None,
                    evaluation={"status": unknown_status, "reason": reason},
                    status=unknown_status,
                ),
                None,
                None,
                None,
            )

        allowed_versions = _extract_allowed_versions(framework)
        if not allowed_versions:
            unknown_status = _get_unknown_policy_status(framework)
            reason = f"No valid allowed version ranges configured for {framework_key}."
            _safe_update(
                policy_span,
                level="WARNING",
                status_message=reason,
                output={
                    "resolved": True,
                    "framework": framework_key,
                    "allowed_versions": [],
                    "status": unknown_status,
                    "reason": reason,
                },
            )
            return (
                _build_result(
                    framework=framework_key,
                    current_version=clean_version,
                    recommendation=None,
                    evaluation={
                        "status": unknown_status,
                        "framework": framework_key,
                        "reason": reason,
                    },
                    status=unknown_status,
                ),
                None,
                None,
                None,
            )

        _safe_update(
            policy_span,
            output={
                "resolved": True,
                "framework": framework_key,
                "allowed_versions": allowed_versions,
            },
        )

    # Step 6: LLM recommendation generation (Ollama)
    prompt_client = _resolve_langfuse_prompt(
        lf,
        include_policy_context=include_policy_context,
        prompt_name=prompt_name,
        prompt_version=prompt_version,
        prompt_label=prompt_label,
        prompt_variant=prompt_variant,
    )
    resolved_prompt_name = (
        prompt_client.name
        if prompt_client is not None
        else _get_langfuse_prompt_name(
            include_policy_context=include_policy_context,
            prompt_name=prompt_name,
        )
    )
    llm_start = time.perf_counter()
    gen_start_dt = datetime.now(timezone.utc)
    llm_latency_ms = None
    llm_metrics = None
    evaluation_mode = "policy_guided" if include_policy_context else "unguided_baseline"
    gen_input = {
        "component": framework_key,
        "current_version": clean_version,
        "include_policy_context": include_policy_context,
    }
    if include_policy_context:
        gen_input["allowed_versions"] = allowed_versions
    gen_span_kwargs = {
        "name": "ollama-recommendation",
        "as_type": "generation",
        "model": MODEL_NAME,
        "model_parameters": {"temperature": 0},
        "input": gen_input,
    }
    if prompt_client is not None:
        gen_span_kwargs["prompt"] = prompt_client

    with _start_observation(lf, **gen_span_kwargs) as gen_span:
        try:
            if generate_recommendation is _DEFAULT_GENERATE_RECOMMENDATION:
                gen_call_kwargs = {
                    "component": framework_key,
                    "current_version": clean_version,
                    "allowed_versions": allowed_versions if include_policy_context else None,
                    "include_policy_context": include_policy_context,
                    "prompt_client": prompt_client,
                }
                if prompt_variant is not None:
                    gen_call_kwargs["prompt_variant"] = prompt_variant
                generated = generate_recommendation_with_metrics(**gen_call_kwargs)
                recommendation = generated["recommendation"]
                llm_metrics = generated["metrics"]
            else:
                rec_kwargs = {
                    "component": framework_key,
                    "current_version": clean_version,
                    "allowed_versions": allowed_versions if include_policy_context else None,
                }
                if not include_policy_context:
                    rec_kwargs["include_policy_context"] = False
                recommendation = generate_recommendation(**rec_kwargs)
                llm_metrics = {"attempts": 1, "retries": 0, "usage_details": None}

            if not isinstance(recommendation, dict):
                raise ValueError("Model response must be a JSON object.")
            llm_latency_ms = round((time.perf_counter() - llm_start) * 1000, 2)

            usage_details = llm_metrics.get("usage_details")
            cost_details = _compute_cost_details(usage_details)
            completion_start_time = llm_metrics.get("completion_start_time")
            ttft_ms = (
                max(0.0, round((completion_start_time - gen_start_dt).total_seconds() * 1000, 2))
                if isinstance(completion_start_time, datetime)
                else None
            )

            llm_metrics["prompt_name"] = resolved_prompt_name
            llm_metrics["prompt_source"] = "langfuse" if prompt_client is not None else "local_fallback"
            if cost_details is not None:
                llm_metrics["cost_details"] = cost_details
            if ttft_ms is not None:
                llm_metrics["ttft_ms"] = ttft_ms

            gen_meta = {
                "latency_ms": llm_latency_ms,
                "evaluation_mode": evaluation_mode,
                "attempts": llm_metrics["attempts"],
                "retries": llm_metrics["retries"],
                "initial_recommended": recommendation.get("initial_recommended"),
                "prompt_name": resolved_prompt_name,
                "prompt_source": llm_metrics["prompt_source"],
            }
            if "matches_standards" in recommendation:
                gen_meta["matches_standards"] = recommendation["matches_standards"]
            if prompt_client is not None:
                gen_meta["langfuse_prompt_version"] = prompt_client.version
                if getattr(prompt_client, "labels", None):
                    gen_meta["prompt_labels"] = list(prompt_client.labels)
            if llm_metrics.get("prompt_version"):
                gen_meta["prompt_version"] = llm_metrics["prompt_version"]
            if ttft_ms is not None:
                gen_meta["ttft_ms"] = ttft_ms

            gen_update = {
                "output": recommendation,
                "metadata": gen_meta,
            }
            if prompt_client is not None:
                gen_update["prompt"] = prompt_client
            if llm_metrics.get("prompt_messages") is not None:
                gen_update["input"] = {**gen_input, "messages": llm_metrics["prompt_messages"]}
            if llm_metrics.get("prompt_version") is not None:
                gen_update["version"] = llm_metrics["prompt_version"]
            if usage_details is not None:
                gen_update["usage_details"] = usage_details
            if cost_details is not None:
                gen_update["cost_details"] = cost_details
            if completion_start_time is not None:
                gen_update["completion_start_time"] = completion_start_time
            _record_attempt_spans(lf, llm_metrics)
            _safe_update(gen_span, **gen_update)
        except Exception as exc:
            llm_latency_ms = round((time.perf_counter() - llm_start) * 1000, 2)
            llm_metrics = getattr(exc, "metrics", None)
            error_type, error_message = _classify_generation_error(exc)
            gen_err_meta = {
                "latency_ms": llm_latency_ms,
                "error_type": error_type,
                "prompt_name": resolved_prompt_name,
                "prompt_source": "langfuse" if prompt_client is not None else "local_fallback",
            }
            if isinstance(llm_metrics, dict):
                gen_err_meta["attempts"] = llm_metrics.get("attempts")
                gen_err_meta["retries"] = llm_metrics.get("retries")
                if llm_metrics.get("prompt_version"):
                    gen_err_meta["prompt_version"] = llm_metrics["prompt_version"]
            gen_err_update = {
                "level": "ERROR",
                "status_message": error_message,
                "output": {"error_type": error_type, "error": error_message},
                "metadata": gen_err_meta,
            }
            if prompt_client is not None:
                gen_err_update["prompt"] = prompt_client
            if isinstance(llm_metrics, dict) and llm_metrics.get("prompt_messages") is not None:
                gen_err_update["input"] = {**gen_input, "messages": llm_metrics["prompt_messages"]}
            if isinstance(llm_metrics, dict) and llm_metrics.get("prompt_version") is not None:
                gen_err_update["version"] = llm_metrics["prompt_version"]
            if isinstance(llm_metrics, dict) and llm_metrics.get("usage_details") is not None:
                gen_err_update["usage_details"] = llm_metrics["usage_details"]
                err_cost = _compute_cost_details(llm_metrics["usage_details"])
                if err_cost is not None:
                    gen_err_update["cost_details"] = err_cost
            if isinstance(llm_metrics, dict) and llm_metrics.get("completion_start_time") is not None:
                gen_err_update["completion_start_time"] = llm_metrics["completion_start_time"]
            _record_attempt_spans(lf, llm_metrics)
            _safe_update(gen_span, **gen_err_update)
            return (
                _build_result(
                    framework=framework_key,
                    current_version=clean_version,
                    recommendation=None,
                    evaluation=None,
                    status="error",
                    error_type=error_type,
                    error=error_message,
                ),
                llm_latency_ms,
                None,
                llm_metrics,
            )

    # Step 7: Deterministic policy evaluation (final authority)
    eval_start = time.perf_counter()
    eval_latency_ms = None
    with _start_observation(
        lf,
        name="deterministic-policy-evaluation",
        as_type="evaluator",
        input=recommendation,
    ) as eval_span:
        try:
            evaluation = check_recommendation(recommendation)
            eval_latency_ms = round((time.perf_counter() - eval_start) * 1000, 2)
        except Exception as exc:
            eval_latency_ms = round((time.perf_counter() - eval_start) * 1000, 2)
            err = f"Deterministic evaluator failed: {exc}"
            _safe_update(
                eval_span,
                level="ERROR",
                status_message=err,
                output={"error_type": "evaluator_error", "error": err},
                metadata={"latency_ms": eval_latency_ms},
            )
            return (
                _build_result(
                    framework=framework_key,
                    current_version=clean_version,
                    recommendation=recommendation,
                    evaluation=None,
                    status="error",
                    error_type="evaluator_error",
                    error=err,
                ),
                llm_latency_ms,
                eval_latency_ms,
                llm_metrics,
            )

        if not isinstance(evaluation, dict) or not isinstance(evaluation.get("status"), str):
            err = "Deterministic evaluator returned an invalid result structure."
            _safe_update(
                eval_span,
                level="ERROR",
                status_message=err,
                output=evaluation,
                metadata={"latency_ms": eval_latency_ms},
            )
            return (
                _build_result(
                    framework=framework_key,
                    current_version=clean_version,
                    recommendation=recommendation,
                    evaluation=evaluation if isinstance(evaluation, dict) else None,
                    status="error",
                    error_type="evaluator_error",
                    error=err,
                ),
                llm_latency_ms,
                eval_latency_ms,
                llm_metrics,
            )

        eval_level = "DEFAULT" if evaluation["status"] == "compliant" else "WARNING"
        violated_rules = evaluation.get("violatedRules")
        violated_rule_ids = [
            v.get("ruleId")
            for v in violated_rules
            if isinstance(v, dict)
        ] if isinstance(violated_rules, list) else []
        _safe_update(
            eval_span,
            output=evaluation,
            level=eval_level,
            status_message=evaluation.get("reason"),
            metadata={
                "latency_ms": eval_latency_ms,
                "status": evaluation["status"],
                "authoritative_compliant": evaluation["status"] == "compliant",
                "permitted_alternative": evaluation.get("permittedAlternative"),
                "checked_rules": evaluation.get("checkedRules", []),
                "manual_review_rules": evaluation.get("manualReviewRules", []),
                "violated_rule_ids": violated_rule_ids,
            },
        )

    # Step 8 & 10: Final status strictly matches evaluator["status"]
    return (
        _build_result(
            framework=framework_key,
            current_version=clean_version,
            recommendation=recommendation,
            evaluation=evaluation,
            status=evaluation["status"],
        ),
        llm_latency_ms,
        eval_latency_ms,
        llm_metrics,
    )


def run_modernization_workflow(
    component,
    current_version,
    project_name=None,
    session_id=None,
    user_id=None,
    include_policy_context=True,
    prompt_name=None,
    prompt_version=None,
    prompt_label=None,
    environment=None,
    prompt_variant=None,
    experiment_metadata=None,
    tags=None,
    include_telemetry=False,
):
    """Run the end-to-end modernization recommendation and policy evaluation workflow."""
    execution_id = uuid.uuid4().hex
    total_start = time.perf_counter()
    lf = _get_langfuse_client()

    clean_project = _clean_optional_str(project_name)
    effective_session_id = _clean_optional_str(session_id) or clean_project
    clean_user = _clean_optional_str(user_id)
    effective_env = _get_tracing_environment(environment)
    governance_meta = _get_governance_metadata()
    evaluation_mode = "policy_guided" if include_policy_context else "unguided_baseline"
    extra_meta = dict(experiment_metadata) if isinstance(experiment_metadata, dict) else {}
    if prompt_variant is not None:
        extra_meta.setdefault("prompt_variant", str(prompt_variant))

    raw_input = {
        "component": component,
        "current_version": current_version,
        "include_policy_context": include_policy_context,
    }
    if clean_project is not None:
        raw_input["project_name"] = clean_project

    trace_meta = {
        "workflow_execution_id": execution_id,
        "framework_input": str(component),
        "current_version": str(current_version),
        "model": MODEL_NAME,
        "evaluation_mode": evaluation_mode,
        "environment": effective_env,
        **governance_meta,
        **extra_meta,
    }
    if clean_project is not None:
        trace_meta["project_name"] = clean_project

    base_tags = ["modernization-compliance", "ollama", evaluation_mode]
    if isinstance(tags, (list, tuple)):
        for tag in tags:
            if isinstance(tag, str) and tag.strip() and tag.strip() not in base_tags:
                base_tags.append(tag.strip())

    trace_attr_kwargs = {
        "trace_name": "modernization-workflow",
        "tags": base_tags,
        "environment": effective_env,
        "metadata": trace_meta,
    }
    if effective_session_id is not None:
        trace_attr_kwargs["session_id"] = effective_session_id
    if clean_user is not None:
        trace_attr_kwargs["user_id"] = clean_user

    try:
        with _start_observation(
            lf,
            name="modernization-workflow",
            as_type="span",
            input=raw_input,
            metadata={
                "workflow_execution_id": execution_id,
                "model": MODEL_NAME,
                "evaluation_mode": evaluation_mode,
                "environment": effective_env,
                **governance_meta,
                **extra_meta,
                **({"project_name": clean_project} if clean_project is not None else {}),
                **({"session_id": effective_session_id} if effective_session_id is not None else {}),
                **({"user_id": clean_user} if clean_user is not None else {}),
            },
        ) as root_span:
            with _trace_attributes(lf, **trace_attr_kwargs):
                try:
                    step_kwargs = {
                        "lf": lf,
                        "execution_id": execution_id,
                        "component": component,
                        "current_version": current_version,
                        "raw_input": raw_input,
                        "include_policy_context": include_policy_context,
                        "prompt_name": prompt_name,
                        "prompt_version": prompt_version,
                        "prompt_label": prompt_label,
                    }
                    if prompt_variant is not None:
                        step_kwargs["prompt_variant"] = prompt_variant
                    result, llm_latency_ms, eval_latency_ms, llm_metrics = _execute_modernization_steps(
                        **step_kwargs
                    )
                except Exception as exc:
                    result = _build_result(
                        framework=component.strip() if isinstance(component, str) else component,
                        current_version=current_version.strip() if isinstance(current_version, str) else current_version,
                        recommendation=None,
                        evaluation=None,
                        status="error",
                        error_type="workflow_error",
                        error=f"Unexpected workflow failure: {exc}",
                    )
                    llm_latency_ms = None
                    eval_latency_ms = None
                    llm_metrics = None

                return _finalize_result(
                    root_span,
                    lf,
                    result,
                    total_start,
                    llm_latency_ms=llm_latency_ms,
                    eval_latency_ms=eval_latency_ms,
                    llm_metrics=llm_metrics,
                    project_name=clean_project,
                    session_id=effective_session_id,
                    user_id=clean_user,
                    include_telemetry=include_telemetry,
                    experiment_metadata=extra_meta,
                )
    except Exception as exc:
        return _build_result(
            framework=component.strip() if isinstance(component, str) else component,
            current_version=current_version.strip() if isinstance(current_version, str) else current_version,
            recommendation=None,
            evaluation=None,
            status="error",
            error_type="workflow_error",
            error=f"Unexpected workflow failure: {exc}",
        )
    finally:
        _safe_flush(lf)


def _summarize_project_results(results):
    """Aggregate dependency statuses into a deterministic project-level summary."""
    statuses = [item.get("status") for item in results]
    summary = {
        "total": len(statuses),
        "compliant": statuses.count("compliant"),
        "non_compliant": statuses.count("non_compliant"),
        "warning": statuses.count("warning"),
        "needs_review": statuses.count("needs_review"),
        "error": statuses.count("error"),
    }

    if summary["total"] == 0:
        project_status = "needs_review"
    elif summary["error"] > 0:
        project_status = "error"
    elif summary["needs_review"] > 0 or summary["warning"] > 0:
        project_status = "needs_review"
    elif summary["non_compliant"] > 0:
        project_status = "non_compliant"
    else:
        project_status = "compliant"

    return summary, project_status


def run_project_modernization_workflow(
    project,
    session_id=None,
    user_id=None,
    include_policy_context=True,
    prompt_name=None,
    prompt_version=None,
    prompt_label=None,
    environment=None,
    include_telemetry=False,
):
    """Run modernization checks across all dependencies of an application/project under one Langfuse session."""
    if not isinstance(project, dict):
        return {
            "project_name": None,
            "session_id": session_id,
            "status": "error",
            "error_type": "invalid_input",
            "error": "Project payload must be a JSON object with 'name' and 'dependencies'.",
            "summary": {"total": 0, "compliant": 0, "non_compliant": 0, "warning": 0, "needs_review": 0, "error": 1},
            "results": [],
        }

    raw_name = project.get("name")
    project_name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else "unnamed-project"
    effective_session_id = _clean_optional_str(session_id) or f"{project_name}-{uuid.uuid4().hex[:8]}"
    clean_user = _clean_optional_str(user_id)
    effective_env = _get_tracing_environment(environment)
    governance_meta = _get_governance_metadata()
    evaluation_mode = "policy_guided" if include_policy_context else "unguided_baseline"

    dependencies = project.get("dependencies")
    if not isinstance(dependencies, list) or len(dependencies) == 0:
        return {
            "project_name": project_name,
            "session_id": effective_session_id,
            "status": "needs_review",
            "summary": {"total": 0, "compliant": 0, "non_compliant": 0, "warning": 0, "needs_review": 0, "error": 0},
            "results": [],
        }

    results = []
    for dep in dependencies:
        if not isinstance(dep, dict):
            results.append(
                _build_result(
                    framework=None,
                    current_version=None,
                    recommendation=None,
                    evaluation=None,
                    status="error",
                    error_type="invalid_input",
                    error="Each dependency entry must be a JSON object.",
                )
            )
            continue

        dep_name = dep.get("name") or dep.get("component")
        dep_version = dep.get("version") or dep.get("current_version")
        results.append(
            run_modernization_workflow(
                component=dep_name,
                current_version=dep_version,
                project_name=project_name,
                session_id=effective_session_id,
                user_id=clean_user,
                include_policy_context=include_policy_context,
                prompt_name=prompt_name,
                prompt_version=prompt_version,
                prompt_label=prompt_label,
                environment=effective_env,
                include_telemetry=include_telemetry,
            )
        )

    summary, project_status = _summarize_project_results(results)
    compliance_rate = round(summary["compliant"] / summary["total"], 4) if summary["total"] else 0.0

    output = {
        "project_name": project_name,
        "session_id": effective_session_id,
        "status": project_status,
        "compliance_rate": compliance_rate,
        "summary": summary,
        "results": results,
    }

    summary_trace_attrs = {
        "trace_name": "project-modernization-summary",
        "session_id": effective_session_id,
        "environment": effective_env,
        "tags": ["modernization-compliance", "project-summary", evaluation_mode],
        "metadata": {
            "project_name": project_name,
            "project_status": project_status,
            "evaluation_mode": evaluation_mode,
            "environment": effective_env,
            **governance_meta,
        },
    }
    if clean_user is not None:
        summary_trace_attrs["user_id"] = clean_user

    lf = _get_langfuse_client()
    try:
        with _start_observation(
            lf,
            name="project-modernization-summary",
            as_type="span",
            input={"project_name": project_name, "dependency_count": len(dependencies)},
            metadata={
                "project_name": project_name,
                "session_id": effective_session_id,
                **governance_meta,
                **({"user_id": clean_user} if clean_user is not None else {}),
            },
        ) as summary_span:
            with _trace_attributes(lf, **summary_trace_attrs):
                level = "ERROR" if project_status == "error" else (
                    "WARNING" if project_status != "compliant" else "DEFAULT"
                )
                _safe_update(
                    summary_span,
                    output=output,
                    level=level,
                    metadata={
                        "project_name": project_name,
                        "session_id": effective_session_id,
                        **governance_meta,
                        **summary,
                    },
                )
                _safe_score_trace(
                    summary_span,
                    name="workflow_error",
                    value=1 if project_status == "error" else 0,
                    data_type="BOOLEAN",
                    comment=f"Project status: {project_status}",
                )
                _safe_score_trace(
                    summary_span,
                    name="end_to_end_compliant",
                    value=1 if project_status == "compliant" else 0,
                    data_type="BOOLEAN",
                    comment=f"{summary['compliant']}/{summary['total']} compliant",
                )
                _safe_score_trace(
                    summary_span,
                    name="project_compliance_rate",
                    value=compliance_rate,
                    data_type="NUMERIC",
                    comment=f"{summary['compliant']}/{summary['total']} compliant",
                )
                if project_status in {"compliant", "non_compliant"}:
                    _safe_score_trace(
                        summary_span,
                        name="project_approved",
                        value=1 if project_status == "compliant" else 0,
                        data_type="BOOLEAN",
                        comment=f"Project status: {project_status}",
                    )
    finally:
        _safe_flush(lf)

    return output


def run_repo_modernization_workflow(
    repo_target,
    project_name=None,
    session_id=None,
    user_id=None,
    include_policy_context=True,
    include_unmapped=False,
    prompt_name=None,
    prompt_version=None,
    prompt_label=None,
    environment=None,
    include_telemetry=False,
):
    """Scan a local directory or Git repo for manifests and run the project workflow."""
    try:
        scan_result = scan_repository(repo_target, include_unmapped=include_unmapped)
    except Exception as exc:
        return {
            "project_name": _clean_optional_str(project_name),
            "session_id": _clean_optional_str(session_id),
            "status": "error",
            "error_type": "repo_scan_error",
            "error": str(exc),
            "summary": {"total": 0, "compliant": 0, "non_compliant": 0, "warning": 0, "needs_review": 0, "error": 1},
            "results": [],
        }

    effective_name = _clean_optional_str(project_name) or scan_result["project_name"]
    output = run_project_modernization_workflow(
        {
            "name": effective_name,
            "dependencies": scan_result["dependencies"],
        },
        session_id=session_id,
        user_id=user_id,
        include_policy_context=include_policy_context,
        prompt_name=prompt_name,
        prompt_version=prompt_version,
        prompt_label=prompt_label,
        environment=environment,
        include_telemetry=include_telemetry,
    )
    output["scan"] = {
        "target": scan_result["target"],
        "is_git_url": scan_result["is_git_url"],
        "manifests_scanned": scan_result["manifests_scanned"],
        "mapped_count": len(scan_result["mapped_dependencies"]),
        "unmapped_count": len(scan_result["unmapped_dependencies"]),
        "unmapped_dependencies": scan_result["unmapped_dependencies"],
    }
    return output


def _record_stage_evaluator_scores(root_span, evaluation):
    """Emit Langfuse trace scores for each applicable Stage B/C/E custom evaluator."""
    scores = evaluation.get("scores") or {}
    for metric_name, check in scores.items():
        if not isinstance(check, dict) or not check.get("applicable"):
            continue
        score_value = check.get("score")
        if score_value is None:
            continue
        _safe_score_trace(
            root_span,
            name=metric_name,
            value=score_value,
            data_type=check.get("data_type", "NUMERIC"),
            comment=check.get("comment"),
        )

    _safe_score_trace(
        root_span,
        name="quality_gate_passed",
        value=1 if evaluation.get("quality_gate_passed") else 0,
        data_type="BOOLEAN",
        comment=(
            "All Stage B/C/E checks passed."
            if evaluation.get("quality_gate_passed")
            else f"Failed checks: {evaluation.get('failure_categories')}"
        ),
    )
    _safe_score_trace(
        root_span,
        name="overall_quality_score",
        value=evaluation.get("overall_score", 0.0),
        data_type="NUMERIC",
        comment=f"Status: {evaluation.get('status')}",
    )


def run_payload_evaluation_workflow(
    payload,
    repo_root=None,
    repo_files=None,
    llm_judge=None,
    environment=None,
):
    """Trace a combined Stage B/C/E modernization payload and score all 5 evaluators in Langfuse."""
    if not isinstance(payload, dict):
        raise ValueError("Modernization payload must be a JSON object.")

    total_start = time.perf_counter()
    lf = _get_langfuse_client()
    trace_meta_in = payload.get("trace_metadata") or {}
    project_id = _clean_optional_str(trace_meta_in.get("project_id")) or "unnamed-project"
    session_id = _clean_optional_str(trace_meta_in.get("session_id")) or f"{project_id}-{uuid.uuid4().hex[:8]}"
    user_id = _clean_optional_str(trace_meta_in.get("user_id"))
    stage = _clean_optional_str(trace_meta_in.get("stage")) or "STAGE_C_TRANSFORMATION"
    agent_name = _clean_optional_str(trace_meta_in.get("agent_name")) or "modernization_agent"
    model_name = _clean_optional_str(trace_meta_in.get("model")) or MODEL_NAME
    effective_env = _get_tracing_environment(environment)
    governance_meta = _get_governance_metadata()

    trace_attr_kwargs = {
        "trace_name": "stage-modernization-evaluation",
        "session_id": session_id,
        "environment": effective_env,
        "tags": ["modernization-compliance", "stage-evaluators", stage.lower()],
        "metadata": {
            "project_id": project_id,
            "stage": stage,
            "agent_name": agent_name,
            "model": model_name,
            "environment": effective_env,
            **governance_meta,
        },
    }
    if user_id is not None:
        trace_attr_kwargs["user_id"] = user_id

    try:
        with _start_observation(
            lf,
            name="stage-modernization-evaluation",
            as_type="span",
            input={
                "trace_metadata": trace_meta_in,
                "standards_context": payload.get("standards_context"),
            },
            metadata={
                "project_id": project_id,
                "session_id": session_id,
                "stage": stage,
                "agent_name": agent_name,
                "model": model_name,
                **governance_meta,
            },
        ) as root_span:
            with _trace_attributes(lf, **trace_attr_kwargs):
                with _start_observation(
                    lf,
                    name="standards-and-scope-context",
                    as_type="span",
                    input=payload.get("standards_context") or {},
                ) as ctx_span:
                    _safe_update(
                        ctx_span,
                        output=payload.get("standards_context") or {},
                    )

                with _start_observation(
                    lf,
                    name="ai-recommendation-snapshot",
                    as_type="span",
                    input={"agent_name": agent_name, "stage": stage, "model": model_name},
                ) as rec_span:
                    _safe_update(
                        rec_span,
                        output=payload.get("ai_recommendation") or {},
                        metadata={
                            "prompt_version": trace_meta_in.get("prompt_version"),
                            "tokens": trace_meta_in.get("tokens"),
                            "cost_usd": trace_meta_in.get("cost_usd"),
                            "duration_ms": trace_meta_in.get("duration_ms"),
                        },
                    )

                exec_val = payload.get("execution_and_validation") or {}
                val_res = exec_val.get("validation_result") or {}
                with _start_observation(
                    lf,
                    name="stage-e-validation",
                    as_type="span",
                    input=exec_val.get("decision") or {},
                ) as val_span:
                    val_passed = val_res.get("passed") if isinstance(val_res, dict) else None
                    _safe_update(
                        val_span,
                        output=exec_val,
                        level="ERROR" if val_passed is False else "DEFAULT",
                        metadata={
                            "check_type": val_res.get("check_type") if isinstance(val_res, dict) else None,
                            "exit_code": val_res.get("exit_code") if isinstance(val_res, dict) else None,
                            "compiler_errors": val_res.get("compiler_errors", []) if isinstance(val_res, dict) else [],
                            "failed_tests": val_res.get("failed_tests", []) if isinstance(val_res, dict) else [],
                        },
                    )

                with _start_observation(
                    lf,
                    name="custom-stage-evaluators",
                    as_type="evaluator",
                    input={"project_id": project_id, "stage": stage},
                ) as eval_span:
                    evaluation = evaluate_modernization_payload(
                        payload,
                        repo_root=repo_root,
                        repo_files=repo_files,
                        llm_judge=llm_judge,
                    )
                    eval_level = "DEFAULT" if evaluation["quality_gate_passed"] else "WARNING"
                    _safe_update(
                        eval_span,
                        output=evaluation,
                        level=eval_level,
                        metadata={
                            "overall_score": evaluation["overall_score"],
                            "quality_gate_passed": evaluation["quality_gate_passed"],
                            "failure_categories": evaluation["failure_categories"],
                        },
                    )

                _record_stage_evaluator_scores(root_span, evaluation)
                latency_ms = round((time.perf_counter() - total_start) * 1000, 2)
                result = {
                    "trace_metadata": {**trace_meta_in, "project_id": project_id, "session_id": session_id},
                    "evaluation": evaluation,
                    "status": evaluation["status"],
                    "latency_ms": latency_ms,
                }
                _safe_update(
                    root_span,
                    output=result,
                    level="DEFAULT" if evaluation["quality_gate_passed"] else "WARNING",
                    metadata={
                        "overall_score": evaluation["overall_score"],
                        "quality_gate_passed": evaluation["quality_gate_passed"],
                        "failure_categories": evaluation["failure_categories"],
                        "latency_ms": latency_ms,
                    },
                )
                return result
    finally:
        _safe_flush(lf)


def _summarize_cycle_runs(run_outputs):
    """Aggregate 5-evaluator metrics, pass rate, and cost-per-passing-run for a cohort."""
    score_names = (
        "scope_compliance",
        "evidence_grounding",
        "dependency_confidence_policy",
        "standards_and_constraint_adherence",
        "validation_outcome",
    )
    metric_averages = {}
    for name in score_names:
        vals = [
            float(item["evaluation"]["scores"][name]["score"])
            for item in run_outputs
            if isinstance(item["evaluation"]["scores"].get(name), dict)
            and item["evaluation"]["scores"][name].get("applicable")
            and item["evaluation"]["scores"][name].get("score") is not None
        ]
        metric_averages[name] = round(sum(vals) / len(vals), 4) if vals else None

    total = len(run_outputs)
    passed_count = sum(1 for item in run_outputs if item["evaluation"]["quality_gate_passed"])
    pass_rate = round(passed_count / total, 4) if total else 0.0

    failure_counts = {}
    total_cost = 0.0
    has_cost = False
    for item in run_outputs:
        for cat in item["evaluation"]["failure_categories"]:
            failure_counts[cat] = failure_counts.get(cat, 0) + 1
        cost = (item.get("trace_metadata") or {}).get("cost_usd")
        if isinstance(cost, (int, float)):
            total_cost += float(cost)
            has_cost = True

    cost_per_passing_run = (
        round(total_cost / passed_count, 6) if has_cost and passed_count > 0 else None
    )

    return {
        "total_runs": total,
        "quality_gate_passed_count": passed_count,
        "quality_gate_pass_rate": pass_rate,
        "metric_averages": metric_averages,
        "failure_category_counts": failure_counts,
        "total_cost_usd": round(total_cost, 6) if has_cost else None,
        "cost_per_passing_run_usd": cost_per_passing_run,
    }


def run_quality_improvement_cycle(
    baseline_payloads,
    improved_payloads,
    repo_root=None,
    repo_files=None,
    llm_judge=None,
    session_id=None,
    environment=None,
):
    """Run baseline vs. improved Stage B/C/E payloads and compute measurable quality deltas."""
    cycle_id = _clean_optional_str(session_id) or f"quality-cycle-{uuid.uuid4().hex[:8]}"

    def _run_cohort(payloads, cohort_label):
        outputs = []
        for idx, raw_payload in enumerate(payloads):
            item_payload = dict(raw_payload)
            meta = dict(item_payload.get("trace_metadata") or {})
            meta.setdefault("session_id", f"{cycle_id}-{cohort_label}")
            meta.setdefault("project_id", f"poc-item-{idx + 1}")
            item_payload["trace_metadata"] = meta
            outputs.append(
                run_payload_evaluation_workflow(
                    item_payload,
                    repo_root=repo_root,
                    repo_files=repo_files,
                    llm_judge=llm_judge,
                    environment=environment,
                )
            )
        return outputs

    baseline_outputs = _run_cohort(baseline_payloads, "baseline")
    improved_outputs = _run_cohort(improved_payloads, "improved")

    baseline_summary = _summarize_cycle_runs(baseline_outputs)
    improved_summary = _summarize_cycle_runs(improved_outputs)

    metric_deltas = {}
    for name, imp_val in improved_summary["metric_averages"].items():
        base_val = baseline_summary["metric_averages"].get(name)
        metric_deltas[name] = (
            round(imp_val - base_val, 4)
            if isinstance(imp_val, float) and isinstance(base_val, float)
            else None
        )

    return {
        "cycle_id": cycle_id,
        "baseline": {
            "summary": baseline_summary,
            "runs": baseline_outputs,
        },
        "improved": {
            "summary": improved_summary,
            "runs": improved_outputs,
        },
        "deltas": {
            "quality_gate_pass_rate": round(
                improved_summary["quality_gate_pass_rate"]
                - baseline_summary["quality_gate_pass_rate"],
                4,
            ),
            "metric_averages": metric_deltas,
        },
    }


if __name__ == "__main__":
    output = run_modernization_workflow("springboot", "2.5.0")
    print(json.dumps(output, indent=2))
