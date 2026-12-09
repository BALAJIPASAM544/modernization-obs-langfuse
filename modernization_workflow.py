"""End-to-end AI modernization compliance workflow with Langfuse observability."""

from contextlib import contextmanager
import json
import os
import time
import uuid

import requests
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from evaluator import check_recommendation, find_framework
from ollama_client import MODEL_NAME, generate_recommendation

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional if env vars are already exported
    load_dotenv = None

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


def _get_langfuse_client():
    """Load environment variables and return a Langfuse client when tracing is active."""
    if load_dotenv is not None:
        load_dotenv()

    if get_client is None or not _is_tracing_enabled():
        return None

    try:
        return get_client()
    except Exception:
        return None


@contextmanager
def _start_observation(lf, **kwargs):
    """Open a Langfuse observation or yield a no-op span when tracing is inactive."""
    if lf is None:
        yield _NoOpObservation()
        return

    with lf.start_as_current_observation(**kwargs) as span:
        yield span


@contextmanager
def _trace_attributes(lf, **kwargs):
    """Attach trace-level attributes when Langfuse is active."""
    if lf is None or propagate_attributes is None:
        yield
        return

    with propagate_attributes(**kwargs):
        yield


def _safe_update(span, **kwargs):
    """Update a Langfuse observation without letting telemetry failures break the workflow."""
    try:
        span.update(**kwargs)
    except Exception:
        pass


def _safe_score_trace(span, **kwargs):
    """Record a Langfuse trace score without overriding or failing workflow execution."""
    try:
        span.score_trace(**kwargs)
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
    if not isinstance(raw_allowed, list):
        return []

    return [entry.strip() for entry in raw_allowed if _is_valid_version_entry(entry)]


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
    if isinstance(cause, requests.Timeout):
        return "model_timeout", f"Ollama request timed out: {exc}"
    if isinstance(cause, requests.ConnectionError):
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


def _finalize_result(root_span, lf, result, total_start, llm_latency_ms=None, eval_latency_ms=None):
    """Record the final-workflow-result span, update the root trace, and return result."""
    total_latency_ms = round((time.perf_counter() - total_start) * 1000, 2)
    latency_metadata = {"total_latency_ms": total_latency_ms}
    if llm_latency_ms is not None:
        latency_metadata["llm_latency_ms"] = llm_latency_ms
    if eval_latency_ms is not None:
        latency_metadata["evaluation_latency_ms"] = eval_latency_ms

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
            metadata={**latency_metadata, "status": result["status"]},
        )

    if is_error:
        _safe_score_trace(
            root_span,
            name="workflow_error",
            value=1,
            data_type="BOOLEAN",
            comment=result.get("error"),
        )
    elif isinstance(result.get("evaluation"), dict):
        _record_policy_scores(root_span, result["evaluation"])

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
        },
    )
    return result


def run_modernization_workflow(component, current_version):
    """Run the end-to-end modernization recommendation and policy evaluation workflow."""
    execution_id = uuid.uuid4().hex
    total_start = time.perf_counter()
    lf = _get_langfuse_client()

    raw_input = {"component": component, "current_version": current_version}

    try:
        with _start_observation(
            lf,
            name="modernization-workflow",
            as_type="span",
            input=raw_input,
            metadata={
                "workflow_execution_id": execution_id,
                "model": MODEL_NAME,
            },
        ) as root_span:
            with _trace_attributes(
                lf,
                trace_name="modernization-workflow",
                tags=["modernization-compliance", "ollama"],
                metadata={
                    "workflow_execution_id": execution_id,
                    "framework_input": str(component),
                    "current_version": str(current_version),
                    "model": MODEL_NAME,
                },
            ):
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
                        result = _build_result(
                            framework=component,
                            current_version=current_version,
                            recommendation=None,
                            evaluation=None,
                            status="error",
                            error_type="invalid_input",
                            error="Component name must be a non-empty string.",
                        )
                        return _finalize_result(root_span, lf, result, total_start)

                    if not isinstance(current_version, str) or not current_version.strip():
                        _safe_update(
                            init_span,
                            level="ERROR",
                            status_message="Current version must be a non-empty string.",
                            output={"valid": False, "error_type": "invalid_input"},
                        )
                        result = _build_result(
                            framework=component.strip(),
                            current_version=current_version,
                            recommendation=None,
                            evaluation=None,
                            status="error",
                            error_type="invalid_input",
                            error="Current version must be a non-empty string.",
                        )
                        return _finalize_result(root_span, lf, result, total_start)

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
                        result = _build_result(
                            framework=clean_component,
                            current_version=clean_version,
                            recommendation=None,
                            evaluation=None,
                            status="error",
                            error_type="evaluator_error",
                            error=err,
                        )
                        return _finalize_result(root_span, lf, result, total_start)

                    if not framework:
                        reason = f"{clean_component} is not defined in the policy pack."
                        _safe_update(
                            policy_span,
                            level="WARNING",
                            status_message=reason,
                            output={"resolved": False, "status": "needs_review", "reason": reason},
                        )
                        result = _build_result(
                            framework=clean_component,
                            current_version=clean_version,
                            recommendation=None,
                            evaluation={"status": "needs_review", "reason": reason},
                            status="needs_review",
                        )
                        return _finalize_result(root_span, lf, result, total_start)

                    allowed_versions = _extract_allowed_versions(framework)
                    if not allowed_versions:
                        reason = f"No valid allowed version ranges configured for {framework_key}."
                        _safe_update(
                            policy_span,
                            level="WARNING",
                            status_message=reason,
                            output={
                                "resolved": True,
                                "framework": framework_key,
                                "allowed_versions": [],
                                "status": "needs_review",
                                "reason": reason,
                            },
                        )
                        result = _build_result(
                            framework=framework_key,
                            current_version=clean_version,
                            recommendation=None,
                            evaluation={
                                "status": "needs_review",
                                "framework": framework_key,
                                "reason": reason,
                            },
                            status="needs_review",
                        )
                        return _finalize_result(root_span, lf, result, total_start)

                    _safe_update(
                        policy_span,
                        output={
                            "resolved": True,
                            "framework": framework_key,
                            "allowed_versions": allowed_versions,
                        },
                    )

                # Step 6: LLM recommendation generation (Ollama)
                llm_start = time.perf_counter()
                llm_latency_ms = None
                with _start_observation(
                    lf,
                    name="ollama-recommendation",
                    as_type="generation",
                    model=MODEL_NAME,
                    model_parameters={"temperature": 0},
                    input={
                        "component": framework_key,
                        "current_version": clean_version,
                        "allowed_versions": allowed_versions,
                    },
                ) as gen_span:
                    try:
                        recommendation = generate_recommendation(
                            component=framework_key,
                            current_version=clean_version,
                            allowed_versions=allowed_versions,
                        )
                        llm_latency_ms = round((time.perf_counter() - llm_start) * 1000, 2)
                        _safe_update(
                            gen_span,
                            output=recommendation,
                            metadata={
                                "latency_ms": llm_latency_ms,
                                "initial_recommended": recommendation.get("initial_recommended"),
                                "matches_standards": recommendation.get("matches_standards"),
                            },
                        )
                    except Exception as exc:
                        llm_latency_ms = round((time.perf_counter() - llm_start) * 1000, 2)
                        error_type, error_message = _classify_generation_error(exc)
                        _safe_update(
                            gen_span,
                            level="ERROR",
                            status_message=error_message,
                            output={"error_type": error_type, "error": error_message},
                            metadata={"latency_ms": llm_latency_ms, "error_type": error_type},
                        )
                        result = _build_result(
                            framework=framework_key,
                            current_version=clean_version,
                            recommendation=None,
                            evaluation=None,
                            status="error",
                            error_type=error_type,
                            error=error_message,
                        )
                        return _finalize_result(
                            root_span, lf, result, total_start, llm_latency_ms=llm_latency_ms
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
                        result = _build_result(
                            framework=framework_key,
                            current_version=clean_version,
                            recommendation=recommendation,
                            evaluation=None,
                            status="error",
                            error_type="evaluator_error",
                            error=err,
                        )
                        return _finalize_result(
                            root_span,
                            lf,
                            result,
                            total_start,
                            llm_latency_ms=llm_latency_ms,
                            eval_latency_ms=eval_latency_ms,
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
                        result = _build_result(
                            framework=framework_key,
                            current_version=clean_version,
                            recommendation=recommendation,
                            evaluation=evaluation if isinstance(evaluation, dict) else None,
                            status="error",
                            error_type="evaluator_error",
                            error=err,
                        )
                        return _finalize_result(
                            root_span,
                            lf,
                            result,
                            total_start,
                            llm_latency_ms=llm_latency_ms,
                            eval_latency_ms=eval_latency_ms,
                        )

                    eval_level = "DEFAULT" if evaluation["status"] == "compliant" else "WARNING"
                    _safe_update(
                        eval_span,
                        output=evaluation,
                        level=eval_level,
                        status_message=evaluation.get("reason"),
                        metadata={
                            "latency_ms": eval_latency_ms,
                            "status": evaluation["status"],
                            "checked_rules": evaluation.get("checkedRules", []),
                            "violated_rule_ids": [
                                v.get("ruleId") for v in evaluation.get("violatedRules", [])
                            ],
                        },
                    )

                # Step 8 & 10: Final status strictly matches evaluator["status"]
                result = _build_result(
                    framework=framework_key,
                    current_version=clean_version,
                    recommendation=recommendation,
                    evaluation=evaluation,
                    status=evaluation["status"],
                )
                return _finalize_result(
                    root_span,
                    lf,
                    result,
                    total_start,
                    llm_latency_ms=llm_latency_ms,
                    eval_latency_ms=eval_latency_ms,
                )
    finally:
        _safe_flush(lf)


if __name__ == "__main__":
    output = run_modernization_workflow("springboot", "2.5.0")
    print(json.dumps(output, indent=2))
