"""End-to-end AI modernization compliance workflow with Langfuse observability."""

from datetime import datetime, timezone
import json
import time
import uuid

import requests

from src.config import clean_optional_str
from src.evaluator import (
    check_recommendation,
    extract_allowed_versions,
    find_framework,
    get_governance_metadata,
    get_unknown_policy_status,
)
from src.logging_config import get_logger
from src.ollama_client import (
    MODEL_NAME,
    generate_recommendation,
    generate_recommendation_with_metrics,
)
from src.redaction import redact_for_telemetry
from src.repo_scanner import scan_repository
from src.stage_workflow import run_payload_evaluation_workflow as _run_stage_payload_workflow
from src.stage_workflow import run_quality_improvement_cycle as _run_stage_quality_cycle
from src.telemetry import (
    compute_cost_details,
    get_langfuse_client,
    get_langfuse_prompt_name,
    get_tracing_environment,
    is_tracing_enabled,
    propagate_attributes,
    publish_prompt_to_langfuse,
    record_attempt_spans,
    record_policy_scores,
    resolve_langfuse_prompt,
    safe_flush,
    safe_score_trace,
    safe_update,
    start_observation,
    trace_attributes,
)

logger = get_logger(__name__)

_DEFAULT_GENERATE_RECOMMENDATION = generate_recommendation

# Backward-compatible aliases for callers and unit test patch targets.
_get_langfuse_client = get_langfuse_client
_compute_cost_details = compute_cost_details
_redact_for_telemetry = redact_for_telemetry
_is_tracing_enabled = is_tracing_enabled
_get_tracing_environment = get_tracing_environment
_safe_update = safe_update
_safe_flush = safe_flush
_publish_prompt_to_langfuse = publish_prompt_to_langfuse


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


def _build_llm_summary_metadata(llm_metrics):
    """Extract concise scalar LLM telemetry fields for span/trace metadata."""
    meta = {}
    if not isinstance(llm_metrics, dict):
        return meta
    for src_key, dst_key in (
        ("attempts", "llm_attempts"),
        ("retries", "llm_retries"),
        ("prompt_name", "llm_prompt_name"),
        ("prompt_version", "llm_prompt_version"),
        ("ttft_ms", "llm_ttft_ms"),
    ):
        if llm_metrics.get(src_key) is not None:
            meta[dst_key] = llm_metrics[src_key]
    usage = llm_metrics.get("usage_details")
    if isinstance(usage, dict):
        meta["llm_input_tokens"] = usage.get("input")
        meta["llm_output_tokens"] = usage.get("output")
        meta["llm_total_tokens"] = usage.get("total")
    cost = llm_metrics.get("cost_details")
    if isinstance(cost, dict):
        meta["llm_total_cost_usd"] = cost.get("total")
    return meta


def _apply_common_generation_fields(update_payload, gen_input, prompt_client, llm_metrics):
    """Attach prompt, token usage, cost, and TTFT fields when available."""
    if prompt_client is not None:
        update_payload["prompt"] = prompt_client
    if not isinstance(llm_metrics, dict):
        return
    if llm_metrics.get("prompt_messages") is not None:
        update_payload["input"] = {**gen_input, "messages": llm_metrics["prompt_messages"]}
    if llm_metrics.get("prompt_version") is not None:
        update_payload["version"] = llm_metrics["prompt_version"]
    if llm_metrics.get("usage_details") is not None:
        update_payload["usage_details"] = llm_metrics["usage_details"]
        cost = llm_metrics.get("cost_details") or compute_cost_details(llm_metrics["usage_details"])
        if cost is not None:
            update_payload["cost_details"] = cost
    if llm_metrics.get("completion_start_time") is not None:
        update_payload["completion_start_time"] = llm_metrics["completion_start_time"]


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

    llm_summary_meta = _build_llm_summary_metadata(llm_metrics)
    group_meta = {
        k: v
        for k, v in (("project_name", project_name), ("session_id", session_id), ("user_id", user_id))
        if v is not None
    }
    governance_meta = get_governance_metadata()

    is_error = result["status"] == "error"
    level = "ERROR" if is_error else ("WARNING" if result["status"] != "compliant" else "DEFAULT")
    status_message = (
        result.get("error")
        if is_error
        else (result["evaluation"].get("reason") if isinstance(result.get("evaluation"), dict) else None)
    )

    with start_observation(
        lf,
        name="final-workflow-result",
        as_type="span",
        input={"framework": result["framework"], "current_version": result["current_version"]},
    ) as final_span:
        safe_update(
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

    safe_score_trace(
        root_span,
        name="workflow_error",
        value=1 if is_error else 0,
        data_type="BOOLEAN",
        comment=result.get("error") if is_error else f"Status: {result['status']}",
    )
    safe_score_trace(
        root_span,
        name="end_to_end_compliant",
        value=1 if result["status"] == "compliant" else 0,
        data_type="BOOLEAN",
        comment=status_message,
    )
    if not is_error and isinstance(result.get("evaluation"), dict):
        record_policy_scores(root_span, result["evaluation"])

    if isinstance(llm_metrics, dict) and "retries" in llm_metrics:
        safe_score_trace(
            root_span,
            name="llm_retries",
            value=llm_metrics["retries"],
            data_type="NUMERIC",
            comment=f"Attempts: {llm_metrics.get('attempts')}",
        )

    safe_update(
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


def _validate_workflow_inputs(lf, execution_id, component, current_version, raw_input):
    """Validate component and current_version inside an initialization span."""
    with start_observation(
        lf,
        name="workflow-initialization",
        as_type="span",
        input=raw_input,
    ) as init_span:
        if not isinstance(component, str) or not component.strip():
            msg = "Component name must be a non-empty string."
            safe_update(
                init_span,
                level="ERROR",
                status_message=msg,
                output={"valid": False, "error_type": "invalid_input"},
            )
            return None, None, _build_result(component, current_version, None, None, "error", "invalid_input", msg)

        if not isinstance(current_version, str) or not current_version.strip():
            msg = "Current version must be a non-empty string."
            safe_update(
                init_span,
                level="ERROR",
                status_message=msg,
                output={"valid": False, "error_type": "invalid_input"},
            )
            return None, None, _build_result(
                component.strip(), current_version, None, None, "error", "invalid_input", msg
            )

        clean_component = component.strip()
        clean_version = current_version.strip()
        safe_update(
            init_span,
            output={
                "valid": True,
                "component": clean_component,
                "current_version": clean_version,
                "workflow_execution_id": execution_id,
            },
        )
        return clean_component, clean_version, None


def _resolve_framework_policy(lf, clean_component, clean_version):
    """Resolve framework key and allowed version ranges from standards.json."""
    with start_observation(
        lf,
        name="framework-policy-resolution",
        as_type="span",
        input={"component": clean_component},
    ) as policy_span:
        try:
            framework_key, framework = find_framework(clean_component)
        except Exception as exc:
            err = f"Failed to resolve framework policy: {exc}"
            safe_update(
                policy_span,
                level="ERROR",
                status_message=err,
                output={"error_type": "evaluator_error", "error": err},
            )
            return None, None, _build_result(
                clean_component, clean_version, None, None, "error", "evaluator_error", err
            )

        if not framework:
            unknown_status = get_unknown_policy_status()
            reason = f"{clean_component} is not defined in the policy pack."
            safe_update(
                policy_span,
                level="WARNING",
                status_message=reason,
                output={"resolved": False, "status": unknown_status, "reason": reason},
            )
            return None, None, _build_result(
                clean_component,
                clean_version,
                None,
                {"status": unknown_status, "reason": reason},
                unknown_status,
            )

        allowed_versions = extract_allowed_versions(framework)
        if not allowed_versions:
            unknown_status = get_unknown_policy_status(framework)
            reason = f"No valid allowed version ranges configured for {framework_key}."
            safe_update(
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
            return None, None, _build_result(
                framework_key,
                clean_version,
                None,
                {"status": unknown_status, "framework": framework_key, "reason": reason},
                unknown_status,
            )

        safe_update(
            policy_span,
            output={
                "resolved": True,
                "framework": framework_key,
                "allowed_versions": allowed_versions,
            },
        )
        return framework_key, allowed_versions, None


def _generate_recommendation_step(
    lf,
    framework_key,
    clean_version,
    allowed_versions,
    include_policy_context=True,
    prompt_name=None,
    prompt_version=None,
    prompt_label=None,
    prompt_variant=None,
):
    """Invoke Ollama recommendation generation with prompt management and Langfuse telemetry."""
    prompt_client = resolve_langfuse_prompt(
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
        else get_langfuse_prompt_name(
            include_policy_context=include_policy_context,
            prompt_name=prompt_name,
        )
    )

    llm_start = time.perf_counter()
    gen_start_dt = datetime.now(timezone.utc)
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

    with start_observation(lf, **gen_span_kwargs) as gen_span:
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
            cost_details = compute_cost_details(usage_details)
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

            gen_update = {"output": recommendation, "metadata": gen_meta}
            _apply_common_generation_fields(gen_update, gen_input, prompt_client, llm_metrics)
            record_attempt_spans(lf, llm_metrics)
            safe_update(gen_span, **gen_update)
            return recommendation, llm_latency_ms, llm_metrics, None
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
            _apply_common_generation_fields(gen_err_update, gen_input, prompt_client, llm_metrics)
            record_attempt_spans(lf, llm_metrics)
            safe_update(gen_span, **gen_err_update)
            return (
                None,
                llm_latency_ms,
                llm_metrics,
                _build_result(framework_key, clean_version, None, None, "error", error_type, error_message),
            )


def _evaluate_recommendation_step(lf, framework_key, clean_version, recommendation):
    """Run deterministic policy evaluation and record evaluator span."""
    eval_start = time.perf_counter()
    with start_observation(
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
            safe_update(
                eval_span,
                level="ERROR",
                status_message=err,
                output={"error_type": "evaluator_error", "error": err},
                metadata={"latency_ms": eval_latency_ms},
            )
            return None, eval_latency_ms, _build_result(
                framework_key, clean_version, recommendation, None, "error", "evaluator_error", err
            )

        if not isinstance(evaluation, dict) or not isinstance(evaluation.get("status"), str):
            err = "Deterministic evaluator returned an invalid result structure."
            safe_update(
                eval_span,
                level="ERROR",
                status_message=err,
                output=evaluation,
                metadata={"latency_ms": eval_latency_ms},
            )
            return None, eval_latency_ms, _build_result(
                framework_key,
                clean_version,
                recommendation,
                evaluation if isinstance(evaluation, dict) else None,
                "error",
                "evaluator_error",
                err,
            )

        eval_level = "DEFAULT" if evaluation["status"] == "compliant" else "WARNING"
        violated_rules = evaluation.get("violatedRules")
        violated_rule_ids = (
            [v.get("ruleId") for v in violated_rules if isinstance(v, dict)]
            if isinstance(violated_rules, list)
            else []
        )
        safe_update(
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
        return evaluation, eval_latency_ms, None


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
    clean_component, clean_version, input_err = _validate_workflow_inputs(
        lf, execution_id, component, current_version, raw_input
    )
    if input_err is not None:
        return input_err, None, None, None

    framework_key, allowed_versions, policy_err = _resolve_framework_policy(
        lf, clean_component, clean_version
    )
    if policy_err is not None:
        return policy_err, None, None, None

    recommendation, llm_latency_ms, llm_metrics, gen_err = _generate_recommendation_step(
        lf,
        framework_key,
        clean_version,
        allowed_versions,
        include_policy_context=include_policy_context,
        prompt_name=prompt_name,
        prompt_version=prompt_version,
        prompt_label=prompt_label,
        prompt_variant=prompt_variant,
    )
    if gen_err is not None:
        return gen_err, llm_latency_ms, None, llm_metrics

    evaluation, eval_latency_ms, eval_err = _evaluate_recommendation_step(
        lf, framework_key, clean_version, recommendation
    )
    if eval_err is not None:
        return eval_err, llm_latency_ms, eval_latency_ms, llm_metrics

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

    clean_project = clean_optional_str(project_name)
    effective_session_id = clean_optional_str(session_id) or clean_project
    clean_user = clean_optional_str(user_id)
    effective_env = get_tracing_environment(environment)
    governance_meta = get_governance_metadata()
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
        with start_observation(
            lf,
            name="modernization-workflow",
            as_type="span",
            input=raw_input,
            metadata={
                "workflow_execution_id": execution_id,
                "model": MODEL_NAME,
                "evaluation_mode": evaluation_mode,
                **governance_meta,
                **({"project_name": clean_project} if clean_project is not None else {}),
                **({"session_id": effective_session_id} if effective_session_id is not None else {}),
                **({"user_id": clean_user} if clean_user is not None else {}),
            },
        ) as root_span:
            with trace_attributes(lf, propagate_fn=propagate_attributes, **trace_attr_kwargs):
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
                    logger.exception(
                        "Workflow execution step failed",
                        extra={"workflow_execution_id": execution_id, "component": str(component)},
                    )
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
        logger.exception(
            "Top-level workflow failure",
            extra={"workflow_execution_id": execution_id, "component": str(component)},
        )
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
        safe_flush(lf)


def summarize_project_results(results):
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


_summarize_project_results = summarize_project_results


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
    effective_session_id = clean_optional_str(session_id) or f"{project_name}-{uuid.uuid4().hex[:8]}"
    clean_user = clean_optional_str(user_id)
    effective_env = get_tracing_environment(environment)
    governance_meta = get_governance_metadata()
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

    summary, project_status = summarize_project_results(results)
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
        with start_observation(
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
            with trace_attributes(lf, propagate_fn=propagate_attributes, **summary_trace_attrs):
                level = "ERROR" if project_status == "error" else (
                    "WARNING" if project_status != "compliant" else "DEFAULT"
                )
                safe_update(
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
                safe_score_trace(
                    summary_span,
                    name="workflow_error",
                    value=1 if project_status == "error" else 0,
                    data_type="BOOLEAN",
                    comment=f"Project status: {project_status}",
                )
                safe_score_trace(
                    summary_span,
                    name="end_to_end_compliant",
                    value=1 if project_status == "compliant" else 0,
                    data_type="BOOLEAN",
                    comment=f"{summary['compliant']}/{summary['total']} compliant",
                )
                safe_score_trace(
                    summary_span,
                    name="project_compliance_rate",
                    value=compliance_rate,
                    data_type="NUMERIC",
                    comment=f"{summary['compliant']}/{summary['total']} compliant",
                )
                if project_status in {"compliant", "non_compliant"}:
                    safe_score_trace(
                        summary_span,
                        name="project_approved",
                        value=1 if project_status == "compliant" else 0,
                        data_type="BOOLEAN",
                        comment=f"Project status: {project_status}",
                    )
    finally:
        safe_flush(lf)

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
            "project_name": clean_optional_str(project_name),
            "session_id": clean_optional_str(session_id),
            "status": "error",
            "error_type": "repo_scan_error",
            "error": str(exc),
            "summary": {"total": 0, "compliant": 0, "non_compliant": 0, "warning": 0, "needs_review": 0, "error": 1},
            "results": [],
        }

    effective_name = clean_optional_str(project_name) or scan_result["project_name"]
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


def run_payload_evaluation_workflow(
    payload,
    repo_root=None,
    repo_files=None,
    llm_judge=None,
    environment=None,
):
    """Delegate Stage B/C/E payload evaluation while preserving workflow patch hooks."""
    return _run_stage_payload_workflow(
        payload,
        repo_root=repo_root,
        repo_files=repo_files,
        llm_judge=llm_judge,
        environment=environment,
        client_factory=_get_langfuse_client,
        propagate_fn=propagate_attributes,
    )


def run_quality_improvement_cycle(
    baseline_payloads,
    improved_payloads,
    repo_root=None,
    repo_files=None,
    llm_judge=None,
    session_id=None,
    environment=None,
):
    """Delegate Stage B/C/E quality improvement cycle while preserving patch hooks."""
    return _run_stage_quality_cycle(
        baseline_payloads,
        improved_payloads,
        repo_root=repo_root,
        repo_files=repo_files,
        llm_judge=llm_judge,
        session_id=session_id,
        environment=environment,
        client_factory=_get_langfuse_client,
        propagate_fn=propagate_attributes,
    )


if __name__ == "__main__":
    output = run_modernization_workflow("springboot", "2.5.0")
    print(json.dumps(output, indent=2))
