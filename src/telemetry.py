"""Langfuse observability, prompt management, cost tracking, and safe telemetry wrappers."""

from contextlib import contextmanager
import os

from src.config import clean_optional_str, get_settings, load_env
from src.logging_config import get_logger
from src.ollama_client import MODEL_NAME, build_langfuse_chat_prompt_payload
from src.redaction import redact_kwargs

logger = get_logger(__name__)

DEFAULT_GUIDED_PROMPT_NAME = "modernization-recommendation"
DEFAULT_BASELINE_PROMPT_NAME = "modernization-baseline"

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


def is_tracing_enabled():
    """Return True when Langfuse tracing is enabled and credentials are configured."""
    return get_settings(load_dotenv_file=False).langfuse_tracing_enabled


def get_tracing_environment(environment=None):
    """Return the Langfuse tracing environment label from arg or environment variables."""
    cleaned = clean_optional_str(environment)
    if cleaned:
        return cleaned
    return get_settings(load_dotenv_file=False).langfuse_environment


def get_langfuse_prompt_name(include_policy_context=True, prompt_name=None):
    """Return the configured Langfuse prompt name for guided or baseline runs."""
    cleaned = clean_optional_str(prompt_name)
    if cleaned:
        return cleaned
    if include_policy_context:
        return clean_optional_str(os.getenv("LANGFUSE_PROMPT_NAME")) or DEFAULT_GUIDED_PROMPT_NAME
    return clean_optional_str(os.getenv("LANGFUSE_BASELINE_PROMPT_NAME")) or DEFAULT_BASELINE_PROMPT_NAME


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


def compute_cost_details(usage_details):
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


def get_langfuse_client():
    """Load environment variables once and return a Langfuse client when tracing is active."""
    load_env()
    if get_client is None or not is_tracing_enabled():
        return None
    try:
        return get_client()
    except Exception as exc:
        logger.warning(
            "Failed to initialize Langfuse client; continuing without tracing",
            extra={"error": str(exc)},
        )
        return None


def publish_prompt_to_langfuse(
    include_policy_context=True,
    prompt_name=None,
    labels=None,
    commit_message=None,
    prompt_variant=None,
    client=None,
):
    """Publish local prompt template files to Langfuse Prompt Management as a chat prompt."""
    lf = client if client is not None else get_langfuse_client()
    if lf is None:
        raise RuntimeError(
            "Langfuse tracing is disabled or credentials are missing; cannot publish prompt."
        )

    target_name = get_langfuse_prompt_name(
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


def resolve_langfuse_prompt(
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

    target_name = get_langfuse_prompt_name(
        include_policy_context=include_policy_context,
        prompt_name=prompt_name,
    )
    effective_label = clean_optional_str(prompt_label) or clean_optional_str(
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
            logger.warning(
                "Langfuse returned fallback prompt; using local template",
                extra={"prompt_name": target_name},
            )
            return None
        return prompt_client
    except Exception as exc:
        if prompt_version is not None or (effective_label and effective_label != "production"):
            logger.warning(
                "Failed to fetch Langfuse prompt; falling back to local template",
                extra={"prompt_name": target_name, "error": str(exc)},
            )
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
        except Exception as bootstrap_exc:
            logger.warning(
                "Failed to fetch or bootstrap Langfuse prompt; using local template",
                extra={"prompt_name": target_name, "error": str(bootstrap_exc)},
            )
            return None


@contextmanager
def safe_telemetry_context(cm_factory, fallback=None):
    """Enter and exit a telemetry context manager without breaking workflow execution."""
    cm = None
    resource = fallback
    try:
        cm = cm_factory()
        resource = cm.__enter__()
    except Exception as exc:
        logger.warning("Telemetry context enter failed; using fallback", extra={"error": str(exc)})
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
        except Exception as exc:
            logger.warning("Telemetry context exit failed", extra={"error": str(exc)})


@contextmanager
def start_observation(lf, **kwargs):
    """Open a Langfuse observation or yield a no-op span when tracing is inactive."""
    if lf is None:
        yield _NoOpObservation()
        return

    sanitized_kwargs = redact_kwargs(kwargs, ("input", "output", "metadata", "status_message"))
    with safe_telemetry_context(
        lambda: lf.start_as_current_observation(**sanitized_kwargs),
        fallback=_NoOpObservation(),
    ) as span:
        yield span


@contextmanager
def trace_attributes(lf, propagate_fn=None, **kwargs):
    """Attach trace-level attributes when Langfuse is active."""
    effective_propagate = propagate_fn if propagate_fn is not None else propagate_attributes
    if lf is None or effective_propagate is None:
        yield
        return

    sanitized_kwargs = redact_kwargs(kwargs, ("metadata", "user_id", "session_id"))
    with safe_telemetry_context(lambda: effective_propagate(**sanitized_kwargs)):
        yield


def safe_update(span, **kwargs):
    """Update a Langfuse observation without letting telemetry failures break the workflow."""
    try:
        sanitized_kwargs = redact_kwargs(kwargs, ("input", "output", "metadata", "status_message"))
        span.update(**sanitized_kwargs)
    except Exception as exc:
        logger.warning("Langfuse span update failed", extra={"error": str(exc)})


def safe_score_trace(span, **kwargs):
    """Record a Langfuse trace score without overriding or failing workflow execution."""
    try:
        sanitized_kwargs = redact_kwargs(kwargs, ("comment", "metadata"))
        span.score_trace(**sanitized_kwargs)
    except Exception as exc:
        logger.warning(
            "Langfuse trace scoring failed",
            extra={"score_name": kwargs.get("name"), "error": str(exc)},
        )


def safe_flush(lf):
    """Flush buffered Langfuse telemetry safely."""
    if lf is None:
        return
    try:
        lf.flush()
    except Exception as exc:
        logger.warning("Langfuse telemetry flush failed", extra={"error": str(exc)})


def record_attempt_spans(lf, llm_metrics):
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

        with start_observation(lf, **span_kwargs) as attempt_span:
            output_payload = (
                item.get("output")
                if success
                else {"raw_content": item.get("raw_content"), "error": item.get("error")}
            )
            safe_update(
                attempt_span,
                output=output_payload,
                level=level,
                status_message=item.get("error"),
            )


def record_policy_scores(root_span, evaluation):
    """Emit Langfuse scores matching the deterministic evaluator's decision."""
    status = evaluation["status"]
    reason = evaluation.get("reason")

    safe_score_trace(
        root_span,
        name="compliance_status",
        value=status,
        data_type="CATEGORICAL",
        comment=reason,
    )

    if status in {"compliant", "non_compliant"}:
        safe_score_trace(
            root_span,
            name="compliance_approved",
            value=1 if status == "compliant" else 0,
            data_type="BOOLEAN",
            comment=reason,
        )

    initial_eval = evaluation.get("initialEvaluation")
    if isinstance(initial_eval, dict) and initial_eval.get("status") in {"compliant", "non_compliant"}:
        safe_score_trace(
            root_span,
            name="initial_llm_compliance",
            value=1 if initial_eval["status"] == "compliant" else 0,
            data_type="BOOLEAN",
            comment=initial_eval.get("reason"),
        )


def record_stage_evaluator_scores(root_span, evaluation):
    """Emit Langfuse trace scores for each applicable Stage B/C/E custom evaluator."""
    scores = evaluation.get("scores") or {}
    for metric_name, check in scores.items():
        if not isinstance(check, dict) or not check.get("applicable"):
            continue
        score_value = check.get("score")
        if score_value is None:
            continue
        safe_score_trace(
            root_span,
            name=metric_name,
            value=score_value,
            data_type=check.get("data_type", "NUMERIC"),
            comment=check.get("comment"),
        )

    safe_score_trace(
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
    safe_score_trace(
        root_span,
        name="overall_quality_score",
        value=evaluation.get("overall_score", 0.0),
        data_type="NUMERIC",
        comment=f"Status: {evaluation.get('status')}",
    )
