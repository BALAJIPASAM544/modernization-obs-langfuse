"""Stage B/C/E payload evaluation and quality improvement cycle workflows."""

import time
import uuid

from src.config import clean_optional_str
from src.evaluator import get_governance_metadata
from src.ollama_client import MODEL_NAME
from src.stage_evaluators import evaluate_modernization_payload
from src.telemetry import (
    get_langfuse_client,
    get_tracing_environment,
    record_stage_evaluator_scores,
    safe_flush,
    safe_update,
    start_observation,
    trace_attributes,
)


def summarize_cycle_runs(run_outputs):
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


def run_payload_evaluation_workflow(
    payload,
    repo_root=None,
    repo_files=None,
    llm_judge=None,
    environment=None,
    client_factory=None,
    propagate_fn=None,
):
    """Trace a combined Stage B/C/E modernization payload and score all 5 evaluators in Langfuse."""
    if not isinstance(payload, dict):
        raise ValueError("Modernization payload must be a JSON object.")

    total_start = time.perf_counter()
    lf = (client_factory or get_langfuse_client)()
    trace_meta_in = payload.get("trace_metadata") or {}
    project_id = clean_optional_str(trace_meta_in.get("project_id")) or "unnamed-project"
    session_id = clean_optional_str(trace_meta_in.get("session_id")) or f"{project_id}-{uuid.uuid4().hex[:8]}"
    user_id = clean_optional_str(trace_meta_in.get("user_id"))
    stage = clean_optional_str(trace_meta_in.get("stage")) or "STAGE_C_TRANSFORMATION"
    agent_name = clean_optional_str(trace_meta_in.get("agent_name")) or "modernization_agent"
    model_name = clean_optional_str(trace_meta_in.get("model")) or MODEL_NAME
    effective_env = get_tracing_environment(environment)
    governance_meta = get_governance_metadata()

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
        with start_observation(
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
            with trace_attributes(lf, propagate_fn=propagate_fn, **trace_attr_kwargs):
                with start_observation(
                    lf,
                    name="standards-and-scope-context",
                    as_type="span",
                    input=payload.get("standards_context") or {},
                ) as ctx_span:
                    safe_update(
                        ctx_span,
                        output=payload.get("standards_context") or {},
                    )

                with start_observation(
                    lf,
                    name="ai-recommendation-snapshot",
                    as_type="span",
                    input={"agent_name": agent_name, "stage": stage, "model": model_name},
                ) as rec_span:
                    safe_update(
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
                with start_observation(
                    lf,
                    name="stage-e-validation",
                    as_type="span",
                    input=exec_val.get("decision") or {},
                ) as val_span:
                    val_passed = val_res.get("passed") if isinstance(val_res, dict) else None
                    safe_update(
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

                with start_observation(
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
                    safe_update(
                        eval_span,
                        output=evaluation,
                        level=eval_level,
                        metadata={
                            "overall_score": evaluation["overall_score"],
                            "quality_gate_passed": evaluation["quality_gate_passed"],
                            "failure_categories": evaluation["failure_categories"],
                        },
                    )

                record_stage_evaluator_scores(root_span, evaluation)
                latency_ms = round((time.perf_counter() - total_start) * 1000, 2)
                result = {
                    "trace_metadata": {**trace_meta_in, "project_id": project_id, "session_id": session_id},
                    "evaluation": evaluation,
                    "status": evaluation["status"],
                    "latency_ms": latency_ms,
                }
                safe_update(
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
        safe_flush(lf)


def run_quality_improvement_cycle(
    baseline_payloads,
    improved_payloads,
    repo_root=None,
    repo_files=None,
    llm_judge=None,
    session_id=None,
    environment=None,
    client_factory=None,
    propagate_fn=None,
):
    """Run baseline vs. improved Stage B/C/E payloads and compute measurable quality deltas."""
    cycle_id = clean_optional_str(session_id) or f"quality-cycle-{uuid.uuid4().hex[:8]}"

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
                    client_factory=client_factory,
                    propagate_fn=propagate_fn,
                )
            )
        return outputs

    baseline_outputs = _run_cohort(baseline_payloads, "baseline")
    improved_outputs = _run_cohort(improved_payloads, "improved")

    baseline_summary = summarize_cycle_runs(baseline_outputs)
    improved_summary = summarize_cycle_runs(improved_outputs)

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
