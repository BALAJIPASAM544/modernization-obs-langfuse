"""Controlled paired A/B prompt experiment runner with Langfuse observability.

Compares Baseline (production prompt) vs. Candidate (improved prompt variant) while
holding constant the Ollama model, model parameters, deterministic evaluator,
standards policy snapshot, dataset, and retry policy.
"""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

from src.evaluator import EVALUATOR_VERSION, STANDARDS
from src.logging_config import configure_logging
from src.modernization_workflow import _redact_for_telemetry, run_modernization_workflow
from src.ollama_client import MODEL_NAME

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "experiment_cases.json"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"

LLM_ERROR_TYPES = {
    "model_timeout",
    "ollama_unavailable",
    "invalid_model_json",
    "missing_required_fields",
    "invalid_model_response",
    "ollama_error",
}


def load_experiment_dataset(dataset_path=None):
    """Load and validate the paired experiment dataset JSON."""
    path = Path(dataset_path) if dataset_path else DEFAULT_DATASET_PATH
    with path.open(encoding="utf-8") as handle:
        cases = json.load(handle)

    if not isinstance(cases, list) or not cases:
        raise ValueError(f"Experiment dataset at {path} must be a non-empty JSON list.")

    normalized = []
    for idx, item in enumerate(cases):
        if not isinstance(item, dict):
            raise ValueError(f"Dataset entry #{idx + 1} must be a JSON object.")
        case_id = str(item.get("id") or f"case-{idx + 1:02d}").strip()
        component = item.get("component")
        current_version = item.get("current_version")
        if not component or not current_version:
            raise ValueError(f"Dataset case '{case_id}' must define 'component' and 'current_version'.")
        normalized.append({
            "id": case_id,
            "component": str(component),
            "current_version": str(current_version),
            "source": item.get("source"),
            "probes": item.get("probes"),
        })
    return normalized, str(path)


def _policy_metadata():
    """Return accurate policy pack status and advisory flags from standards.json."""
    policy_pack = STANDARDS.get("policyPack", {})
    enforcement = STANDARDS.get("enforcement", {})
    advisory_only = bool(
        enforcement.get("automatedChecksAreAdvisoryUntilApproved", False)
        or policy_pack.get("approvalRequiredBeforeEnforcement", False)
        or policy_pack.get("status") != "approved"
    )
    return {
        "policy_pack_id": policy_pack.get("id"),
        "policy_pack_status": policy_pack.get("status", "unknown"),
        "policy_schema_version": STANDARDS.get("schemaVersion"),
        "advisory_only": advisory_only,
        "evaluator_version": EVALUATOR_VERSION,
    }


def _extract_case_record(case, variant_role, prompt_variant, workflow_out):
    """Extract normalized per-case metrics without dropping errors from denominators."""
    telemetry = workflow_out.get("telemetry") or {}
    rec = workflow_out.get("recommendation")
    eval_data = workflow_out.get("evaluation") or {}
    error_type = workflow_out.get("error_type")
    attempts = telemetry.get("llm_attempts")
    retries = telemetry.get("llm_retries")

    llm_invoked = bool(
        (isinstance(attempts, int) and attempts > 0)
        or rec is not None
        or (error_type in LLM_ERROR_TYPES)
    )
    valid_structured_output = (
        bool(isinstance(rec, dict) and error_type is None)
        if llm_invoked
        else None
    )

    usage = telemetry.get("usage_details") if isinstance(telemetry.get("usage_details"), dict) else {}
    cost = telemetry.get("cost_details") if isinstance(telemetry.get("cost_details"), dict) else {}

    violated_rules = eval_data.get("violatedRules") if isinstance(eval_data, dict) else None
    violated_ids = [
        v.get("ruleId")
        for v in (violated_rules or [])
        if isinstance(v, dict) and v.get("ruleId")
    ]

    return {
        "case_id": case["id"],
        "component": case["component"],
        "current_version": case["current_version"],
        "variant_role": variant_role,
        "prompt_variant": prompt_variant,
        "prompt_version": telemetry.get("llm_prompt_version"),
        "prompt_source": telemetry.get("prompt_source"),
        "status": workflow_out.get("status"),
        "llm_invoked": llm_invoked,
        "valid_structured_output": valid_structured_output,
        "recommended": rec.get("recommended") if isinstance(rec, dict) else None,
        "initial_recommended": rec.get("initial_recommended") if isinstance(rec, dict) else None,
        "matches_standards": rec.get("matches_standards") if isinstance(rec, dict) else None,
        "violated_rules": violated_ids,
        "evaluation_reason": _redact_for_telemetry(eval_data.get("reason")) if isinstance(eval_data, dict) else None,
        "attempts": attempts if isinstance(attempts, int) else (1 if llm_invoked else 0),
        "retries": retries if isinstance(retries, int) else 0,
        "error_type": error_type,
        "error": _redact_for_telemetry(workflow_out.get("error")),
        "total_latency_ms": telemetry.get("total_latency_ms"),
        "llm_latency_ms": telemetry.get("llm_latency_ms"),
        "ttft_ms": telemetry.get("llm_ttft_ms"),
        "input_tokens": usage.get("input"),
        "output_tokens": usage.get("output"),
        "total_tokens": usage.get("total"),
        "total_cost_usd": cost.get("total"),
    }


def _safe_rate(numerator, denominator):
    """Compute a 4-decimal rate without hiding zero denominators."""
    return round(numerator / denominator, 4) if denominator > 0 else 0.0


def _compute_variant_metrics(records):
    """Compute explicit denominator-aware metrics across all cases (including errors)."""
    total = len(records)
    statuses = [r["status"] for r in records]
    status_counts = {
        "compliant": statuses.count("compliant"),
        "non_compliant": statuses.count("non_compliant"),
        "needs_review": statuses.count("needs_review"),
        "warning": statuses.count("warning"),
        "error": statuses.count("error"),
    }
    decisive_total = status_counts["compliant"] + status_counts["non_compliant"]

    llm_records = [r for r in records if r["llm_invoked"]]
    llm_invoked_count = len(llm_records)
    valid_output_count = sum(1 for r in llm_records if r["valid_structured_output"] is True)

    total_retries = sum(r["retries"] for r in llm_records)
    total_latencies = [
        float(r["total_latency_ms"])
        for r in records
        if isinstance(r.get("total_latency_ms"), (int, float))
    ]
    llm_latencies = [
        float(r["llm_latency_ms"])
        for r in llm_records
        if isinstance(r.get("llm_latency_ms"), (int, float))
    ]

    input_tokens = [r["input_tokens"] for r in records if isinstance(r.get("input_tokens"), int)]
    output_tokens = [r["output_tokens"] for r in records if isinstance(r.get("output_tokens"), int)]
    total_tokens = [r["total_tokens"] for r in records if isinstance(r.get("total_tokens"), int)]
    costs = [float(r["total_cost_usd"]) for r in records if isinstance(r.get("total_cost_usd"), (int, float))]

    error_breakdown = {}
    for r in records:
        if r.get("error_type"):
            et = r["error_type"]
            error_breakdown[et] = error_breakdown.get(et, 0) + 1

    return {
        "denominators": {
            "total_cases": total,
            "llm_invoked_cases": llm_invoked_count,
            "decisive_cases": decisive_total,
        },
        "status_counts": status_counts,
        "compliant_rate": _safe_rate(status_counts["compliant"], total),
        "decisive_compliance_rate": _safe_rate(status_counts["compliant"], decisive_total),
        "non_compliance_rate": _safe_rate(status_counts["non_compliant"], total),
        "needs_review_rate": _safe_rate(
            status_counts["needs_review"] + status_counts["warning"], total
        ),
        "error_rate": _safe_rate(status_counts["error"], total),
        "valid_structured_output_count": valid_output_count,
        "valid_structured_output_rate_llm": _safe_rate(valid_output_count, llm_invoked_count),
        "valid_structured_output_rate_total": _safe_rate(valid_output_count, total),
        "total_retries": total_retries,
        "avg_retries_per_llm_call": _safe_rate(total_retries, llm_invoked_count),
        "error_breakdown": error_breakdown,
        "avg_total_latency_ms": (
            round(sum(total_latencies) / len(total_latencies), 2) if total_latencies else None
        ),
        "avg_llm_latency_ms": (
            round(sum(llm_latencies) / len(llm_latencies), 2) if llm_latencies else None
        ),
        "token_usage": {
            "cases_with_usage": len(total_tokens),
            "total_input_tokens": sum(input_tokens) if input_tokens else None,
            "total_output_tokens": sum(output_tokens) if output_tokens else None,
            "total_tokens": sum(total_tokens) if total_tokens else None,
        },
        "total_cost_usd": round(sum(costs), 8) if costs else None,
    }


def _classify_paired_outcome(base_rec, cand_rec):
    """Classify a paired case honestly into improved, regressed, or unchanged."""
    rank = {"error": 0, "non_compliant": 1, "needs_review": 2, "warning": 2, "compliant": 3}
    b_rank = rank.get(base_rec["status"], 1)
    c_rank = rank.get(cand_rec["status"], 1)

    if c_rank > b_rank:
        return "improved"
    if c_rank < b_rank:
        return "regressed"

    # Same compliance tier: check structured validity and retry overhead.
    b_valid = bool(base_rec.get("valid_structured_output"))
    c_valid = bool(cand_rec.get("valid_structured_output"))
    if c_valid and not b_valid:
        return "improved"
    if b_valid and not c_valid:
        return "regressed"

    if cand_rec["retries"] < base_rec["retries"]:
        return "improved"
    if cand_rec["retries"] > base_rec["retries"]:
        return "regressed"

    return "unchanged"


def _compare_variants(baseline_records, candidate_records, baseline_metrics, candidate_metrics):
    """Build side-by-side paired case comparisons and metric deltas."""
    paired_cases = []
    improvements = []
    regressions = []
    unchanged = []

    for base_rec, cand_rec in zip(baseline_records, candidate_records):
        outcome_change = _classify_paired_outcome(base_rec, cand_rec)
        pair = {
            "case_id": base_rec["case_id"],
            "component": base_rec["component"],
            "current_version": base_rec["current_version"],
            "outcome_change": outcome_change,
            "baseline": base_rec,
            "candidate": cand_rec,
        }
        paired_cases.append(pair)
        if outcome_change == "improved":
            improvements.append(pair)
        elif outcome_change == "regressed":
            regressions.append(pair)
        else:
            unchanged.append(pair)

    def _delta(key):
        return round(candidate_metrics[key] - baseline_metrics[key], 4)

    latency_delta = None
    if (
        isinstance(baseline_metrics.get("avg_llm_latency_ms"), (int, float))
        and isinstance(candidate_metrics.get("avg_llm_latency_ms"), (int, float))
    ):
        latency_delta = round(
            candidate_metrics["avg_llm_latency_ms"] - baseline_metrics["avg_llm_latency_ms"], 2
        )

    return {
        "deltas": {
            "compliant_rate": _delta("compliant_rate"),
            "decisive_compliance_rate": _delta("decisive_compliance_rate"),
            "valid_structured_output_rate_llm": _delta("valid_structured_output_rate_llm"),
            "error_rate": _delta("error_rate"),
            "total_retries": candidate_metrics["total_retries"] - baseline_metrics["total_retries"],
            "avg_llm_latency_ms": latency_delta,
        },
        "counts": {
            "improved": len(improvements),
            "regressed": len(regressions),
            "unchanged": len(unchanged),
        },
        "improvements": [
            {
                "case_id": p["case_id"],
                "baseline_status": p["baseline"]["status"],
                "candidate_status": p["candidate"]["status"],
                "baseline_rec": p["baseline"]["recommended"],
                "candidate_rec": p["candidate"]["recommended"],
                "baseline_retries": p["baseline"]["retries"],
                "candidate_retries": p["candidate"]["retries"],
            }
            for p in improvements
        ],
        "regressions": [
            {
                "case_id": p["case_id"],
                "baseline_status": p["baseline"]["status"],
                "candidate_status": p["candidate"]["status"],
                "baseline_rec": p["baseline"]["recommended"],
                "candidate_rec": p["candidate"]["recommended"],
                "baseline_error": p["baseline"]["error_type"],
                "candidate_error": p["candidate"]["error_type"],
            }
            for p in regressions
        ],
        "paired_cases": paired_cases,
    }


def run_prompt_experiment(
    dataset_path=None,
    cases=None,
    experiment_id=None,
    baseline_variant="production",
    candidate_variant="candidate",
    baseline_prompt_name=None,
    baseline_prompt_version=None,
    baseline_prompt_label=None,
    candidate_prompt_name=None,
    candidate_prompt_version=None,
    candidate_prompt_label=None,
    environment=None,
    user_id=None,
):
    """Execute a controlled paired A/B prompt experiment on the active workflow."""
    if cases is None:
        loaded_cases, resolved_dataset_path = load_experiment_dataset(dataset_path)
    else:
        loaded_cases = list(cases)
        resolved_dataset_path = str(dataset_path) if dataset_path else "in_memory"

    exp_id = experiment_id or f"prompt-exp-{uuid.uuid4().hex[:8]}"
    policy_meta = _policy_metadata()
    started_at = datetime.now(timezone.utc).isoformat()

    variants = (
        {
            "role": "baseline",
            "prompt_variant": baseline_variant,
            "prompt_name": baseline_prompt_name,
            "prompt_version": baseline_prompt_version,
            "prompt_label": baseline_prompt_label,
        },
        {
            "role": "candidate",
            "prompt_variant": candidate_variant,
            "prompt_name": candidate_prompt_name,
            "prompt_version": candidate_prompt_version,
            "prompt_label": candidate_prompt_label,
        },
    )

    records_by_role = {"baseline": [], "candidate": []}

    for case in loaded_cases:
        for v in variants:
            role = v["role"]
            exp_meta = {
                "experiment_id": exp_id,
                "experiment_variant": role,
                "prompt_variant": v["prompt_variant"],
                "case_id": case["id"],
                "case_source": case.get("source"),
            }
            tags = [
                "prompt-experiment",
                exp_id,
                f"variant:{role}",
                f"prompt:{v['prompt_variant']}",
                f"case:{case['id']}",
            ]
            out = run_modernization_workflow(
                component=case["component"],
                current_version=case["current_version"],
                project_name=f"{exp_id}-{role}",
                session_id=f"{exp_id}-{role}",
                user_id=user_id,
                include_policy_context=True,
                prompt_name=v["prompt_name"],
                prompt_version=v["prompt_version"],
                prompt_label=v["prompt_label"],
                environment=environment,
                prompt_variant=v["prompt_variant"],
                experiment_metadata=exp_meta,
                tags=tags,
                include_telemetry=True,
            )
            records_by_role[role].append(
                _extract_case_record(case, role, v["prompt_variant"], out)
            )

    baseline_metrics = _compute_variant_metrics(records_by_role["baseline"])
    candidate_metrics = _compute_variant_metrics(records_by_role["candidate"])
    comparison = _compare_variants(
        records_by_role["baseline"],
        records_by_role["candidate"],
        baseline_metrics,
        candidate_metrics,
    )

    return {
        "experiment_id": exp_id,
        "started_at_utc": started_at,
        "experiment_constants": {
            "model": MODEL_NAME,
            "temperature": 0,
            "max_retries": 1,
            "dataset": resolved_dataset_path,
            "total_cases": len(loaded_cases),
            **policy_meta,
        },
        "variants": {
            "baseline": {
                "prompt_variant": baseline_variant,
                "prompt_name": baseline_prompt_name,
                "prompt_version": baseline_prompt_version,
                "prompt_label": baseline_prompt_label,
                "metrics": baseline_metrics,
                "cases": records_by_role["baseline"],
            },
            "candidate": {
                "prompt_variant": candidate_variant,
                "prompt_name": candidate_prompt_name,
                "prompt_version": candidate_prompt_version,
                "prompt_label": candidate_prompt_label,
                "metrics": candidate_metrics,
                "cases": records_by_role["candidate"],
            },
        },
        "comparison": comparison,
    }


def build_markdown_summary(report):
    """Build a concise, honest human-readable Markdown report from experiment results."""
    constants = report["experiment_constants"]
    base_m = report["variants"]["baseline"]["metrics"]
    cand_m = report["variants"]["candidate"]["metrics"]
    comp = report["comparison"]
    deltas = comp["deltas"]

    b_denom = base_m["denominators"]
    c_denom = cand_m["denominators"]

    lines = [
        f"# Prompt Experiment Report: `{report['experiment_id']}`",
        "",
        "## Experiment Constants & Governance",
        f"- **Model / Config:** `{constants['model']}` (`temperature={constants['temperature']}`, `max_retries={constants['max_retries']}`)",
        f"- **Dataset:** `{constants['dataset']}` (`{constants['total_cases']}` cases)",
        f"- **Evaluator:** `evaluator.py` v`{constants['evaluator_version']}`",
        f"- **Policy Pack:** `{constants['policy_pack_id']}` (`status={constants['policy_pack_status']}`, `advisory_only={constants['advisory_only']}`)",
        "",
        "## Summary Metrics (Explicit Denominators)",
        "| Metric | Baseline (`production`) | Candidate (`candidate`) | Delta |",
        "| :--- | :--- | :--- | :--- |",
        (
            f"| Compliant / Total | {base_m['status_counts']['compliant']}/{b_denom['total_cases']} ({base_m['compliant_rate']:.1%}) | "
            f"{cand_m['status_counts']['compliant']}/{c_denom['total_cases']} ({cand_m['compliant_rate']:.1%}) | "
            f"{deltas['compliant_rate']:+.1%} |"
        ),
        (
            f"| Decisive Compliance (Compliant / Decisive) | "
            f"{base_m['status_counts']['compliant']}/{b_denom['decisive_cases']} ({base_m['decisive_compliance_rate']:.1%}) | "
            f"{cand_m['status_counts']['compliant']}/{c_denom['decisive_cases']} ({cand_m['decisive_compliance_rate']:.1%}) | "
            f"{deltas['decisive_compliance_rate']:+.1%} |"
        ),
        (
            f"| Valid Structured Output (LLM-invoked) | "
            f"{base_m['valid_structured_output_count']}/{b_denom['llm_invoked_cases']} ({base_m['valid_structured_output_rate_llm']:.1%}) | "
            f"{cand_m['valid_structured_output_count']}/{c_denom['llm_invoked_cases']} ({cand_m['valid_structured_output_rate_llm']:.1%}) | "
            f"{deltas['valid_structured_output_rate_llm']:+.1%} |"
        ),
        (
            f"| Error Rate (Errors / Total) | "
            f"{base_m['status_counts']['error']}/{b_denom['total_cases']} ({base_m['error_rate']:.1%}) | "
            f"{cand_m['status_counts']['error']}/{c_denom['total_cases']} ({cand_m['error_rate']:.1%}) | "
            f"{deltas['error_rate']:+.1%} |"
        ),
        (
            f"| Total Retries | {base_m['total_retries']} | {cand_m['total_retries']} | {deltas['total_retries']:+d} |"
        ),
        (
            f"| Avg LLM Latency (ms) | {base_m['avg_llm_latency_ms']} | {cand_m['avg_llm_latency_ms']} | {deltas['avg_llm_latency_ms']} |"
        ),
        (
            f"| Total Tokens | {base_m['token_usage']['total_tokens']} | {cand_m['token_usage']['total_tokens']} | - |"
        ),
        "",
        "## Paired Case Outcomes",
        f"- **Improved:** {comp['counts']['improved']}",
        f"- **Regressed:** {comp['counts']['regressed']}",
        f"- **Unchanged:** {comp['counts']['unchanged']}",
    ]

    if comp["improvements"]:
        lines.append("")
        lines.append("### Improvements")
        for item in comp["improvements"]:
            lines.append(
                f"- `{item['case_id']}`: `{item['baseline_status']}` (`rec={item['baseline_rec']}`, retries={item['baseline_retries']}) "
                f"-> `{item['candidate_status']}` (`rec={item['candidate_rec']}`, retries={item['candidate_retries']}`)"
            )

    if comp["regressions"]:
        lines.append("")
        lines.append("### Regressions")
        for item in comp["regressions"]:
            lines.append(
                f"- `{item['case_id']}`: `{item['baseline_status']}` (`rec={item['baseline_rec']}`, err={item['baseline_error']}) "
                f"-> `{item['candidate_status']}` (`rec={item['candidate_rec']}`, err={item['candidate_error']}`)"
            )

    lines.extend([
        "",
        "## Per-Case Comparison",
        "| Case | Component | Current | Baseline Status (Rec) | Candidate Status (Rec) | Change |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ])
    for pair in comp["paired_cases"]:
        b = pair["baseline"]
        c = pair["candidate"]
        lines.append(
            f"| `{pair['case_id']}` | `{pair['component']}` | `{pair['current_version']}` | "
            f"`{b['status']}` (`{b['recommended']}`, r={b['retries']}) | "
            f"`{c['status']}` (`{c['recommended']}`, r={c['retries']}) | **{pair['outcome_change']}** |"
        )

    lines.extend([
        "",
        "## Limitations & Notes",
        f"- Policy pack `{constants['policy_pack_id']}` is currently `{constants['policy_pack_status']}` (`advisory_only={constants['advisory_only']}`).",
        "- All totals include technical errors and fail-closed `needs_review` cases in the overall denominator.",
    ])
    return "\n".join(lines) + "\n"


def write_experiment_reports(report, output_dir=None):
    """Write JSON, CSV, and Markdown experiment artifacts to output_dir."""
    out_dir = Path(output_dir) if output_dir else DEFAULT_REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    exp_id = report["experiment_id"]

    json_path = out_dir / f"{exp_id}.json"
    csv_path = out_dir / f"{exp_id}.csv"
    md_path = out_dir / f"{exp_id}.md"

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    csv_columns = [
        "case_id",
        "component",
        "current_version",
        "outcome_change",
        "baseline_status",
        "baseline_recommended",
        "baseline_valid_output",
        "baseline_retries",
        "baseline_error_type",
        "baseline_total_latency_ms",
        "baseline_total_tokens",
        "candidate_status",
        "candidate_recommended",
        "candidate_valid_output",
        "candidate_retries",
        "candidate_error_type",
        "candidate_total_latency_ms",
        "candidate_total_tokens",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_columns)
        writer.writeheader()
        for pair in report["comparison"]["paired_cases"]:
            b = pair["baseline"]
            c = pair["candidate"]
            writer.writerow({
                "case_id": pair["case_id"],
                "component": pair["component"],
                "current_version": pair["current_version"],
                "outcome_change": pair["outcome_change"],
                "baseline_status": b["status"],
                "baseline_recommended": b["recommended"],
                "baseline_valid_output": b["valid_structured_output"],
                "baseline_retries": b["retries"],
                "baseline_error_type": b["error_type"],
                "baseline_total_latency_ms": b["total_latency_ms"],
                "baseline_total_tokens": b["total_tokens"],
                "candidate_status": c["status"],
                "candidate_recommended": c["recommended"],
                "candidate_valid_output": c["valid_structured_output"],
                "candidate_retries": c["retries"],
                "candidate_error_type": c["error_type"],
                "candidate_total_latency_ms": c["total_latency_ms"],
                "candidate_total_tokens": c["total_tokens"],
            })

    md_text = build_markdown_summary(report)
    md_path.write_text(md_text, encoding="utf-8")

    return {
        "json": str(json_path),
        "csv": str(csv_path),
        "markdown": str(md_path),
    }


def main():
    configure_logging()
    parser = argparse.ArgumentParser(
        description="Run a controlled paired A/B prompt quality experiment with Langfuse tracing."
    )
    parser.add_argument("--dataset", default=None, help="Path to experiment dataset JSON (default: experiment_cases.json)")
    parser.add_argument("--experiment-id", default=None, help="Optional experiment identifier")
    parser.add_argument("--output-dir", default=None, help="Directory for JSON/CSV/Markdown reports (default: reports/)")
    parser.add_argument("--env", default=None, help="Langfuse tracing environment label")
    parser.add_argument("--user-id", default=None, help="Optional actor user_id for Langfuse traces")
    parser.add_argument("--baseline-variant", default="production", help="Baseline local prompt variant key")
    parser.add_argument("--candidate-variant", default="candidate", help="Candidate local prompt variant key")
    parser.add_argument("--baseline-prompt-name", default=None, help="Optional Langfuse prompt name override for baseline")
    parser.add_argument("--baseline-prompt-version", type=int, default=None, help="Optional Langfuse prompt version for baseline")
    parser.add_argument("--baseline-prompt-label", default=None, help="Optional Langfuse prompt label for baseline")
    parser.add_argument("--candidate-prompt-name", default=None, help="Optional Langfuse prompt name override for candidate")
    parser.add_argument("--candidate-prompt-version", type=int, default=None, help="Optional Langfuse prompt version for candidate")
    parser.add_argument("--candidate-prompt-label", default=None, help="Optional Langfuse prompt label for candidate")
    args = parser.parse_args()

    report = run_prompt_experiment(
        dataset_path=args.dataset,
        experiment_id=args.experiment_id,
        baseline_variant=args.baseline_variant,
        candidate_variant=args.candidate_variant,
        baseline_prompt_name=args.baseline_prompt_name,
        baseline_prompt_version=args.baseline_prompt_version,
        baseline_prompt_label=args.baseline_prompt_label,
        candidate_prompt_name=args.candidate_prompt_name,
        candidate_prompt_version=args.candidate_prompt_version,
        candidate_prompt_label=args.candidate_prompt_label,
        environment=args.env,
        user_id=args.user_id,
    )
    paths = write_experiment_reports(report, output_dir=args.output_dir)
    print(build_markdown_summary(report))
    print("Generated reports:")
    for kind, path in paths.items():
        print(f"  {kind:10} {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
