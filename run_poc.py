"""Controlled batch evaluation and baseline comparison runner for the AI Modernization Compliance POC."""

import argparse
import json
from pathlib import Path
import time
import uuid

from evaluator import check_recommendation
from modernization_workflow import (
    _summarize_project_results,
    run_modernization_workflow,
    run_project_modernization_workflow,
)

CASES_PATH = Path(__file__).with_name("cases.json")

DEFAULT_LIVE_SUITE = [
    {"name": "springboot", "version": "2.5.0"},
    {"name": "react", "version": "18.2.0"},
    {"name": "angular", "version": "16.0.0"},
    {"name": "dotnet", "version": "8.0.0"},
    {"name": "nodejs", "version": "20.11.0"},
    {"name": "struts", "version": "2.3.37"},
]


def _compute_metrics(results, latencies_ms=None):
    """Compute summary counts and denominator-aware rates from workflow/evaluator results."""
    summary, overall_status = _summarize_project_results(results)
    total = summary["total"]
    decisive_total = summary["compliant"] + summary["non_compliant"]
    auto_triaged_rate = round(decisive_total / total, 4) if total else 0.0
    end_to_end_compliance_rate = round(summary["compliant"] / total, 4) if total else 0.0
    decisive_compliance_rate = round(summary["compliant"] / decisive_total, 4) if decisive_total else 0.0
    non_compliance_rate = round(summary["non_compliant"] / total, 4) if total else 0.0
    manual_review_rate = round((summary["needs_review"] + summary["warning"]) / total, 4) if total else 0.0
    technical_failure_rate = round(summary["error"] / total, 4) if total else 0.0

    avg_latency_ms = None
    if latencies_ms:
        avg_latency_ms = round(sum(latencies_ms) / len(latencies_ms), 2)

    return {
        "overall_status": overall_status,
        "summary": summary,
        "end_to_end_compliance_rate": end_to_end_compliance_rate,
        "decisive_compliance_rate": decisive_compliance_rate,
        "non_compliance_rate": non_compliance_rate,
        "manual_review_rate": manual_review_rate,
        "auto_triaged_rate": auto_triaged_rate,
        "technical_failure_rate": technical_failure_rate,
        "avg_latency_ms": avg_latency_ms,
    }


def run_mock_suite():
    """Run all controlled mock fixtures in cases.json against evaluator.check_recommendation."""
    with CASES_PATH.open(encoding="utf-8") as handle:
        cases = json.load(handle)

    matched = 0
    all_evals = []
    latencies_ms = []

    for case in cases:
        recs = case.get("mock_recommendations", [])
        actual_statuses = []
        for rec in recs:
            start = time.perf_counter()
            evaluation = check_recommendation(rec)
            latencies_ms.append(round((time.perf_counter() - start) * 1000, 3))
            all_evals.append(evaluation)
            actual_statuses.append(evaluation["status"])

        if "expected_statuses" in case:
            expected_display = case["expected_statuses"]
            match = actual_statuses == expected_display
            actual_display = actual_statuses
        else:
            expected_display = case["expected_status"]
            match = bool(actual_statuses) and all(s == expected_display for s in actual_statuses)
            actual_display = actual_statuses[0] if len(actual_statuses) == 1 else actual_statuses

        if match:
            matched += 1

        print(
            f'{case["id"]:36} expected={str(expected_display):14} '
            f'got={str(actual_display):14} {"PASS" if match else "FAIL"}'
        )

    metrics = _compute_metrics(all_evals, latencies_ms)
    print(f"\nMock cases passed: {matched}/{len(cases)} (evaluations={len(all_evals)})")
    print(
        f'Auto-triaged={metrics["auto_triaged_rate"]:.1%} '
        f'(compliant={metrics["summary"]["compliant"]}, '
        f'non_compliant={metrics["summary"]["non_compliant"]}, '
        f'needs_review={metrics["summary"]["needs_review"]})'
    )
    return 0 if matched == len(cases) else 1, metrics


def _run_suite(suite, include_policy_context, session_id, project_name, user_id):
    """Execute a controlled suite through modernization_workflow."""
    latencies_ms = []
    t0 = time.perf_counter()
    project_output = run_project_modernization_workflow(
        {"name": project_name, "dependencies": suite},
        session_id=session_id,
        user_id=user_id,
        include_policy_context=include_policy_context,
    )
    total_ms = round((time.perf_counter() - t0) * 1000, 2)
    results = project_output.get("results", [])
    if results:
        latencies_ms = [round(total_ms / len(results), 2)] * len(results)
    metrics = _compute_metrics(results, latencies_ms)
    metrics["session_id"] = project_output.get("session_id")
    metrics["total_wall_ms"] = total_ms
    return project_output, metrics


def _print_suite_results(label, project_output, metrics):
    """Print per-component outcomes and denominator-aware summary metrics."""
    print(f"\n=== {label} (session_id={metrics.get('session_id')}) ===")
    for item in project_output.get("results", []):
        rec = item.get("recommendation") or {}
        eval_data = item.get("evaluation") or {}
        violated = [v.get("ruleId") for v in eval_data.get("violatedRules", []) if isinstance(v, dict)]
        print(
            f'  {str(item.get("framework")):12} current={str(item.get("current_version")):8} '
            f'rec={str(rec.get("recommended")):8} status={str(item.get("status")):14} '
            f'violated={violated or "-"}'
            + (f' error={item.get("error_type")}' if item.get("error_type") else "")
        )

    s = metrics["summary"]
    print(
        f'Summary: total={s["total"]} compliant={s["compliant"]} non_compliant={s["non_compliant"]} '
        f'needs_review={s["needs_review"]} error={s["error"]} | '
        f'e2e_compliance={metrics["end_to_end_compliance_rate"]:.1%} '
        f'decisive_compliance={metrics["decisive_compliance_rate"]:.1%} '
        f'non_compliance={metrics["non_compliance_rate"]:.1%} '
        f'manual_review={metrics["manual_review_rate"]:.1%} '
        f'error_rate={metrics["technical_failure_rate"]:.1%} '
        f'wall_ms={metrics["total_wall_ms"]}'
    )


def main():
    parser = argparse.ArgumentParser(description="AI Modernization Compliance POC Runner")
    parser.add_argument(
        "--mode",
        choices=("mock", "live", "compare"),
        default="mock",
        help="mock: deterministic cases.json check; live: policy-guided Ollama run; compare: unguided baseline vs policy-guided",
    )
    parser.add_argument("--project-name", default="poc-demo-app", help="Project name for Langfuse grouping")
    parser.add_argument("--user-id", default=None, help="Optional actor user_id for Langfuse traces")
    parser.add_argument("--component", default=None, help="Run a single component instead of the controlled suite")
    parser.add_argument("--version", default="2.5.0", help="Current version when --component is specified")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON summary at the end")
    args = parser.parse_args()

    if args.mode == "mock":
        exit_code, metrics = run_mock_suite()
        if args.json:
            print(json.dumps(metrics, indent=2))
        return exit_code

    run_id = uuid.uuid4().hex[:8]
    if args.component:
        if args.mode == "live":
            res = run_modernization_workflow(
                args.component,
                args.version,
                project_name=args.project_name,
                session_id=f"live-{run_id}",
                user_id=args.user_id,
                include_policy_context=True,
            )
            print(json.dumps(res, indent=2))
            return 0 if res.get("status") != "error" else 1

        base = run_modernization_workflow(
            args.component,
            args.version,
            project_name=args.project_name,
            session_id=f"baseline-{run_id}",
            user_id=args.user_id,
            include_policy_context=False,
        )
        guided = run_modernization_workflow(
            args.component,
            args.version,
            project_name=args.project_name,
            session_id=f"guided-{run_id}",
            user_id=args.user_id,
            include_policy_context=True,
        )
        print(json.dumps({"unguided_baseline": base, "policy_guided": guided}, indent=2))
        return 0

    if args.mode == "live":
        out, metrics = _run_suite(
            DEFAULT_LIVE_SUITE,
            include_policy_context=True,
            session_id=f"guided-{run_id}",
            project_name=args.project_name,
            user_id=args.user_id,
        )
        _print_suite_results("Policy-Guided Modernization Run", out, metrics)
        if args.json:
            print(json.dumps(metrics, indent=2))
        return 0

    base_out, base_metrics = _run_suite(
        DEFAULT_LIVE_SUITE,
        include_policy_context=False,
        session_id=f"baseline-{run_id}",
        project_name=f"{args.project_name}-baseline",
        user_id=args.user_id,
    )
    guided_out, guided_metrics = _run_suite(
        DEFAULT_LIVE_SUITE,
        include_policy_context=True,
        session_id=f"guided-{run_id}",
        project_name=f"{args.project_name}-guided",
        user_id=args.user_id,
    )
    _print_suite_results("Unguided Baseline (No Policy Context)", base_out, base_metrics)
    _print_suite_results("Policy-Guided + Deterministic Evaluator", guided_out, guided_metrics)
    if args.json:
        print(json.dumps({"unguided_baseline": base_metrics, "policy_guided": guided_metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
