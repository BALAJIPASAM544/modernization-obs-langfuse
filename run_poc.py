"""Controlled batch evaluation and baseline comparison runner for the AI Modernization Compliance POC."""

import argparse
import json
from pathlib import Path
import time
import uuid

from src.evaluator import check_recommendation
from src.modernization_workflow import (
    _summarize_project_results,
    publish_prompt_to_langfuse,
    run_modernization_workflow,
    run_project_modernization_workflow,
    run_quality_improvement_cycle,
)
from src.repo_scanner import scan_repository

DATA_DIR = Path(__file__).resolve().parent / "data"
CASES_PATH = DATA_DIR / "cases.json"
STAGE_PAYLOADS_PATH = DATA_DIR / "stage_payloads.json"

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


def _run_suite(
    suite,
    include_policy_context,
    session_id,
    project_name,
    user_id,
    prompt_name=None,
    prompt_version=None,
    prompt_label=None,
    environment=None,
):
    """Execute a controlled suite through modernization_workflow."""
    latencies_ms = []
    t0 = time.perf_counter()
    project_output = run_project_modernization_workflow(
        {"name": project_name, "dependencies": suite},
        session_id=session_id,
        user_id=user_id,
        include_policy_context=include_policy_context,
        prompt_name=prompt_name,
        prompt_version=prompt_version,
        prompt_label=prompt_label,
        environment=environment,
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


def _print_scan_summary(scan_result):
    """Print manifests and dependencies discovered by the repo scanner."""
    print(f'\n=== Repo Manifest Scan: {scan_result["project_name"]} ===')
    print(f'Target: {scan_result["target"]}')
    print(f'Manifests scanned ({len(scan_result["manifests_scanned"])}): {scan_result["manifests_scanned"]}')
    print(f'Mapped dependencies ({len(scan_result["mapped_dependencies"])}):')
    for dep in scan_result["mapped_dependencies"]:
        print(f'  {dep["name"]:12} version={dep["version"]:16} source={", ".join(dep["sources"])}')
    if scan_result["unmapped_dependencies"]:
        print(f'Unmapped dependencies ({len(scan_result["unmapped_dependencies"])}):')
        for dep in scan_result["unmapped_dependencies"]:
            print(f'  {dep["name"]:24} version={dep["version"]:12} source={", ".join(dep["sources"])}')


def _print_quality_cycle_report(cycle_report):
    """Print baseline vs. improved 5-evaluator metrics and deltas."""
    print(f'\n=== Quality Improvement Cycle (cycle_id={cycle_report["cycle_id"]}) ===')
    for label in ("baseline", "improved"):
        summary = cycle_report[label]["summary"]
        print(
            f'\n[{label.upper()}] runs={summary["total_runs"]} '
            f'quality_gate_passed={summary["quality_gate_passed_count"]}/{summary["total_runs"]} '
            f'({summary["quality_gate_pass_rate"]:.1%})'
            + (
                f' cost_per_passing_run=${summary["cost_per_passing_run_usd"]:.4f}'
                if summary.get("cost_per_passing_run_usd") is not None
                else ""
            )
        )
        for metric_name, avg in summary["metric_averages"].items():
            avg_str = f"{avg:.2f}" if isinstance(avg, float) else "N/A"
            print(f"  {metric_name:36} avg={avg_str}")
        if summary["failure_category_counts"]:
            print(f'  failure_categories: {summary["failure_category_counts"]}')

    deltas = cycle_report["deltas"]
    print(f'\n[DELTAS] quality_gate_pass_rate={deltas["quality_gate_pass_rate"]:+.1%}')
    for metric_name, delta in deltas["metric_averages"].items():
        delta_str = f"{delta:+.2f}" if isinstance(delta, float) else "N/A"
        print(f"  {metric_name:36} delta={delta_str}")


def main():
    parser = argparse.ArgumentParser(description="AI Modernization Compliance POC Runner")
    parser.add_argument(
        "--mode",
        choices=("mock", "scan", "publish-prompt", "live", "compare", "quality-cycle"),
        default="mock",
        help="mock: deterministic cases.json check; scan: extract repo manifests only; publish-prompt: push local prompts/ to Langfuse; live: policy-guided Ollama run; compare: unguided baseline vs policy-guided; quality-cycle: Stage B/C/E 5-evaluator baseline vs improved cycle",
    )
    parser.add_argument("--payloads", default=None, help="JSON file of baseline_runs and improved_runs for --mode quality-cycle")
    parser.add_argument("--repo", default=None, help="Local directory or Git URL to scan for manifests")
    parser.add_argument(
        "--include-unmapped",
        action="store_true",
        help="Include dependencies not defined in standards.json when scanning --repo",
    )
    parser.add_argument("--project-name", default=None, help="Project name for Langfuse grouping (defaults to poc-demo-app or scanned repo name)")
    parser.add_argument("--user-id", default=None, help="Optional actor user_id for Langfuse traces")
    parser.add_argument("--prompt-name", default=None, help="Langfuse prompt name override (default: modernization-recommendation / modernization-baseline)")
    parser.add_argument("--prompt-label", default=None, help="Langfuse prompt label to fetch or publish (e.g. production, prompt-a, prompt-b)")
    parser.add_argument("--prompt-version", type=int, default=None, help="Exact Langfuse prompt version integer to fetch")
    parser.add_argument("--baseline-prompt", action="store_true", help="Target the baseline prompt template when using --mode publish-prompt")
    parser.add_argument("--commit-message", default=None, help="Commit message when using --mode publish-prompt")
    parser.add_argument("--env", default=None, help="Langfuse tracing environment label (e.g. local-poc, staging, ci)")
    parser.add_argument("--component", default=None, help="Run a single component instead of the controlled suite")
    parser.add_argument("--version", default="2.5.0", help="Current version when --component is specified")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON summary at the end")
    args = parser.parse_args()

    if args.mode == "mock":
        exit_code, metrics = run_mock_suite()
        if args.json:
            print(json.dumps(metrics, indent=2))
        return exit_code

    if args.mode == "quality-cycle":
        payload_path = Path(args.payloads) if args.payloads else STAGE_PAYLOADS_PATH
        with payload_path.open(encoding="utf-8") as handle:
            bundle = json.load(handle)
        repo_root = args.repo if args.repo and Path(args.repo).is_dir() else None
        cycle_report = run_quality_improvement_cycle(
            baseline_payloads=bundle.get("baseline_runs", []),
            improved_payloads=bundle.get("improved_runs", []),
            repo_root=repo_root,
            repo_files=bundle.get("repo_files"),
            environment=args.env,
        )
        _print_quality_cycle_report(cycle_report)
        if args.json:
            print(json.dumps(cycle_report, indent=2))
        return 0 if cycle_report["improved"]["summary"]["quality_gate_pass_rate"] == 1.0 else 1

    if args.mode == "publish-prompt":
        labels = [args.prompt_label] if args.prompt_label else ["production"]
        created = publish_prompt_to_langfuse(
            include_policy_context=not args.baseline_prompt,
            prompt_name=args.prompt_name,
            labels=labels,
            commit_message=args.commit_message,
        )
        print(
            f'Published prompt "{created.name}" version={created.version} '
            f'labels={getattr(created, "labels", labels)}'
        )
        return 0

    if args.mode == "scan":
        if not args.repo:
            parser.error("--mode scan requires --repo <local-path-or-git-url>.")
        scan_result = scan_repository(args.repo, include_unmapped=args.include_unmapped)
        if args.project_name:
            scan_result["project_name"] = args.project_name
        _print_scan_summary(scan_result)
        if args.json:
            print(json.dumps(scan_result, indent=2))
        return 0

    run_id = uuid.uuid4().hex[:8]
    if args.component:
        effective_project = args.project_name or "poc-demo-app"
        if args.mode == "live":
            res = run_modernization_workflow(
                args.component,
                args.version,
                project_name=effective_project,
                session_id=f"live-{run_id}",
                user_id=args.user_id,
                include_policy_context=True,
                prompt_name=args.prompt_name,
                prompt_version=args.prompt_version,
                prompt_label=args.prompt_label,
                environment=args.env,
            )
            print(json.dumps(res, indent=2))
            return 0 if res.get("status") != "error" else 1

        base = run_modernization_workflow(
            args.component,
            args.version,
            project_name=effective_project,
            session_id=f"baseline-{run_id}",
            user_id=args.user_id,
            include_policy_context=False,
            environment=args.env,
        )
        guided = run_modernization_workflow(
            args.component,
            args.version,
            project_name=effective_project,
            session_id=f"guided-{run_id}",
            user_id=args.user_id,
            include_policy_context=True,
            prompt_name=args.prompt_name,
            prompt_version=args.prompt_version,
            prompt_label=args.prompt_label,
            environment=args.env,
        )
        print(json.dumps({"unguided_baseline": base, "policy_guided": guided}, indent=2))
        return 0

    scan_result = None
    if args.repo:
        scan_result = scan_repository(args.repo, include_unmapped=args.include_unmapped)
        _print_scan_summary(scan_result)
        suite = scan_result["dependencies"]
        effective_project = args.project_name or scan_result["project_name"]
    else:
        suite = DEFAULT_LIVE_SUITE
        effective_project = args.project_name or "poc-demo-app"

    if args.mode == "live":
        out, metrics = _run_suite(
            suite,
            include_policy_context=True,
            session_id=f"guided-{run_id}",
            project_name=effective_project,
            user_id=args.user_id,
            prompt_name=args.prompt_name,
            prompt_version=args.prompt_version,
            prompt_label=args.prompt_label,
            environment=args.env,
        )
        _print_suite_results("Policy-Guided Modernization Run", out, metrics)
        if args.json:
            print(json.dumps(metrics, indent=2))
        return 0

    base_out, base_metrics = _run_suite(
        suite,
        include_policy_context=False,
        session_id=f"baseline-{run_id}",
        project_name=f"{effective_project}-baseline",
        user_id=args.user_id,
        environment=args.env,
    )
    guided_out, guided_metrics = _run_suite(
        suite,
        include_policy_context=True,
        session_id=f"guided-{run_id}",
        project_name=f"{effective_project}-guided",
        user_id=args.user_id,
        prompt_name=args.prompt_name,
        prompt_version=args.prompt_version,
        prompt_label=args.prompt_label,
        environment=args.env,
    )
    _print_suite_results("Unguided Baseline (No Policy Context)", base_out, base_metrics)
    _print_suite_results("Policy-Guided + Deterministic Evaluator", guided_out, guided_metrics)
    if args.json:
        print(json.dumps({"unguided_baseline": base_metrics, "policy_guided": guided_metrics}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
