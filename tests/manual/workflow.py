from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
from langfuse import get_client

from src.evaluator import check_all

load_dotenv()
lf=get_client()

def analyze(project):
    """
    Analyzes a project and returns a list of dependencies."""
    with lf.start_as_current_observation(name="analyze-project") as span:
        dependencies=project.get("dependencies",[])
        span.update(
            input=project,
            output={"dependency_count":len(dependencies)},
        )

        return dependencies

def recommend(dependencies,mock_recommendations):
    """
    Recommends versions for a list of dependencies."""
    with lf.start_as_current_observation(name="generate-recommendation") as span:
        recommendations=mock_recommendations

        span.update(
            input={"dependencies":dependencies},
            output={"recommendations":recommendations},
            metadata={"mode":"mock"}

        )
        return recommendations

def summarize(results):
    """
    Summarizes the results of the evaluation."""
    statuses=[result["status"] for result in results]
    return {
        "total":len(statuses),
        "compliant":statuses.count("compliant"),
        "non_compliant":statuses.count("non_compliant"),
        "warning":statuses.count("warning"),
        "needs_review":statuses.count("needs_review")

    }

def run(case):
    with lf.start_as_current_observation(name="modernization-workflow") as root:
        root.update(
            input=case["project"],
            metadata={"case_id": case["id"]}
        )

        dependencies = analyze(case["project"])
        recommendations = recommend(
            dependencies,
            case["mock_recommendations"]
        )

        with lf.start_as_current_observation(name="compliance-check") as check_span:
            results = check_all(recommendations)
            summary = summarize(results)

            check_span.update(
                input=recommendations,
                output={"results": results, "summary": summary}
            )

        trace_id = lf.get_current_trace_id()

        # Only emit a binary approval score when every result is decisive.
        decisive = all(
            result["status"] in {"compliant", "non_compliant"}
            for result in results
        )

        if decisive:
            approved = all(
                result["status"] == "compliant"
                for result in results
            )

            lf.create_score(
                trace_id=trace_id,
                name="framework_approved",
                value=1 if approved else 0,
                data_type="BOOLEAN",
                comment="; ".join(result["reason"] for result in results)
            )

        lf.create_score(
            trace_id=trace_id,
            name="non_compliant_count",
            value=summary["non_compliant"],
            data_type="NUMERIC"
        )

        root.update(
            output={
                "workflow_status": "completed",
                "policy_status": (
                    "needs_review"
                    if summary["needs_review"] or summary["warning"]
                    else (
                        "non_compliant"
                        if summary["non_compliant"]
                        else "compliant"
                    )
                ),
                "summary": summary
            }
        )

        return results

