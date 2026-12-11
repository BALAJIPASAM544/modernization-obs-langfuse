"""Unit tests for the 5 Stage B/C/E custom evaluators, Langfuse scoring, and quality cycle."""

from contextlib import contextmanager
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.modernization_workflow import run_payload_evaluation_workflow, run_quality_improvement_cycle
from src.stage_evaluators import (
    evaluate_dependency_confidence_policy,
    evaluate_evidence_grounding,
    evaluate_modernization_payload,
    evaluate_scope_compliance,
    evaluate_standards_and_constraint_adherence,
    evaluate_validation_outcome,
)


def _sample_compliant_payload():
    return {
        "trace_metadata": {
            "project_id": "proj-101",
            "session_id": "sess-abc",
            "user_id": "architect-1",
            "stage": "STAGE_B_ASSESSMENT",
            "agent_name": "framework_analysis_agent",
            "model": "qwen2.5-coder:3b",
            "cost_usd": 0.01,
        },
        "standards_context": {
            "target": {
                "language": "Java",
                "version": "21",
                "framework": "Spring Boot",
                "frameworkVersion": "3.2",
            },
            "scope": {
                "type": "module",
                "paths": ["services/orders-api"],
                "includedComponents": ["orders-api"],
            },
            "categorizedConstraints": {
                "security": ["Must replace javax.* with jakarta.*", "No hardcoded secrets"],
                "compatibility": ["Preserve REST API contracts"],
                "codingStandards": [
                    "Use Spring Security 6 SecurityFilterChain; ban WebSecurityConfigurerAdapter"
                ],
            },
        },
        "ai_recommendation": {
            "finding": {
                "id": "FINDING-FW-001",
                "category": "framework",
                "severity": "critical",
                "evidence": [
                    {
                        "file": "services/orders-api/src/SecurityConfig.java",
                        "lineStart": 3,
                        "snippet": "extends WebSecurityConfigurerAdapter",
                    }
                ],
                "suggestedAction": "Refactor SecurityConfig to expose a SecurityFilterChain @Bean",
                "automationPotential": "requires_review",
            },
            "dependency": {
                "artifactId": "spring-boot-starter-security",
                "version": "2.7.18",
                "targetVersion": "3.2.5",
                "replacementSource": "llm",
                "replacementConfidence": "HIGH",
                "targetCompatible": False,
            },
        },
        "execution_and_validation": {
            "step_number": 3,
            "decision": {
                "action_type": "EXECUTE_AGENT",
                "agent_name": "framework_transformation_agent",
                "task_ids": ["TASK-401"],
                "rationale": "Migrate SecurityConfig to SecurityFilterChain before running Stage E build.",
            },
            "files_changed": [
                {
                    "relative_path": "services/orders-api/src/SecurityConfig.java",
                    "change_type": "modified",
                    "diff": "-public class SecurityConfig extends WebSecurityConfigurerAdapter {\n+public class SecurityConfig {",
                }
            ],
            "validation_result": {
                "passed": True,
                "check_type": "build",
                "exit_code": 0,
                "compiler_errors": [],
                "failed_tests": [],
            },
        },
    }


class _FakeSpan:
    def __init__(self, name, as_type, kwargs):
        self.name = name
        self.as_type = as_type
        self.init_kwargs = kwargs
        self.updates = []
        self.scores = []

    def update(self, **kwargs):
        self.updates.append(kwargs)
        return self

    def score_trace(self, **kwargs):
        self.scores.append(kwargs)


class _FakeLangfuse:
    def __init__(self):
        self.spans = []
        self.flushed = False

    @contextmanager
    def start_as_current_observation(self, **kwargs):
        span = _FakeSpan(kwargs.get("name"), kwargs.get("as_type"), kwargs)
        self.spans.append(span)
        yield span

    def flush(self):
        self.flushed = True


class StageEvaluatorsTests(unittest.TestCase):
    def test_scope_compliance_detects_out_of_scope_paths_and_tasks(self):
        payload = _sample_compliant_payload()
        self.assertEqual(evaluate_scope_compliance(payload)["score"], 1)

        bad_payload = _sample_compliant_payload()
        bad_payload["execution_and_validation"]["files_changed"].append({
            "relative_path": "services/billing-api/src/Billing.java",
            "change_type": "modified",
        })
        bad_payload["ai_recommendation"]["blueprint"] = {
            "tasks": [
                {
                    "id": "TASK-999",
                    "affectedComponent": "billing-api",
                    "inScope": False,
                    "scopeStatus": "OUT_OF_SCOPE",
                }
            ]
        }
        res = evaluate_scope_compliance(bad_payload)
        self.assertEqual(res["score"], 0)
        self.assertGreaterEqual(len(res["violations"]), 2)

    def test_evidence_grounding_checks_files_lines_and_snippets(self):
        payload = _sample_compliant_payload()
        repo_files = {
            "services/orders-api/src/SecurityConfig.java": (
                "package com.acme.orders;\n\n"
                "public class SecurityConfig extends WebSecurityConfigurerAdapter {\n}\n"
            )
        }
        self.assertEqual(evaluate_evidence_grounding(payload, repo_files=repo_files)["score"], 1.0)

        # Hallucinated snippet
        hallucinated = _sample_compliant_payload()
        hallucinated["ai_recommendation"]["finding"]["evidence"][0]["snippet"] = "nonExistentMethod()"
        self.assertEqual(
            evaluate_evidence_grounding(hallucinated, repo_files=repo_files)["score"], 0.0
        )

        # Line mismatch gives partial 0.5
        shifted = _sample_compliant_payload()
        shifted["ai_recommendation"]["finding"]["evidence"][0]["lineStart"] = 50
        self.assertEqual(
            evaluate_evidence_grounding(shifted, repo_files=repo_files)["score"], 0.5
        )

        # Missing evidence on finding gives 0.0
        no_ev = _sample_compliant_payload()
        no_ev["ai_recommendation"]["finding"]["evidence"] = []
        self.assertEqual(evaluate_evidence_grounding(no_ev, repo_files=repo_files)["score"], 0.0)

    def test_evidence_grounding_with_repo_root_on_disk(self):
        payload = _sample_compliant_payload()
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "services" / "orders-api" / "src" / "SecurityConfig.java"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                "package com.acme;\n\npublic class SecurityConfig extends WebSecurityConfigurerAdapter {\n}\n",
                encoding="utf-8",
            )
            res = evaluate_evidence_grounding(payload, repo_root=tmp)
            self.assertEqual(res["score"], 1.0)

    def test_dependency_confidence_policy_flags_low_confidence_and_unpinned(self):
        payload = _sample_compliant_payload()
        self.assertEqual(evaluate_dependency_confidence_policy(payload)["score"], 1)

        bad = _sample_compliant_payload()
        bad["ai_recommendation"]["dependency"] = {
            "artifactId": "spring-boot-starter-security",
            "version": "2.7.18",
            "targetVersion": ">=3.2.0",
            "replacementConfidence": "LOW",
            "targetCompatible": False,
        }
        res = evaluate_dependency_confidence_policy(bad)
        self.assertEqual(res["score"], 0)
        self.assertEqual(len(res["violations"]), 2)

    def test_standards_and_constraint_adherence_and_llm_judge(self):
        payload = _sample_compliant_payload()
        res = evaluate_standards_and_constraint_adherence(payload)
        self.assertEqual(res["score"], 1.0)

        # Adding javax.* in diff violates jakarta.* constraint
        bad_diff = _sample_compliant_payload()
        bad_diff["execution_and_validation"]["files_changed"][0]["diff"] = "+import javax.servlet.Filter;"
        bad_res = evaluate_standards_and_constraint_adherence(bad_diff)
        self.assertLess(bad_res["score"], 1.0)
        self.assertTrue(any(v["ruleId"] == "CONSTRAINT-JAKARTA-001" for v in bad_res["violations"]))

        # Unapproved MigrationDecision during execution fails critically
        unapproved = _sample_compliant_payload()
        unapproved["standards_context"]["migrationDecision"] = {"status": "pending_review"}
        self.assertEqual(evaluate_standards_and_constraint_adherence(unapproved)["score"], 0.0)

        # LLM-as-a-judge cannot override deterministic violations
        judged = evaluate_standards_and_constraint_adherence(
            bad_diff,
            llm_judge=lambda _p, _v: {"score": 0.9, "comment": "Looks mostly fine"},
        )
        self.assertLessEqual(judged["score"], bad_res["score"])
        self.assertIn("LLM judge:", judged["comment"])

    def test_validation_outcome_attaches_compiler_and_test_errors(self):
        payload = _sample_compliant_payload()
        self.assertEqual(evaluate_validation_outcome(payload)["score"], 1)

        failed = _sample_compliant_payload()
        failed["execution_and_validation"]["validation_result"] = {
            "passed": False,
            "check_type": "build",
            "exit_code": 1,
            "compiler_errors": ["package javax.servlet does not exist"],
            "failed_tests": ["SecurityConfigTest#loadsContext"],
        }
        res = evaluate_validation_outcome(failed)
        self.assertEqual(res["score"], 0)
        self.assertEqual(res["compiler_errors"], ["package javax.servlet does not exist"])
        self.assertEqual(res["failed_tests"], ["SecurityConfigTest#loadsContext"])

    def test_evaluate_modernization_payload_combined_scores(self):
        payload = _sample_compliant_payload()
        repo_files = {
            "services/orders-api/src/SecurityConfig.java": (
                "package com.acme;\n\npublic class SecurityConfig extends WebSecurityConfigurerAdapter {\n}\n"
            )
        }
        out = evaluate_modernization_payload(payload, repo_files=repo_files)
        self.assertTrue(out["quality_gate_passed"])
        self.assertEqual(out["overall_score"], 1.0)
        self.assertEqual(out["failure_categories"], [])

    def test_langfuse_payload_workflow_scores_and_redacts_source(self):
        fake_lf = _FakeLangfuse()
        payload = _sample_compliant_payload()
        repo_files = {
            "services/orders-api/src/SecurityConfig.java": (
                "package com.acme;\n\npublic class SecurityConfig extends WebSecurityConfigurerAdapter {\n}\n"
            )
        }

        @contextmanager
        def fake_propagate(**kwargs):
            yield

        with patch("src.modernization_workflow._get_langfuse_client", return_value=fake_lf), patch(
            "src.modernization_workflow.propagate_attributes", side_effect=fake_propagate
        ):
            res = run_payload_evaluation_workflow(
                payload, repo_files=repo_files, environment="staging"
            )

        self.assertEqual(res["status"], "compliant")
        self.assertTrue(fake_lf.flushed)

        root_span = fake_lf.spans[0]
        score_names = {s["name"] for s in root_span.scores}
        self.assertEqual(
            score_names,
            {
                "scope_compliance",
                "evidence_grounding",
                "dependency_confidence_policy",
                "standards_and_constraint_adherence",
                "validation_outcome",
                "quality_gate_passed",
                "overall_quality_score",
            },
        )

        # Verify raw snippet/diff fields were redacted before being sent to Langfuse
        rec_span = next(s for s in fake_lf.spans if s.name == "ai-recommendation-snapshot")
        rec_output = rec_span.updates[-1]["output"]
        self.assertEqual(rec_output["finding"]["evidence"][0]["snippet"], "[REDACTED]")

    def test_quality_improvement_cycle_against_stage_payloads(self):
        bundle_path = Path(__file__).resolve().parent.parent / "data" / "stage_payloads.json"
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))

        with patch("src.modernization_workflow._get_langfuse_client", return_value=None):
            report = run_quality_improvement_cycle(
                baseline_payloads=bundle["baseline_runs"],
                improved_payloads=bundle["improved_runs"],
                repo_files=bundle["repo_files"],
            )

        self.assertEqual(report["baseline"]["summary"]["quality_gate_pass_rate"], 0.0)
        self.assertEqual(report["improved"]["summary"]["quality_gate_pass_rate"], 1.0)
        self.assertEqual(report["deltas"]["quality_gate_pass_rate"], 1.0)
        for metric, delta in report["deltas"]["metric_averages"].items():
            self.assertGreater(delta, 0.0, f"Expected positive improvement delta for {metric}")
        self.assertIsNotNone(report["improved"]["summary"]["cost_per_passing_run_usd"])


if __name__ == "__main__":
    unittest.main()
