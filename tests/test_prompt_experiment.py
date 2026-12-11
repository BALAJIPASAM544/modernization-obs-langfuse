"""Automated unit tests for the paired prompt A/B experiment using mocked Ollama & Langfuse."""

from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import requests

from src.ollama_client import _build_messages_and_version
from run_prompt_experiment import run_prompt_experiment, write_experiment_reports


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

    def get_prompt(self, name, **kwargs):
        raise RuntimeError("No remote prompt in unit test")

    def create_prompt(self, **kwargs):
        raise RuntimeError("Skip remote prompt creation in unit test")

    @contextmanager
    def start_as_current_observation(self, **kwargs):
        span = _FakeSpan(kwargs.get("name"), kwargs.get("as_type"), kwargs)
        self.spans.append(span)
        yield span

    def flush(self):
        self.flushed = True


class PromptExperimentTests(unittest.TestCase):
    def test_prompt_variants_load_independently_without_changing_default(self):
        default_msgs, default_ver = _build_messages_and_version(
            "springboot", "2.5.0", allowed_versions=[">=4.2.0,<4.3.0"]
        )
        prod_msgs, prod_ver = _build_messages_and_version(
            "springboot", "2.5.0", allowed_versions=[">=4.2.0,<4.3.0"], prompt_variant="production"
        )
        cand_msgs, cand_ver = _build_messages_and_version(
            "springboot", "2.5.0", allowed_versions=[">=4.2.0,<4.3.0"], prompt_variant="candidate"
        )

        self.assertEqual(default_msgs, prod_msgs)
        self.assertEqual(default_ver, prod_ver)
        self.assertTrue(prod_ver.startswith("local-") or prod_ver.startswith("production-"))
        self.assertTrue(cand_ver.startswith("candidate-"))
        self.assertNotEqual(prod_msgs[1]["content"], cand_msgs[1]["content"])
        self.assertIn("grounded, transparent recommendations", cand_msgs[0]["content"])

    def test_paired_experiment_captures_improvements_regressions_errors_and_denominators(self):
        fake_lf = _FakeLangfuse()
        captured_trace_attrs = []

        @contextmanager
        def fake_propagate(**kwargs):
            captured_trace_attrs.append(kwargs)
            yield

        cases = [
            {"id": "c-improve", "component": "springboot", "current_version": "2.5.0", "source": "test"},
            {"id": "c-regress", "component": "react", "current_version": "18.2.0", "source": "test"},
            {"id": "c-error", "component": "nodejs", "current_version": "25.0.0", "source": "test"},
            {"id": "c-unknown", "component": "struts", "current_version": "2.3.37", "source": "test"},
        ]

        def fake_ollama_request(messages, timeout=180):
            sys_content = messages[0]["content"]
            usr_content = messages[-1]["content"]
            is_candidate = "grounded, transparent recommendations" in sys_content
            now = datetime.now(timezone.utc)
            usage = {"input": 100, "output": 40, "total": 140}

            # Case 1: springboot -> baseline overshoots to 4.3.0 (non_compliant), candidate picks 4.2.1 (compliant)
            if "springboot" in usr_content:
                rec_ver = "4.2.1" if is_candidate else "4.3.0"
                return (
                    json.dumps({
                        "component": "springboot",
                        "current": "2.5.0",
                        "initial_recommended": "3.4.0",
                        "matches_standards": False,
                        "recommended": rec_ver,
                        "reason": f"Selected {rec_ver}",
                    }),
                    usage,
                    now,
                )

            # Case 2: react -> baseline compliant (19.3.0), candidate regresses (19.4.0)
            if "react" in usr_content:
                rec_ver = "19.4.0" if is_candidate else "19.3.0"
                return (
                    json.dumps({
                        "component": "react",
                        "current": "18.2.0",
                        "initial_recommended": "19.0.0",
                        "matches_standards": False,
                        "recommended": rec_ver,
                        "reason": f"Selected {rec_ver}",
                    }),
                    usage,
                    now,
                )

            # Case 3: nodejs -> baseline hits timeout error, candidate returns compliant 24.0.0
            if "nodejs" in usr_content:
                if not is_candidate:
                    raise requests.Timeout("Simulated timeout")
                return (
                    json.dumps({
                        "component": "nodejs",
                        "current": "25.0.0",
                        "initial_recommended": "25.0.0",
                        "matches_standards": False,
                        "recommended": "24.0.0",
                        "reason": "Selected 24.0.0 from allowed LTS range.",
                    }),
                    usage,
                    now,
                )

            raise AssertionError(f"Unexpected prompt content: {usr_content}")

        with patch("src.modernization_workflow._get_langfuse_client", return_value=fake_lf), patch(
            "src.modernization_workflow.propagate_attributes", side_effect=fake_propagate
        ), patch("src.ollama_client._request_ollama_with_usage", side_effect=fake_ollama_request):
            report = run_prompt_experiment(
                cases=cases,
                experiment_id="exp-unit-001",
                environment="test-env",
            )

        self.assertEqual(report["experiment_constants"]["total_cases"], 4)
        self.assertEqual(report["experiment_constants"]["policy_pack_status"], "proposed")
        self.assertTrue(report["experiment_constants"]["advisory_only"])

        base_m = report["variants"]["baseline"]["metrics"]
        cand_m = report["variants"]["candidate"]["metrics"]

        # Verify errors and needs_review are NOT dropped from denominators!
        self.assertEqual(base_m["denominators"]["total_cases"], 4)
        self.assertEqual(base_m["denominators"]["llm_invoked_cases"], 3)
        self.assertEqual(base_m["status_counts"]["error"], 1)
        self.assertEqual(base_m["status_counts"]["needs_review"], 1)
        self.assertEqual(base_m["status_counts"]["compliant"], 1)
        self.assertEqual(base_m["status_counts"]["non_compliant"], 1)
        self.assertEqual(base_m["error_rate"], 0.25)

        self.assertEqual(cand_m["denominators"]["total_cases"], 4)
        self.assertEqual(cand_m["denominators"]["llm_invoked_cases"], 3)
        self.assertEqual(cand_m["status_counts"]["compliant"], 2)
        self.assertEqual(cand_m["status_counts"]["non_compliant"], 1)
        self.assertEqual(cand_m["status_counts"]["needs_review"], 1)
        self.assertEqual(cand_m["status_counts"]["error"], 0)

        # Honest reporting of both improvements (2) and regressions (1)
        comp = report["comparison"]
        self.assertEqual(comp["counts"], {"improved": 2, "regressed": 1, "unchanged": 1})
        self.assertEqual(
            {item["case_id"] for item in comp["improvements"]},
            {"c-improve", "c-error"},
        )
        self.assertEqual(comp["regressions"][0]["case_id"], "c-regress")

        # Separate Langfuse traces & tags captured for all 8 runs (4 cases x 2 variants)
        self.assertEqual(len(captured_trace_attrs), 8)
        self.assertTrue(any("variant:baseline" in attr["tags"] for attr in captured_trace_attrs))
        self.assertTrue(any("variant:candidate" in attr["tags"] for attr in captured_trace_attrs))
        self.assertTrue(all(attr["metadata"]["experiment_id"] == "exp-unit-001" for attr in captured_trace_attrs))

        # Write JSON, CSV, Markdown reports
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_experiment_reports(report, output_dir=tmp)
            self.assertTrue(Path(paths["json"]).is_file())
            self.assertTrue(Path(paths["csv"]).is_file())
            self.assertTrue(Path(paths["markdown"]).is_file())

            with Path(paths["csv"]).open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]["outcome_change"], "improved")
            self.assertEqual(rows[1]["outcome_change"], "regressed")


if __name__ == "__main__":
    unittest.main()
