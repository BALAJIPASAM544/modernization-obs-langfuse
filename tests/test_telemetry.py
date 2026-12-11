"""Unit tests for Langfuse TTFT, cost_details, prompt management, and environment telemetry."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
import unittest
from unittest.mock import patch

from src.modernization_workflow import _compute_cost_details, run_modernization_workflow
from src.ollama_client import build_langfuse_chat_prompt_payload, generate_recommendation_with_metrics


class _FakeResponse:
    def __init__(self, lines):
        self._lines = lines

    def raise_for_status(self):
        return None

    def iter_lines(self, decode_unicode=True):
        for line in self._lines:
            yield line


class _FakePromptClient:
    def __init__(self, name="modernization-recommendation", version=2):
        self.name = name
        self.version = version
        self.labels = ["prompt-b"]
        self.is_fallback = False

    def compile(self, **kwargs):
        return [
            {"role": "system", "content": "System prompt B"},
            {"role": "user", "content": f"Comp={kwargs['component_json']} Allowed={kwargs.get('allowed_json')}"},
        ]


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
    def __init__(self, prompt_client):
        self.prompt_client = prompt_client
        self.spans = []
        self.flushed = False

    def get_prompt(self, name, **kwargs):
        return self.prompt_client

    @contextmanager
    def start_as_current_observation(self, **kwargs):
        span = _FakeSpan(kwargs.get("name"), kwargs.get("as_type"), kwargs)
        self.spans.append(span)
        yield span

    def flush(self):
        self.flushed = True


class TelemetryTests(unittest.TestCase):
    def test_build_langfuse_chat_prompt_payload_converts_placeholders(self):
        payload = build_langfuse_chat_prompt_payload(include_policy_context=True)
        self.assertEqual(len(payload), 2)
        self.assertEqual(payload[0]["role"], "system")
        self.assertIn("{{component_json}}", payload[1]["content"])
        self.assertIn("{{current_json}}", payload[1]["content"])
        self.assertIn("{{allowed_json}}", payload[1]["content"])
        self.assertNotIn("$component_json", payload[1]["content"])

    def test_compute_cost_details_uses_rates_or_zero(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OLLAMA_INPUT_COST_PER_1M", None)
            os.environ.pop("OLLAMA_OUTPUT_COST_PER_1M", None)
            zero_cost = _compute_cost_details({"input": 1000, "output": 500, "total": 1500})
            self.assertEqual(zero_cost, {"input": 0.0, "output": 0.0, "total": 0.0})

        with patch.dict(
            os.environ,
            {"OLLAMA_INPUT_COST_PER_1M": "0.50", "OLLAMA_OUTPUT_COST_PER_1M": "1.50"},
        ):
            priced = _compute_cost_details({"input": 1_000_000, "output": 500_000, "total": 1_500_000})
            self.assertEqual(priced, {"input": 0.5, "output": 0.75, "total": 1.25})

    def test_streaming_captures_completion_start_time_and_usage(self):
        rec_payload = {
            "component": "springboot",
            "current": "2.3.12.RELEASE",
            "initial_recommended": "3.4.0",
            "matches_standards": False,
            "recommended": "4.2.0",
            "reason": "Selected 4.2.0 from allowed versions.",
        }
        raw_json = json.dumps(rec_payload)
        chunks = [
            json.dumps({"message": {"role": "assistant", "content": raw_json[:10]}, "done": False}),
            json.dumps({"message": {"role": "assistant", "content": raw_json[10:]}, "done": False}),
            json.dumps({
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "prompt_eval_count": 120,
                "eval_count": 45,
            }),
        ]

        with patch("src.ollama_client.requests.post", return_value=_FakeResponse(chunks)):
            out = generate_recommendation_with_metrics(
                component="springboot",
                current_version="2.3.12.RELEASE",
                allowed_versions=[">=4.2.0,<4.3.0"],
                prompt_client=_FakePromptClient(),
            )

        self.assertEqual(out["recommendation"]["recommended"], "4.2.0")
        self.assertEqual(out["metrics"]["usage_details"], {"input": 120, "output": 45, "total": 165})
        self.assertIsInstance(out["metrics"]["completion_start_time"], datetime)
        self.assertEqual(out["metrics"]["prompt_version"], "langfuse:modernization-recommendation:v2")

    def test_workflow_populates_prompt_cost_ttft_and_environment(self):
        fake_prompt = _FakePromptClient(name="modernization-recommendation", version=2)
        fake_lf = _FakeLangfuse(fake_prompt)
        ttft_dt = datetime.now(timezone.utc)
        mocked_gen = {
            "recommendation": {
                "component": "springboot",
                "current": "2.3.12.RELEASE",
                "initial_recommended": "3.4.0",
                "matches_standards": False,
                "recommended": "4.2.0",
                "reason": "Matched policy allowlist.",
            },
            "metrics": {
                "attempts": 1,
                "retries": 0,
                "usage_details": {"input": 200, "output": 50, "total": 250},
                "completion_start_time": ttft_dt,
                "prompt_version": "langfuse:modernization-recommendation:v2",
                "prompt_messages": [{"role": "user", "content": "compiled"}],
                "attempt_history": [],
            },
        }

        captured_attrs = {}

        @contextmanager
        def fake_propagate(**kwargs):
            captured_attrs.update(kwargs)
            yield

        with patch("src.modernization_workflow._get_langfuse_client", return_value=fake_lf), patch(
            "src.modernization_workflow.propagate_attributes", side_effect=fake_propagate
        ), patch(
            "src.modernization_workflow.generate_recommendation_with_metrics", return_value=mocked_gen
        ):
            res = run_modernization_workflow(
                "springboot",
                "2.3.12.RELEASE",
                prompt_label="prompt-b",
                environment="staging",
            )

        self.assertEqual(res["status"], "compliant")
        self.assertTrue(fake_lf.flushed)
        self.assertEqual(captured_attrs["environment"], "staging")

        gen_spans = [s for s in fake_lf.spans if s.as_type == "generation"]
        self.assertEqual(len(gen_spans), 1)
        gen_span = gen_spans[0]
        self.assertIs(gen_span.init_kwargs["prompt"], fake_prompt)
        last_update = gen_span.updates[-1]
        self.assertIs(last_update["prompt"], fake_prompt)
        self.assertEqual(last_update["completion_start_time"], ttft_dt)
        self.assertEqual(last_update["cost_details"], {"input": 0.0, "output": 0.0, "total": 0.0})
        self.assertEqual(last_update["usage_details"], {"input": 200, "output": 50, "total": 250})
        self.assertEqual(last_update["metadata"]["prompt_name"], "modernization-recommendation")
        self.assertEqual(last_update["metadata"]["langfuse_prompt_version"], 2)


if __name__ == "__main__":
    unittest.main()
