"""Unit tests verifying refactored prompts, schema validation, and authoritative evaluation."""

import json
import unittest
from unittest.mock import patch

from src.evaluator import check_recommendation
from src.modernization_workflow import run_modernization_workflow
from src.ollama_client import (
    _build_messages_and_version,
    _validate_recommendation,
    build_langfuse_chat_prompt_payload,
    generate_recommendation_with_metrics,
)


class PromptRefactorTests(unittest.TestCase):
    def test_all_prompt_variants_load_with_required_placeholders_and_no_hardcoding(self):
        base_msgs, base_ver = _build_messages_and_version(
            "springboot", "2.5.0", include_policy_context=False
        )
        prod_msgs, prod_ver = _build_messages_and_version(
            "springboot",
            "2.5.0",
            allowed_versions=[">=4.2.0,<4.3.0"],
            include_policy_context=True,
            prompt_variant="production",
        )
        cand_msgs, cand_ver = _build_messages_and_version(
            "springboot",
            "2.5.0",
            allowed_versions=[">=4.2.0,<4.3.0"],
            include_policy_context=True,
            prompt_variant="candidate",
        )

        self.assertEqual(len(base_msgs), 2)
        self.assertEqual(len(prod_msgs), 2)
        self.assertEqual(len(cand_msgs), 2)

        # Distinct version tags and content across baseline, production, and candidate
        self.assertEqual(len({base_ver, prod_ver, cand_ver}), 3)
        self.assertNotEqual(base_msgs[1]["content"], prod_msgs[1]["content"])
        self.assertNotEqual(prod_msgs[1]["content"], cand_msgs[1]["content"])

        # Baseline omits policy ranges; production and candidate include them
        self.assertNotIn("4.2.0", base_msgs[1]["content"])
        self.assertIn("springboot", base_msgs[1]["content"])
        self.assertIn("2.5.0", base_msgs[1]["content"])
        self.assertIn(">=4.2.0,<4.3.0", prod_msgs[1]["content"])
        self.assertIn(">=4.2.0,<4.3.0", cand_msgs[1]["content"])

        # No hardcoded compliance verdicts or numeric version anchoring in any prompt
        for msgs in (base_msgs, prod_msgs, cand_msgs):
            combined = f"{msgs[0]['content']}\n{msgs[1]['content']}"
            self.assertNotIn("matches_standards", combined)
            self.assertNotIn("3.4.0", combined)

        # Langfuse mustache payload preserves placeholders for all variants
        lf_base = build_langfuse_chat_prompt_payload(include_policy_context=False)
        lf_prod = build_langfuse_chat_prompt_payload(include_policy_context=True)
        lf_cand = build_langfuse_chat_prompt_payload(
            include_policy_context=True, prompt_variant="candidate"
        )
        for payload in (lf_base, lf_prod, lf_cand):
            self.assertIn("{{component_json}}", payload[1]["content"])
            self.assertIn("{{current_json}}", payload[1]["content"])
        self.assertNotIn("{{allowed_json}}", lf_base[1]["content"])
        self.assertIn("{{allowed_json}}", lf_prod[1]["content"])
        self.assertIn("{{allowed_json}}", lf_cand[1]["content"])

    def test_schema_validation_accepts_five_field_output_and_rejects_malformed(self):
        valid_five_field = {
            "component": "springboot",
            "current": "2.5.0",
            "initial_recommended": "3.2.0",
            "recommended": "4.2.0",
            "reason": "Upgrading to supported baseline; dependency compatibility unverified.",
        }
        _validate_recommendation(valid_five_field)

        # Missing required field
        missing_rec = dict(valid_five_field)
        missing_rec.pop("reason")
        with self.assertRaises(ValueError):
            _validate_recommendation(missing_rec)

        # Empty string field
        empty_rec = dict(valid_five_field, reason="   ")
        with self.assertRaises(ValueError):
            _validate_recommendation(empty_rec)

        # Malformed optional matches_standards type
        bad_bool = dict(valid_five_field, matches_standards="true")
        with self.assertRaises(ValueError):
            _validate_recommendation(bad_bool)

        # Invalid/range version string
        range_ver = dict(valid_five_field, recommended=">=4.2.0")
        with self.assertRaises(ValueError):
            _validate_recommendation(range_ver)

    def test_evaluator_is_authoritative_and_selects_permitted_alternative(self):
        # Even if an LLM claims matches_standards=True on an out-of-policy version, evaluator rejects it.
        out_of_policy = {
            "component": "springboot",
            "current": "2.5.0",
            "initial_recommended": "3.2.0",
            "matches_standards": True,
            "recommended": "3.2.0",
            "reason": "Claimed compliant without checking policy.",
        }
        eval_res = check_recommendation(out_of_policy)
        self.assertEqual(eval_res["status"], "non_compliant")
        self.assertEqual(eval_res["permittedAlternative"], "4.2.0")
        self.assertEqual(eval_res["initialEvaluation"]["status"], "non_compliant")

    def test_workflow_handles_malformed_llm_response_and_enforces_evaluator(self):
        # 1. Malformed JSON / missing fields handled safely as error
        with patch("src.modernization_workflow._get_langfuse_client", return_value=None), patch(
            "src.ollama_client._request_ollama_with_usage",
            return_value=('{"component": "springboot"}', None, None),
        ):
            err_res = run_modernization_workflow("springboot", "2.5.0")
        self.assertEqual(err_res["status"], "error")
        self.assertEqual(err_res["error_type"], "missing_required_fields")

        # 2. Out-of-policy LLM output is still marked non_compliant by workflow evaluator
        out_of_policy_json = json.dumps({
            "component": "springboot",
            "current": "2.5.0",
            "initial_recommended": "3.2.0",
            "recommended": "3.2.0",
            "reason": "General upgrade suggestion.",
        })
        with patch("src.modernization_workflow._get_langfuse_client", return_value=None), patch(
            "src.ollama_client._request_ollama_with_usage",
            return_value=(out_of_policy_json, {"input": 80, "output": 30, "total": 110}, None),
        ):
            res = run_modernization_workflow("springboot", "2.5.0", prompt_variant="candidate")
        self.assertEqual(res["status"], "non_compliant")
        self.assertEqual(res["evaluation"]["permittedAlternative"], "4.2.0")

        # 3. Direct call to generate_recommendation_with_metrics works with 5-field output
        with patch(
            "src.ollama_client._request_ollama_with_usage",
            return_value=(out_of_policy_json, {"input": 80, "output": 30, "total": 110}, None),
        ):
            gen = generate_recommendation_with_metrics(
                "springboot",
                "2.5.0",
                allowed_versions=[">=4.2.0,<4.3.0"],
                prompt_variant="candidate",
            )
        self.assertEqual(gen["recommendation"]["recommended"], "3.2.0")


if __name__ == "__main__":
    unittest.main()
