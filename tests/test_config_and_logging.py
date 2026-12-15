"""Unit tests for centralized environment configuration and structured logging."""

import io
import json
import logging
import os
import unittest
from unittest.mock import patch

from src.config import get_settings
from src.logging_config import _HANDLER_MARKER, configure_logging, get_logger
from src.modernization_workflow import _safe_flush, _safe_update
from src.ollama_client import _resolve_model_name, _resolve_ollama_url, generate_recommendation_with_metrics


class ConfigAndLoggingTests(unittest.TestCase):
    def test_settings_defaults_and_env_overrides(self):
        env = {
            "OLLAMA_URL": "http://ollama.internal:11434/api/chat",
            "OLLAMA_MODEL": "qwen2.5-coder:7b",
            "OLLAMA_TIMEOUT_SECONDS": "45.5",
            "OLLAMA_MAX_RETRIES": "3",
            "LOG_LEVEL": "debug",
            "LOG_FORMAT": "json",
            "UI_HOST": "0.0.0.0",
            "UI_PORT": "9090",
            "GIT_CLONE_TIMEOUT_SECONDS": "60",
            "LANGFUSE_TRACING_ENABLED": "true",
            "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
            "LANGFUSE_SECRET_KEY": "sk-lf-test",
            "LANGFUSE_BASE_URL": "https://lf.example.com/",
            "LANGFUSE_TRACING_ENVIRONMENT": "staging",
        }
        with patch.dict(os.environ, env, clear=False):
            settings = get_settings(load_dotenv_file=False)

        self.assertEqual(settings.ollama_url, "http://ollama.internal:11434/api/chat")
        self.assertEqual(settings.ollama_model, "qwen2.5-coder:7b")
        self.assertEqual(settings.ollama_timeout_s, 45.5)
        self.assertEqual(settings.ollama_max_retries, 3)
        self.assertEqual(settings.log_level, "DEBUG")
        self.assertEqual(settings.log_format, "json")
        self.assertEqual(settings.ui_host, "0.0.0.0")
        self.assertEqual(settings.ui_port, 9090)
        self.assertEqual(settings.git_clone_timeout_s, 60)
        self.assertTrue(settings.langfuse_tracing_enabled)
        self.assertEqual(settings.langfuse_base_url, "https://lf.example.com")
        self.assertEqual(settings.langfuse_environment, "staging")

    def test_settings_validation_rejects_invalid_values(self):
        with patch.dict(os.environ, {"OLLAMA_TIMEOUT_SECONDS": "-5"}, clear=False):
            with self.assertRaises(ValueError):
                get_settings(load_dotenv_file=False)

        with patch.dict(os.environ, {"LOG_FORMAT": "xml"}, clear=False):
            with self.assertRaises(ValueError):
                get_settings(load_dotenv_file=False)

        with patch.dict(os.environ, {"UI_PORT": "70000"}, clear=False):
            with self.assertRaises(ValueError):
                get_settings(load_dotenv_file=False)

    def test_structured_json_logging_redacts_secrets_and_is_idempotent(self):
        stream = io.StringIO()
        root = logging.getLogger()
        original_level = root.level
        try:
            with patch.dict(os.environ, {"LOG_LEVEL": "INFO", "LOG_FORMAT": "json"}, clear=False):
                configure_logging(stream=stream, force=True)
                configure_logging(stream=stream)
                marker_handlers = [
                    h for h in root.handlers if getattr(h, _HANDLER_MARKER, False)
                ]
                self.assertEqual(len(marker_handlers), 1)

                test_logger = get_logger("src.test_logging")
                test_logger.info(
                    "Calling service with api_key='supersecretvalue'",
                    extra={
                        "workflow_execution_id": "exec-123",
                        "token_hint": "sk-abcdefghijklmnopqrstuvwxyz1234",
                    },
                )

            line = stream.getvalue().strip().splitlines()[-1]
            record = json.loads(line)
            self.assertEqual(record["level"], "INFO")
            self.assertEqual(record["logger"], "src.test_logging")
            self.assertEqual(record["workflow_execution_id"], "exec-123")
            self.assertIn("[REDACTED]", record["message"])
            self.assertNotIn("supersecretvalue", record["message"])
            self.assertEqual(record["token_hint"], "[REDACTED]")
        finally:
            for handler in list(root.handlers):
                if getattr(handler, _HANDLER_MARKER, False):
                    root.removeHandler(handler)
            root.setLevel(original_level)

    def test_ollama_client_respects_env_overrides(self):
        with patch.dict(
            os.environ,
            {
                "OLLAMA_URL": "http://127.0.0.1:22434/api/chat",
                "OLLAMA_MODEL": "qwen2.5-coder:14b",
                "OLLAMA_TIMEOUT_SECONDS": "12",
                "OLLAMA_MAX_RETRIES": "0",
            },
            clear=False,
        ):
            self.assertEqual(_resolve_ollama_url(), "http://127.0.0.1:22434/api/chat")
            self.assertEqual(_resolve_model_name(), "qwen2.5-coder:14b")

            valid_payload = json.dumps({
                "component": "react",
                "current": "18.2.0",
                "initial_recommended": "19.0.0",
                "recommended": "19.0.0",
                "reason": "Latest approved LTS/release.",
            })
            with patch(
                "src.ollama_client._request_ollama_with_usage",
                return_value=(valid_payload, {"input": 10, "output": 5, "total": 15}, None),
            ) as mock_req:
                res = generate_recommendation_with_metrics(
                    "react",
                    "18.2.0",
                    allowed_versions=[">=19.0.0"],
                )
            self.assertEqual(res["recommendation"]["recommended"], "19.0.0")
            self.assertEqual(mock_req.call_args.kwargs["timeout"], 12.0)

    def test_telemetry_helpers_log_warning_instead_of_failing_silently(self):
        class BrokenSpan:
            def update(self, **kwargs):
                raise RuntimeError("span update boom")

        class BrokenLangfuse:
            def flush(self):
                raise RuntimeError("flush boom")

        with self.assertLogs("src.telemetry", level="WARNING") as captured:
            _safe_update(BrokenSpan(), output={"status": "ok"})
            _safe_flush(BrokenLangfuse())

        joined = "\n".join(captured.output)
        self.assertIn("Langfuse span update failed", joined)
        self.assertIn("Langfuse telemetry flush failed", joined)


if __name__ == "__main__":
    unittest.main()
