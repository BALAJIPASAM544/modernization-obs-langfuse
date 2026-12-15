"""Unit tests for API authentication, security headers, and repository scanner hardening."""

import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import requests

from src.repo_scanner import scan_repository
from src.ui_server import RunJobManager, create_ui_server


class SecurityHardeningTests(unittest.TestCase):
    def setUp(self):
        self.manager = RunJobManager(max_workers=2)
        self.server = create_ui_server(host="127.0.0.1", port=0, job_manager=self.manager)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.manager.shutdown(wait=True)
        self.thread.join(timeout=2)

    def test_healthz_and_security_headers(self):
        health = requests.get(f"{self.base_url}/healthz", timeout=2)
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")
        self.assertEqual(health.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(health.headers.get("X-Frame-Options"), "DENY")
        self.assertEqual(health.headers.get("Referrer-Policy"), "no-referrer")

        html = requests.get(f"{self.base_url}/", timeout=2)
        self.assertEqual(html.status_code, 200)
        self.assertIn("default-src 'self'", html.headers.get("Content-Security-Policy", ""))

    def test_bearer_auth_enforced_when_ui_auth_token_configured(self):
        with patch.dict(os.environ, {"UI_AUTH_TOKEN": "top-secret-token"}, clear=False):
            # Healthz remains accessible without token for readiness probes
            health = requests.get(f"{self.base_url}/healthz", timeout=2)
            self.assertEqual(health.status_code, 200)

            # API endpoints require Bearer token
            unauth_cfg = requests.get(f"{self.base_url}/api/config?check_ollama=false", timeout=2)
            self.assertEqual(unauth_cfg.status_code, 401)
            self.assertEqual(unauth_cfg.headers.get("WWW-Authenticate"), "Bearer")

            wrong_auth = requests.post(
                f"{self.base_url}/api/scan",
                headers={"Authorization": "Bearer wrong-token"},
                json={"repo_target": "."},
                timeout=2,
            )
            self.assertEqual(wrong_auth.status_code, 401)

            authed_cfg = requests.get(
                f"{self.base_url}/api/config?check_ollama=false",
                headers={"Authorization": "Bearer top-secret-token"},
                timeout=2,
            )
            self.assertEqual(authed_cfg.status_code, 200)

    def test_internal_errors_do_not_leak_exception_details(self):
        with patch.object(self.manager, "submit", side_effect=RuntimeError("db password=secret")):
            resp = requests.post(
                f"{self.base_url}/api/runs",
                json={"mode": "single", "component": "react", "current_version": "18.2.0"},
                timeout=2,
            )
        self.assertEqual(resp.status_code, 500)
        self.assertEqual(resp.json(), {"error": "Internal server error."})

    def test_repo_allowed_roots_enforced_on_scanner_and_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            allowed_dir = Path(tmp) / "allowed" / "app"
            disallowed_dir = Path(tmp) / "forbidden" / "app"
            allowed_dir.mkdir(parents=True)
            disallowed_dir.mkdir(parents=True)
            (allowed_dir / "package.json").write_text('{"dependencies":{"react":"18.2.0"}}', encoding="utf-8")
            (disallowed_dir / "package.json").write_text('{"dependencies":{"react":"18.2.0"}}', encoding="utf-8")

            with patch.dict(os.environ, {"REPO_ALLOWED_ROOTS": str(Path(tmp) / "allowed")}, clear=False):
                ok = scan_repository(str(allowed_dir))
                self.assertEqual(ok["manifests_scanned"], ["package.json"])

                with self.assertRaises(PermissionError):
                    scan_repository(str(disallowed_dir))

                api_forbidden = requests.post(
                    f"{self.base_url}/api/scan",
                    json={"repo_target": str(disallowed_dir)},
                    timeout=2,
                )
                self.assertEqual(api_forbidden.status_code, 403)

    def test_xml_doctype_rejected_and_oversized_manifests_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "unsafe-xml"
            root.mkdir()
            (root / "pom.xml").write_text(
                """<?xml version="1.0"?>
<!DOCTYPE foo [<!ENTITY xxe "boom">]>
<project><parent><groupId>org.springframework.boot</groupId><artifactId>spring-boot-starter-parent</artifactId><version>2.7.0</version></parent></project>""",
                encoding="utf-8",
            )
            (root / "package.json").write_text(
                '{"dependencies": {"react": "' + ("18.2.0" + " " * 2000) + '"}}',
                encoding="utf-8",
            )

            with patch.dict(os.environ, {"SCANNER_MAX_FILE_BYTES": "1024"}, clear=False):
                scan = scan_repository(str(root))
            self.assertEqual(scan["manifests_scanned"], [])
            self.assertEqual(scan["dependencies"], [])

    def test_git_url_validation_and_safe_clone_invocation(self):
        with patch.dict(
            os.environ,
            {"GIT_ALLOWED_HOSTS": "github.com", "GIT_ALLOW_INSECURE_HTTP": "false"},
            clear=False,
        ):
            with self.assertRaises(PermissionError):
                scan_repository("http://github.com/org/repo.git")

            with self.assertRaises(PermissionError):
                scan_repository("https://evil.example.com/org/repo.git")

            with self.assertRaises(ValueError):
                scan_repository("--upload-pack=calc.git")

            class FakeProc:
                returncode = 0
                stdout = ""
                stderr = ""

            with patch("src.repo_scanner.subprocess.run", return_value=FakeProc()) as mock_run:
                res = scan_repository("https://github.com/org/repo.git")

            self.assertEqual(res["project_name"], "repo")
            cmd = mock_run.call_args.args[0]
            self.assertIn("--", cmd)
            self.assertEqual(cmd[cmd.index("--") + 1], "https://github.com/org/repo.git")
            self.assertEqual(mock_run.call_args.kwargs["env"].get("GIT_TERMINAL_PROMPT"), "0")

    def test_openapi_schema_docs_and_max_body_limit(self):
        schema_resp = requests.get(f"{self.base_url}/openapi.json", timeout=2)
        self.assertEqual(schema_resp.status_code, 200)
        schema = schema_resp.json()
        self.assertEqual(schema["info"]["title"], "AI Modernization Compliance API")
        self.assertIn("/api/runs", schema["paths"])
        self.assertIn("/api/scan", schema["paths"])
        self.assertIn("/healthz", schema["paths"])

        docs_resp = requests.get(f"{self.base_url}/docs", timeout=2)
        self.assertEqual(docs_resp.status_code, 200)

        with patch("src.ui_server.MAX_BODY_BYTES", 32):
            oversized = requests.post(
                f"{self.base_url}/api/runs",
                data='{"mode":"single","component":"react","current_version":"18.2.0"}',
                headers={"Content-Type": "application/json"},
                timeout=2,
            )
        self.assertEqual(oversized.status_code, 400)
        self.assertIn("Request body must be between 0 and 32 bytes", oversized.json()["error"])


if __name__ == "__main__":
    unittest.main()
