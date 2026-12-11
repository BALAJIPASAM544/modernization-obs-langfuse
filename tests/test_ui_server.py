"""Unit tests for the local modernization UI server and background job execution."""

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import requests

from src.ui_server import RunJobManager, create_ui_server, normalize_run_request


class UIServerTests(unittest.TestCase):
    def setUp(self):
        self.manager = RunJobManager()
        self.server = create_ui_server(host="127.0.0.1", port=0, job_manager=self.manager)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def _wait_for_job(self, job_id, timeout=5.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            resp = requests.get(f"{self.base_url}/api/runs/{job_id}", timeout=2)
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            if data["status"] in {"completed", "failed"}:
                return data
            time.sleep(0.05)
        self.fail(f"Timed out waiting for job {job_id}")

    def test_serves_html_and_config(self):
        html_resp = requests.get(f"{self.base_url}/", timeout=2)
        self.assertEqual(html_resp.status_code, 200)
        self.assertIn("AI Modernization Compliance UI", html_resp.text)

        cfg_resp = requests.get(f"{self.base_url}/api/config?check_ollama=false", timeout=2)
        self.assertEqual(cfg_resp.status_code, 200)
        cfg = cfg_resp.json()
        fw_ids = {fw["id"] for fw in cfg["frameworks"]}
        self.assertTrue({"springboot", "react", "angular", "dotnet", "nodejs"}.issubset(fw_ids))
        self.assertIn("langfuse", cfg)
        self.assertIn("ollama", cfg)

    def test_single_mode_runs_in_background_and_returns_telemetry(self):
        def fake_llm(component, current_version, allowed_versions=None, include_policy_context=True):
            return {
                "component": component,
                "current": current_version,
                "initial_recommended": "3.4.0",
                "recommended": "4.2.0",
                "reason": "Selected 4.2.0 from configured policy ranges.",
            }

        with patch("src.modernization_workflow._get_langfuse_client", return_value=None), patch(
            "src.modernization_workflow.generate_recommendation", side_effect=fake_llm
        ):
            post_resp = requests.post(
                f"{self.base_url}/api/runs",
                json={
                    "mode": "single",
                    "component": "springboot",
                    "current_version": "2.5.0",
                    "session_id": "ui-test-session",
                    "user_id": "tester",
                    "include_policy_context": True,
                },
                timeout=2,
            )
            self.assertEqual(post_resp.status_code, 202)
            submitted = post_resp.json()
            self.assertEqual(submitted["session_id"], "ui-test-session")

            done = self._wait_for_job(submitted["job_id"])
            self.assertEqual(done["status"], "completed")
            self.assertEqual(done["result"]["status"], "compliant")
            self.assertEqual(done["result"]["recommendation"]["recommended"], "4.2.0")
            self.assertIn("telemetry", done["result"])

            list_resp = requests.get(f"{self.base_url}/api/runs", timeout=2)
            self.assertEqual(list_resp.status_code, 200)
            runs = list_resp.json()["runs"]
            self.assertEqual(runs[0]["job_id"], submitted["job_id"])
            self.assertEqual(runs[0]["outcome_status"], "compliant")

    def test_scan_and_repo_mode_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "demo-repo"
            root.mkdir()
            (root / "package.json").write_text(
                json.dumps({"dependencies": {"react": "^18.2.0"}}),
                encoding="utf-8",
            )

            scan_resp = requests.post(
                f"{self.base_url}/api/scan",
                json={"repo_target": str(root), "include_unmapped": False},
                timeout=2,
            )
            self.assertEqual(scan_resp.status_code, 200)
            scan_data = scan_resp.json()
            self.assertEqual(scan_data["project_name"], "demo-repo")
            self.assertEqual(scan_data["manifests_scanned"], ["package.json"])

            def fake_llm(component, current_version, allowed_versions=None, include_policy_context=True):
                return {
                    "component": component,
                    "current": current_version,
                    "initial_recommended": "19.3.0",
                    "recommended": "19.3.0",
                    "reason": "Target aligns with allowed policy.",
                }

            with patch("src.modernization_workflow._get_langfuse_client", return_value=None), patch(
                "src.modernization_workflow.generate_recommendation", side_effect=fake_llm
            ):
                run_resp = requests.post(
                    f"{self.base_url}/api/runs",
                    json={"mode": "repo", "repo_target": str(root)},
                    timeout=2,
                )
                self.assertEqual(run_resp.status_code, 202)
                done = self._wait_for_job(run_resp.json()["job_id"])
                self.assertEqual(done["status"], "completed")
                self.assertEqual(done["result"]["status"], "compliant")
                self.assertEqual(done["result"]["scan"]["manifests_scanned"], ["package.json"])
                self.assertIn("telemetry", done["result"]["results"][0])

    def test_project_mode_and_validation_errors(self):
        bad_resp = requests.post(
            f"{self.base_url}/api/runs",
            json={"mode": "single", "component": ""},
            timeout=2,
        )
        self.assertEqual(bad_resp.status_code, 400)
        self.assertIn("error", bad_resp.json())

        with self.assertRaises(ValueError):
            normalize_run_request({"mode": "project", "dependencies": []})

        def fake_llm(component, current_version, allowed_versions=None, include_policy_context=True):
            return {
                "component": component,
                "current": current_version,
                "initial_recommended": "24.0.0",
                "recommended": "24.0.0",
                "reason": "LTS release.",
            }

        with patch("src.modernization_workflow._get_langfuse_client", return_value=None), patch(
            "src.modernization_workflow.generate_recommendation", side_effect=fake_llm
        ):
            proj_resp = requests.post(
                f"{self.base_url}/api/runs",
                json={
                    "mode": "project",
                    "project_name": "custom-ui-proj",
                    "dependencies": [{"name": "nodejs", "version": "20.11.0"}],
                },
                timeout=2,
            )
            self.assertEqual(proj_resp.status_code, 202)
            done = self._wait_for_job(proj_resp.json()["job_id"])
            self.assertEqual(done["status"], "completed")
            self.assertEqual(done["result"]["project_name"], "custom-ui-proj")
            self.assertEqual(done["result"]["status"], "compliant")


if __name__ == "__main__":
    unittest.main()
