"""Unit tests for repository manifest scanning and Maven version compatibility."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.evaluator import check_recommendation
from src.modernization_workflow import run_repo_modernization_workflow
from src.repo_scanner import is_git_url, scan_repository


class RepoScannerTests(unittest.TestCase):
    def test_is_git_url_detection(self):
        self.assertTrue(is_git_url("https://github.com/shinyay/legacy-spring-boot-sample.git"))
        self.assertTrue(is_git_url("git@github.com:org/repo.git"))
        self.assertFalse(is_git_url("C:/repos/my-app"))
        self.assertFalse(is_git_url(""))

    def test_scans_fullstack_repo_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "sample-app"
            (root / "backend").mkdir(parents=True)
            (root / "frontend").mkdir(parents=True)
            (root / "frontend" / "node_modules" / "ignored-pkg").mkdir(parents=True)

            (root / "backend" / "pom.xml").write_text(
                """<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://maven.apache.org/POM/4.0.0">
  <modelVersion>4.0.0</modelVersion>
  <parent>
    <groupId>org.springframework.boot</groupId>
    <artifactId>spring-boot-starter-parent</artifactId>
    <version>2.3.12.RELEASE</version>
  </parent>
  <properties>
    <java.version>1.8</java.version>
    <springfox.version>2.9.2</springfox.version>
  </properties>
  <dependencies>
    <dependency>
      <groupId>io.springfox</groupId>
      <artifactId>springfox-swagger2</artifactId>
      <version>${springfox.version}</version>
    </dependency>
  </dependencies>
</project>
""",
                encoding="utf-8",
            )
            (root / "frontend" / "package.json").write_text(
                json.dumps({
                    "name": "sample-frontend",
                    "dependencies": {
                        "react": "^16.13.1",
                        "axios": "^1.11.0",
                    },
                }),
                encoding="utf-8",
            )
            (root / "frontend" / "node_modules" / "ignored-pkg" / "package.json").write_text(
                json.dumps({"name": "ignored", "dependencies": {"react": "18.0.0"}}),
                encoding="utf-8",
            )
            (root / "Dockerfile").write_text(
                "FROM node:12-alpine AS build\nFROM openjdk:8-jre-alpine\n",
                encoding="utf-8",
            )

            scan_mapped = scan_repository(str(root), include_unmapped=False)
            self.assertEqual(scan_mapped["project_name"], "sample-app")
            self.assertEqual(
                {(d["name"], d["version"]) for d in scan_mapped["dependencies"]},
                {
                    ("springboot", "2.3.12.RELEASE"),
                    ("react", "16.13.1"),
                    ("nodejs", "12.0.0"),
                },
            )
            self.assertIn("backend/pom.xml", scan_mapped["manifests_scanned"])
            self.assertIn("frontend/package.json", scan_mapped["manifests_scanned"])
            self.assertIn("Dockerfile", scan_mapped["manifests_scanned"])
            self.assertNotIn("frontend/node_modules/ignored-pkg/package.json", scan_mapped["manifests_scanned"])

            scan_all = scan_repository(str(root), include_unmapped=True)
            unmapped_names = {d["name"] for d in scan_all["unmapped_dependencies"]}
            self.assertTrue({"java", "springfox-swagger2", "axios"}.issubset(unmapped_names))
            all_names = {d["name"] for d in scan_all["dependencies"]}
            self.assertTrue({"springboot", "react", "nodejs", "java", "springfox-swagger2", "axios"}.issubset(all_names))

    def test_scans_gradle_and_dotnet_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "polyglot-app"
            root.mkdir()
            (root / "build.gradle").write_text(
                "plugins {\n    id 'org.springframework.boot' version '2.7.18'\n}\n",
                encoding="utf-8",
            )
            (root / "App.csproj").write_text(
                "<Project><PropertyGroup><TargetFramework>net8.0</TargetFramework></PropertyGroup></Project>",
                encoding="utf-8",
            )
            (root / "package.json").write_text(
                json.dumps({"dependencies": {"@angular/core": "~16.2.0"}}),
                encoding="utf-8",
            )

            scan = scan_repository(str(root))
            self.assertEqual(
                {(d["name"], d["version"]) for d in scan["dependencies"]},
                {
                    ("springboot", "2.7.18"),
                    ("dotnet", "8.0.0"),
                    ("angular", "16.2.0"),
                },
            )

    def test_evaluator_accepts_maven_release_current_version(self):
        result = check_recommendation({
            "component": "springboot",
            "current": "2.3.12.RELEASE",
            "recommended": "4.2.0",
        })
        self.assertEqual(result["status"], "compliant")
        self.assertEqual(result["versionChange"], "upgrade")

    def test_evaluator_still_rejects_prerelease_recommended_version(self):
        result = check_recommendation({
            "component": "springboot",
            "current": "2.3.12.RELEASE",
            "recommended": "3.3.0.M1",
        })
        self.assertEqual(result["status"], "needs_review")

    def test_run_repo_modernization_workflow_handles_bad_path(self):
        res = run_repo_modernization_workflow("Z:/nonexistent/repo/path")
        self.assertEqual(res["status"], "error")
        self.assertEqual(res["error_type"], "repo_scan_error")

    def test_run_repo_modernization_workflow_with_mocked_llm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "sb-repo"
            root.mkdir()
            (root / "pom.xml").write_text(
                """<project>
  <parent>
    <groupId>org.springframework.boot</groupId>
    <artifactId>spring-boot-starter-parent</artifactId>
    <version>2.3.12.RELEASE</version>
  </parent>
</project>""",
                encoding="utf-8",
            )

            def fake_llm(component, current_version, allowed_versions=None, include_policy_context=True):
                return {
                    "component": component,
                    "current": current_version,
                    "initial_recommended": "3.4.0",
                    "matches_standards": False,
                    "recommended": "4.2.0",
                    "reason": "Selected 4.2.0 from allowed versions.",
                }

            with patch("src.modernization_workflow._get_langfuse_client", return_value=None), patch(
                "src.modernization_workflow.generate_recommendation", side_effect=fake_llm
            ):
                res = run_repo_modernization_workflow(str(root))

            self.assertEqual(res["project_name"], "sb-repo")
            self.assertEqual(res["status"], "compliant")
            self.assertEqual(res["summary"]["compliant"], 1)
            self.assertEqual(res["scan"]["manifests_scanned"], ["pom.xml"])
            self.assertEqual(res["results"][0]["evaluation"]["versionChange"], "upgrade")


if __name__ == "__main__":
    unittest.main()
