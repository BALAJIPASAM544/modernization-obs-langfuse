# AI Modernization Compliance & Langfuse Observability POC

Observability, deterministic policy compliance, Stage B/C/E evaluation, and controlled prompt experimentation for AI-assisted software modernization using local Ollama (`qwen2.5-coder:3b`) and Langfuse.

## Project Structure

```text
langfuse/
├── .github/
│   └── workflows/
│       └── ci.yml              # GitHub Actions CI (uv lock check, ruff, pytest, deterministic smoke checks)
├── pyproject.toml              # Project metadata, bounded dependencies, pytest & ruff config
├── uv.lock                     # Pinned transitive dependency lockfile
├── .python-version             # Pinned Python 3.12 runtime version
├── run_poc.py                  # Main CLI (mock, scan, live, compare, quality-cycle, publish-prompt)
├── run_prompt_experiment.py    # Controlled A/B prompt experiment runner (JSON/CSV/Markdown reports)
├── run_ui.py                   # Local web UI launcher for inputs + background Langfuse tracing
├── src/
│   ├── config.py               # Environment-driven configuration & shared defaults
│   ├── logging_config.py       # Structured text/JSON logging with secret redaction
│   ├── evaluator.py            # Deterministic version & code pattern evaluator
│   ├── stage_evaluators.py     # 5 Stage B/C/E evaluators (scope, evidence, dependency, standards, Stage E)
│   ├── stage_workflow.py       # Stage B/C/E evaluation & quality improvement cycle runners
│   ├── redaction.py            # Telemetry secret & source snippet redaction
│   ├── telemetry.py            # Langfuse client, prompt management, cost & safe span wrappers
│   ├── modernization_workflow.py # End-to-end modernization workflow orchestration
│   ├── ollama_client.py        # Ollama streaming client, schema validation & prompt variants
│   ├── repo_scanner.py         # Local/Git repository manifest scanner
│   └── ui_server.py            # FastAPI + Uvicorn web UI/API server & worker pool
├── ui/
│   └── index.html              # Single-page input UI
├── config/
│   └── standards.json          # Organizational version allowlists, rules, enforcement & audit policy
├── data/
│   ├── cases.json              # Deterministic mock cases
│   ├── experiment_cases.json   # Paired prompt A/B experiment dataset
│   └── stage_payloads.json     # Sample Stage B/C/E baseline vs. improved payloads
├── prompts/
│   ├── recommendation_system.txt
│   ├── recommendation_user.txt
│   ├── baseline_recommendation_system.txt
│   ├── baseline_recommendation_user.txt
│   └── variants/
│       ├── candidate_recommendation_system.txt
│       └── candidate_recommendation_user.txt
├── tests/
│   ├── test_prompt_experiment.py
│   ├── test_repo_scanner.py
│   ├── test_stage_evaluators.py
│   ├── test_telemetry.py
│   └── manual/                 # Standalone manual smoke scripts
├── reports/                    # Generated experiment outputs (JSON, CSV, Markdown)
└── docs/                       # Research notes & architecture diagrams
```

## Reproducible Setup & Verification

Requires Python `3.12` (pinned in `.python-version`) and [uv](https://docs.astral.sh/uv/) (or `pip` with `pyproject.toml`).

```powershell
# Install exact locked runtime + dev dependencies into .venv
uv sync --frozen

# Verify lockfile, linter, unit tests, and deterministic smoke suites
uv lock --check
uv run --no-sync ruff check .
uv run --no-sync pytest
uv run --no-sync python run_poc.py --mode mock
uv run --no-sync python run_poc.py --mode quality-cycle
```

## Quick Commands (Windows PowerShell)

```powershell
# 1. Run all unit tests (offline)
uv run --no-sync pytest

# 2. Run deterministic mock evaluator suite
uv run --no-sync python run_poc.py --mode mock

# 3. Run Stage B/C/E 5-evaluator quality cycle
uv run --no-sync python run_poc.py --mode quality-cycle

# 4. Run live paired A/B prompt experiment (requires Ollama + Langfuse .env)
uv run --no-sync python run_prompt_experiment.py --experiment-id prompt-exp-live-02 --env local-poc

# 5. Launch the FastAPI + Uvicorn Web UI & OpenAPI docs (/docs)
uv run --no-sync python run_ui.py --port 8080
```
