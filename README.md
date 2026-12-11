# AI Modernization Compliance & Langfuse Observability POC

Observability, deterministic policy compliance, Stage B/C/E evaluation, and controlled prompt experimentation for AI-assisted software modernization using local Ollama (`qwen2.5-coder:3b`) and Langfuse.

## Project Structure

```text
langfuse/
├── run_poc.py                  # Main CLI (mock, scan, live, compare, quality-cycle, publish-prompt)
├── run_prompt_experiment.py    # Controlled A/B prompt experiment runner (JSON/CSV/Markdown reports)
├── run_ui.py                   # Local web UI launcher for inputs + background Langfuse tracing
├── src/
│   ├── evaluator.py            # Deterministic version & code pattern evaluator
│   ├── stage_evaluators.py     # 5 Stage B/C/E evaluators (scope, evidence, dependency, standards, Stage E)
│   ├── modernization_workflow.py # Langfuse tracing, prompt management, redaction & quality cycles
│   ├── ollama_client.py        # Ollama streaming client, schema validation & prompt variants
│   ├── repo_scanner.py         # Local/Git repository manifest scanner
│   └── ui_server.py            # Stdlib HTTP server & background job runner for the web UI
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

## Quick Commands (Windows PowerShell)

```powershell
# 1. Run all unit tests (offline)
.\compliance\Scripts\python.exe -m unittest discover -s tests -p "test*.py" -v

# 2. Run deterministic mock evaluator suite
.\compliance\Scripts\python.exe run_poc.py --mode mock

# 3. Run Stage B/C/E 5-evaluator quality cycle
.\compliance\Scripts\python.exe run_poc.py --mode quality-cycle

# 4. Run live paired A/B prompt experiment (requires Ollama + Langfuse .env)
.\compliance\Scripts\python.exe run_prompt_experiment.py --experiment-id prompt-exp-live-02 --env local-poc

# 5. Launch the local input Web UI (runs workflows + Langfuse tracing in the background)
.\compliance\Scripts\python.exe run_ui.py --port 8080
```
