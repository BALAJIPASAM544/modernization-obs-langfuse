# Prompt Experiment Report: `prompt-exp-live-01`

## Experiment Constants & Governance
- **Model / Config:** `qwen2.5-coder:3b` (`temperature=0`, `max_retries=1`)
- **Dataset:** `C:\Users\bpasam\Documents\langfuse\experiment_cases.json` (`10` cases)
- **Evaluator:** `evaluator.py` v`1.1.0`
- **Policy Pack:** `org-modernization-baseline` (`status=proposed`, `advisory_only=True`)

## Summary Metrics (Explicit Denominators)
| Metric | Baseline (`production`) | Candidate (`candidate`) | Delta |
| :--- | :--- | :--- | :--- |
| Compliant / Total | 9/10 (90.0%) | 7/10 (70.0%) | -20.0% |
| Decisive Compliance (Compliant / Decisive) | 9/9 (100.0%) | 7/9 (77.8%) | -22.2% |
| Valid Structured Output (LLM-invoked) | 9/9 (100.0%) | 9/9 (100.0%) | +0.0% |
| Error Rate (Errors / Total) | 0/10 (0.0%) | 0/10 (0.0%) | +0.0% |
| Total Retries | 0 | 0 | +0 |
| Avg LLM Latency (ms) | 5839.32 | 5335.22 | -504.1 |
| Total Tokens | 4223 | 5840 | - |

## Paired Case Outcomes
- **Improved:** 0
- **Regressed:** 2
- **Unchanged:** 8

### Regressions
- `exp-01-springboot-legacy`: `compliant` (`rec=4.2.0`, err=None) -> `non_compliant` (`rec=3.0.0`, err=None`)
- `exp-02-springboot-maven-release`: `compliant` (`rec=4.2.0`, err=None) -> `non_compliant` (`rec=3.0.0`, err=None`)

## Per-Case Comparison
| Case | Component | Current | Baseline Status (Rec) | Candidate Status (Rec) | Change |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `exp-01-springboot-legacy` | `springboot` | `2.5.0` | `compliant` (`4.2.0`, r=0) | `non_compliant` (`3.0.0`, r=0) | **regressed** |
| `exp-02-springboot-maven-release` | `Spring Boot` | `2.3.12.RELEASE` | `compliant` (`4.2.0`, r=0) | `non_compliant` (`3.0.0`, r=0) | **regressed** |
| `exp-03-springboot-already-compliant` | `springboot` | `4.2.0` | `compliant` (`4.2.1`, r=0) | `compliant` (`4.2.1`, r=0) | **unchanged** |
| `exp-04-react-upgrade` | `react` | `18.2.0` | `compliant` (`19.3.1`, r=0) | `compliant` (`19.3.0`, r=0) | **unchanged** |
| `exp-05-react-already-compliant` | `React` | `19.3.0` | `compliant` (`19.3.1`, r=0) | `compliant` (`19.3.0`, r=0) | **unchanged** |
| `exp-06-angular-disjoint` | `angular` | `16.0.0` | `compliant` (`22.0.0`, r=0) | `compliant` (`22.0.0`, r=0) | **unchanged** |
| `exp-07-dotnet-alias` | `net` | `8.0.0` | `compliant` (`11.0.0`, r=0) | `compliant` (`10.0.0`, r=0) | **unchanged** |
| `exp-08-nodejs-upgrade` | `nodejs` | `20.11.0` | `compliant` (`26.0.0`, r=0) | `compliant` (`26.0.0`, r=0) | **unchanged** |
| `exp-09-nodejs-policy-gap` | `Node.js` | `25.0.0` | `compliant` (`26.0.0`, r=0) | `compliant` (`26.0.0`, r=0) | **unchanged** |
| `exp-10-struts-unknown` | `struts` | `2.3.37` | `needs_review` (`None`, r=0) | `needs_review` (`None`, r=0) | **unchanged** |

## Limitations & Notes
- Policy pack `org-modernization-baseline` is currently `proposed` (`advisory_only=True`).
- All totals include technical errors and fail-closed `needs_review` cases in the overall denominator.
