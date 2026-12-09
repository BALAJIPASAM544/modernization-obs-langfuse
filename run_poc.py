
# run_poc.py
import json
from pathlib import Path

from workflow import run, lf

CASES_PATH = Path(__file__).with_name("cases.json")

with CASES_PATH.open(encoding="utf-8") as f:
    cases = json.load(f)

matched = 0

for case in cases:
    results = run(case)
    actual_statuses = [result["status"] for result in results]

    if "expected_statuses" in case:
        expected_statuses = case["expected_statuses"]
        match = actual_statuses == expected_statuses
        actual_display = actual_statuses
        expected_display = expected_statuses
    else:
        expected = case["expected_status"]
        actual = actual_statuses[0] if len(actual_statuses) == 1 else None
        match = actual == expected
        actual_display = actual
        expected_display = expected

    if match:
        matched += 1

    print(
        f'{case["id"]:24} '
        f'expected={expected_display} '
        f'got={actual_display} '
        f'{"PASS" if match else "FAIL"}'
    )

print(f"\nResult: {matched}/{len(cases)} tests passed")

lf.flush()
