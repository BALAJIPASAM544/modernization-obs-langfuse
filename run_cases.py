
import json
from pathlib import Path

from evaluator import check_recommendation

CASES_PATH = Path(__file__).with_name("cases.json")

with CASES_PATH.open(encoding="utf-8") as file:
    cases = json.load(file)

passed = 0

for case in cases:
    recommendation = case["mock_recommendations"][0]

    result = check_recommendation(recommendation)

    actual = result["status"]
    expected = case["expected_status"]

    success = actual == expected

    if success:
        passed += 1

    print(
        f'{case["id"]} | Expected: {expected} | '
        f'Actual: {actual} | {"PASS" if success else "FAIL"}'
    )

    print(f'  Reason: {result["reason"]}')

print(f"\nSummary: {passed}/{len(cases)} passed")
