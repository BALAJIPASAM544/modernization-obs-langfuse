
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluator import check_recommendation

CASES_PATH = PROJECT_ROOT / "data" / "cases.json"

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
