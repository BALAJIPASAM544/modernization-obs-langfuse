
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluator import check_recommendation

tests = [
    {
        "name": "Missing component",
        "input": {"recommended": "4.2.1"},
        "expected": "needs_review"
    },
    {
        "name": "Missing recommended version",
        "input": {"component": "springboot"},
        "expected": "needs_review"
    },
    {
        "name": "Unknown framework",
        "input": {
            "component": "struts",
            "recommended": "6.0"
        },
        "expected": "needs_review"
    },
    {
        "name": "Empty recommendation",
        "input": {},
        "expected": "needs_review"
    },
    {
        "name": "Invalid version",
        "input": {
            "component": "springboot",
            "recommended": "abc"
        },
        "expected": "needs_review"
    }
]

passed = 0

for test in tests:
    result = check_recommendation(test["input"])

    actual = result["status"]
    expected = test["expected"]

    success = actual == expected

    if success:
        passed += 1

    print(
        f'{test["name"]} | '
        f'Expected: {expected} | '
        f'Actual: {actual} | '
        f'{"PASS" if success else "FAIL"}'
    )

    print(f'  Reason: {result["reason"]}')

print(f"\nEdge cases: {passed}/{len(tests)} passed")
