from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluator import find_framework, check_recommendation

test_names=["spring-boot", "SpringBoot", "Spring Boot", "SpringBoot Framework", "Spring Boot Framework"]
for name in test_names:
    key,framework=find_framework(name)

    if framework:
        print(f"{name} matches framework key: {key}, displayName: {framework.get("displayName")}, aliases: {framework.get("aliases")}")
    else:
        print(f"{name}->NOT found in frameworks")



result=check_recommendation({
    "component": "Spring Boot",
    "recommended": "2.7.0"
})

print(result)