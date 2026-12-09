
# evaluator.py
import json
import re
from pathlib import Path

from packaging.specifiers import SpecifierSet
from packaging.version import Version, InvalidVersion

STANDARDS_PATH = Path(__file__).with_name("standards.json")

with STANDARDS_PATH.open(encoding="utf-8") as f:
    STANDARDS = json.load(f)


def normalize_name(value):
    """Make framework names comparable despite case, spaces, or punctuation."""
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def get_frameworks():
    """
    Expected policy-pack structure:
      standards["frameworks"] = {
        "springBoot": {
          "aliases": ["spring-boot"],
          "versionPolicy": {"allowedVersions": []},
          "rules": [...]
        }
      }
    Also accepts standards["technologyStandards"].
    """
    frameworks = STANDARDS.get("frameworks")

    if not isinstance(frameworks, dict):
        frameworks = STANDARDS.get("technologyStandards")

    if isinstance(frameworks, dict):
        return frameworks

    # Fallback: frameworks may be represented directly at root.
    return {
        key: value
        for key, value in STANDARDS.items()
        if isinstance(value, dict)
        and ("versionPolicy" in value or "rules" in value)
    }


def find_framework(component):
    requested = normalize_name(component)

    for key, framework in get_frameworks().items():
        # candidates = [key]
        # candidates.extend(framework.get("aliases", []))
        candidates = [key]

        display_name = framework.get("displayName")
        if display_name:
            candidates.append(display_name)

            candidates.extend(framework.get("aliases", []))

        if any(normalize_name(candidate) == requested for candidate in candidates):
            return key, framework

    return None, None


def version_matches(policy_entry, version):
    """
    Supports exact versions: '4.1.1'
    and specifiers: '>=4.1,<5.0'
    """
    try:
        parsed_version = Version(str(version))
        entry = str(policy_entry).strip()

        # Exact version string
        if not any(op in entry for op in ["<", ">", "=", "!", "~"]):
            return parsed_version == Version(entry)

        return parsed_version in SpecifierSet(entry)

    except (InvalidVersion, ValueError):
        return False


def check_recommendation(rec):
    component = rec.get("component")
    recommended = rec.get("recommended")

    if not component or not recommended:
        return {
            "status": "needs_review",
            "reason": "Recommendation is missing component or recommended version."
        }

    try:
        Version(str(recommended))
    except InvalidVersion:
        return {
            "status": "needs_review",
            "reason": f"Invalid version format: {recommended}"
        }

    key, framework = find_framework(component)

    if not framework:
        return {
            "status": "needs_review",
            "reason": f"{component} is not defined in the policy pack."
        }

    version_policy = framework.get("versionPolicy", {})

    allowed = (
        version_policy.get("allowedVersions")
        or version_policy.get("approvedVersions")
        or []
    )
    warning_versions = version_policy.get("warningVersions", [])

    # Empty approved list means policy has not been configured.
    if not allowed:
        return {
            "status": "needs_review",
            "framework": key,
            "reason": f"No approved versions configured for {key}."
        }

    if any(version_matches(entry, recommended) for entry in allowed):
        return {
            "status": "compliant",
            "framework": key,
            "reason": f"{key} {recommended} matches the configured allowlist."
        }

    if any(version_matches(entry, recommended) for entry in warning_versions):
        return {
            "status": "warning",
            "framework": key,
            "reason": f"{key} {recommended} matches a policy warning range."
        }

    return {
        "status": "non_compliant",
        "framework": key,
        "reason": (
            f"{key} {recommended} does not match configured "
            f"approved versions: {allowed}"
        )
    }


def check_all(recommendations):
    results = []

    for recommendation in recommendations:
        result = check_recommendation(recommendation)
        result["component"] = recommendation.get("component")
        result["recommended"] = recommendation.get("recommended")
        results.append(result)

    return results
