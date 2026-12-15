
# evaluator.py
import json
import re

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from src.config import SECRET_PATTERNS, get_settings

EVALUATOR_VERSION = "1.1.0"
STANDARDS_PATH = get_settings().standards_path

with STANDARDS_PATH.open(encoding="utf-8") as f:
    STANDARDS = json.load(f)

CODE_FIELDS = ("code", "snippet", "patch", "diff", "changes")
CODE_RULE_CHECKS = (
    (
        "REACT-002",
        re.compile(r"dangerouslySetInnerHTML"),
        "Code snippet uses dangerouslySetInnerHTML without verified sanitization.",
    ),
    (
        "ANG-002",
        re.compile(r"bypassSecurityTrust(?:Html|Script|Style|Url|ResourceUrl)"),
        "Code snippet uses Angular security sanitization bypass APIs.",
    ),
    (
        "NODE-002",
        re.compile(r"shell\s*:\s*true|child_process\.exec\s*\("),
        "Code snippet uses potentially unsafe shell command execution.",
    ),
    (
        "SB-004",
        re.compile(r"(?is)\b(?:SELECT|INSERT|UPDATE|DELETE)\b[^;\n]*['\"]\s*\+"),
        "Code snippet appears to concatenate strings into a SQL statement.",
    ),
)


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
        candidates = [key]

        display_name = framework.get("displayName")
        if display_name:
            candidates.append(display_name)

        candidates.extend(framework.get("aliases", []))

        if any(normalize_name(candidate) == requested for candidate in candidates):
            return key, framework

    return None, None


def is_valid_policy_entry(policy_entry):
    """Return True if policy_entry is a valid PEP 440 version or specifier."""
    if not isinstance(policy_entry, str) or not policy_entry.strip():
        return False

    entry = policy_entry.strip()
    try:
        if not any(op in entry for op in ("<", ">", "=", "!", "~")):
            Version(entry)
        else:
            SpecifierSet(entry)
        return True
    except (InvalidVersion, InvalidSpecifier):
        return False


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


def get_applicable_rules(framework_key, framework):
    """Collect globalRules applying to framework_key and framework-specific rules."""
    rules = []
    for rule in STANDARDS.get("globalRules", []):
        applies_to = rule.get("appliesTo", [])
        if not applies_to or framework_key in applies_to:
            rules.append(rule)

    rules.extend(framework.get("rules", []))
    return rules


def extract_allowed_versions(framework):
    """Extract valid target version ranges from a resolved framework policy."""
    if not isinstance(framework, dict):
        return []
    version_policy = framework.get("versionPolicy")
    if not isinstance(version_policy, dict):
        return []
    raw_allowed = (
        version_policy.get("allowedVersions")
        or version_policy.get("approvedVersions")
        or []
    )
    if not isinstance(raw_allowed, list) or not raw_allowed:
        return []
    if not all(is_valid_policy_entry(entry) for entry in raw_allowed):
        return []
    return [entry.strip() for entry in raw_allowed]


def get_unknown_policy_status(framework=None):
    """Determine fail-closed status for unknown frameworks/versions from standards."""
    if isinstance(framework, dict):
        vp_unknown = framework.get("versionPolicy", {}).get("unknownVersionResult")
        if vp_unknown:
            return vp_unknown
    return STANDARDS.get("enforcement", {}).get("onUnknownPolicyOrVersion", "needs_review")


_get_unknown_status = get_unknown_policy_status


def get_governance_metadata():
    """Return concise, filterable governance metadata from standards.json and evaluator."""
    policy_pack = STANDARDS.get("policyPack", {})
    enforcement = STANDARDS.get("enforcement", {})
    advisory_only = bool(
        enforcement.get("automatedChecksAreAdvisoryUntilApproved", False)
        or policy_pack.get("approvalRequiredBeforeEnforcement", False)
    )
    meta = {
        "evaluator_version": EVALUATOR_VERSION,
        "advisory_only": advisory_only,
    }
    if policy_pack.get("id"):
        meta["policy_pack_id"] = str(policy_pack["id"])
    if policy_pack.get("status"):
        meta["policy_pack_status"] = str(policy_pack["status"])
    if STANDARDS.get("schemaVersion"):
        meta["policy_schema_version"] = str(STANDARDS["schemaVersion"])
    return meta


def _build_audit_metadata(framework_key=None, framework=None, rule_ids=None, evidence=None):
    """Build audit and governance metadata per standards['audit'] and policyPack."""
    audit_cfg = STANDARDS.get("audit", {})
    policy_pack = STANDARDS.get("policyPack", {})
    enforcement = STANDARDS.get("enforcement", {})

    meta = {
        "advisoryOnly": bool(
            enforcement.get("automatedChecksAreAdvisoryUntilApproved", False)
            or policy_pack.get("approvalRequiredBeforeEnforcement", False)
        )
    }

    if audit_cfg.get("recordEvaluatorVersion", True):
        meta["evaluatorVersion"] = EVALUATOR_VERSION

    if audit_cfg.get("recordPolicyPackVersion", True) and policy_pack:
        meta["policyPack"] = {
            "id": policy_pack.get("id"),
            "schemaVersion": STANDARDS.get("schemaVersion"),
            "status": policy_pack.get("status"),
        }

    if audit_cfg.get("recordRuleId", True) and rule_ids:
        meta["ruleIds"] = list(dict.fromkeys(rule_ids))

    if isinstance(framework, dict):
        vp = framework.get("versionPolicy", {})
        if vp.get("sourceOfTruth"):
            meta["sourceOfTruth"] = vp["sourceOfTruth"]
        if vp.get("lastVerified"):
            meta["lastVerified"] = vp["lastVerified"]

    if audit_cfg.get("recordEvidenceSnippet", True) and evidence:
        meta["evidence"] = evidence

    return meta


def _parse_release_version(raw_version):
    """Parse a version string and reject pre-release/dev versions for strict policy checks."""
    text = str(raw_version).strip()
    parsed = Version(text)
    if parsed.is_prerelease or parsed.is_devrelease:
        raise InvalidVersion(f"Pre-release or dev version is not permitted: {text}")
    return parsed


def _parse_current_version(raw_version):
    """Parse a current version string, tolerating Maven/Java GA suffixes like .RELEASE."""
    text = str(raw_version).strip()
    cleaned = re.sub(r"[.-](?:RELEASE|GA|FINAL)$", "", text, flags=re.IGNORECASE)
    return Version(cleaned)


def _policy_versions_label():
    """Return accurate policy-version wording reflecting approval status."""
    policy_pack = STANDARDS.get("policyPack", {})
    enforcement = STANDARDS.get("enforcement", {})
    advisory_only = bool(
        enforcement.get("automatedChecksAreAdvisoryUntilApproved", False)
        or policy_pack.get("approvalRequiredBeforeEnforcement", False)
        or policy_pack.get("status") != "approved"
    )
    return "configured policy versions" if advisory_only else "configured approved versions"


def _select_permitted_alternative(allowed):
    """Select a deterministic concrete version satisfying the configured policy allowlist."""
    for entry in allowed:
        text = str(entry).strip()
        if not any(op in text for op in ("<", ">", "=", "!", "~")):
            if version_matches(text, text):
                return text
        for spec_part in text.split(","):
            part = spec_part.strip()
            if part.startswith((">=", "==")):
                candidate = part[2:].strip()
                if version_matches(text, candidate):
                    return candidate
    return None


def _evaluate_version_policy(version_str, framework_key, allowed, warning_versions):
    """Evaluate a parsed release version string against allowed and warning lists."""
    if any(version_matches(entry, version_str) for entry in allowed):
        return (
            "compliant",
            f"{framework_key} {version_str} matches the configured allowlist.",
        )

    if any(version_matches(entry, version_str) for entry in warning_versions):
        return (
            "warning",
            f"{framework_key} {version_str} matches a policy warning range.",
        )

    return (
        "non_compliant",
        f"{framework_key} {version_str} does not match {_policy_versions_label()}: {allowed}",
    )


def _check_rule_patterns(rec, applicable_rules):
    """Run deterministic pattern checks for global and framework security/quality rules."""
    rules_by_id = {rule["id"]: rule for rule in applicable_rules if "id" in rule}
    violations = []
    redact_secrets = STANDARDS.get("audit", {}).get("avoidRecordingSecretsOrSensitiveSource", True)

    # Check secret patterns across code fields and reason text.
    if "GEN-SEC-001" in rules_by_id:
        for field in (*CODE_FIELDS, "reason"):
            value = rec.get(field)
            if isinstance(value, str):
                for pattern in SECRET_PATTERNS:
                    if pattern.search(value):
                        rule = rules_by_id["GEN-SEC-001"]
                        violations.append({
                            "ruleId": "GEN-SEC-001",
                            "title": rule.get("title"),
                            "severity": rule.get("severity", "critical"),
                            "field": field,
                            "reason": "Potential hardcoded secret or credential detected.",
                            "evidence": "[REDACTED]" if redact_secrets else field,
                            "remediation": rule.get("remediation"),
                        })
                        break

    # Check code-only anti-patterns when code/snippet/diff fields are supplied.
    for field in CODE_FIELDS:
        value = rec.get(field)
        if not isinstance(value, str) or not value.strip():
            continue
        for rule_id, pattern, message in CODE_RULE_CHECKS:
            if rule_id in rules_by_id and pattern.search(value):
                rule = rules_by_id[rule_id]
                violations.append({
                    "ruleId": rule_id,
                    "title": rule.get("title"),
                    "severity": rule.get("severity", "high"),
                    "field": field,
                    "reason": message,
                    "evidence": "[REDACTED]" if redact_secrets else f"{field} matched {rule_id}",
                    "remediation": rule.get("remediation"),
                })

    return violations


def _enforcement_action(severity):
    """Map highest violation severity to standards['enforcement'] action."""
    enforcement = STANDARDS.get("enforcement", {})
    if severity == "critical":
        return enforcement.get("onCriticalViolation", "flag_and_block_poc_acceptance")
    if severity == "high":
        return enforcement.get("onHighViolation", "flag_for_review")
    return "flag_for_review"


def check_recommendation(rec):
    if not isinstance(rec, dict):
        return {
            "status": _get_unknown_status(),
            "reason": "Recommendation must be a JSON object.",
            "audit": _build_audit_metadata(),
        }

    component = rec.get("component")
    recommended = rec.get("recommended")

    if not component or not recommended:
        return {
            "status": _get_unknown_status(),
            "reason": "Recommendation is missing component or recommended version.",
            "audit": _build_audit_metadata(),
        }

    try:
        parsed_recommended = _parse_release_version(recommended)
    except InvalidVersion:
        return {
            "status": _get_unknown_status(),
            "reason": f"Invalid version format: {recommended}",
            "audit": _build_audit_metadata(),
        }

    version_change = None
    if rec.get("current") is not None and str(rec.get("current")).strip():
        try:
            parsed_current = _parse_current_version(rec["current"])
            if parsed_recommended > parsed_current:
                version_change = "upgrade"
            elif parsed_recommended == parsed_current:
                version_change = "same"
            else:
                version_change = "downgrade"
        except InvalidVersion:
            return {
                "status": _get_unknown_status(),
                "reason": f"Invalid current version format: {rec.get('current')}",
                "audit": _build_audit_metadata(),
            }

    key, framework = find_framework(component)

    if not framework:
        return {
            "status": _get_unknown_status(),
            "reason": f"{component} is not defined in the policy pack.",
            "audit": _build_audit_metadata(),
        }

    version_policy = framework.get("versionPolicy", {})
    allowed = (
        version_policy.get("allowedVersions")
        or version_policy.get("approvedVersions")
        or []
    )
    warning_versions = version_policy.get("warningVersions", [])
    applicable_rules = get_applicable_rules(key, framework)
    version_rules = [
        rule
        for rule in applicable_rules
        if rule.get("category") in {"framework_version", "runtime_version"}
        or rule.get("validation", {}).get("type") == "version_allowlist"
    ]
    version_rule_ids = [rule["id"] for rule in version_rules if "id" in rule]

    # Empty or invalid allowlist fails closed per standards.
    if not allowed or not all(is_valid_policy_entry(entry) for entry in allowed):
        return {
            "status": _get_unknown_status(framework),
            "framework": key,
            "reason": f"No valid target versions configured for {key}.",
            "audit": _build_audit_metadata(key, framework, version_rule_ids),
        }

    recommended_str = str(recommended).strip()
    version_status, version_reason = _evaluate_version_policy(
        recommended_str, key, allowed, warning_versions
    )

    violations = _check_rule_patterns(rec, applicable_rules)

    # Check supply-chain rule GEN-SUPPLY-001 against optional dependency lists.
    if isinstance(rec.get("dependencies"), list):
        for dep in rec["dependencies"]:
            if not isinstance(dep, dict):
                continue
            dep_name = dep.get("name") or dep.get("component")
            dep_ver = dep.get("version") or dep.get("recommended")
            if dep_name and dep_ver:
                dep_eval = check_recommendation({"component": dep_name, "recommended": dep_ver})
                if dep_eval["status"] != "compliant":
                    violations.append({
                        "ruleId": "GEN-SUPPLY-001",
                        "title": "Approved Dependencies Only",
                        "severity": "high",
                        "field": "dependencies",
                        "reason": f"Dependency {dep_name} {dep_ver}: {dep_eval['reason']}",
                        "evidence": f"{dep_name}=={dep_ver}",
                    })

    # If the LLM supplied an unguided initial_recommended version, evaluate it too for tracing.
    initial_evaluation = None
    if rec.get("initial_recommended") is not None and str(rec.get("initial_recommended")).strip():
        initial_str = str(rec["initial_recommended"]).strip()
        try:
            _parse_release_version(initial_str)
            init_status, init_reason = _evaluate_version_policy(
                initial_str, key, allowed, warning_versions
            )
        except InvalidVersion:
            init_status = _get_unknown_status(framework)
            init_reason = f"Invalid initial version format: {initial_str}"
        initial_evaluation = {
            "version": initial_str,
            "status": init_status,
            "reason": init_reason,
        }

    # Combine version policy outcome with any rule violations.
    final_status = version_status
    final_reason = version_reason
    violated_rule_ids = []
    all_violations = list(violations)

    if version_status == "non_compliant":
        if version_rules:
            for rule in version_rules:
                rule_id = rule.get("id")
                if not rule_id:
                    continue
                violated_rule_ids.append(rule_id)
                all_violations.insert(0, {
                    "ruleId": rule_id,
                    "title": rule.get("title"),
                    "severity": rule.get("severity", "high"),
                    "field": "recommended",
                    "reason": version_reason,
                    "evidence": f"{key}=={recommended_str}",
                    "remediation": rule.get("remediation"),
                })
        else:
            violated_rule_ids.append("VERSION-ALLOWLIST")
            all_violations.insert(0, {
                "ruleId": "VERSION-ALLOWLIST",
                "title": "Configured Version Allowlist",
                "severity": "high",
                "field": "recommended",
                "reason": version_reason,
                "evidence": f"{key}=={recommended_str}",
            })

    if violations:
        final_status = "non_compliant"
        violated_rule_ids.extend(v["ruleId"] for v in violations)
        violation_summary = "; ".join(f"{v['ruleId']}: {v['reason']}" for v in violations)
        if version_status == "compliant":
            final_reason = f"Policy rule violation(s) detected — {violation_summary}"
        else:
            final_reason = f"{version_reason} Additional violation(s): {violation_summary}"

    has_code_fields = any(
        isinstance(rec.get(field), str) and rec.get(field).strip()
        for field in CODE_FIELDS
    )
    has_dependencies = isinstance(rec.get("dependencies"), list)
    code_rule_ids = {rule_id for rule_id, _, _ in CODE_RULE_CHECKS}
    automated_ids = set(version_rule_ids) | {"GEN-SEC-001"}
    if has_code_fields:
        automated_ids |= code_rule_ids
    if has_dependencies:
        automated_ids.add("GEN-SUPPLY-001")

    applicable_rule_ids = [rule["id"] for rule in applicable_rules if "id" in rule]
    checked_rule_ids = [rid for rid in applicable_rule_ids if rid in automated_ids]
    manual_review_rule_ids = [rid for rid in applicable_rule_ids if rid not in automated_ids]
    evidence = (
        [v.get("evidence") for v in all_violations if v.get("evidence")]
        if all_violations
        else ([f"{key}=={recommended_str}"] if final_status == "non_compliant" else None)
    )

    result = {
        "status": final_status,
        "framework": key,
        "reason": final_reason,
        "checkedRules": checked_rule_ids,
        "manualReviewRules": manual_review_rule_ids,
        "violatedRules": all_violations,
        "audit": _build_audit_metadata(
            key,
            framework,
            violated_rule_ids or version_rule_ids,
            evidence=evidence,
        ),
    }

    if version_change is not None:
        result["versionChange"] = version_change

    if initial_evaluation is not None:
        result["initialEvaluation"] = initial_evaluation

    if final_status == "non_compliant":
        severities = [v.get("severity", "high") for v in all_violations]
        highest = "critical" if "critical" in severities else "high"
        result["enforcementAction"] = _enforcement_action(highest)
        if version_status == "non_compliant":
            alternative = _select_permitted_alternative(allowed)
            if alternative is not None:
                result["permittedAlternative"] = alternative

    return result


def check_all(recommendations):
    results = []

    for recommendation in recommendations:
        result = check_recommendation(recommendation)
        result["component"] = recommendation.get("component")
        result["recommended"] = recommendation.get("recommended")
        results.append(result)

    return results
