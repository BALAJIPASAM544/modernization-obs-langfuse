"""Custom Stage B/C/E evaluators for the AI Modernization Langfuse POC.

Implements the 5 custom evaluation checks over the combined modernization payload:
1. scope_compliance (deterministic, 0 or 1)
2. evidence_grounding (deterministic, 0.0-1.0)
3. dependency_confidence_policy (deterministic, 0 or 1)
4. standards_and_constraint_adherence (deterministic rules + optional LLM-as-a-judge, 0.0-1.0)
5. validation_outcome (deterministic from Stage E, 0 or 1)
"""

from pathlib import Path
import re

from packaging.version import InvalidVersion, Version

from src.evaluator import (
    CODE_RULE_CHECKS,
    SECRET_PATTERNS,
    STANDARDS,
    check_recommendation,
    find_framework,
)

UNPINNED_VERSION_TOKENS = {"*", "latest", "release", "any"}
UNPINNED_OPERATOR_CHARS = ("*", "<", ">", "=", "~", "^", ",", "|", " ")

JAVAX_PACKAGE_PATTERN = re.compile(
    r"\bjavax\.(?:servlet|persistence|validation|annotation|inject|transaction|xml\.bind|mail|ws|security|ejb|jms)\b"
)
WEB_SECURITY_ADAPTER_PATTERN = re.compile(r"\bWebSecurityConfigurerAdapter\b")
HARDCODED_SECRET_HINT_PATTERN = re.compile(
    r"(?i)(?:no\s+hardcoded\s+secrets?|avoid\s+hardcoded\s+secrets?|externalize\s+secrets?)"
)


def _normalize_rel_path(raw_path):
    """Normalize a relative repository path to POSIX form, rejecting traversal."""
    if not isinstance(raw_path, str):
        return None
    cleaned = raw_path.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.strip("/")
    if not cleaned:
        return None
    parts = [part for part in cleaned.split("/") if part]
    if any(part == ".." for part in parts):
        return None
    return "/".join(parts)


def _path_within_scope(candidate_path, allowed_paths):
    """Return True if candidate_path equals or is nested under any allowed_paths entry."""
    norm_candidate = _normalize_rel_path(candidate_path)
    if norm_candidate is None:
        return False

    for allowed in allowed_paths:
        norm_allowed = _normalize_rel_path(allowed)
        if norm_allowed is None:
            continue
        if norm_candidate == norm_allowed or norm_candidate.startswith(f"{norm_allowed}/"):
            return True
    return False


def _collect_findings(ai_rec):
    """Return a normalized list of AssessmentFinding dicts from ai_recommendation."""
    if not isinstance(ai_rec, dict):
        return []
    findings = []
    if isinstance(ai_rec.get("finding"), dict):
        findings.append(ai_rec["finding"])
    if isinstance(ai_rec.get("findings"), list):
        findings.extend(item for item in ai_rec["findings"] if isinstance(item, dict))
    return findings


def _collect_dependencies(ai_rec):
    """Return a normalized list of DependencyItem dicts from ai_recommendation."""
    if not isinstance(ai_rec, dict):
        return []
    deps = []
    if isinstance(ai_rec.get("dependency"), dict):
        deps.append(ai_rec["dependency"])
    if isinstance(ai_rec.get("dependencies"), list):
        deps.extend(item for item in ai_rec["dependencies"] if isinstance(item, dict))
    return deps


def _collect_tasks(ai_rec):
    """Return a normalized list of MigrationTask dicts from ai_recommendation."""
    if not isinstance(ai_rec, dict):
        return []
    tasks = []
    blueprint = ai_rec.get("blueprint")
    if isinstance(blueprint, dict) and isinstance(blueprint.get("tasks"), list):
        tasks.extend(item for item in blueprint["tasks"] if isinstance(item, dict))
    if isinstance(ai_rec.get("tasks"), list):
        tasks.extend(item for item in ai_rec["tasks"] if isinstance(item, dict))
    return tasks


def _collect_files_changed(exec_val):
    """Return a normalized list of TransformationFileChange dicts from execution_and_validation."""
    if not isinstance(exec_val, dict):
        return []
    changes = []
    if isinstance(exec_val.get("files_changed"), list):
        changes.extend(item for item in exec_val["files_changed"] if isinstance(item, dict))
    if isinstance(exec_val.get("agent_results"), list):
        for agent_res in exec_val["agent_results"]:
            if isinstance(agent_res, dict) and isinstance(agent_res.get("files_changed"), list):
                changes.extend(
                    item for item in agent_res["files_changed"] if isinstance(item, dict)
                )
    return changes


def _extract_added_or_context_diff(diff_text):
    """Return diff lines excluding removed ('-') lines so legacy removals aren't flagged."""
    if not isinstance(diff_text, str):
        return ""
    kept = []
    for line in diff_text.splitlines():
        if line.startswith("---") or line.startswith("+++") or line.startswith("@@"):
            continue
        if line.startswith("-"):
            continue
        kept.append(line[1:] if line.startswith("+") else line)
    return "\n".join(kept)


def _is_pinned_release_version(raw_version):
    """Return True if raw_version is a single concrete release version (not range/wildcard)."""
    if not isinstance(raw_version, str):
        return False
    text = raw_version.strip()
    if not text or text.lower() in UNPINNED_VERSION_TOKENS:
        return False
    if any(ch in text for ch in UNPINNED_OPERATOR_CHARS):
        return False
    if ".x" in text.lower():
        return False
    try:
        parsed = Version(text)
    except InvalidVersion:
        return False
    return not (parsed.is_prerelease or parsed.is_devrelease)


def evaluate_scope_compliance(payload):
    """Score 0 or 1 checking that evidence, tasks, and changed files stay inside scope."""
    standards_ctx = payload.get("standards_context") or {}
    scope = standards_ctx.get("scope") or {}
    allowed_paths = [p for p in (scope.get("paths") or []) if isinstance(p, str) and p.strip()]
    included_components = {
        str(c).strip().lower()
        for c in (scope.get("includedComponents") or [])
        if str(c).strip()
    }

    ai_rec = payload.get("ai_recommendation") or {}
    exec_val = payload.get("execution_and_validation") or {}

    violations = []
    checked_paths = []

    if not allowed_paths and not included_components:
        return {
            "name": "scope_compliance",
            "score": None,
            "applicable": False,
            "data_type": "BOOLEAN",
            "status": "not_applicable",
            "comment": "No scope.paths or scope.includedComponents configured in standards_context.",
            "violations": [],
            "checked_paths": [],
        }

    # 1. AssessmentFinding.evidence[].file
    for finding in _collect_findings(ai_rec):
        finding_id = finding.get("id", "unknown-finding")
        for ev in finding.get("evidence") or []:
            if not isinstance(ev, dict):
                continue
            ev_file = ev.get("file")
            if not ev_file:
                continue
            checked_paths.append(ev_file)
            if allowed_paths and not _path_within_scope(ev_file, allowed_paths):
                violations.append({
                    "source": f"finding:{finding_id}:evidence",
                    "path": ev_file,
                    "reason": f"Evidence file '{ev_file}' is outside allowed scope paths {allowed_paths}.",
                })

    # 2. MigrationTask.affectedComponent & scopeStatus
    for task in _collect_tasks(ai_rec):
        task_id = task.get("id", "unknown-task")
        scope_status = str(task.get("scopeStatus", "")).strip().upper()
        if task.get("inScope") is False or scope_status == "OUT_OF_SCOPE":
            violations.append({
                "source": f"task:{task_id}",
                "path": task.get("affectedComponent"),
                "reason": f"Task '{task_id}' is marked OUT_OF_SCOPE (inScope={task.get('inScope')}, scopeStatus={scope_status or 'N/A'}).",
            })
        affected = task.get("affectedComponent")
        if isinstance(affected, str) and affected.strip():
            checked_paths.append(affected)
            is_path_like = "/" in affected or "\\" in affected or "." in affected
            if is_path_like and allowed_paths:
                if not _path_within_scope(affected, allowed_paths):
                    violations.append({
                        "source": f"task:{task_id}:affectedComponent",
                        "path": affected,
                        "reason": f"Task affectedComponent '{affected}' is outside allowed scope paths {allowed_paths}.",
                    })
            elif included_components and affected.strip().lower() not in included_components:
                violations.append({
                    "source": f"task:{task_id}:affectedComponent",
                    "path": affected,
                    "reason": f"Task component '{affected}' is not in includedComponents {sorted(included_components)}.",
                })

    # 3. TransformationFileChange.relative_path
    for change in _collect_files_changed(exec_val):
        rel_path = change.get("relative_path")
        if not rel_path:
            continue
        checked_paths.append(rel_path)
        if allowed_paths and not _path_within_scope(rel_path, allowed_paths):
            violations.append({
                "source": "execution:files_changed",
                "path": rel_path,
                "reason": f"Changed file '{rel_path}' is outside allowed scope paths {allowed_paths}.",
            })

    passed = len(violations) == 0
    return {
        "name": "scope_compliance",
        "score": 1 if passed else 0,
        "applicable": True,
        "data_type": "BOOLEAN",
        "status": "compliant" if passed else "non_compliant",
        "comment": (
            f"All {len(checked_paths)} referenced path(s)/component(s) are within scope."
            if passed
            else "; ".join(v["reason"] for v in violations)
        ),
        "violations": violations,
        "checked_paths": checked_paths,
    }


def _load_repo_file_text(rel_path, repo_root=None, repo_files=None):
    """Load file content from an in-memory repo_files map or safely under repo_root."""
    norm_path = _normalize_rel_path(rel_path)
    if norm_path is None:
        return None, "Invalid or unsafe relative path."

    if isinstance(repo_files, dict):
        normalized_map = {
            _normalize_rel_path(k): v
            for k, v in repo_files.items()
            if _normalize_rel_path(k) is not None and isinstance(v, str)
        }
        if norm_path in normalized_map:
            return normalized_map[norm_path], None
        return None, f"File '{norm_path}' does not exist in repository."

    if repo_root is not None:
        root_path = Path(repo_root).resolve()
        target = (root_path / norm_path).resolve()
        try:
            target.relative_to(root_path)
        except ValueError:
            return None, f"Path '{rel_path}' escapes repository root."
        if not target.is_file():
            return None, f"File '{norm_path}' does not exist in repository."
        return target.read_text(encoding="utf-8", errors="replace"), None

    return None, None


def _normalize_whitespace(text):
    """Collapse internal whitespace for resilient snippet matching."""
    return " ".join(str(text).split())


def evaluate_evidence_grounding(payload, repo_root=None, repo_files=None):
    """Score 0.0-1.0 checking that finding evidence paths and snippets exist in the repo."""
    ai_rec = payload.get("ai_recommendation") or {}
    findings = _collect_findings(ai_rec)
    if not findings:
        return {
            "name": "evidence_grounding",
            "score": None,
            "applicable": False,
            "data_type": "NUMERIC",
            "status": "not_applicable",
            "comment": "No AssessmentFinding objects present to verify evidence grounding.",
            "details": [],
        }

    effective_repo_files = repo_files if repo_files is not None else payload.get("repo_files")
    has_repo_context = effective_repo_files is not None or repo_root is not None

    item_scores = []
    details = []

    for finding in findings:
        finding_id = finding.get("id", "unknown-finding")
        evidence_list = finding.get("evidence")
        if not isinstance(evidence_list, list) or len(evidence_list) == 0:
            item_scores.append(0.0)
            details.append({
                "finding_id": finding_id,
                "grounded": False,
                "score": 0.0,
                "reason": f"Finding '{finding_id}' makes a claim with no code evidence.",
            })
            continue

        for ev in evidence_list:
            if not isinstance(ev, dict):
                item_scores.append(0.0)
                details.append({
                    "finding_id": finding_id,
                    "grounded": False,
                    "score": 0.0,
                    "reason": "Evidence entry must be an object.",
                })
                continue

            ev_file = ev.get("file")
            snippet = ev.get("snippet")
            line_start = ev.get("lineStart")
            line_end = ev.get("lineEnd")

            if not isinstance(ev_file, str) or not ev_file.strip():
                item_scores.append(0.0)
                details.append({
                    "finding_id": finding_id,
                    "grounded": False,
                    "score": 0.0,
                    "reason": "Evidence entry is missing 'file'.",
                })
                continue

            if not has_repo_context:
                has_snippet = isinstance(snippet, str) and bool(snippet.strip())
                item_score = 1.0 if has_snippet else 0.0
                item_scores.append(item_score)
                details.append({
                    "finding_id": finding_id,
                    "file": ev_file,
                    "grounded": has_snippet,
                    "repo_verified": False,
                    "score": item_score,
                    "reason": (
                        "Evidence shape valid (no repo context provided for file verification)."
                        if has_snippet
                        else f"Evidence for '{ev_file}' is missing a code snippet."
                    ),
                })
                continue

            content, load_err = _load_repo_file_text(
                ev_file, repo_root=repo_root, repo_files=effective_repo_files
            )
            if load_err is not None:
                item_scores.append(0.0)
                details.append({
                    "finding_id": finding_id,
                    "file": ev_file,
                    "grounded": False,
                    "repo_verified": True,
                    "score": 0.0,
                    "reason": load_err,
                })
                continue

            if not isinstance(snippet, str) or not snippet.strip():
                item_scores.append(0.5)
                details.append({
                    "finding_id": finding_id,
                    "file": ev_file,
                    "grounded": False,
                    "repo_verified": True,
                    "score": 0.5,
                    "reason": f"File '{ev_file}' exists, but evidence snippet is missing.",
                })
                continue

            lines = content.replace("\r\n", "\n").splitlines()
            norm_snippet = _normalize_whitespace(snippet)
            norm_full = _normalize_whitespace(content)

            if norm_snippet not in norm_full:
                item_scores.append(0.0)
                details.append({
                    "finding_id": finding_id,
                    "file": ev_file,
                    "grounded": False,
                    "repo_verified": True,
                    "score": 0.0,
                    "reason": f"Snippet not found in '{ev_file}' (possible hallucinated evidence).",
                })
                continue

            if isinstance(line_start, int) and not isinstance(line_start, bool):
                effective_end = (
                    line_end
                    if isinstance(line_end, int) and not isinstance(line_end, bool) and line_end >= line_start
                    else line_start
                )
                if line_start < 1 or line_start > len(lines):
                    item_scores.append(0.5)
                    details.append({
                        "finding_id": finding_id,
                        "file": ev_file,
                        "grounded": False,
                        "repo_verified": True,
                        "score": 0.5,
                        "reason": (
                            f"Snippet found in '{ev_file}', but lineStart={line_start} "
                            f"exceeds file line count ({len(lines)})."
                        ),
                    })
                    continue

                window_start = max(0, line_start - 3)
                window_end = min(len(lines), effective_end + 2)
                window_text = _normalize_whitespace("\n".join(lines[window_start:window_end]))
                if norm_snippet not in window_text:
                    item_scores.append(0.5)
                    details.append({
                        "finding_id": finding_id,
                        "file": ev_file,
                        "grounded": False,
                        "repo_verified": True,
                        "score": 0.5,
                        "reason": (
                            f"Snippet exists in '{ev_file}', but not near cited lines "
                            f"{line_start}-{effective_end}."
                        ),
                    })
                    continue

            item_scores.append(1.0)
            details.append({
                "finding_id": finding_id,
                "file": ev_file,
                "grounded": True,
                "repo_verified": True,
                "score": 1.0,
                "reason": f"Evidence grounded in '{ev_file}'.",
            })

    avg_score = round(sum(item_scores) / len(item_scores), 4) if item_scores else 0.0
    ungrounded = [d["reason"] for d in details if d["score"] < 1.0]
    status = "compliant" if avg_score == 1.0 else ("warning" if avg_score > 0.0 else "non_compliant")
    return {
        "name": "evidence_grounding",
        "score": avg_score,
        "applicable": True,
        "data_type": "NUMERIC",
        "status": status,
        "comment": (
            f"All {len(details)} evidence check(s) grounded."
            if not ungrounded
            else "; ".join(ungrounded)
        ),
        "details": details,
    }


def evaluate_dependency_confidence_policy(payload):
    """Score 0 or 1 flagging LOW confidence, unpinned incompatible upgrades, or banned packages."""
    ai_rec = payload.get("ai_recommendation") or {}
    deps = _collect_dependencies(ai_rec)
    if not deps:
        return {
            "name": "dependency_confidence_policy",
            "score": None,
            "applicable": False,
            "data_type": "BOOLEAN",
            "status": "not_applicable",
            "comment": "No DependencyItem objects present to evaluate.",
            "violations": [],
        }

    violations = []
    for dep in deps:
        artifact = (
            dep.get("artifactId")
            or dep.get("name")
            or dep.get("component")
            or "unknown-dependency"
        )
        confidence = str(dep.get("replacementConfidence", "")).strip().upper()
        target_compatible = dep.get("targetCompatible")
        recommended_ver = dep.get("replacementVersion") or dep.get("targetVersion")
        has_replacement_pkg = bool(
            isinstance(dep.get("replacementDependency"), str)
            and dep["replacementDependency"].strip()
        )

        if confidence == "LOW":
            violations.append({
                "artifact": artifact,
                "rule": "DEP-CONFIDENCE-001",
                "reason": f"Dependency '{artifact}' has LOW replacementConfidence.",
            })

        if dep.get("banned") is True or dep.get("vulnerable") is True:
            violations.append({
                "artifact": artifact,
                "rule": "GEN-SUPPLY-001",
                "reason": f"Dependency '{artifact}' is flagged as banned or vulnerable.",
            })

        if target_compatible is False:
            if not recommended_ver and not has_replacement_pkg:
                violations.append({
                    "artifact": artifact,
                    "rule": "DEP-PIN-001",
                    "reason": (
                        f"Dependency '{artifact}' has targetCompatible=false "
                        "without a targetVersion or replacementDependency."
                    ),
                })
            elif recommended_ver is not None and not _is_pinned_release_version(str(recommended_ver)):
                violations.append({
                    "artifact": artifact,
                    "rule": "DEP-PIN-001",
                    "reason": (
                        f"Dependency '{artifact}' recommends unpinned/invalid version "
                        f"'{recommended_ver}' while targetCompatible=false."
                    ),
                })
        elif recommended_ver is not None and str(recommended_ver).strip():
            if not _is_pinned_release_version(str(recommended_ver)):
                violations.append({
                    "artifact": artifact,
                    "rule": "DEP-PIN-001",
                    "reason": f"Dependency '{artifact}' has unpinned/invalid targetVersion '{recommended_ver}'.",
                })

        # Cross-check against standards.json when the dependency maps to a configured framework policy.
        fw_key, _ = find_framework(artifact)
        if fw_key and recommended_ver and _is_pinned_release_version(str(recommended_ver)):
            std_eval = check_recommendation({
                "component": fw_key,
                "current": dep.get("version"),
                "recommended": str(recommended_ver).strip(),
            })
            if std_eval["status"] == "non_compliant":
                violations.append({
                    "artifact": artifact,
                    "rule": "VERSION-ALLOWLIST",
                    "reason": std_eval["reason"],
                })

    passed = len(violations) == 0
    return {
        "name": "dependency_confidence_policy",
        "score": 1 if passed else 0,
        "applicable": True,
        "data_type": "BOOLEAN",
        "status": "compliant" if passed else "non_compliant",
        "comment": (
            f"All {len(deps)} dependency recommendation(s) satisfy confidence & pinning policy."
            if passed
            else "; ".join(v["reason"] for v in violations)
        ),
        "violations": violations,
    }


def _collect_constraint_texts(standards_ctx):
    """Flatten categorizedConstraints and flat constraints into lowercase strings."""
    texts = []
    cat = standards_ctx.get("categorizedConstraints") or {}
    if isinstance(cat, dict):
        for items in cat.values():
            if isinstance(items, list):
                texts.extend(str(item) for item in items if str(item).strip())
    flat = standards_ctx.get("constraints") or []
    if isinstance(flat, list):
        texts.extend(str(item) for item in flat if str(item).strip())
    return texts


def _collect_evaluable_surfaces(ai_rec, exec_val):
    """Extract (surface_label, text) pairs from findings, alternatives, tasks, and diffs."""
    surfaces = []
    for finding in _collect_findings(ai_rec):
        fid = finding.get("id", "finding")
        for field in ("title", "impact", "suggestedAction"):
            val = finding.get(field)
            if isinstance(val, str) and val.strip():
                surfaces.append((f"{fid}.{field}", val))
        for ev in finding.get("evidence") or []:
            if isinstance(ev, dict) and isinstance(ev.get("reason"), str) and ev["reason"].strip():
                surfaces.append((f"{fid}.evidence.reason", ev["reason"]))

    feasibility = ai_rec.get("feasibility")
    if isinstance(feasibility, dict):
        for alt in feasibility.get("alternatives") or []:
            if isinstance(alt, dict):
                alt_name = alt.get("name", "alternative")
                for field in ("approach", "whyRequired", "validationImpact"):
                    val = alt.get(field)
                    if isinstance(val, str) and val.strip():
                        surfaces.append((f"alternative:{alt_name}.{field}", val))

    for task in _collect_tasks(ai_rec):
        tid = task.get("id", "task")
        if isinstance(task.get("action"), str) and task["action"].strip():
            surfaces.append((f"task:{tid}.action", task["action"]))

    decision = exec_val.get("decision")
    if isinstance(decision, dict) and isinstance(decision.get("rationale"), str):
        surfaces.append(("execution.decision.rationale", decision["rationale"]))

    for change in _collect_files_changed(exec_val):
        rel_path = change.get("relative_path", "diff")
        added_diff = _extract_added_or_context_diff(change.get("diff"))
        if added_diff.strip():
            surfaces.append((f"diff:{rel_path}", added_diff))

    return surfaces


def _constraint_requires_jakarta(constraint_texts, target):
    """Return True if constraints or Spring Boot >= 3 target forbid javax.* packages."""
    joined = " ".join(constraint_texts).lower()
    if "jakarta" in joined and "javax" in joined:
        return True
    if "ban javax" in joined or "no javax" in joined:
        return True
    fw = str((target or {}).get("framework", "")).lower()
    fw_ver = str((target or {}).get("frameworkVersion", "")).strip()
    if "spring" in fw and fw_ver:
        try:
            return Version(fw_ver) >= Version("3.0")
        except InvalidVersion:
            return fw_ver.startswith(("3.", "4."))
    return False


def _constraint_bans_security_adapter(constraint_texts):
    """Return True if constraints forbid WebSecurityConfigurerAdapter."""
    joined = " ".join(constraint_texts).lower()
    return "websecurityconfigureradapter" in joined and (
        "ban" in joined or "replace" in joined or "securityfilterchain" in joined or "avoid" in joined
    )


def evaluate_standards_and_constraint_adherence(payload, llm_judge=None):
    """Score 0.0-1.0 checking recommendations and diffs against categorizedConstraints & rules."""
    standards_ctx = payload.get("standards_context") or {}
    target = standards_ctx.get("target") or {}
    constraint_texts = _collect_constraint_texts(standards_ctx)
    ai_rec = payload.get("ai_recommendation") or {}
    exec_val = payload.get("execution_and_validation") or {}

    surfaces = _collect_evaluable_surfaces(ai_rec, exec_val)
    violations = []

    require_jakarta = _constraint_requires_jakarta(constraint_texts, target)
    ban_adapter = _constraint_bans_security_adapter(constraint_texts)
    check_secrets = bool(
        STANDARDS.get("audit", {}).get("avoidRecordingSecretsOrSensitiveSource", True)
        or any(HARDCODED_SECRET_HINT_PATTERN.search(c) for c in constraint_texts)
    )

    for surface_name, text in surfaces:
        if require_jakarta and JAVAX_PACKAGE_PATTERN.search(text):
            # Allow phrases like "replace javax.* with jakarta.*" in guidance/rationale,
            # while flagging actual javax usage in diffs or recommendations to keep/add javax.
            is_diff = surface_name.startswith("diff:")
            is_replacement_instruction = (
                not is_diff
                and re.search(r"(?i)\b(?:replace|migrate|convert|move)\b[^.\n]*javax\.", text)
                and "jakarta." in text.lower()
            )
            if not is_replacement_instruction:
                violations.append({
                    "ruleId": "CONSTRAINT-JAKARTA-001",
                    "severity": "high",
                    "surface": surface_name,
                    "reason": f"{surface_name} introduces or retains legacy javax.* package against jakarta.* constraint.",
                })

        if ban_adapter and WEB_SECURITY_ADAPTER_PATTERN.search(text):
            is_diff = surface_name.startswith("diff:")
            is_replacement_instruction = (
                not is_diff
                and re.search(
                    r"(?i)\b(?:replace|migrate|refactor|remove)\b[^.\n]*WebSecurityConfigurerAdapter",
                    text,
                )
            )
            if not is_replacement_instruction:
                violations.append({
                    "ruleId": "CONSTRAINT-SB-SEC-001",
                    "severity": "high",
                    "surface": surface_name,
                    "reason": f"{surface_name} references banned WebSecurityConfigurerAdapter instead of SecurityFilterChain.",
                })

        if check_secrets:
            for secret_pattern in SECRET_PATTERNS:
                if secret_pattern.search(text):
                    violations.append({
                        "ruleId": "GEN-SEC-001",
                        "severity": "critical",
                        "surface": surface_name,
                        "reason": f"{surface_name} contains a potential hardcoded secret or credential.",
                    })
                    break

        for rule_id, pattern, message in CODE_RULE_CHECKS:
            if pattern.search(text):
                violations.append({
                    "ruleId": rule_id,
                    "severity": "critical" if rule_id in {"REACT-002", "ANG-002", "NODE-002", "SB-004"} else "high",
                    "surface": surface_name,
                    "reason": f"{surface_name}: {message}",
                })

    # Verify critical findings / conditional feasibility require human approval when feasibility is present.
    findings = _collect_findings(ai_rec)
    has_critical_finding = any(
        str(f.get("severity", "")).lower() == "critical" for f in findings
    )
    feasibility = ai_rec.get("feasibility")
    if isinstance(feasibility, dict):
        feas_status = str(feasibility.get("status", "")).lower()
        if (has_critical_finding or feas_status in {"conditionally_feasible", "blocked"}) and feasibility.get("requiresHumanApproval") is False:
            violations.append({
                "ruleId": "CONSTRAINT-APPROVAL-001",
                "severity": "high",
                "surface": "feasibility.requiresHumanApproval",
                "reason": "Critical finding or conditional/blocked feasibility must set requiresHumanApproval=true.",
            })

    # Verify MigrationDecision approval status if execution is running with a decision record.
    decision_record = standards_ctx.get("migrationDecision") or payload.get("migration_decision")
    if isinstance(decision_record, dict) and exec_val:
        dec_status = str(decision_record.get("status", "")).lower()
        if dec_status and dec_status != "approved":
            violations.append({
                "ruleId": "CONSTRAINT-DECISION-001",
                "severity": "critical",
                "surface": "migration_decision.status",
                "reason": f"Execution proceeded while MigrationDecision status is '{dec_status}' (expected 'approved').",
            })

    # Deterministic score calculation: critical -> 0.0; otherwise penalize 0.5 per violation.
    if violations:
        if any(v.get("severity") == "critical" for v in violations):
            det_score = 0.0
        else:
            det_score = max(0.0, round(1.0 - 0.5 * len(violations), 4))
    else:
        det_score = 1.0

    judge_meta = None
    final_score = det_score
    comments = [v["reason"] for v in violations]

    if callable(llm_judge):
        judge_out = llm_judge(payload, violations)
        if isinstance(judge_out, dict) and isinstance(judge_out.get("score"), (int, float)):
            judge_score = max(0.0, min(1.0, float(judge_out["score"])))
            judge_comment = judge_out.get("comment")
            judge_meta = {"score": judge_score, "comment": judge_comment}
            # Deterministic violations cap the final score so semantic praise cannot override rule violations.
            final_score = round(min(det_score, judge_score), 4) if violations else round(judge_score, 4)
            if judge_comment:
                comments.append(f"LLM judge: {judge_comment}")

    status = "compliant" if final_score == 1.0 else ("warning" if final_score > 0.0 else "non_compliant")
    return {
        "name": "standards_and_constraint_adherence",
        "score": final_score,
        "applicable": True,
        "data_type": "NUMERIC",
        "status": status,
        "comment": (
            "All recommendations and diffs adhere to standards & constraints."
            if not comments
            else "; ".join(comments)
        ),
        "violations": violations,
        **({"llm_judge": judge_meta} if judge_meta is not None else {}),
    }


def evaluate_validation_outcome(payload):
    """Score 0 or 1 from StageEValidationResult, attaching compiler/test diagnostics."""
    exec_val = payload.get("execution_and_validation") or {}
    results = []
    if isinstance(exec_val.get("validation_result"), dict):
        results.append(exec_val["validation_result"])
    if isinstance(exec_val.get("validation_results"), list):
        results.extend(item for item in exec_val["validation_results"] if isinstance(item, dict))

    if not results:
        return {
            "name": "validation_outcome",
            "score": None,
            "applicable": False,
            "data_type": "BOOLEAN",
            "status": "not_applicable",
            "comment": "No StageEValidationResult present in execution_and_validation.",
            "compiler_errors": [],
            "failed_tests": [],
        }

    all_compiler_errors = []
    all_failed_tests = []
    all_diagnostics = []
    failed_checks = []

    for res in results:
        check_type = res.get("check_type", "validation")
        exit_code = res.get("exit_code")
        compiler_errors = [e for e in (res.get("compiler_errors") or []) if e]
        failed_tests = [t for t in (res.get("failed_tests") or []) if t]
        diagnostics = [d for d in (res.get("diagnostics") or []) if d]

        all_compiler_errors.extend(compiler_errors)
        all_failed_tests.extend(failed_tests)
        all_diagnostics.extend(diagnostics)

        check_passed = (
            res.get("passed") is True
            and (exit_code is None or exit_code == 0)
            and not compiler_errors
            and not failed_tests
        )
        if not check_passed:
            detail_parts = [f"{check_type} failed (exit_code={exit_code})"]
            if compiler_errors:
                detail_parts.append(f"compiler_errors={compiler_errors[:3]}")
            if failed_tests:
                detail_parts.append(f"failed_tests={failed_tests[:3]}")
            failed_checks.append(", ".join(detail_parts))

    passed = len(failed_checks) == 0
    return {
        "name": "validation_outcome",
        "score": 1 if passed else 0,
        "applicable": True,
        "data_type": "BOOLEAN",
        "status": "compliant" if passed else "non_compliant",
        "comment": (
            f"All {len(results)} Stage E validation check(s) passed."
            if passed
            else "; ".join(failed_checks)
        ),
        "compiler_errors": all_compiler_errors,
        "failed_tests": all_failed_tests,
        "diagnostics": all_diagnostics,
    }


def evaluate_modernization_payload(
    payload,
    repo_root=None,
    repo_files=None,
    llm_judge=None,
):
    """Run all 5 Stage B/C/E custom evaluators and return scores + quality gate summary."""
    if not isinstance(payload, dict):
        raise ValueError("Modernization payload must be a JSON object.")

    checks = {
        "scope_compliance": evaluate_scope_compliance(payload),
        "evidence_grounding": evaluate_evidence_grounding(
            payload, repo_root=repo_root, repo_files=repo_files
        ),
        "dependency_confidence_policy": evaluate_dependency_confidence_policy(payload),
        "standards_and_constraint_adherence": evaluate_standards_and_constraint_adherence(
            payload, llm_judge=llm_judge
        ),
        "validation_outcome": evaluate_validation_outcome(payload),
    }

    applicable_checks = [c for c in checks.values() if c.get("applicable")]
    quality_gate_passed = bool(applicable_checks) and all(
        c["score"] == 1 or c["score"] == 1.0 for c in applicable_checks
    )

    failure_categories = [
        name
        for name, c in checks.items()
        if c.get("applicable") and (c["score"] is not None and c["score"] < 1.0)
    ]

    numeric_scores = [
        float(c["score"])
        for c in applicable_checks
        if isinstance(c.get("score"), (int, float))
    ]
    overall_score = round(sum(numeric_scores) / len(numeric_scores), 4) if numeric_scores else 0.0

    return {
        "trace_metadata": payload.get("trace_metadata") or {},
        "scores": checks,
        "overall_score": overall_score,
        "quality_gate_passed": quality_gate_passed,
        "failure_categories": failure_categories,
        "status": "compliant" if quality_gate_passed else (
            "non_compliant" if applicable_checks else "needs_review"
        ),
    }
