"""Repository manifest scanner for extracting framework and dependency versions."""

import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from src.evaluator import find_framework

IGNORED_DIRS = frozenset({
    ".git",
    ".gradle",
    ".idea",
    ".mvn",
    ".venv",
    "__pycache__",
    "bin",
    "build",
    "dist",
    "node_modules",
    "obj",
    "target",
    "venv",
})

_GIT_URL_PATTERN = re.compile(r"^(?:https?|ssh|git)://|^git@[^:]+:.+")
_NPM_FRAMEWORK_MAP = {
    "react": "react",
    "@angular/core": "angular",
}
_DOTNET_TFM_PATTERN = re.compile(r"^net(?:coreapp)?(\d+\.\d+)(?:\.\d+)?$", re.IGNORECASE)
_DOCKER_FROM_PATTERN = re.compile(r"^\s*FROM\s+(?:--platform=\S+\s+)?([^\s]+)", re.IGNORECASE)
_VERSION_PREFIX_PATTERN = re.compile(r"(\d+(?:\.\d+){0,2})")
_GRADLE_PLUGIN_PATTERNS = (
    re.compile(
        r"""id\s*\(?\s*['"]org\.springframework\.boot['"]\s*\)?\s*version\s*\(?\s*['"]([^'"]+)['"]\s*\)?"""
    ),
    re.compile(
        r"""org\.springframework\.boot:spring-boot-(?:starter-parent|dependencies):([0-9A-Za-z._-]+)"""
    ),
)


def is_git_url(target):
    """Return True if target looks like a Git clone URL rather than a local path."""
    if not isinstance(target, str):
        return False
    cleaned = target.strip()
    if not cleaned:
        return False
    if _GIT_URL_PATTERN.match(cleaned):
        return True
    return cleaned.endswith(".git") and not Path(cleaned).exists()


def _derive_project_name(target, repo_root):
    """Derive a clean project name from a Git URL or local directory path."""
    if is_git_url(target):
        slug = target.strip().rstrip("/").rsplit("/", 1)[-1]
        if ":" in slug and target.strip().startswith("git@"):
            slug = slug.rsplit(":", 1)[-1]
        if slug.endswith(".git"):
            slug = slug[:-4]
        return slug or "scanned-repo"
    return repo_root.resolve().name or "scanned-repo"


def _local_tag(element):
    """Return XML element tag name without namespace prefix."""
    return element.tag.rsplit("}", 1)[-1]


def _child_by_name(parent, name):
    """Find the first direct child element matching local tag name."""
    if parent is None:
        return None
    for child in parent:
        if _local_tag(child) == name:
            return child
    return None


def _child_text(parent, name):
    """Return stripped text of the first direct child matching local tag name."""
    child = _child_by_name(parent, name)
    if child is not None and child.text:
        return child.text.strip()
    return None


def _resolve_maven_props(value, properties):
    """Substitute ${property} placeholders from Maven <properties>."""
    if not value:
        return value
    resolved = value
    for _ in range(3):
        next_val = re.sub(
            r"\$\{([^}]+)\}",
            lambda m: properties.get(m.group(1), m.group(0)),
            resolved,
        )
        if next_val == resolved:
            break
        resolved = next_val
    return resolved


def _normalize_numeric_version(raw_version):
    """Extract and zero-pad a numeric version string like '12' -> '12.0.0' or '8.0' -> '8.0.0'."""
    if not isinstance(raw_version, str):
        return None
    match = _VERSION_PREFIX_PATTERN.search(raw_version.strip())
    if not match:
        return None
    parts = match.group(1).split(".")
    while len(parts) < 3:
        parts.append("0")
    return ".".join(parts[:3])


def _clean_npm_version(raw_spec):
    """Strip common npm range operators (^, ~, >=, =, v) when a concrete version is present."""
    if not isinstance(raw_spec, str):
        return None
    cleaned = raw_spec.strip()
    if not cleaned or cleaned in {"*", "latest"} or "||" in cleaned or cleaned.startswith(("workspace:", "git+", "http")):
        return None
    cleaned = re.sub(r"^[~^=v]+", "", cleaned).strip()
    if re.match(r"^\d+(?:\.\d+)*(?:-[0-9A-Za-z.-]+)?$", cleaned):
        return cleaned
    return _normalize_numeric_version(cleaned)


def _record_entry(bucket, name, version, source, mapped):
    """Append or merge source info for a discovered dependency entry."""
    key = (name, version)
    if key in bucket:
        if source not in bucket[key]["sources"]:
            bucket[key]["sources"].append(source)
        return
    bucket[key] = {
        "name": name,
        "version": version,
        "source": source,
        "sources": [source],
        "mapped": mapped,
    }


def _scan_pom_xml(path, rel_path, mapped_bucket, unmapped_bucket):
    """Extract Spring Boot, Java, and Maven dependencies from a pom.xml file."""
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return False

    properties = {}
    props_el = _child_by_name(root, "properties")
    if props_el is not None:
        for prop in props_el:
            if prop.text and prop.text.strip():
                properties[_local_tag(prop)] = prop.text.strip()

    parent_el = _child_by_name(root, "parent")
    parent_group = _child_text(parent_el, "groupId")
    parent_artifact = _child_text(parent_el, "artifactId")
    parent_version = _resolve_maven_props(_child_text(parent_el, "version"), properties)
    has_spring_boot = False

    if (
        parent_group == "org.springframework.boot"
        and parent_artifact in {"spring-boot-starter-parent", "spring-boot-dependencies"}
        and parent_version
    ):
        _record_entry(mapped_bucket, "springboot", parent_version, rel_path, mapped=True)
        has_spring_boot = True

    java_version = (
        properties.get("java.version")
        or properties.get("maven.compiler.release")
        or properties.get("maven.compiler.source")
    )
    if java_version and "${" not in java_version:
        _record_entry(unmapped_bucket, "java", java_version, rel_path, mapped=False)

    deps_containers = [_child_by_name(root, "dependencies")]
    dep_mgmt = _child_by_name(root, "dependencyManagement")
    if dep_mgmt is not None:
        deps_containers.append(_child_by_name(dep_mgmt, "dependencies"))

    for container in deps_containers:
        if container is None:
            continue
        for dep in container:
            if _local_tag(dep) != "dependency":
                continue
            gid = _child_text(dep, "groupId")
            aid = _child_text(dep, "artifactId")
            ver = _resolve_maven_props(_child_text(dep, "version"), properties)
            if not aid or not ver or "${" in ver:
                continue
            if gid == "org.springframework.boot" and not has_spring_boot:
                _record_entry(mapped_bucket, "springboot", ver, rel_path, mapped=True)
                has_spring_boot = True
            elif gid != "org.springframework.boot":
                _record_entry(unmapped_bucket, aid, ver, rel_path, mapped=False)

    return True


def _scan_gradle(path, rel_path, mapped_bucket, unmapped_bucket):
    """Extract Spring Boot version from build.gradle or build.gradle.kts."""
    try:
        content = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False

    for pattern in _GRADLE_PLUGIN_PATTERNS:
        match = pattern.search(content)
        if match:
            _record_entry(mapped_bucket, "springboot", match.group(1), rel_path, mapped=True)
            break

    java_match = re.search(r"JavaLanguageVersion\.of\((\d+)\)|sourceCompatibility\s*=\s*['\"]?([0-9.]+)", content)
    if java_match:
        java_ver = java_match.group(1) or java_match.group(2)
        _record_entry(unmapped_bucket, "java", java_ver, rel_path, mapped=False)
    return True


def _scan_package_json(path, rel_path, mapped_bucket, unmapped_bucket):
    """Extract React, Angular, Node.js engine, and npm dependencies from package.json."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False

    if not isinstance(data, dict):
        return False

    engines = data.get("engines")
    if isinstance(engines, dict) and isinstance(engines.get("node"), str):
        node_ver = _clean_npm_version(engines["node"])
        if node_ver:
            _record_entry(mapped_bucket, "nodejs", node_ver, rel_path, mapped=True)

    seen_pkgs = set()
    for section in ("dependencies", "peerDependencies", "devDependencies"):
        deps = data.get(section)
        if not isinstance(deps, dict):
            continue
        for pkg_name, raw_ver in deps.items():
            if pkg_name in seen_pkgs or not isinstance(raw_ver, str):
                continue
            seen_pkgs.add(pkg_name)
            cleaned_ver = _clean_npm_version(raw_ver)
            if not cleaned_ver:
                continue
            mapped_name = _NPM_FRAMEWORK_MAP.get(pkg_name)
            if mapped_name:
                _record_entry(mapped_bucket, mapped_name, cleaned_ver, rel_path, mapped=True)
            else:
                _record_entry(unmapped_bucket, pkg_name, cleaned_ver, rel_path, mapped=False)
    return True


def _scan_node_version_file(path, rel_path, mapped_bucket):
    """Extract Node.js runtime version from .nvmrc or .node-version."""
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return False
    normalized = _normalize_numeric_version(text)
    if normalized:
        _record_entry(mapped_bucket, "nodejs", normalized, rel_path, mapped=True)
        return True
    return False


def _scan_dockerfile(path, rel_path, mapped_bucket, unmapped_bucket):
    """Extract Node.js and .NET runtime versions from Dockerfile FROM instructions."""
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return False

    found_any = False
    for line in lines:
        match = _DOCKER_FROM_PATTERN.match(line)
        if not match:
            continue
        image_ref = match.group(1)
        if ":" not in image_ref:
            continue
        image_name, tag = image_ref.rsplit(":", 1)
        image_lower = image_name.lower()
        version = _normalize_numeric_version(tag)
        if not version:
            continue

        if image_lower == "node" or image_lower.endswith("/node"):
            _record_entry(mapped_bucket, "nodejs", version, rel_path, mapped=True)
            found_any = True
        elif "dotnet/" in image_lower or image_lower.endswith("/dotnet"):
            _record_entry(mapped_bucket, "dotnet", version, rel_path, mapped=True)
            found_any = True
        elif "openjdk" in image_lower or "temurin" in image_lower:
            _record_entry(unmapped_bucket, "java", version, rel_path, mapped=False)
            found_any = True

    return found_any or True


def _scan_csproj(path, rel_path, mapped_bucket, unmapped_bucket):
    """Extract .NET target framework and PackageReference entries from *.csproj."""
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return False

    for elem in root.iter():
        tag = _local_tag(elem)
        if tag in {"TargetFramework", "TargetFrameworks"} and elem.text:
            for tfm in elem.text.split(";"):
                match = _DOTNET_TFM_PATTERN.match(tfm.strip())
                if match:
                    norm = _normalize_numeric_version(match.group(1))
                    if norm:
                        _record_entry(mapped_bucket, "dotnet", norm, rel_path, mapped=True)
        elif tag == "PackageReference":
            pkg_id = elem.attrib.get("Include") or elem.attrib.get("Update")
            pkg_ver = elem.attrib.get("Version")
            if pkg_id and pkg_ver:
                _record_entry(unmapped_bucket, pkg_id, pkg_ver, rel_path, mapped=False)
    return True


def _scan_global_json(path, rel_path, mapped_bucket):
    """Extract .NET SDK version from global.json."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    sdk = data.get("sdk") if isinstance(data, dict) else None
    if isinstance(sdk, dict) and isinstance(sdk.get("version"), str):
        norm = _normalize_numeric_version(sdk["version"])
        if norm:
            _record_entry(mapped_bucket, "dotnet", norm, rel_path, mapped=True)
            return True
    return False


def _scan_directory(repo_root, target_label, include_unmapped=False):
    """Walk repo_root and parse all recognized dependency/runtime manifests."""
    mapped_bucket = {}
    unmapped_bucket = {}
    manifests_scanned = []

    for dirpath, dirnames, filenames in os.walk(repo_root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
        for filename in sorted(filenames):
            full_path = Path(dirpath) / filename
            rel_path = full_path.relative_to(repo_root).as_posix()
            lower_name = filename.lower()

            matched = False
            if lower_name == "pom.xml":
                matched = _scan_pom_xml(full_path, rel_path, mapped_bucket, unmapped_bucket)
            elif lower_name in {"build.gradle", "build.gradle.kts"}:
                matched = _scan_gradle(full_path, rel_path, mapped_bucket, unmapped_bucket)
            elif lower_name == "package.json":
                matched = _scan_package_json(full_path, rel_path, mapped_bucket, unmapped_bucket)
            elif lower_name in {".nvmrc", ".node-version"}:
                matched = _scan_node_version_file(full_path, rel_path, mapped_bucket)
            elif lower_name == "dockerfile" or lower_name.endswith(".dockerfile"):
                matched = _scan_dockerfile(full_path, rel_path, mapped_bucket, unmapped_bucket)
            elif lower_name.endswith(".csproj"):
                matched = _scan_csproj(full_path, rel_path, mapped_bucket, unmapped_bucket)
            elif lower_name == "global.json":
                matched = _scan_global_json(full_path, rel_path, mapped_bucket)

            if matched:
                manifests_scanned.append(rel_path)

    mapped_list = list(mapped_bucket.values())
    unmapped_list = list(unmapped_bucket.values())

    # Canonicalize mapped names against standards.json in case policy keys evolve.
    for entry in mapped_list:
        canonical_key, framework = find_framework(entry["name"])
        if framework and canonical_key:
            entry["name"] = canonical_key

    dependencies = list(mapped_list)
    if include_unmapped:
        dependencies.extend(unmapped_list)

    return {
        "project_name": _derive_project_name(target_label, repo_root),
        "target": target_label,
        "is_git_url": is_git_url(target_label),
        "manifests_scanned": manifests_scanned,
        "dependencies": dependencies,
        "mapped_dependencies": mapped_list,
        "unmapped_dependencies": unmapped_list,
    }


def scan_repository(target, include_unmapped=False):
    """Scan a local directory or Git URL and return a workflow-ready project payload."""
    if not isinstance(target, str) or not target.strip():
        raise ValueError("Repository target must be a non-empty local path or Git URL.")

    clean_target = target.strip()
    if is_git_url(clean_target):
        with tempfile.TemporaryDirectory(prefix="poc_repo_scan_") as tmp_dir:
            clone_dir = Path(tmp_dir) / "repo"
            proc = subprocess.run(
                ["git", "clone", "--depth", "1", "--quiet", clean_target, str(clone_dir)],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if proc.returncode != 0:
                err_msg = (proc.stderr or proc.stdout or "git clone failed").strip()
                raise RuntimeError(f"Failed to clone repository '{clean_target}': {err_msg}")
            return _scan_directory(clone_dir, clean_target, include_unmapped=include_unmapped)

    local_path = Path(clean_target).expanduser()
    if not local_path.exists() or not local_path.is_dir():
        raise FileNotFoundError(f"Repository directory not found: {clean_target}")

    return _scan_directory(local_path.resolve(), clean_target, include_unmapped=include_unmapped)
