"""Milestone 7C.3A -- read-only local repository readiness audit.

Uses the Python standard library only. Runs no project scripts; writes no
files; makes no network requests. Git commands (if available) are read-only.
Never prints matched credential values, environment values, or Git remotes.
This is a heuristic scan, not proof that a repository is safe to publish.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import importlib.metadata as metadata
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


EXCLUDED_DIRS = {
    ".git", ".venv", "venv", "env", ".env", "__pycache__", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".idea", ".vscode", ".tox", ".nox",
    "node_modules", "site-packages", "dist", "build", "data", "reports",
    "logs", "output", "outputs", "audit", "tmp", "temp",
}
TEXT_SUFFIXES = {
    ".py", ".pyw", ".ipynb", ".md", ".txt", ".rst", ".json", ".toml",
    ".ini", ".cfg", ".yaml", ".yml", ".ps1", ".bat", ".cmd", ".sh",
    ".js", ".ts", ".html", ".htm", ".xml", ".sql",
}
DATA_SUFFIXES = {
    ".csv", ".parquet", ".feather", ".xlsx", ".xls", ".zip", ".gz",
    ".pkl", ".pickle", ".joblib", ".npy", ".npz", ".sqlite", ".db",
}
PRIVATE_DIRS = EXCLUDED_DIRS - {".git"}
MAX_SCAN_BYTES = 2_000_000
MAX_PRINT = 80
KNOWN_DISTRIBUTIONS = {
    "pandas": "pandas", "numpy": "numpy", "scipy": "scipy",
    "statsmodels": "statsmodels", "sklearn": "scikit-learn",
    "requests": "requests", "yfinance": "yfinance", "plotly": "plotly",
    "dash": "dash", "matplotlib": "matplotlib", "seaborn": "seaborn",
    "bs4": "beautifulsoup4", "lxml": "lxml", "pandas_datareader": "pandas-datareader",
    "dotenv": "python-dotenv", "openpyxl": "openpyxl", "pyarrow": "pyarrow",
    "joblib": "joblib", "tqdm": "tqdm", "fredapi": "fredapi",
    "pytz": "pytz", "dateutil": "python-dateutil", "numba": "numba",
    "yaml": "PyYAML", "PIL": "Pillow", "packaging": "packaging",
}
SECRET_NAME = re.compile(
    r"(?:api[_-]?key|access[_-]?key|secret|password|passwd|"
    r"access[_-]?token|auth[_-]?token|refresh[_-]?token|client[_-]?secret|"
    r"bearer[_-]?token|private[_-]?key|(?:^|[_-])token(?:$|[_-]))",
    re.I,
)
SECRET_ASSIGNMENT = re.compile(
    r"""(?i)["']?([\w-]*(?:api[_-]?key|access[_-]?key|secret|password|passwd|token|private[_-]?key)[\w-]*)["']?\s*[:=]\s*(['"])([^'"\r\n]+)\2"""
)
URL_SECRET = re.compile(
    r"""(?i)[?&](?:api[_-]?key|access[_-]?key|token|access_token|password|client_secret)=([^\s'"&#<>]+)"""
)
TOKEN_SIGNATURES = [
    ("private key material", re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----")),
    ("GitHub token-like value", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")),
    ("cloud access-key-like value", re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")),
    ("API token-like value", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("literal bearer credential", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]{20,}")),
    ("credential in URL", re.compile(r"(?i)\b(?:https?|postgres(?:ql)?|mysql)://[^\s/:@]+:[^\s/@]+@")),
]
ABSOLUTE_PATH = re.compile(
    r"""(?i)(?:[A-Z]:[\\/]+Users[\\/]+|/home/[^/\s]+/|/Users/[^/\s]+/)"""
)


def private_name(name: str) -> bool:
    n = name.lower()
    return (
        n == ".env" or (n.startswith(".env.") and n not in {".env.example", ".env.template"})
        or n.endswith((".pem", ".key", ".p12", ".pfx", ".kdbx"))
        or n in {"api_key.txt", "api_keys.txt", "id_rsa", "id_ed25519", "credentials.json", "secrets.json", ".netrc", ".npmrc", ".pypirc"}
        or bool(re.fullmatch(r"(?:credentials|secrets)(?:[-_.].+)?\.(?:json|yaml|yml|toml|ini|txt)", n))
    )


def is_placeholder(value: str) -> bool:
    value = value.strip()
    lower = value.lower()
    if not value or lower in {"none", "null", "changeme", "replace_me", "your_key", "your_api_key", "dummy", "example", "test", "redacted"}:
        return True
    if lower.startswith(("your_", "your-", "insert_", "replace_", "placeholder", "example_", "dummy_", "test_", "redacted", "<", "${", "$env:", "{")):
        return True
    return bool(re.fullmatch(r"[xX*._-]+", value))


def label_path(rel: Path) -> str:
    return rel.as_posix()


def entries(root: Path):
    for base, dirs, files in os.walk(root, followlinks=False):
        folder = Path(base)
        dirs[:] = sorted(
            d for d in dirs
            if d.lower() not in EXCLUDED_DIRS and not d.lower().startswith(".venv_")
            and not (folder / d).is_symlink()
            and not private_name(d)
        )
        for name in sorted(files):
            path = folder / name
            if not path.is_symlink() and path.is_file():
                yield path


def scan_python(text: str, rel: Path, imports: dict, hits: set, syntax: list):
    try:
        tree = ast.parse(text, filename=str(rel))
    except (SyntaxError, ValueError) as exc:
        syntax.append((label_path(rel), getattr(exc, "lineno", None) or 0))
        return
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports[alias.name.split(".")[0]].add(label_path(rel))
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            imports[node.module.split(".")[0]].add(label_path(rel))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            value = node.value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                for target in targets:
                    key = target.id if isinstance(target, ast.Name) else target.attr if isinstance(target, ast.Attribute) else ""
                    if SECRET_NAME.search(key) and not is_placeholder(value.value):
                        hits.add((label_path(rel), node.lineno, "literal credential assignment"))
        elif isinstance(node, ast.Call):
            # Detect literal defaults to environment lookups, which can
            # accidentally embed a secret even when getenv is used.
            fn = node.func
            is_getenv = isinstance(fn, ast.Attribute) and fn.attr == "getenv"
            is_environ_get = (
                isinstance(fn, ast.Attribute) and fn.attr == "get"
                and isinstance(fn.value, ast.Attribute) and fn.value.attr == "environ"
            )
            if is_getenv or is_environ_get:
                key = node.args[0] if node.args else None
                default = node.args[1] if len(node.args) >= 2 else next((kw.value for kw in node.keywords if kw.arg == "default"), None)
                if (
                    isinstance(key, ast.Constant) and isinstance(key.value, str)
                    and SECRET_NAME.search(key.value) and isinstance(default, ast.Constant)
                    and isinstance(default.value, str) and not is_placeholder(default.value)
                ):
                    hits.add((label_path(rel), node.lineno, "literal secret fallback"))


def audit_sources(root: Path):
    imports = defaultdict(set)
    hits, paths = set(), set()
    syntax, skipped, private_files = [], [], []
    scanned = Counter()
    reviewed_python = 0

    for path in entries(root):
        rel = path.relative_to(root)
        if private_name(path.name):
            private_files.append(label_path(rel))
            continue
        if path.resolve() == Path(__file__).resolve():
            # Do not flag the scanner's own example patterns.
            continue
        if path.suffix.lower() not in TEXT_SUFFIXES and path.name not in {".gitignore", ".env.example", ".env.template", "Dockerfile", "Makefile"}:
            continue
        try:
            if path.stat().st_size > MAX_SCAN_BYTES:
                skipped.append((label_path(rel), "over 2 MB"))
                continue
            text = path.read_text(encoding="utf-8-sig", errors="strict")
        except (OSError, UnicodeError):
            skipped.append((label_path(rel), "unreadable/non-UTF-8"))
            continue
        scanned[path.suffix.lower() or "configuration"] += 1

        if path.suffix.lower() in {".py", ".pyw"}:
            reviewed_python += 1
            scan_python(text, rel, imports, hits, syntax)

        for lineno, line in enumerate(text.splitlines(), 1):
            for match in SECRET_ASSIGNMENT.finditer(line):
                if not is_placeholder(match.group(3)):
                    hits.add((label_path(rel), lineno, "credential-like assignment"))
            for match in URL_SECRET.finditer(line):
                if not is_placeholder(match.group(1)):
                    hits.add((label_path(rel), lineno, "literal URL credential"))
            for kind, pattern in TOKEN_SIGNATURES:
                if pattern.search(line):
                    hits.add((label_path(rel), lineno, kind))
            if ABSOLUTE_PATH.search(line):
                paths.add((label_path(rel), lineno))

    # Include private directory existence without opening their contents.
    for folder in root.iterdir():
        if folder.name.lower() in {".env", "secrets", "credentials"} and folder.is_dir():
            private_files.append(folder.name + "/")
    return imports, hits, paths, syntax, skipped, private_files, scanned, reviewed_python


def dependency_audit(root: Path, imports: dict):
    local_names = {x.stem for x in root.glob("*.py")}
    if (root / "src").is_dir():
        local_names.add("src")
        local_names.update(x.stem for x in (root / "src").rglob("*.py"))
        local_names.update(x.name for x in (root / "src").iterdir() if x.is_dir())
    try:
        package_map = metadata.packages_distributions()
    except Exception:
        package_map = {}
    rows = []
    for name in sorted(imports, key=str.casefold):
        if name in sys.stdlib_module_names or name in local_names or name == "__future__":
            continue
        distributions = [KNOWN_DISTRIBUTIONS[name]] if name in KNOWN_DISTRIBUTIONS else package_map.get(name, [])
        if len(distributions) != 1:
            rows.append((name, "REVIEW: ambiguous/unmapped", str(len(imports[name]))))
            continue
        dist = distributions[0]
        try:
            version = metadata.version(dist)
        except metadata.PackageNotFoundError:
            version = "NOT INSTALLED"
        rows.append((dist, version, str(len(imports[name]))))
    return sorted(set(rows), key=lambda x: x[0].lower())


def file_category(rel: Path) -> str | None:
    parts = tuple(x.lower() for x in rel.parts)
    name = rel.name.lower()
    if private_name(name):
        return "private credential file"
    if any(p in PRIVATE_DIRS or p.startswith(".venv_") for p in parts[:-1]):
        return "local/private directory"
    if rel.suffix.lower() in DATA_SUFFIXES:
        return "data/model/archive file"
    if rel.suffix.lower() in {".html", ".htm", ".pdf", ".png", ".jpg", ".jpeg", ".svg"}:
        return "generated output (review)"
    if name.endswith(".log"):
        return "log file"
    return None


def git_read(root: Path, *args: str):
    # Prevent optional index refresh and interactive prompts.
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0")
    try:
        return subprocess.run(
            ["git", "-C", str(root), *args],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            check=False, timeout=30, env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def audit_git(root: Path):
    if not shutil.which("git"):
        print("Git installed: NO (or not on PATH)")
        return "REVIEW", [], False
    print("Git installed: YES")
    probe = git_read(root, "rev-parse", "--show-toplevel")
    if probe is None:
        print("Git repository detection failed.")
        return "REVIEW", [], False
    if probe.returncode != 0:
        print("Git repository: not initialised/detected")
        return "NOT INITIALISED", [], False
    top = Path(os.fsdecode(probe.stdout.rstrip(b"\r\n"))).resolve()
    if top != root:
        print("Git repository: project lies within a parent repository; review scope.")
        return "REVIEW PARENT", [], False
    print("Git repository: project root")
    index = git_read(root, "ls-files", "-z")
    if index is None or index.returncode != 0:
        print("Tracked-file inspection failed.")
        return "REVIEW", [], False
    tracked = [Path(os.fsdecode(x)) for x in index.stdout.split(b"\x00") if x]
    risky = [(label_path(x), file_category(x)) for x in tracked if file_category(x)]
    head = git_read(root, "rev-parse", "--verify", "HEAD")
    has_history = head is not None and head.returncode == 0
    print(f"Tracked/staged paths: {len(tracked)}")
    print(f"Tracked paths requiring publication review: {len(risky)}")
    print(f"Existing commit history: {'YES -- history not scanned' if has_history else 'No commit detected'}")
    return "ROOT REPOSITORY", risky, has_history


def inventory(root: Path):
    print("\n[1] PROJECT INVENTORY")
    for directory in ("src", "data/raw", "data/processed", "data/audit", "reports"):
        path = root / directory
        if not path.is_dir():
            print(f"{directory}: MISSING")
            continue
        count = total = 0
        errors = 0
        for base, dirs, files in os.walk(path, followlinks=False):
            dirs[:] = [d for d in dirs if d not in {".git", "__pycache__", ".venv"} and not (Path(base) / d).is_symlink()]
            for name in files:
                f = Path(base) / name
                try:
                    if f.is_file() and not f.is_symlink():
                        count += 1
                        total += f.stat().st_size
                except OSError:
                    errors += 1
        print(f"{directory}: {count} files | {total / 1024**2:.2f} MiB" + (f" | unreadable: {errors}" if errors else ""))
    for name in ("README.md", ".gitignore", "requirements.txt", "pyproject.toml", "LICENSE"):
        print(f"{name}: {'present' if (root / name).is_file() else 'not found'}")


def print_items(rows):
    rows = sorted(rows)
    for row in rows[:MAX_PRINT]:
        print("  " + " | ".join(str(x) for x in row))
    if len(rows) > MAX_PRINT:
        print(f"  ... {len(rows)-MAX_PRINT} more (display capped)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent,
                        help="Project root (default: parent of src/)")
    args = parser.parse_args()
    root = args.root.resolve()
    if not (root / "src").is_dir():
        print("ERROR: expected src/ under project root. Save this script in src/ or use --root.")
        return 2

    print("MILESTONE 7C.3A - READ-ONLY PUBLICATION AUDIT")
    print("Python:", sys.version.split()[0])
    inventory(root)

    print("\n[2] SOURCE / CREDENTIAL / PORTABILITY REVIEW")
    imports, hits, paths, syntax, skipped, private, scanned, python_count = audit_sources(root)
    print(f"Text files scanned: {sum(scanned.values())} (Python: {python_count})")
    print(f"Private credential file candidates (contents not read): {len(private)}")
    print_items((f,) for f in private)
    print(f"Credential-like findings: {len(hits)} (values redacted; verify locally)")
    print_items(hits)
    print(f"Machine-specific path references: {len(paths)}")
    print_items(paths)
    print(f"Python syntax parse failures: {len(syntax)}")
    print_items(syntax)
    print(f"Eligible text files skipped: {len(skipped)}")
    print_items(skipped)
    print("Data, generated reports, environment/cache directories and Git history are excluded from text scan.")

    print("\n[3] IMPORT-BASED DEPENDENCY CANDIDATES")
    deps = dependency_audit(root, imports)
    print("Distribution | installed version/status | importing source files")
    for name, version, count in deps:
        print(f"  {name} | {version} | {count}")
    print("Static imports only: optional/dynamic dependencies need manual review.")

    print("\n[4] GIT INDEX REVIEW")
    git_status, risky, has_history = audit_git(root)
    print_items(risky)

    print("\n[5] SUMMARY")
    print(f"Credential candidates: {len(hits)}")
    print(f"Private files to exclude: {len(private)}")
    print(f"Machine-specific references: {len(paths)}")
    print(f"Syntax failures: {len(syntax)}")
    print(f"Eligible files skipped: {len(skipped)}")
    print(f"Git status: {git_status}")
    print(f"Tracked paths requiring review: {len(risky)}")
    print(f"Existing commit history requires separate review: {'YES' if has_history else 'not verified / no commit detected'}")
    print("Publication decision: MANUAL REVIEW REQUIRED")
    print("No changes made. No project scripts run. No network requests.")
    print("Do not upload raw data, unreviewed derived datasets/HTML, keys or local configurations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
