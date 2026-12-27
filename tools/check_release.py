"""Audit the exact Git tree to be published; this command never prints candidate secret values."""

import argparse
import hashlib
import re
import subprocess
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
FIGURE = "docs/assets/pipeline.png"
FIGURE_SHA256 = "f07a59980a2d557d329a186aa5fdc77ac9cb43aca2091d3c30db757c766c3ebe"
LIBRARY = "src/logic_tgrpo/prototypes.json"
LIBRARY_SHA256 = "461e9389f0ac5703148b09cdf2f3881c39cf5c3d375c6d1f396c58dfa7a9e2cc"
TOP_LEVEL = {
    ".dockerignore",
    ".gitattributes",
    ".gitignore",
    "CITATION.cff",
    "Dockerfile.solver",
    "README.md",
    "THIRD_PARTY_NOTICES.md",
    "pyproject.toml",
}
SUBTREES = {
    "src/logic_tgrpo/": {".py"},
    "tests/": {".py"},
    "tools/": {".py"},
    "docs/": {".md"},
    "licenses/": {".txt"},
    ".github/workflows/": {".yml"},
}
LOCAL_DIRS = {"data", "datasets", "models", "runs", "results", "outputs", "checkpoints", "artifacts"}
FLAGGED_TEXT = {
    "credential-like token": re.compile(
        r"\b(?:sk-[A-Za-z0-9_-]{18,}|hf_[A-Za-z0-9_-]{18,}|gh[pousr]_[A-Za-z0-9_]{25,}|"
        r"AKIA[A-Z0-9]{16}|xox[baprs]-[A-Za-z0-9-]{15,})\b"
    ),
    "assigned credential": re.compile(
        r"""(?im)^\s*(?:[a-z0-9_]*(?:api[_-]?key|password|access[_-]?token|client[_-]?secret))"""
        r"""\s*[:=]\s*["'][^"']{10,}["']"""
    ),
    "private key": re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----"),
    "machine-specific path": re.compile(
        r"(?i)(?:/(?:home|root|mnt)/[a-z0-9_.-]+/|[a-z]:[/\\][a-z0-9_ .-]+[/\\])"
    ),
    "Gurobi license configuration": re.compile(r"(?im)^\s*(?:WLSACCESSID|WLSSECRET)\s*="),
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def blob_entries(staged):
    args = ("ls-files", "--stage", "-z") if staged else ("ls-tree", "-r", "-z", "HEAD")
    for entry in git(*args).split(b"\0"):
        if not entry:
            continue
        attrs, path = entry.split(b"\t", 1)
        mode, second, third = attrs.decode("ascii").split()
        yield path.decode("utf-8"), mode, second if staged else third


def allowed(path):
    item = PurePosixPath(path)
    if path in TOP_LEVEL or path in {FIGURE, LIBRARY}:
        return True
    if any(
        part.casefold() in LOCAL_DIRS or part.casefold().startswith("checkpoint-")
        for part in item.parts[:-1]
    ):
        return False
    return any(
        path.startswith(prefix) and item.suffix in suffixes for prefix, suffixes in SUBTREES.items()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--staged", action="store_true", help="Audit the full Git index instead of HEAD."
    )
    args = parser.parse_args()
    entries = list(blob_entries(args.staged))
    if not entries:
        parser.exit(1, "No Git files to audit. Stage the code first.\n")
    problems = []
    for missing in sorted({FIGURE, LIBRARY} - {path for path, _, _ in entries}):
        problems.append(f"{missing}: missing release asset")
    for path, mode, oid in entries:
        if mode not in {"100644", "100755"} or not allowed(path):
            problems.append(f"{path}: unapproved path or file type")
            continue
        raw = git("cat-file", "blob", oid)
        if path == FIGURE:
            if hashlib.sha256(raw).hexdigest() != FIGURE_SHA256:
                problems.append(f"{path}: expected the reviewed Figure 1 PNG")
            continue
        if path == LIBRARY and hashlib.sha256(raw).hexdigest() != LIBRARY_SHA256:
            problems.append(f"{path}: expected the reviewed library of 17 prototypes")
        if len(raw) > 256 * 1024 or b"\x00" in raw:
            problems.append(f"{path}: oversized or binary content")
            continue
        try:
            contents = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            problems.append(f"{path}: not UTF-8 text")
            continue
        for reason, pattern in FLAGGED_TEXT.items():
            if match := pattern.search(contents):
                line = contents.count("\n", 0, match.start()) + 1
                problems.append(f"{path}:{line}: {reason}")
    if problems:
        parser.exit(1, "\n".join(problems) + "\n")
    print(f"Audited {len(entries)} Git files: code, documents, Figure 1 and prototypes checked.")


if __name__ == "__main__":
    main()
