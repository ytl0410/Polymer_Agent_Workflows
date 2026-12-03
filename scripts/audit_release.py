#!/usr/bin/env python3
"""Check the pristine source-only release without importing workflow modules."""
import ast
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {".py", ".sh", ".sbatch", ".env", ".json", ".md", ".txt"}
# Build patterns from parts so the audit does not flag its own source.
PRIVATE = re.compile(
    r"/" + r"(?:srv/home|Users|Volumes|scratch/user|mnt/cephfs)/"
    r"|[a-zA-Z0-9._%+-]+@" + r"[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
    r"|https://" + r"(?!example\.)[^\s'\"]*\.openai\.azure\.com"
)
TOKEN = re.compile(r"-----BEGIN " + r"(?:RSA |OPENSSH |EC )?PRIVATE KEY"
                   r"|\b" + r"sk-[A-Za-z0-9_-]{20,}")

def inspect(root=ROOT):
    errors = []
    files = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            errors.append(relative + ": symlinks are not allowed")
            continue
        if not path.is_file():
            continue
        if path.suffix not in ALLOWED and path.name != ".gitignore":
            errors.append(relative + ": non-allowlisted file")
            continue
        text = path.read_text(encoding="utf-8")
        files.append(relative)
        if "\x00" in text or PRIVATE.search(text) or TOKEN.search(text):
            errors.append(relative + ": private or binary content")
        if path.suffix == ".py":
            try:
                tree = ast.parse(text, filename=relative)
                compile(tree, relative, "exec")
                for node in ast.walk(tree):
                    if isinstance(node, ast.keyword) and node.arg in {
                        "api_key", "azure_endpoint", "azure_deployment", "password"
                    } and isinstance(node.value, ast.Constant) and node.value.value:
                        errors.append(relative + ": hardcoded credential/deployment argument")
            except (SyntaxError, ValueError) as exc:
                errors.append(relative + ": " + str(exc))
        if path.suffix in {".sh", ".sbatch", ".env"}:
            result = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
            if result.returncode:
                errors.append(relative + ": shell syntax error: " + result.stderr.strip())
    return files, errors

if __name__ == "__main__":
    files, errors = inspect()
    for error in errors:
        print(error)
    print(f"Checked {len(files)} text files; findings={len(errors)}")
    sys.exit(bool(errors))
