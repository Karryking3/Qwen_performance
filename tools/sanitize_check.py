#!/usr/bin/env python3
"""Public-repo sanitization & hygiene gate for Qwen_Extreme_Performance.

Checks tracked/working files for:
  1. Unsanitized private IPv4 addresses (10.x.x.x, 172.16-31.x.x, 192.168.x.x)
  2. Common secret/token patterns (GitHub PAT, AWS keys, private keys)
  3. Hardcoded personal home paths (/Users/<name>/, /home/<name>/)
  4. Oversized binary artifacts (> 5 MB) that should live in GitHub Releases instead of git

Add `# sanitize-ok` on a line to explicitly allow a false positive.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_FILE_BYTES = 5 * 1024 * 1024

SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules"}
SKIP_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".ico", ".woff", ".woff2", ".pdf"}

RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "Private IPv4 address",
        re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3})\b"),
    ),
    (
        "Potential secret or token",
        re.compile(r"(?:ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)"),
    ),
    (
        "Hardcoded local user home path",
        re.compile(r"(?:/Users/[A-Za-z0-9._-]+/|/home/(?!datasets/|workspace/|runner/|ubuntu/)[A-Za-z0-9._-]+/)"),
    ),
]


def scan_repo() -> list[str]:
    findings: list[str] = []
    for path in sorted(ROOT.rglob("*")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if not path.is_file():
            continue

        rel = path.relative_to(ROOT)
        if rel == Path("tools/sanitize_check.py"):
            continue

        size = path.stat().st_size
        if size > MAX_FILE_BYTES:
            findings.append(f"{rel}: file size {size / (1024*1024):.2f} MB exceeds 5 MB limit (use GitHub Releases)")
            continue

        if path.suffix.lower() in SKIP_EXTS:
            continue

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        for lineno, line in enumerate(text.splitlines(), start=1):
            if "sanitize-ok" in line:
                continue
            for label, pattern in RULES:
                match = pattern.search(line)
                if match:
                    findings.append(f"{rel}:{lineno}: [{label}] matched `{match.group(0)}`")

    return findings


def main() -> int:
    findings = scan_repo()
    if findings:
        print("Sanitize check failed (GitHub Public safety gate):", file=sys.stderr)
        for item in findings:
            print(f"  - {item}", file=sys.stderr)
        return 1
    print("OK: sanitize check passed (no private IPs, tokens, personal paths, or oversized binaries).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
