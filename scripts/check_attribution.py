#!/usr/bin/env python3
"""Block tool-attribution text and scratch paths from entering the repository.

Project rule: no file, commit message or metadata may credit a code-generation tool,
and no committed file may contain local scratch paths. The patterns are stored
base64-encoded so that this script does not match itself.

Usage:
  check_attribution.py --staged            # staged files (pre-commit hook)
  check_attribution.py --all               # every tracked file (CI, audits)
  check_attribution.py --message FILE      # a commit message (commit-msg hook)
  check_attribution.py --commits A..B      # commit messages and authors in a range (CI)
"""

from __future__ import annotations

import argparse
import base64
import re
import subprocess
import sys

_ENCODED = (
    "Y2xhdWRlCmFudGhyb3BpYwpjby1hdXRob3JlZC1ieQpjaGF0Z3B0CmNvcGlsb3QKXGJncHQtPzQKXGJncHQtPzUK"
    "XGJnZW1pbmlcYgpcYmFpWy0gXShnZW5lcmF0ZWR8YXNzaXN0ZWR8d3JpdHRlbilcYgood3JpdHRlbnxnZW5lcmF0"
    "ZWR8YXNzaXN0ZWQpICh3aXRofGJ5KSAoYW4/ICk/KGFpfGxsbSlcYgovcHJpdmF0ZS90bXAvClxiY29kZXhcYg=="
)
PATTERNS = [re.compile(p, re.IGNORECASE) for p in base64.b64decode(_ENCODED).decode().splitlines()]


def _git(*args: str) -> bytes:
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout


def scan_text(label: str, text: str) -> list[str]:
    hits = []
    for lineno, line in enumerate(text.splitlines(), 1):
        for pat in PATTERNS:
            if pat.search(line):
                hits.append(f"{label}:{lineno}: matches blocked pattern #{PATTERNS.index(pat)}")
    return hits


def _decode(blob: bytes) -> str | None:
    if b"\0" in blob[:8192]:
        return None  # binary file
    return blob.decode("utf-8", errors="replace")


def scan_files(paths: list[str], staged: bool) -> list[str]:
    hits = []
    for path in paths:
        hits += scan_text(f"(path) {path}", path)
        blob = _git("show", f":{path}") if staged else open(path, "rb").read()
        text = _decode(blob)
        if text is not None:
            hits += scan_text(path, text)
    return hits


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--staged", action="store_true")
    g.add_argument("--all", action="store_true")
    g.add_argument("--message")
    g.add_argument("--commits")
    a = ap.parse_args()

    if a.staged:
        out = _git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z")
        hits = scan_files([p for p in out.decode().split("\0") if p], staged=True)
    elif a.all:
        out = _git("ls-files", "-z")
        hits = scan_files([p for p in out.decode().split("\0") if p], staged=False)
    elif a.message:
        with open(a.message, encoding="utf-8") as f:
            hits = scan_text("commit message", f.read())
    else:
        log = _git("log", "--format=%H%n%an <%ae>%n%cn <%ce>%n%B%n----", a.commits).decode()
        hits = scan_text(f"commits {a.commits}", log)

    for h in hits:
        print(h, file=sys.stderr)
    if hits:
        print(f"\n{len(hits)} blocked match(es). Remove them before committing.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
