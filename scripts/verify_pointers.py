#!/usr/bin/env python3
"""Static pre-bundle preflight check: verify all bundle version pointers agree.

CPU-only, stdlib-only check. Inspects all four bundle pointer sites:
  1. approach2_worker/config.py   -> WORKER_BUNDLE_VERSION
  2. approach2_engine/config.py   -> DEFAULT_WORKER_BUNDLE_URL
  3. runpod/bootstrap.sh          -> BUNDLE_URL default
  4. runpod/orchestrator.py       -> DEFAULT_BUNDLE_URL

Exits 0 iff every pointer is found and references the exact same bundle version
(and matches --expected when supplied). Exits 1 on any missing or mismatched
pointer.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

POINTER_SPECS: List[Tuple[str, Path, re.Pattern[str]]] = [
    (
        "approach2_worker/config.py:WORKER_BUNDLE_VERSION",
        REPO_ROOT / "approach2_worker" / "config.py",
        re.compile(r'WORKER_BUNDLE_VERSION\s*(?::\s*str\s*)?=\s*["\'](v[0-9a-z]+)["\']'),
    ),
    (
        "approach2_engine/config.py:DEFAULT_WORKER_BUNDLE_URL",
        REPO_ROOT / "approach2_engine" / "config.py",
        re.compile(
            r'DEFAULT_WORKER_BUNDLE_URL\s*(?::\s*str\s*)?=\s*\(?[^)\n]*(?:\n[^)\n]*)*?a2_worker_bundle_(v[0-9a-z]+)\.zip',
        ),
    ),
    (
        "runpod/bootstrap.sh:BUNDLE_URL",
        REPO_ROOT / "runpod" / "bootstrap.sh",
        re.compile(r'BUNDLE_URL="\$\{BUNDLE_URL:-[^}]*a2_worker_bundle_(v[0-9a-z]+)\.zip\}"'),
    ),
    (
        "runpod/orchestrator.py:DEFAULT_BUNDLE_URL",
        REPO_ROOT / "runpod" / "orchestrator.py",
        re.compile(
            r'DEFAULT_BUNDLE_URL\s*(?::\s*str\s*)?=\s*\(?[^)\n]*(?:\n[^)\n]*)*?a2_worker_bundle_(v[0-9a-z]+)\.zip',
        ),
    ),
]


def check_pointers(expected: Optional[str] = None) -> Tuple[bool, Dict[str, Optional[str]], List[str]]:
    """Parse all pointer files and return `(ok, versions_by_name, errors)`."""
    versions: Dict[str, Optional[str]] = {}
    errors: List[str] = []

    for label, path, pattern in POINTER_SPECS:
        if not path.is_file():
            versions[label] = None
            errors.append(f"MISSING FILE: {label} ({path})")
            continue
        text = path.read_text(encoding="utf-8")
        m = pattern.search(text)
        if not m:
            versions[label] = None
            errors.append(f"POINTER NOT FOUND: {label} in {path}")
            continue
        versions[label] = m.group(1)

    found = {v for v in versions.values() if v is not None}
    if len(found) > 1:
        errors.append(
            "VERSION MISMATCH across pointers: "
            + ", ".join(f"{k}={v}" for k, v in versions.items())
        )
    elif len(found) == 1 and expected is not None:
        only_ver = next(iter(found))
        if only_ver != expected:
            errors.append(f"EXPECTED {expected!r}, found {only_ver!r}")

    ok = len(errors) == 0 and len(found) == 1
    return ok, versions, errors


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify all worker bundle version pointers are in sync."
    )
    parser.add_argument(
        "--expected",
        default=None,
        help="Optional expected version tag (e.g. v97).",
    )
    args = parser.parse_args(argv)

    ok, versions, errors = check_pointers(expected=args.expected)
    for label, ver in versions.items():
        print(f"  {label} -> {ver or 'MISSING'}")

    if not ok:
        for err in errors:
            print(f"FAIL: {err}", file=sys.stderr)
        return 1

    agreed = next(iter(versions.values()))
    print(f"PASS: all {len(versions)} bundle pointers agree on {agreed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
