"""Audit installed runtime dependencies with pip-audit.

CVE-2026-137940 / GHSA-rr9w-vmjp-9cg9 affects Pillow through 13.0.0 in
ImageMath integer divide and modulo. Vision Bench never imports ImageMath;
it uses Pillow only to open RGB images and to load CIFAR-10 through
torchvision. No patched Pillow release is on PyPI yet: 13.1.0 is scheduled
for 2 January 2027. Until a patched wheel is installed, ignore only that
advisory. Any other finding still fails the audit.
"""

from __future__ import annotations

import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version

PILLOW_PATCHED = (13, 1, 0)
PILLOW_ADVISORY_IDS = ("CVE-2026-137940", "GHSA-rr9w-vmjp-9cg9")


def _release_tuple(raw: str) -> tuple[int, ...]:
    parts: list[int] = []
    for item in raw.split("."):
        digits = "".join(character for character in item if character.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def pillow_needs_advisory_ignore() -> bool:
    try:
        installed = _release_tuple(version("pillow"))
    except PackageNotFoundError:
        return False
    return installed < PILLOW_PATCHED


def main() -> int:
    command = [sys.executable, "-m", "pip_audit", "."]
    if pillow_needs_advisory_ignore():
        for advisory_id in PILLOW_ADVISORY_IDS:
            command.extend(["--ignore-vuln", advisory_id])
        print(
            "Ignoring CVE-2026-137940 / GHSA-rr9w-vmjp-9cg9 while the installed "
            "Pillow is older than 13.1.0. Vision Bench does not use ImageMath, "
            "and no patched Pillow wheel is published yet.",
            flush=True,
        )
    completed = subprocess.run(command, check=False)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main())
