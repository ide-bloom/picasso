"""Print the CHANGELOG.md section for a version (used for GitHub Release notes).

Usage: python scripts/changelog_section.py v0.1.0 [CHANGELOG.md]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


def section(text: str, version: str) -> str:
    version = version.removeprefix("v")
    lines = text.splitlines()
    start = None
    heading = re.compile(rf"^## \[{re.escape(version)}\]")
    for i, line in enumerate(lines):
        if start is None and heading.match(line):
            start = i + 1
        elif start is not None and line.startswith("## "):
            return "\n".join(lines[start:i]).strip() + "\n"
    if start is None:
        raise SystemExit(f"CHANGELOG has no section for {version}")
    body = [line for line in lines[start:] if not re.match(r"^\[[^\]]+\]: ", line)]
    return "\n".join(body).strip() + "\n"


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("CHANGELOG.md")
    sys.stdout.write(section(path.read_text(encoding="utf-8"), sys.argv[1]))


if __name__ == "__main__":
    main()
