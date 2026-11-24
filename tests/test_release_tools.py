from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from changelog_section import section  # noqa: E402

import picasso  # noqa: E402


def test_changelog_has_a_section_for_the_current_version() -> None:
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    notes = section(text, f"v{picasso.__version__}")
    assert "### Added" in notes
    assert "## [" not in notes
    assert "]: https://" not in notes


def test_missing_version_is_an_error() -> None:
    with pytest.raises(SystemExit, match="no section"):
        section("## [1.0.0]\n- x\n", "v9.9.9")


def test_worker_version_matches_package_version() -> None:
    csproj = (ROOT / "winml" / "src" / "Picasso.WinML" / "Picasso.WinML.csproj").read_text(
        encoding="utf-8"
    )
    assert f"<Version>{picasso.__version__}</Version>" in csproj
