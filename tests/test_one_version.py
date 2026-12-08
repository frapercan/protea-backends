"""One version string: pyproject.toml holds it, and what repeats it agrees.

The package and its documentation read the version from the installed
distribution; the changelog's newest release entry is checked against
pyproject.toml, the one place the version is written.
"""

from __future__ import annotations

import importlib.metadata
import re
from pathlib import Path

import protea_backends

ROOT = Path(__file__).resolve().parents[1]


def _declared() -> str:
    """The version pyproject.toml declares: the first ``version`` key, [tool.poetry]'s."""
    declared = re.search(
        r'^version = "(\d+\.\d+\.\d+)"$',
        (ROOT / "pyproject.toml").read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    assert declared is not None, "pyproject.toml declares no version"
    return declared.group(1)


def test_the_newest_released_changelog_entry_is_the_declared_version() -> None:
    entry = re.search(
        r"^## \[(\d+\.\d+\.\d+)\]",
        (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    assert entry is not None, "the changelog has no release entry"
    assert entry.group(1) == _declared()


def test_the_package_writes_no_version_of_its_own() -> None:
    try:
        installed = importlib.metadata.version("protea-backends")
    except importlib.metadata.PackageNotFoundError:
        installed = "0+unknown"
    assert protea_backends.__version__ == installed
    source = (ROOT / "src" / "protea_backends" / "__init__.py").read_text(encoding="utf-8")
    assert not re.search(r"__version__\s*=\s*[\"']\d+\.\d+", source)
