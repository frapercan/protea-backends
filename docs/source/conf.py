"""Sphinx configuration for ``protea-backends``."""

from __future__ import annotations

import os
import sys
from importlib.metadata import version as _pkg_version

# Make the source tree importable so autodoc can resolve symbols
# without an installed wheel.
sys.path.insert(0, os.path.abspath("../../src"))

# ── Project info ─────────────────────────────────────────────
project = "protea-backends"
author = "Francisco Miguel Pérez Canales"
copyright = "2026, Francisco Miguel Pérez Canales"

try:
    release = _pkg_version("protea-backends")
except Exception:
    # pyproject.toml holds the one version string; a tree built without
    # installing the package has no version to show.
    release = "0+unknown"
version = release

# ── Extensions ───────────────────────────────────────────────
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
]

autosummary_generate = True
autodoc_default_options = {
    "members": True,
    "show-inheritance": True,
    "special-members": "__init__",
    "exclude-members": "__weakref__,__init_subclass__,__subclasshook__",
}
autodoc_typehints = "description"
napoleon_google_docstring = True
napoleon_numpy_docstring = False

# Heavy ML deps and protea-contracts live outside the docs build
# environment. autodoc would otherwise crash trying to import them;
# mock them out here so autodoc can introspect signatures from source.
autodoc_mock_imports = [
    "torch",
    "transformers",
    "sentencepiece",
    "esm",
    "protea_contracts",
]

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
}

# ── HTML output ──────────────────────────────────────────────
html_theme = "shibuya"
html_title = "protea-backends"
html_static_path: list[str] = []

templates_path = ["_templates"]
exclude_patterns: list[str] = []

master_doc = "index"
