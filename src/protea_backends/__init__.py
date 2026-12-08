"""Protein language model embedding backends for the PROTEA stack."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _distribution_version

#: The installed distribution's version: pyproject.toml holds the one version
#: string, and a source tree read without installing it reports "0+unknown".
try:
    __version__ = _distribution_version("protea-backends")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = ["__version__"]
