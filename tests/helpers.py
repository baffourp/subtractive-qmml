"""Shared fixtures for the test suite.

Paths resolve from the repository root, so the suite runs from any
working directory.
"""

from pathlib import Path

from ase.io import read

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SCRIPTS = ROOT / "scripts"
CLUSTER = DATA / "ethanol_water.xyz"
SMALL = DATA / "ethanol_4w.xyz"
MDSTART = DATA / "md_start.xyz"


def load(path):
    """Read a structure with periodicity off, as every driver does."""
    a = read(str(path))
    a.pbc = False
    return a
