"""Locations used by the package: the repository, its results folder, and the
workspace one level up that holds external code (LTdecode, QDistRnd)."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent
RESULTS = REPO / "results"
