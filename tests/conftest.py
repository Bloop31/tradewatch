import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _run_from_repo_root() -> None:
    """Config and corpus paths are relative to the repo root."""
    os.chdir(ROOT)
