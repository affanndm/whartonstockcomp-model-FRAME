"""Shared case fixture: every test reads the same guarded official YAML.

Keeping the fixture here prevents separate test files from inventing slightly
different Laura Gao timelines or WInS balances.
"""

from pathlib import Path

import pytest

from frame.case.config import load_case
from frame.case.models import CaseConfiguration

CASE_PATH = Path(__file__).resolve().parents[1] / "configs" / "case.yaml"


@pytest.fixture
def case_configuration() -> CaseConfiguration:
    """Return validated case facts, with no market or simulation assumptions."""
    return load_case(CASE_PATH)
