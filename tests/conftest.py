from pathlib import Path

import pytest

from frame.case.config import load_case
from frame.case.models import CaseConfiguration

CASE_PATH = Path(__file__).resolve().parents[1] / "configs" / "case.yaml"


@pytest.fixture
def case_configuration() -> CaseConfiguration:
    return load_case(CASE_PATH)
