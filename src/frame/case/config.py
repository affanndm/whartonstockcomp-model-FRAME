"""Explicit loading of the source-controlled competition case configuration."""

from pathlib import Path

import yaml

from frame.case.models import CaseConfiguration


def load_case(path: Path) -> CaseConfiguration:
    """Parse YAML and reject any departure from exact official facts."""
    with path.open("r", encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    return CaseConfiguration.model_validate(document)
