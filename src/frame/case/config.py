"""Load official case YAML into the guarded long-term and WInS models.

YAML is an input format, not an authority to change the competition facts.
The model validators enforce the reviewed dates, amounts, and separation.
"""

from pathlib import Path

import yaml

from frame.case.models import CaseConfiguration


def load_case(path: Path) -> CaseConfiguration:
    """Parse YAML and reject any departure from exact official facts."""
    # Safe loading disallows arbitrary YAML object construction. Parsing alone
    # is insufficient: model_validate also checks exact competition values.
    with path.open("r", encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    return CaseConfiguration.model_validate(document)
